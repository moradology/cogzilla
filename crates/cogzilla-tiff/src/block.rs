//! Checked TIFF block descriptors and typed band decoding.

use cogzilla_codec::{
    BlockDecodeOptions, BlockLayout, CodecError, DecodedBlock, MaskBlockLayout, PlanarConfig,
    TileNodata, decode_block, decode_mask_tile_rows, decode_tile_rows_unmasked_with_nodata,
};
use cogzilla_raster::{BandIndex, ByteRange, Sample, SampleType, SampleValue, Size};

use crate::{CogIndex, IfdMeta, MaskIfdMeta, TiffError, TileLocation};

/// Lookup result for a paired internal transparency mask tile or planar alpha-plane tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidecarTileRange {
    /// Non-empty sidecar tile at `(offset, len)` bytes in the TIFF stream.
    Present {
        /// Byte offset from the start of the TIFF stream.
        offset: u64,
        /// Compressed byte length of the sidecar tile.
        len: u32,
    },
    /// Sparse (`byte_count == 0`) mask/alpha tile — 100% transparent, zero I/O needed.
    SparseTransparent,
    /// Not applicable (e.g. no sidecar, querying the alpha plane itself, or out of bounds).
    NotApplicable,
}

impl SidecarTileRange {
    /// Return the half-open [`ByteRange`] when `self` is [`Self::Present`] and does not overflow `u64`.
    #[inline]
    pub const fn byte_range(self) -> Option<ByteRange> {
        match self {
            Self::Present { offset, len } => ByteRange::from_offset_len(offset, len as u64),
            Self::SparseTransparent | Self::NotApplicable => None,
        }
    }
}

/// One overlapping internal mask tile/strip slice contributing to a mismatched-grid data block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskOverlapPiece {
    /// Linear tile/strip index within the mask IFD.
    pub mask_idx: usize,
    /// Byte offset from the start of the TIFF stream.
    pub offset: u64,
    /// Compressed byte length of the mask tile/strip.
    pub len: u32,
    /// Actual stored row count of this mask tile/strip (`< mask.tile_height` on partial final strip).
    pub mask_rows: u32,
    /// Source X origin inside the decoded mask tile.
    pub src_x: u32,
    /// Source Y origin inside the decoded mask tile.
    pub src_y: u32,
    /// Destination X origin inside the data block's validity buffer.
    pub dst_x: u32,
    /// Destination Y origin inside the data block's validity buffer.
    pub dst_y: u32,
    /// Width of the overlapping pixel rectangle to copy.
    pub copy_w: u32,
    /// Height of the overlapping pixel rectangle to copy.
    pub copy_h: u32,
}

/// Resolution plan for an internal transparency mask IFD whose tile/strip grid may differ from
/// the data IFD's tile/strip grid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MaskBlockPlan {
    /// Fast path: mask IFD shares the exact tile/strip geometry of the data IFD.
    SameGrid(SidecarTileRange),
    /// Mismatched grid where every overlapping mask tile is sparse (`byte_count == 0`) or the
    /// data block lies outside the mask's valid image extent — 100% transparent, zero I/O needed.
    SparseTransparent,
    /// Mismatched grid requiring one or more overlapping mask tiles to be decoded and stitched
    /// into a `(dst_width × dst_height)` validity buffer at data-block stride.
    Stitched {
        /// Width of the destination data block in pixels (`ifd.tile_width`).
        dst_width: u32,
        /// Stored height of the destination data block in pixels (`ifd.block_height(tile_idx)`).
        dst_height: u32,
        /// Populated (`byte_count > 0`) mask tile overlaps to fetch and copy. Sparse overlaps
        /// are omitted because the stitched buffer is zero-initialized.
        pieces: Vec<MaskOverlapPiece>,
    },
}

impl MaskBlockPlan {
    /// Stitch pre-decoded mask blocks (resolved by `mask_idx` via `get_decoded`) into a
    /// `(dst_width × dst_height)` validity buffer (`0` = nodata, `255` = valid) at data-block
    /// stride. Callers decoding multiple data tiles that overlap the same larger mask block
    /// (e.g. a single-strip mask spanning many data tiles) can decode each `mask_idx` once and
    /// share the decoded buffer across tiles.
    pub fn stitch_from_decoded<'b>(
        mask_ifd: &MaskIfdMeta,
        dst_width: u32,
        dst_height: u32,
        pieces: &[MaskOverlapPiece],
        mut get_decoded: impl FnMut(usize) -> Option<&'b [u8]>,
    ) -> Result<Vec<u8>, CodecError> {
        let dst_w = dst_width as usize;
        let dst_h = dst_height as usize;
        let src_w = mask_ifd.tile_width as usize;
        let mut out = vec![0u8; dst_w.saturating_mul(dst_h)];
        for piece in pieces {
            let decoded = get_decoded(piece.mask_idx).ok_or_else(|| {
                CodecError::Unsupported(
                    "missing pre-decoded mask block for stitched internal mask".into(),
                )
            })?;
            let copy_w = piece.copy_w as usize;
            let copy_h = piece.copy_h as usize;
            let src_x = piece.src_x as usize;
            let src_y = piece.src_y as usize;
            let dst_x = piece.dst_x as usize;
            let dst_y = piece.dst_y as usize;
            for row in 0..copy_h {
                let s_off = (src_y + row).saturating_mul(src_w).saturating_add(src_x);
                let d_off = (dst_y + row).saturating_mul(dst_w).saturating_add(dst_x);
                if let (Some(src_slice), Some(dst_slice)) = (
                    decoded.get(s_off..s_off.saturating_add(copy_w)),
                    out.get_mut(d_off..d_off.saturating_add(copy_w)),
                ) {
                    dst_slice.copy_from_slice(src_slice);
                }
            }
        }
        Ok(out)
    }

    /// Decode and stitch `piece_bytes` (aligned 1-to-1 with `pieces`) into a `(dst_width × dst_height)`
    /// validity buffer (`0` = nodata, `255` = valid) at data-block stride.
    pub fn decode_stitched(
        mask_ifd: &MaskIfdMeta,
        dst_width: u32,
        dst_height: u32,
        pieces: &[MaskOverlapPiece],
        piece_bytes: &[&[u8]],
    ) -> Result<Vec<u8>, CodecError> {
        if pieces.len() != piece_bytes.len() {
            return Err(CodecError::Unsupported(
                "mismatched mask piece byte count for stitched internal mask decode".into(),
            ));
        }
        let mut decoded_pieces = Vec::with_capacity(pieces.len());
        for (piece, bytes) in pieces.iter().zip(piece_bytes.iter()) {
            decoded_pieces.push(decode_mask_tile_rows(bytes, &mask_ifd.layout, piece.mask_rows)?);
        }
        let mut idx = 0usize;
        Self::stitch_from_decoded(mask_ifd, dst_width, dst_height, pieces, |_| {
            let slice = decoded_pieces.get(idx).map(Vec::as_slice);
            idx += 1;
            slice
        })
    }
}

/// Return `true` when `mask_ifd` shares the exact tile/strip block grid of `ifd`.
#[inline]
pub const fn mask_grid_matches_ifd(ifd: &IfdMeta, mask_ifd: &MaskIfdMeta) -> bool {
    mask_ifd.tile_width == ifd.tile_width
        && mask_ifd.tile_height == ifd.tile_height
        && mask_ifd.tiles_across == ifd.tiles_across
        && mask_ifd.tiles_down == ifd.tiles_down
}

/// Single source of truth for selecting which validity sidecar (if any) governs an [`IfdMeta`].
///
/// When `apply_mask` is true and an internal `mask_ifd` is present, that mask IFD
/// exclusively governs validity (so a planar or chunky alpha band is neither fetched nor applied
/// as a second validity mask, matching GDAL and ensuring `mask=255, alpha=0` remains valid).
#[derive(Debug, Clone, Copy)]
pub enum ValiditySidecar<'a> {
    /// No validity sidecar tile is required.
    None,
    /// An internal transparency mask IFD (`NewSubfileType & 4 != 0`), with matching or mismatched
    /// tile/strip geometry.
    Mask(&'a MaskIfdMeta),
    /// A separate alpha plane in a `PlanarConfig::Planar` IFD (0-based plane index).
    PlanarAlpha(usize),
}

impl<'a> ValiditySidecar<'a> {
    /// Resolve the single-tile sidecar byte range for linear tile index `tile_idx` in `ifd`.
    ///
    /// For a [`Self::Mask`] whose tile/strip grid differs from `ifd`, returns
    /// [`SidecarTileRange::NotApplicable`]; use [`Self::mask_block_plan`] to resolve all
    /// overlapping mask tiles.
    #[inline]
    pub fn tile_range(&self, ifd: &IfdMeta, tile_idx: u32) -> SidecarTileRange {
        let per_plane = ((ifd.tiles_across as usize) * (ifd.tiles_down as usize)).max(1);
        match *self {
            Self::None => SidecarTileRange::NotApplicable,
            Self::Mask(mask_ifd) => {
                if !mask_grid_matches_ifd(ifd, mask_ifd) {
                    return SidecarTileRange::NotApplicable;
                }
                let mask_idx = (tile_idx as usize) % per_plane;
                let Some(&len) = mask_ifd.tile_byte_counts.get(mask_idx) else {
                    return SidecarTileRange::NotApplicable;
                };
                if len == 0 {
                    return SidecarTileRange::SparseTransparent;
                }
                match mask_ifd.tile_offsets.get(mask_idx) {
                    Some(&offset) => SidecarTileRange::Present { offset, len },
                    None => SidecarTileRange::NotApplicable,
                }
            }
            Self::PlanarAlpha(alpha_plane) => {
                let plane = (tile_idx as usize) / per_plane;
                if plane == alpha_plane {
                    return SidecarTileRange::NotApplicable;
                }
                let alpha_idx = alpha_plane * per_plane + (tile_idx as usize) % per_plane;
                let Some(&offset) = ifd.tile_offsets.get(alpha_idx) else {
                    return SidecarTileRange::NotApplicable;
                };
                let Some(&len) = ifd.tile_byte_counts.get(alpha_idx) else {
                    return SidecarTileRange::NotApplicable;
                };
                if len == 0 {
                    SidecarTileRange::SparseTransparent
                } else {
                    SidecarTileRange::Present { offset, len }
                }
            }
        }
    }

    /// Resolve the [`MaskBlockPlan`] for linear tile index `tile_idx` in `ifd` when `self` is
    /// [`Self::Mask`]. Returns `None` for [`Self::None`] and [`Self::PlanarAlpha`].
    pub fn mask_block_plan(&self, ifd: &IfdMeta, tile_idx: u32) -> Option<MaskBlockPlan> {
        let mask_ifd = self.mask_ifd()?;
        if mask_grid_matches_ifd(ifd, mask_ifd) {
            return Some(MaskBlockPlan::SameGrid(self.tile_range(ifd, tile_idx)));
        }
        if ifd.tiles_across == 0
            || ifd.tiles_down == 0
            || ifd.tile_width == 0
            || ifd.tile_height == 0
            || mask_ifd.tiles_across == 0
            || mask_ifd.tiles_down == 0
            || mask_ifd.tile_width == 0
            || mask_ifd.tile_height == 0
        {
            return Some(MaskBlockPlan::SparseTransparent);
        }
        let per_plane = ((ifd.tiles_across as usize) * (ifd.tiles_down as usize)).max(1);
        let local_idx = (tile_idx as usize) % per_plane;
        let dtx = (local_idx as u32) % ifd.tiles_across;
        let dty = (local_idx as u32) / ifd.tiles_across;
        let dx0 = dtx.saturating_mul(ifd.tile_width);
        let dy0 = dty.saturating_mul(ifd.tile_height);
        let dx1 = dx0
            .saturating_add(ifd.tile_width)
            .min(ifd.width)
            .min(mask_ifd.width);
        let dy1 = dy0
            .saturating_add(ifd.tile_height)
            .min(ifd.height)
            .min(mask_ifd.height);
        if dx0 >= dx1 || dy0 >= dy1 {
            return Some(MaskBlockPlan::SparseTransparent);
        }

        let mtx0 = dx0 / mask_ifd.tile_width;
        let mtx1 = ((dx1 - 1) / mask_ifd.tile_width).min(mask_ifd.tiles_across - 1);
        let mty0 = dy0 / mask_ifd.tile_height;
        let mty1 = ((dy1 - 1) / mask_ifd.tile_height).min(mask_ifd.tiles_down - 1);

        let mut pieces = Vec::new();
        for mty in mty0..=mty1 {
            let my0 = mty.saturating_mul(mask_ifd.tile_height);
            let my1 = my0.saturating_add(mask_ifd.tile_height);
            let iy0 = dy0.max(my0);
            let iy1 = dy1.min(my1);
            if iy0 >= iy1 {
                continue;
            }
            for mtx in mtx0..=mtx1 {
                let mx0 = mtx.saturating_mul(mask_ifd.tile_width);
                let mx1 = mx0.saturating_add(mask_ifd.tile_width);
                let ix0 = dx0.max(mx0);
                let ix1 = dx1.min(mx1);
                if ix0 >= ix1 {
                    continue;
                }
                let mask_idx =
                    (mty as usize).saturating_mul(mask_ifd.tiles_across as usize) + (mtx as usize);
                let Some(&len) = mask_ifd.tile_byte_counts.get(mask_idx) else {
                    continue;
                };
                if len == 0 {
                    continue;
                }
                let Some(&offset) = mask_ifd.tile_offsets.get(mask_idx) else {
                    continue;
                };
                pieces.push(MaskOverlapPiece {
                    mask_idx,
                    offset,
                    len,
                    mask_rows: mask_ifd.block_height(mask_idx),
                    src_x: ix0 - mx0,
                    src_y: iy0 - my0,
                    dst_x: ix0 - dx0,
                    dst_y: iy0 - dy0,
                    copy_w: ix1 - ix0,
                    copy_h: iy1 - iy0,
                });
            }
        }
        if pieces.is_empty() {
            Some(MaskBlockPlan::SparseTransparent)
        } else {
            Some(MaskBlockPlan::Stitched {
                dst_width: ifd.tile_width,
                dst_height: ifd.block_height(tile_idx),
                pieces,
            })
        }
    }

    /// Return the paired internal [`MaskIfdMeta`] if this sidecar is [`Self::Mask`].
    #[inline]
    pub const fn mask_ifd(&self) -> Option<&'a MaskIfdMeta> {
        match *self {
            Self::Mask(m) => Some(m),
            Self::None | Self::PlanarAlpha(_) => None,
        }
    }

    /// Return the 0-based alpha plane index if this sidecar is [`Self::PlanarAlpha`].
    #[inline]
    pub const fn planar_alpha_plane(&self) -> Option<usize> {
        match *self {
            Self::PlanarAlpha(ap) => Some(ap),
            Self::None | Self::Mask(_) => None,
        }
    }
}

impl IfdMeta {
    /// Return the 0-based alpha plane index if this IFD is `PlanarConfig::Planar` with an
    /// `ExtraSamples` alpha channel (e.g. planar Gray+Alpha or planar RGBA).
    #[inline]
    pub fn planar_alpha_plane(&self) -> Option<usize> {
        if self.layout.planar_config != PlanarConfig::Planar {
            return None;
        }
        cogzilla_codec::alpha_channel_index(
            self.layout.samples_per_pixel as usize,
            &self.layout.extra_samples,
        )
    }

    /// Select the governing [`ValiditySidecar`] for this IFD.
    ///
    /// When `apply_mask` is `true`, an internal `mask_ifd` takes exclusive precedence over any
    /// planar or chunky alpha band (whether its tile/strip grid matches `self` or requires
    /// mismatched-grid stitching).
    #[inline]
    pub fn validity_sidecar(&self, apply_mask: bool) -> ValiditySidecar<'_> {
        if !apply_mask {
            return ValiditySidecar::None;
        }
        if let Some(mask_ifd) = self.mask_ifd.as_deref()
            && mask_ifd.tile_width > 0
            && mask_ifd.tile_height > 0
            && mask_ifd.tiles_across > 0
            && mask_ifd.tiles_down > 0
        {
            return ValiditySidecar::Mask(mask_ifd);
        }
        if let Some(ap) = self.planar_alpha_plane() {
            return ValiditySidecar::PlanarAlpha(ap);
        }
        ValiditySidecar::None
    }
}

/// Checked descriptor for a single band of a populated TIFF tile or strip, produced by
/// [`CogIndex::block`].
///
/// Carries the block's byte range, optional validity sidecar (internal transparency mask IFD or
/// planar alpha plane) range, codec layout, actual stored row count (which may be less than
/// `layout.tile_height` on the final partial strip of a stripped TIFF), and exact typed nodata
/// sentinel so callers can fetch byte ranges using any I/O strategy and decode with
/// [`Self::decode`] or [`Self::decode_from_slice`].
#[derive(Debug, Clone, Copy)]
pub struct TiffBlock<'a> {
    ifd: &'a IfdMeta,
    ifd_index: usize,
    tile_idx: u32,
    coord: (u32, u32),
    band: BandIndex,
    range: ByteRange,
    sidecar: ValiditySidecar<'a>,
    sidecar_range: SidecarTileRange,
    mask_range: Option<ByteRange>,
    layout: &'a BlockLayout,
    mask_layout: Option<&'a MaskBlockLayout>,
    stored_rows: u32,
    mask_rows: u32,
    sparse_mask: bool,
    mismatched_mask: bool,
    nodata: Option<SampleValue>,
}

impl<'a> TiffBlock<'a> {
    /// Zero-based IFD index in the parent [`CogIndex`].
    #[inline]
    pub const fn ifd_index(&self) -> usize {
        self.ifd_index
    }

    /// Block grid coordinate `(tx, ty)` within the IFD.
    #[inline]
    pub const fn coord(&self) -> (u32, u32) {
        self.coord
    }

    /// Selected 1-based image [`BandIndex`].
    #[inline]
    pub const fn band(&self) -> BandIndex {
        self.band
    }

    /// Half-open byte range `[start, end)` of the compressed tile or strip payload in the TIFF stream.
    #[inline]
    pub const fn range(&self) -> ByteRange {
        self.range
    }

    /// Half-open byte range of the paired internal transparency mask tile or strip
    /// (`NewSubfileType & 4 != 0`), if present.
    ///
    /// Returns `None` for images without an internal transparency mask IFD (including
    /// planar-alpha-only images, matching [`Self::mask_layout`]); use [`Self::sidecar_range`] for
    /// the unified sidecar range across both internal mask IFDs and planar alpha planes.
    #[inline]
    pub const fn mask_range(&self) -> Option<ByteRange> {
        self.mask_range
    }

    /// Governing [`ValiditySidecar`] selected for this block's IFD.
    #[inline]
    pub const fn validity_sidecar(&self) -> ValiditySidecar<'a> {
        self.sidecar
    }

    /// Resolved [`SidecarTileRange`] for this block (present, sparse transparent, or not applicable).
    #[inline]
    pub const fn sidecar_range(&self) -> SidecarTileRange {
        self.sidecar_range
    }

    /// Codec layout of this tile or strip.
    #[inline]
    pub const fn layout(&self) -> &'a BlockLayout {
        self.layout
    }

    /// Codec layout of the paired internal transparency mask IFD, if any.
    #[inline]
    pub const fn mask_layout(&self) -> Option<&'a MaskBlockLayout> {
        self.mask_layout
    }

    /// Actual number of rows stored in this block (`< layout.tile_height` on a partial final strip).
    #[inline]
    pub const fn stored_rows(&self) -> u32 {
        self.stored_rows
    }

    /// Exact typed nodata sentinel resolved from the parent [`CogIndex`], if any.
    #[inline]
    pub const fn nodata(&self) -> Option<SampleValue> {
        self.nodata
    }

    /// Build the [`BlockDecodeOptions`] passed to [`cogzilla_codec::decode_block`].
    ///
    /// When an internal transparency mask IFD governs validity, chunky alpha masking is disabled
    /// so the mask IFD has exclusive precedence over conflicting alpha values.
    #[inline]
    pub const fn decode_options(&self) -> BlockDecodeOptions {
        let mut opts = BlockDecodeOptions::new(self.stored_rows);
        if let Some(nd) = self.nodata {
            opts = opts.with_nodata(nd);
        }
        if matches!(self.sidecar, ValiditySidecar::Mask(_)) {
            opts = opts.with_apply_alpha_mask(false);
        }
        opts
    }

    /// Resolve the [`MaskBlockPlan`] for this block if it is governed by an internal transparency
    /// mask IFD (`ValiditySidecar::Mask`).
    #[inline]
    pub fn mask_block_plan(&self) -> Option<MaskBlockPlan> {
        self.sidecar.mask_block_plan(self.ifd, self.tile_idx)
    }

    /// Decode this block from externally fetched `sample_bytes` (for [`Self::range`]) and
    /// externally fetched mismatched-grid internal mask piece bytes (aligned 1-to-1 with
    /// `MaskBlockPlan::Stitched::pieces` from [`Self::mask_block_plan`]).
    pub fn decode_with_mask_pieces(
        &self,
        sample_bytes: &[u8],
        piece_bytes: &[&[u8]],
    ) -> Result<DecodedTiffBand, CodecError> {
        let opts = self.decode_options();
        let decoded = decode_block(sample_bytes, self.layout, &opts)?;
        let mask = match (self.sidecar, self.mask_block_plan()) {
            (
                ValiditySidecar::Mask(mask_ifd),
                Some(MaskBlockPlan::Stitched {
                    dst_width,
                    dst_height,
                    pieces,
                }),
            ) => Some(MaskBlockPlan::decode_stitched(
                mask_ifd,
                dst_width,
                dst_height,
                &pieces,
                piece_bytes,
            )?),
            (_, Some(MaskBlockPlan::SparseTransparent)) => None,
            (ValiditySidecar::Mask(_), Some(MaskBlockPlan::SameGrid(_))) => {
                return Err(CodecError::Unsupported(
                    "same-grid internal mask block; use decode() with single mask_bytes".into(),
                ));
            }
            _ => None,
        };
        let block_band = match self.layout.planar_config {
            PlanarConfig::Chunky => self.band,
            PlanarConfig::Planar => BandIndex::new(1).ok_or_else(|| {
                CodecError::Unsupported("invalid planar block band index".into())
            })?,
        };
        Ok(DecodedTiffBand {
            block: decoded,
            block_band,
            mask,
            all_masked: self.sparse_mask,
        })
    }

    /// Decode this block from externally fetched `sample_bytes` (for [`Self::range`]) and optional
    /// `mask_bytes` (for [`Self::sidecar_range`], carrying either internal transparency mask bytes
    /// from [`Self::mask_range`] or paired planar alpha-plane bytes).
    ///
    /// Returns [`CodecError::Unsupported`] if this block has a required validity sidecar range
    /// (`matches!(self.sidecar_range(), SidecarTileRange::Present { .. })`) and `mask_bytes` is
    /// `None`, or if this block requires mismatched-grid mask stitching (use
    /// [`Self::decode_from_slice`] or [`Self::decode_with_mask_pieces`]).
    pub fn decode(
        &self,
        sample_bytes: &[u8],
        mask_bytes: Option<&[u8]>,
    ) -> Result<DecodedTiffBand, CodecError> {
        if self.mismatched_mask && !self.sparse_mask {
            return Err(CodecError::Unsupported(
                "block has a mismatched-grid internal transparency mask; use decode_from_slice() or decode_with_mask_pieces()"
                    .into(),
            ));
        }
        let opts = self.decode_options();
        let decoded = decode_block(sample_bytes, self.layout, &opts)?;
        let mask = match (self.sidecar, self.sidecar_range, mask_bytes) {
            (ValiditySidecar::Mask(mask_ifd), SidecarTileRange::Present { .. }, Some(mbytes)) => {
                Some(decode_mask_tile_rows(mbytes, &mask_ifd.layout, self.mask_rows)?)
            }
            (ValiditySidecar::Mask(_), SidecarTileRange::Present { .. }, None) => {
                return Err(CodecError::Unsupported(
                    "block has an internal transparency mask; pass mask bytes from mask_range()"
                        .into(),
                ));
            }
            (ValiditySidecar::PlanarAlpha(_), SidecarTileRange::Present { .. }, Some(abytes)) => {
                let alpha_tile = decode_tile_rows_unmasked_with_nodata(
                    abytes,
                    self.layout,
                    TileNodata::default(),
                    self.stored_rows,
                )?;
                let alpha_band = alpha_tile.bands.first().ok_or_else(|| {
                    CodecError::Unsupported("decoded planar alpha tile has no bands".into())
                })?;
                let n = alpha_band.data.len();
                let mut validity = Vec::with_capacity(n);
                for i in 0..n {
                    let a = alpha_band.data.get_f32(i);
                    validity.push(if !a.is_nan() && a > 0.0 { 255u8 } else { 0u8 });
                }
                Some(validity)
            }
            (ValiditySidecar::PlanarAlpha(_), SidecarTileRange::Present { .. }, None) => {
                return Err(CodecError::Unsupported(
                    "block has a planar alpha validity sidecar; pass sidecar bytes from sidecar_range()"
                        .into(),
                ));
            }
            _ => None,
        };
        let block_band = match self.layout.planar_config {
            PlanarConfig::Chunky => self.band,
            PlanarConfig::Planar => BandIndex::new(1).ok_or_else(|| {
                CodecError::Unsupported("invalid planar block band index".into())
            })?,
        };
        Ok(DecodedTiffBand {
            block: decoded,
            block_band,
            mask,
            all_masked: self.sparse_mask,
        })
    }

    /// Resolve [`Self::range`] (and [`Self::sidecar_range`] when present) from a contiguous
    /// in-memory TIFF buffer and decode via [`Self::decode`].
    ///
    /// Returns [`TiffError::NeedMoreBytes`] if `bytes` is truncated before the end of the sample
    /// or sidecar byte range.
    pub fn decode_from_slice(&self, bytes: &[u8]) -> Result<DecodedTiffBand, TiffError> {
        let sample_bytes = self.range.slice(bytes).ok_or(TiffError::NeedMoreBytes {
            required: self.range.end,
            available: bytes.len() as u64,
        })?;
        if self.mismatched_mask
            && !self.sparse_mask
            && let Some(MaskBlockPlan::Stitched { pieces, .. }) = self.mask_block_plan()
        {
            let mut piece_slices = Vec::with_capacity(pieces.len());
            for piece in &pieces {
                let srange = ByteRange::from_offset_len(piece.offset, u64::from(piece.len))
                    .ok_or(TiffError::Corrupt("sidecar tile byte range overflows u64"))?;
                let slice = srange.slice(bytes).ok_or(TiffError::NeedMoreBytes {
                    required: srange.end,
                    available: bytes.len() as u64,
                })?;
                piece_slices.push(slice);
            }
            return self
                .decode_with_mask_pieces(sample_bytes, &piece_slices)
                .map_err(TiffError::from);
        }
        let sidecar_bytes = match self.sidecar_range {
            SidecarTileRange::Present { offset, len } => {
                let srange = ByteRange::from_offset_len(offset, u64::from(len))
                    .ok_or(TiffError::Corrupt("sidecar tile byte range overflows u64"))?;
                Some(srange.slice(bytes).ok_or(TiffError::NeedMoreBytes {
                    required: srange.end,
                    available: bytes.len() as u64,
                })?)
            }
            SidecarTileRange::SparseTransparent | SidecarTileRange::NotApplicable => None,
        };
        self.decode(sample_bytes, sidecar_bytes)
            .map_err(TiffError::from)
    }
}

/// Decoded single band of a TIFF tile or strip returned by [`TiffBlock::decode`] and
/// [`TiffBlock::decode_from_slice`].
///
/// Exposes checked native typed [`Sample`] reads that preserve exact sample precision (including
/// 32-bit and 64-bit integer values beyond the `f32`/`f64` significand boundary) alongside
/// combined nodata, alpha, and internal-mask validity.
#[derive(Debug)]
pub struct DecodedTiffBand {
    block: DecodedBlock,
    block_band: BandIndex,
    mask: Option<Vec<u8>>,
    all_masked: bool,
}

impl DecodedTiffBand {
    /// Decoded dimensions `(width, height)` of this band in pixels.
    #[inline]
    pub fn size(&self) -> Size {
        self.block
            .band(self.block_band)
            .map_or(Size::new(0, 0), |b| b.size())
    }

    /// Number of pixels in this decoded band (`size().width * size().height`).
    #[inline]
    pub fn len(&self) -> usize {
        self.block.band(self.block_band).map_or(0, |b| b.len())
    }

    /// Returns `true` when this band contains zero pixels.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Native [`SampleType`] of this band's samples.
    #[inline]
    pub const fn sample_type(&self) -> SampleType {
        self.block.sample_type()
    }

    /// Checked native typed read of pixel `index`, returning its exact [`SampleValue`] and
    /// combined validity flag, or `None` if `index` is out of bounds.
    ///
    /// Samples matching the configured typed nodata sentinel or masked by an internal transparency
    /// mask IFD preserve their underlying [`SampleValue`] with `valid: false`.
    #[inline]
    pub fn sample(&self, index: usize) -> Option<Sample> {
        let mut sample = self.block.band(self.block_band)?.sample(index)?;
        if self.all_masked {
            sample.valid = false;
        } else if let Some(ref mask) = self.mask
            && mask.get(index).copied().unwrap_or(0) == 0
        {
            sample.valid = false;
        }
        Some(sample)
    }

    /// Returns `Some(true)` if pixel `index` is valid, `Some(false)` if it is nodata, masked, or
    /// non-finite, or `None` if `index` is out of bounds.
    #[inline]
    pub fn is_valid(&self, index: usize) -> Option<bool> {
        self.sample(index).map(|s| s.valid)
    }
}

impl CogIndex {
    /// Resolve the `GDAL_NODATA` sentinel as an exact typed [`SampleValue`] for `sample_type`,
    /// preserving full integer precision without lossy `f32` rounding.
    pub fn typed_nodata(&self, sample_type: SampleType) -> Option<SampleValue> {
        match sample_type {
            SampleType::Bool | SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint8 => {
                let v = self
                    .nodata_u64
                    .or_else(|| self.nodata_f64.and_then(cogzilla_raster::exact_u64_from_f64))?;
                u8::try_from(v).ok().map(SampleValue::U8)
            }
            SampleType::Int8 => {
                let v = self
                    .nodata_i64
                    .or_else(|| self.nodata_f64.and_then(cogzilla_raster::exact_i64_from_f64))?;
                i8::try_from(v).ok().map(SampleValue::I8)
            }
            SampleType::Uint12 | SampleType::Uint16 => {
                let v = self
                    .nodata_u64
                    .or_else(|| self.nodata_f64.and_then(cogzilla_raster::exact_u64_from_f64))?;
                u16::try_from(v).ok().map(SampleValue::U16)
            }
            SampleType::Int16 => {
                let v = self
                    .nodata_i64
                    .or_else(|| self.nodata_f64.and_then(cogzilla_raster::exact_i64_from_f64))?;
                i16::try_from(v).ok().map(SampleValue::I16)
            }
            SampleType::Uint32 => {
                let v = self
                    .nodata_u64
                    .or_else(|| self.nodata_f64.and_then(cogzilla_raster::exact_u64_from_f64))?;
                u32::try_from(v).ok().map(SampleValue::U32)
            }
            SampleType::Int32 => {
                let v = self
                    .nodata_i64
                    .or_else(|| self.nodata_f64.and_then(cogzilla_raster::exact_i64_from_f64))?;
                i32::try_from(v).ok().map(SampleValue::I32)
            }
            SampleType::Uint64 => {
                let v = self
                    .nodata_u64
                    .or_else(|| self.nodata_f64.and_then(cogzilla_raster::exact_u64_from_f64))?;
                Some(SampleValue::U64(v))
            }
            SampleType::Int64 => {
                let v = self
                    .nodata_i64
                    .or_else(|| self.nodata_f64.and_then(cogzilla_raster::exact_i64_from_f64))?;
                Some(SampleValue::I64(v))
            }
            SampleType::Float16 => self
                .nodata
                .or_else(|| self.nodata_f64.map(|v| v as f32))
                .map(|v| SampleValue::F32(cogzilla_codec::quantize_f16_nodata(v))),
            SampleType::Float32 => self
                .nodata
                .or_else(|| self.nodata_f64.map(|v| v as f32))
                .map(SampleValue::F32),
            SampleType::Float64 => self
                .nodata_f64
                .or_else(|| self.nodata.map(f64::from))
                .map(SampleValue::F64),
            SampleType::CInt16 | SampleType::CFloat32 => self
                .nodata
                .or_else(|| self.nodata_f64.map(|v| v as f32))
                .map(|v| SampleValue::ComplexF32(v, 0.0)),
            SampleType::CInt32 | SampleType::CFloat64 => self
                .nodata_f64
                .or_else(|| self.nodata.map(f64::from))
                .map(|v| SampleValue::ComplexF64(v, 0.0)),
        }
    }

    /// Look up a checked [`TiffBlock`] descriptor for IFD `ifd_index`, tile/strip coordinate
    /// `(tx, ty)`, and 1-based image [`BandIndex`].
    ///
    /// Returns:
    /// - `Ok(Some(block))` when the coordinates and band are in range and the block has stored bytes,
    /// - `Ok(None)` when the coordinates and band are valid but the block is sparse (`byte_count == 0`),
    /// - `Err(TiffError::TileOutOfRange { .. })` when `ifd_index`, `(tx, ty)`, or `band` is out of range.
    pub fn block(
        &self,
        ifd_index: usize,
        coord: (u32, u32),
        band: BandIndex,
    ) -> Result<Option<TiffBlock<'_>>, TiffError> {
        let (tx, ty) = coord;
        let band_zero = band.zero_based();
        let Some(ifd) = self.ifds.get(ifd_index) else {
            return Err(TiffError::TileOutOfRange {
                tx,
                ty,
                band: band_zero,
                tiles_across: 0,
                tiles_down: 0,
                bands: 0,
            });
        };

        let (offset, len) = match ifd.tile(tx, ty, band_zero)? {
            TileLocation::Sparse => return Ok(None),
            TileLocation::Data { offset, len } => (offset, len),
        };
        let range = ByteRange::from_offset_len(offset, u64::from(len))
            .ok_or(TiffError::Corrupt("tile byte range overflows u64"))?;

        let tile_idx = ifd.tile_index(tx, ty, band_zero) as u32;
        let stored_rows = ifd.block_height(tile_idx);

        let sidecar = ifd.validity_sidecar(true);
        let mask_layout = sidecar.mask_ifd().map(|m| &m.layout);
        let (sidecar_range, mask_range, mask_rows, sparse_mask, mismatched_mask) = match sidecar {
            ValiditySidecar::Mask(mask_ifd) if !mask_grid_matches_ifd(ifd, mask_ifd) => {
                match sidecar.mask_block_plan(ifd, tile_idx) {
                    Some(MaskBlockPlan::SparseTransparent) => {
                        (SidecarTileRange::SparseTransparent, None, 0, true, true)
                    }
                    Some(MaskBlockPlan::Stitched { pieces, .. }) => {
                        for piece in &pieces {
                            let _ = ByteRange::from_offset_len(piece.offset, u64::from(piece.len))
                                .ok_or(TiffError::Corrupt("sidecar tile byte range overflows u64"))?;
                        }
                        (SidecarTileRange::NotApplicable, None, 0, false, true)
                    }
                    _ => (SidecarTileRange::NotApplicable, None, 0, false, true),
                }
            }
            _ => {
                let sr = sidecar.tile_range(ifd, tile_idx);
                let mrows = match sidecar {
                    ValiditySidecar::Mask(mask_ifd) => {
                        let per_plane =
                            ((ifd.tiles_across as usize) * (ifd.tiles_down as usize)).max(1);
                        mask_ifd.block_height((tile_idx as usize) % per_plane)
                    }
                    ValiditySidecar::PlanarAlpha(_) => stored_rows,
                    ValiditySidecar::None => 0,
                };
                let (mrange, smask) = match (sidecar, sr) {
                    (ValiditySidecar::Mask(_), SidecarTileRange::Present { offset, len }) => {
                        let mrange = ByteRange::from_offset_len(offset, u64::from(len))
                            .ok_or(TiffError::Corrupt("sidecar tile byte range overflows u64"))?;
                        (Some(mrange), false)
                    }
                    (_, SidecarTileRange::Present { offset, len }) => {
                        // Validate range arithmetic up front even though mask_range() is strictly for
                        // internal transparency mask IFDs.
                        let _ = ByteRange::from_offset_len(offset, u64::from(len))
                            .ok_or(TiffError::Corrupt("sidecar tile byte range overflows u64"))?;
                        (None, false)
                    }
                    (_, SidecarTileRange::SparseTransparent) => (None, true),
                    (_, SidecarTileRange::NotApplicable) => (None, false),
                };
                (sr, mrange, mrows, smask, false)
            }
        };
        let is_planar_alpha_band = ifd.planar_alpha_plane() == Some(band_zero as usize);
        let nodata = if is_planar_alpha_band {
            None
        } else {
            self.typed_nodata(ifd.sample_type)
        };

        Ok(Some(TiffBlock {
            ifd,
            ifd_index,
            tile_idx,
            coord,
            band,
            range,
            sidecar,
            sidecar_range,
            mask_range,
            layout: &ifd.layout,
            mask_layout,
            stored_rows,
            mask_rows,
            sparse_mask,
            mismatched_mask,
            nodata,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geotiff::{
        BigTiffMode, GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec,
        GeoTiffWriteOptions, try_write_geotiff_with_options,
    };
    use crate::parse_cog;
    use bytes::BufMut;

    #[test]
    fn cog_index_block_out_of_range_and_truncated_slice_errors() {
        let spec = GeoTiffSpec {
            width: 32,
            height: 32,
            bands: 2,
            sample: GeoTiffSample::U16,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[0],
            bbox: [0.0, 0.0, 32.0, 32.0],
            epsg: 3857,
            nodata: Some("0"),
        };
        let opts = GeoTiffWriteOptions {
            tile_size: Some(16),
            ..Default::default()
        };
        let bytes = try_write_geotiff_with_options(&spec, opts, |buf| {
            for i in 0..(32 * 32 * 2) {
                buf.put_u16_le((i % 1000) as u16);
            }
        })
        .unwrap();

        let index = parse_cog(&bytes).unwrap();
        let b1 = BandIndex::new(1).unwrap();
        let b3 = BandIndex::new(3).unwrap();

        // Out-of-range IFD, tx, ty, and band all return TileOutOfRange.
        assert!(matches!(
            index.block(99, (0, 0), b1),
            Err(TiffError::TileOutOfRange {
                tiles_across: 0,
                tiles_down: 0,
                bands: 0,
                ..
            })
        ));
        assert!(matches!(
            index.block(0, (2, 0), b1),
            Err(TiffError::TileOutOfRange { tx: 2, ty: 0, .. })
        ));
        assert!(matches!(
            index.block(0, (0, 2), b1),
            Err(TiffError::TileOutOfRange { tx: 0, ty: 2, .. })
        ));
        assert!(matches!(
            index.block(0, (0, 0), b3),
            Err(TiffError::TileOutOfRange { band: 2, .. })
        ));

        // Valid block accessors + truncated buffer triggers NeedMoreBytes.
        let blk = index.block(0, (1, 1), b1).unwrap().expect("populated tile");
        assert_eq!(blk.ifd_index(), 0);
        assert_eq!(blk.coord(), (1, 1));
        assert_eq!(blk.band(), b1);
        assert_eq!(blk.stored_rows(), 16);
        assert_eq!(blk.nodata(), Some(SampleValue::U16(0)));
        assert_eq!(blk.layout().tile_width, 16);
        assert_eq!(blk.decode_options().actual_rows(), 16);
        assert_eq!(blk.decode_options().nodata(), Some(SampleValue::U16(0)));

        let truncated = &bytes[..(blk.range().end as usize - 1)];
        assert!(matches!(
            blk.decode_from_slice(truncated),
            Err(TiffError::NeedMoreBytes { required, available })
                if required == blk.range().end && available == truncated.len() as u64
        ));
    }

    #[test]
    fn cog_index_block_decodes_classic_and_bigtiff_chunky_and_planar_with_nodata() {
        for bigtiff in [BigTiffMode::Auto, BigTiffMode::Force] {
            for layout in [GeoTiffLayout::Chunky, GeoTiffLayout::Planar] {
                let spec = GeoTiffSpec {
                    width: 16,
                    height: 16,
                    bands: 2,
                    sample: GeoTiffSample::I16,
                    sample_format_tag: true,
                    layout,
                    photometric: GeoTiffPhotometric::MinIsBlack,
                    extra_samples: &[0],
                    bbox: [-10.0, -5.0, 6.0, 11.0],
                    epsg: 4326,
                    nodata: Some("-9999"),
                };
                let opts = GeoTiffWriteOptions {
                    tile_size: Some(16),
                    bigtiff,
                    ..Default::default()
                };
                let band0_vals: Vec<i16> = (0..256)
                    .map(|i| if i % 17 == 0 { -9999 } else { (i as i16) - 100 })
                    .collect();
                let band1_vals: Vec<i16> = (0..256)
                    .map(|i| if i % 19 == 0 { -9999 } else { (i as i16) * 3 })
                    .collect();

                let tiff = try_write_geotiff_with_options(&spec, opts, |buf| match layout {
                    GeoTiffLayout::Chunky => {
                        for i in 0..256 {
                            buf.put_i16_le(band0_vals[i]);
                            buf.put_i16_le(band1_vals[i]);
                        }
                    }
                    GeoTiffLayout::Planar => {
                        for &v in &band0_vals {
                            buf.put_i16_le(v);
                        }
                        for &v in &band1_vals {
                            buf.put_i16_le(v);
                        }
                    }
                })
                .unwrap();

                let index = parse_cog(&tiff).unwrap();
                assert_eq!(index.is_bigtiff, bigtiff == BigTiffMode::Force);
                assert_eq!(index.epsg(), Some(4326));

                for (b_idx, expected) in [(1u16, &band0_vals), (2u16, &band1_vals)] {
                    let blk = index
                        .block(0, (0, 0), BandIndex::new(b_idx).unwrap())
                        .unwrap()
                        .expect("tile");
                    let decoded = blk.decode_from_slice(&tiff).unwrap();
                    assert_eq!(decoded.size(), Size::new(16, 16));
                    assert_eq!(decoded.len(), 256);
                    assert!(!decoded.is_empty());
                    assert_eq!(decoded.sample_type(), SampleType::Int16);
                    assert_eq!(decoded.sample(256), None);
                    assert_eq!(decoded.is_valid(256), None);

                    for (p, &want) in expected.iter().enumerate() {
                        assert_eq!(
                            decoded.sample(p),
                            Some(Sample {
                                value: SampleValue::I16(want),
                                valid: want != -9999,
                            }),
                            "bigtiff={bigtiff:?} layout={layout:?} band={b_idx} p={p}"
                        );
                    }
                }
            }
        }
    }

    /// Build a minimal 2x1 Planar Gray+Alpha uncompressed TIFF (`gray=[7,7]`, `alpha=[255,0]`)
    /// with an optional internal 8-bit transparency mask IFD (`NewSubfileType = 4`).
    fn build_planar_gray_alpha_tiff(
        gray: [u8; 2],
        alpha: [u8; 2],
        mask: Option<[u8; 2]>,
    ) -> Vec<u8> {
        use crate::tags::*;

        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());

        let n_entries: u16 = 13;
        let ifd0_end = 8 + 2 + (n_entries as usize) * 12 + 4;
        let mut extra = Vec::new();

        // BitsPerSample = [8, 8] (4 bytes inline in value field: 0x0008_0008)
        let bps_inline = u32::from_le_bytes([8, 0, 8, 0]);
        // SampleFormat = [1, 1] (4 bytes inline)
        let sf_inline = u32::from_le_bytes([1, 0, 1, 0]);

        let gray_off = (ifd0_end + extra.len()) as u32;
        extra.extend_from_slice(&gray);
        let alpha_off = (ifd0_end + extra.len()) as u32;
        extra.extend_from_slice(&alpha);

        let offsets_off = (ifd0_end + extra.len()) as u32;
        extra.extend_from_slice(&gray_off.to_le_bytes());
        extra.extend_from_slice(&alpha_off.to_le_bytes());

        let counts_off = (ifd0_end + extra.len()) as u32;
        extra.extend_from_slice(&2u32.to_le_bytes());
        extra.extend_from_slice(&2u32.to_le_bytes());

        let next_ifd_off = if mask.is_some() {
            (ifd0_end + extra.len()) as u32
        } else {
            0u32
        };

        let mut entries: Vec<(u16, u16, u32, u32)> = vec![
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 2),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 1),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 2, bps_inline),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
            (TAG_STRIP_OFFSETS, TYPE_LONG, 2, offsets_off),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 2),
            (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 1),
            (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 2, counts_off),
            (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 2), // Planar
            (TAG_EXTRA_SAMPLES, TYPE_SHORT, 1, 2), // UnassociatedAlpha
            (TAG_SAMPLE_FORMAT, TYPE_SHORT, 2, sf_inline),
            (TAG_NEW_SUBFILE_TYPE, TYPE_LONG, 1, 0),
        ];
        entries.sort_by_key(|e| e.0);

        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, typ, cnt, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&next_ifd_off.to_le_bytes());
        buf.extend_from_slice(&extra);

        if let Some(mask_bytes) = mask {
            let mask_ifd_start = buf.len();
            let mask_n_entries: u16 = 11;
            let mask_data_off = (mask_ifd_start + 2 + (mask_n_entries as usize) * 12 + 4) as u32;
            let mut m_entries: Vec<(u16, u16, u32, u32)> = vec![
                (TAG_NEW_SUBFILE_TYPE, TYPE_LONG, 1, 4), // Transparency mask
                (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 2),
                (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 1),
                (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 8),
                (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
                (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 4),
                (TAG_STRIP_OFFSETS, TYPE_LONG, 1, mask_data_off),
                (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
                (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 1),
                (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, 2),
                (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
            ];
            m_entries.sort_by_key(|e| e.0);
            buf.extend_from_slice(&(m_entries.len() as u16).to_le_bytes());
            for (tag, typ, cnt, val) in m_entries {
                buf.extend_from_slice(&tag.to_le_bytes());
                buf.extend_from_slice(&typ.to_le_bytes());
                buf.extend_from_slice(&cnt.to_le_bytes());
                buf.extend_from_slice(&val.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&mask_bytes);
        }

        buf
    }

    #[test]
    fn tiff_block_planar_gray_alpha_and_mask_ifd_precedence_1698() {
        // 1. Planar Gray+Alpha with NO mask IFD: gray=[7, 7], alpha=[255, 0].
        let tiff_no_mask = build_planar_gray_alpha_tiff([7, 7], [255, 0], None);
        let idx = parse_cog(&tiff_no_mask).expect("parse planar gray+alpha");
        let blk = idx
            .block(0, (0, 0), BandIndex::new(1).unwrap())
            .unwrap()
            .expect("gray block");
        assert!(matches!(blk.validity_sidecar(), ValiditySidecar::PlanarAlpha(1)));
        assert_eq!(
            blk.mask_range(),
            None,
            "mask_range() is strictly for internal mask IFDs (matches mask_layout())"
        );
        assert!(blk.mask_layout().is_none());
        assert!(
            matches!(blk.sidecar_range(), SidecarTileRange::Present { .. }),
            "planar alpha sidecar exposes sidecar_range()"
        );
        let dec = blk.decode_from_slice(&tiff_no_mask).unwrap();
        assert_eq!(
            dec.sample(0),
            Some(Sample { value: SampleValue::U8(7), valid: true })
        );
        assert_eq!(
            dec.sample(1),
            Some(Sample { value: SampleValue::U8(7), valid: false })
        );

        // Reading the alpha band itself must not mask itself or require a sidecar fetch.
        let alpha_blk = idx
            .block(0, (0, 0), BandIndex::new(2).unwrap())
            .unwrap()
            .expect("alpha block");
        assert_eq!(alpha_blk.mask_range(), None);
        let alpha_dec = alpha_blk.decode_from_slice(&tiff_no_mask).unwrap();
        assert_eq!(
            alpha_dec.sample(0),
            Some(Sample { value: SampleValue::U8(255), valid: true })
        );
        assert_eq!(
            alpha_dec.sample(1),
            Some(Sample { value: SampleValue::U8(0), valid: true })
        );

        // 2. Planar Gray+Alpha WITH conflicting internal mask IFD:
        //    gray=[7, 7], alpha=[255, 0], mask=[0, 255] -> internal mask takes exclusive precedence!
        let tiff_with_mask = build_planar_gray_alpha_tiff([7, 7], [255, 0], Some([0, 255]));
        let idx_m = parse_cog(&tiff_with_mask).expect("parse planar gray+alpha with mask IFD");
        let blk_m = idx_m
            .block(0, (0, 0), BandIndex::new(1).unwrap())
            .unwrap()
            .expect("gray block with mask");
        assert!(matches!(blk_m.validity_sidecar(), ValiditySidecar::Mask(_)));
        assert!(blk_m.mask_range().is_some());
        assert!(blk_m.mask_layout().is_some());
        let dec_m = blk_m.decode_from_slice(&tiff_with_mask).unwrap();
        assert_eq!(
            dec_m.sample(0),
            Some(Sample { value: SampleValue::U8(7), valid: false }),
            "mask=0 must invalidate even when alpha=255"
        );
        assert_eq!(
            dec_m.sample(1),
            Some(Sample { value: SampleValue::U8(7), valid: true }),
            "mask=255 must keep pixel valid even when alpha=0"
        );
    }

    #[cfg(feature = "full-codecs")]
    #[test]
    fn tiff_block_decode_preserves_uint8_lerc_intrinsic_validity_1698() {
        use crate::tags::*;

        // Build a minimal valid LERC2 v4 2x1 UInt8 blob where:
        //   pixel 0 = genuine 0 (valid)
        //   pixel 1 = LERC-masked (invalid)
        let mut lerc = Vec::new();
        lerc.extend_from_slice(b"Lerc2 ");
        lerc.extend_from_slice(&4i32.to_le_bytes()); // version = 4
        let csum_off = lerc.len();
        lerc.extend_from_slice(&0u32.to_le_bytes()); // Fletcher32 checksum placeholder
        lerc.extend_from_slice(&1i32.to_le_bytes()); // height = 1
        lerc.extend_from_slice(&2i32.to_le_bytes()); // width = 2
        lerc.extend_from_slice(&1i32.to_le_bytes()); // depth = 1
        lerc.extend_from_slice(&1i32.to_le_bytes()); // num_valid_pixels = 1
        lerc.extend_from_slice(&8i32.to_le_bytes()); // micro_block_size = 8
        let blob_size_off = lerc.len();
        lerc.extend_from_slice(&0i32.to_le_bytes()); // blob_size placeholder
        lerc.extend_from_slice(&1i32.to_le_bytes()); // data_type = 1 (Byte / u8)
        lerc.extend_from_slice(&0.0f64.to_le_bytes()); // max_z_error = 0.0
        lerc.extend_from_slice(&0.0f64.to_le_bytes()); // z_min = 0.0
        lerc.extend_from_slice(&0.0f64.to_le_bytes()); // z_max = 0.0
        // RLE bitset mask: 1 literal byte 0x80 (bit7=1 valid, bit6=0 invalid), then EOF -32768.
        let mask_rle: [u8; 5] = [1, 0, 0x80, 0x00, 0x80];
        lerc.extend_from_slice(&(mask_rle.len() as i32).to_le_bytes());
        lerc.extend_from_slice(&mask_rle);
        // Patch blob_size and Fletcher32 checksum (over bytes after checksum field).
        let total_len = lerc.len() as i32;
        lerc[blob_size_off..blob_size_off + 4].copy_from_slice(&total_len.to_le_bytes());
        let mut sum1: u32 = 0xffff;
        let mut sum2: u32 = 0xffff;
        let payload = &lerc[14..];
        let mut chunks = payload.chunks_exact(2);
        for pair in &mut chunks {
            sum1 += u32::from(pair[0]) << 8;
            sum1 += u32::from(pair[1]);
            sum2 += sum1;
        }
        if let Some(&last) = chunks.remainder().first() {
            sum1 += u32::from(last) << 8;
            sum2 += sum1;
        }
        sum1 = (sum1 & 0xffff) + (sum1 >> 16);
        sum2 = (sum2 & 0xffff) + (sum2 >> 16);
        sum1 = (sum1 & 0xffff) + (sum1 >> 16);
        sum2 = (sum2 & 0xffff) + (sum2 >> 16);
        let checksum = (sum2 << 16) | sum1;
        lerc[csum_off..csum_off + 4].copy_from_slice(&checksum.to_le_bytes());

        // Wrap in a minimal 2x1 UInt8 LERC TIFF with no GDAL_NODATA.
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes());
        let n_entries: u16 = 11;
        let data_off = (8 + 2 + (n_entries as usize) * 12 + 4) as u32;
        let mut entries: Vec<(u16, u16, u32, u32)> = vec![
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 2),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 1),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 8),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 34887), // LERC
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
            (TAG_STRIP_OFFSETS, TYPE_LONG, 1, data_off),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
            (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 1),
            (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, lerc.len() as u32),
            (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
            (TAG_SAMPLE_FORMAT, TYPE_SHORT, 1, 1),
        ];
        entries.sort_by_key(|e| e.0);
        tiff.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, typ, cnt, val) in entries {
            tiff.extend_from_slice(&tag.to_le_bytes());
            tiff.extend_from_slice(&typ.to_le_bytes());
            tiff.extend_from_slice(&cnt.to_le_bytes());
            tiff.extend_from_slice(&val.to_le_bytes());
        }
        tiff.extend_from_slice(&0u32.to_le_bytes());
        tiff.extend_from_slice(&lerc);

        let idx = parse_cog(&tiff).expect("parse UInt8 LERC TIFF");
        let blk = idx
            .block(0, (0, 0), BandIndex::new(1).unwrap())
            .unwrap()
            .expect("populated LERC block");
        let dec = blk.decode_from_slice(&tiff).expect("decode LERC block");
        assert_eq!(
            dec.sample(0),
            Some(Sample { value: SampleValue::U8(0), valid: true }),
            "genuine 0 in UInt8 LERC tile must remain valid"
        );
        assert_eq!(
            dec.sample(1),
            Some(Sample { value: SampleValue::U8(0), valid: false }),
            "LERC-masked pixel in UInt8 LERC tile must be invalid"
        );
    }

    #[test]
    #[allow(clippy::manual_is_multiple_of)]
    fn tiff_block_mismatched_mask_grid_65x49_with_sparse_quadrant_and_edge_tiles() {
        use crate::tags::*;

        // 65x49 UInt16 image with 32x32 data tiles (3x2 = 6 tiles) and 16x16 1-bit internal mask
        // tiles (5x4 = 20 tiles). Mask tile (mtx=1, mty=0) is sparse (byte_count == 0), covering
        // x in 16..32, y in 0..16 inside data tile (0, 0).
        // Valid pixels hold 7; masked pixels hold 900.
        let (w, h) = (65u32, 49u32);
        let (dtw, dth) = (32u32, 32u32);
        let (mtw, mth) = (16u32, 16u32);
        let (d_across, d_down) = (w.div_ceil(dtw), h.div_ceil(dth)); // 3 x 2 = 6
        let (m_across, m_down) = (w.div_ceil(mtw), h.div_ceil(mth)); // 5 x 4 = 20

        let expected_valid = |x: u32, y: u32| -> bool {
            if x >= w || y >= h {
                return false;
            }
            let mtx = x / mtw;
            let mty = y / mth;
            // Quadrant (1, 0) is sparse transparent (byte_count == 0).
            if mtx == 1 && mty == 0 {
                return false;
            }
            // Checkerboard per quadrant + edge pixels so every quadrant and edge tile is distinct.
            match (mtx % 2, mty % 2) {
                (0, 0) => (x + y) % 3 != 0,
                (1, 0) => false,
                (0, 1) => x % 2 == 0,
                (1, 1) => y % 2 == 0,
                _ => unreachable!(),
            }
        };

        // Build uncompressed data tiles (32x32 u16 = 2048 bytes each).
        let mut data_tiles: Vec<Vec<u8>> = Vec::with_capacity((d_across * d_down) as usize);
        for dty in 0..d_down {
            for dtx in 0..d_across {
                let mut tile = Vec::with_capacity((dtw * dth * 2) as usize);
                for ly in 0..dth {
                    let y = dty * dth + ly;
                    for lx in 0..dtw {
                        let x = dtx * dtw + lx;
                        let val: u16 = if expected_valid(x, y) { 7 } else { 900 };
                        tile.extend_from_slice(&val.to_le_bytes());
                    }
                }
                data_tiles.push(tile);
            }
        }

        // Build 1-bit MSB-first uncompressed mask tiles (16x16 / 8 = 32 bytes each; sparse for (1,0)).
        let mut mask_tiles: Vec<Option<Vec<u8>>> = Vec::with_capacity((m_across * m_down) as usize);
        for mty in 0..m_down {
            for mtx in 0..m_across {
                if mtx == 1 && mty == 0 {
                    mask_tiles.push(None);
                    continue;
                }
                let row_bytes = mtw.div_ceil(8) as usize;
                let mut tile = vec![0u8; row_bytes * (mth as usize)];
                for ly in 0..mth {
                    let y = mty * mth + ly;
                    for lx in 0..mtw {
                        let x = mtx * mtw + lx;
                        if expected_valid(x, y) {
                            tile[(ly as usize) * row_bytes + (lx as usize) / 8] |=
                                1u8 << (7 - (lx % 8));
                        }
                    }
                }
                mask_tiles.push(Some(tile));
            }
        }

        // Assemble standard little-endian TIFF with IFD0 (data) -> IFD1 (1-bit internal mask).
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset

        let ifd0_entries = 11u16;
        let ifd0_end = 8 + 2 + (ifd0_entries as usize) * 12 + 4;
        let data_offs_pos = ifd0_end;
        let data_counts_pos = data_offs_pos + data_tiles.len() * 4;
        let mut cursor = data_counts_pos + data_tiles.len() * 4;
        let mut data_offsets = Vec::with_capacity(data_tiles.len());
        let mut data_counts = Vec::with_capacity(data_tiles.len());
        for t in &data_tiles {
            data_offsets.push(cursor as u32);
            data_counts.push(t.len() as u32);
            cursor += t.len();
        }
        let ifd1_off = cursor as u32;

        let mut e0: Vec<(u16, u16, u32, u32)> = vec![
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, w),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, h),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 16),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
            (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
            (TAG_TILE_WIDTH, TYPE_LONG, 1, dtw),
            (TAG_TILE_LENGTH, TYPE_LONG, 1, dth),
            (TAG_TILE_OFFSETS, TYPE_LONG, data_tiles.len() as u32, data_offs_pos as u32),
            (TAG_TILE_BYTE_COUNTS, TYPE_LONG, data_tiles.len() as u32, data_counts_pos as u32),
        ];
        e0.sort_by_key(|e| e.0);
        buf.extend_from_slice(&(e0.len() as u16).to_le_bytes());
        for (tag, typ, cnt, val) in e0 {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&ifd1_off.to_le_bytes());
        for off in &data_offsets {
            buf.extend_from_slice(&off.to_le_bytes());
        }
        for cnt in &data_counts {
            buf.extend_from_slice(&cnt.to_le_bytes());
        }
        for t in &data_tiles {
            buf.extend_from_slice(t);
        }
        assert_eq!(buf.len(), ifd1_off as usize);

        let ifd1_entries = 12u16;
        let ifd1_end = buf.len() + 2 + (ifd1_entries as usize) * 12 + 4;
        let mask_offs_pos = ifd1_end;
        let mask_counts_pos = mask_offs_pos + mask_tiles.len() * 4;
        let mut mcursor = mask_counts_pos + mask_tiles.len() * 4;
        let mut mask_offsets = Vec::with_capacity(mask_tiles.len());
        let mut mask_counts = Vec::with_capacity(mask_tiles.len());
        for mt in &mask_tiles {
            if let Some(bytes) = mt {
                mask_offsets.push(mcursor as u32);
                mask_counts.push(bytes.len() as u32);
                mcursor += bytes.len();
            } else {
                mask_offsets.push(0);
                mask_counts.push(0);
            }
        }
        let mut e1: Vec<(u16, u16, u32, u32)> = vec![
            (TAG_NEW_SUBFILE_TYPE, TYPE_LONG, 1, 4), // transparency mask
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, w),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, h),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 1),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 4), // TransparencyMask
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
            (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
            (TAG_TILE_WIDTH, TYPE_LONG, 1, mtw),
            (TAG_TILE_LENGTH, TYPE_LONG, 1, mth),
            (TAG_TILE_OFFSETS, TYPE_LONG, mask_tiles.len() as u32, mask_offs_pos as u32),
            (TAG_TILE_BYTE_COUNTS, TYPE_LONG, mask_tiles.len() as u32, mask_counts_pos as u32),
        ];
        e1.sort_by_key(|e| e.0);
        buf.extend_from_slice(&(e1.len() as u16).to_le_bytes());
        for (tag, typ, cnt, val) in e1 {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        for off in &mask_offsets {
            buf.extend_from_slice(&off.to_le_bytes());
        }
        for cnt in &mask_counts {
            buf.extend_from_slice(&cnt.to_le_bytes());
        }
        for bytes in mask_tiles.iter().flatten() {
            buf.extend_from_slice(bytes);
        }

        let idx = parse_cog(&buf).expect("parse 65x49 mismatched-grid masked TIFF");
        assert!(matches!(idx.ifds[0].validity_sidecar(true), ValiditySidecar::Mask(_)));

        // Verify single-arg decode() fails loud rather than silently dropping the mismatched mask.
        let blk00 = idx
            .block(0, (0, 0), BandIndex::new(1).unwrap())
            .unwrap()
            .expect("tile (0,0)");
        assert!(blk00.decode(blk00.range().slice(&buf).unwrap(), None).is_err());
        match blk00.mask_block_plan() {
            Some(MaskBlockPlan::Stitched { pieces, .. }) => {
                // 3 non-sparse 16x16 quadrants overlap tile (0,0); quadrant (1,0) is sparse and omitted.
                assert_eq!(pieces.len(), 3, "expected 3 populated mask pieces for tile (0,0)");
            }
            other => panic!("expected Stitched plan for tile (0,0), got {other:?}"),
        }

        // Verify EVERY pixel in all 6 data tiles (including partial edge tiles and sparse quadrant).
        let mut valid_count = 0usize;
        let mut masked_count = 0usize;
        for dty in 0..d_down {
            for dtx in 0..d_across {
                let blk = idx
                    .block(0, (dtx, dty), BandIndex::new(1).unwrap())
                    .unwrap()
                    .expect("populated data tile");
                let dec = blk.decode_from_slice(&buf).expect("decode stitched tile");
                for ly in 0..dth {
                    let y = dty * dth + ly;
                    for lx in 0..dtw {
                        let x = dtx * dtw + lx;
                        let px = (ly * dtw + lx) as usize;
                        let sample = dec.sample(px).expect("pixel in tile");
                        let exp_valid = expected_valid(x, y);
                        assert_eq!(
                            sample.valid, exp_valid,
                            "validity mismatch at image ({x},{y}) in tile ({dtx},{dty})"
                        );
                        if x < w && y < h {
                            if exp_valid {
                                assert_eq!(sample.value, SampleValue::U16(7));
                                valid_count += 1;
                            } else {
                                assert_eq!(sample.value, SampleValue::U16(900));
                                masked_count += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(valid_count > 0 && masked_count > 0);
        assert_eq!(valid_count + masked_count, (w * h) as usize);
    }
}
