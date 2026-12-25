//! Checked TIFF block descriptors and typed band decoding.

use cogzilla_codec::{
    BlockDecodeOptions, BlockLayout, CodecError, DecodedBlock, MaskBlockLayout, PlanarConfig,
    TileDecodeMode, TileNodata, decode_block, decode_mask_tile_rows, decode_tile_rows_with_mode,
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
            decoded_pieces.push(decode_mask_tile_rows(
                bytes,
                &mask_ifd.layout,
                piece.mask_rows,
            )?);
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
                if !ifd.alpha_masked_bands().contains(&plane) {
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
    /// Zero-based alpha band and color association for this resolution level.
    pub fn alpha_channel(&self) -> Option<(usize, cogzilla_codec::AlphaKind)> {
        cogzilla_codec::alpha_channel(self.samples_per_pixel as usize, &self.extra_samples)
    }

    /// Zero-based bands that zero alpha hides, see [`cogzilla_codec::alpha_masked_bands`].
    pub fn alpha_masked_bands(&self) -> std::ops::Range<usize> {
        cogzilla_codec::alpha_masked_bands(self.samples_per_pixel as usize, &self.extra_samples)
    }

    /// Return the 0-based alpha plane index if this IFD is `PlanarConfig::Planar` with an
    /// `ExtraSamples` alpha channel (e.g. planar Gray+Alpha or planar RGBA).
    #[inline]
    pub fn planar_alpha_plane(&self) -> Option<usize> {
        if self.layout.planar_config != PlanarConfig::Planar {
            return None;
        }
        self.alpha_channel().map(|(index, _)| index)
    }

    /// Resolve nodata and masking for a tile in TIFF storage order. A direct read of a planar
    /// alpha tile uses the default (absent) nodata value. An internal mask takes precedence
    /// over alpha while preserving intrinsic LERC validity. It also replaces the file's
    /// `GDAL_NODATA` but not a caller's override, which only the caller can tell apart: pass
    /// `nodata` as absent for the former.
    #[inline]
    pub fn tile_decode_policy<T: Default>(
        &self,
        tile_idx: Option<usize>,
        nodata: T,
        apply_mask: bool,
    ) -> (T, TileDecodeMode) {
        let plane = tile_idx.map(|idx| {
            let per_plane = u64::from(self.tiles_across) * u64::from(self.tiles_down);
            (idx as u64 / per_plane.max(1)) as usize
        });
        let has_internal_mask = apply_mask && self.usable_mask_ifd().is_some();
        let nodata = if plane.is_some() && plane == self.planar_alpha_plane() {
            T::default()
        } else {
            nodata
        };
        let mode = if !apply_mask {
            TileDecodeMode::Unmasked
        } else if has_internal_mask {
            TileDecodeMode::IgnoreAlpha
        } else {
            TileDecodeMode::Masked
        };
        (nodata, mode)
    }

    /// Select the governing [`ValiditySidecar`] for this IFD.
    ///
    /// When `apply_mask` is `true`, an internal `mask_ifd` takes exclusive precedence over any
    /// planar or chunky alpha band (whether its tile/strip grid matches `self` or requires
    /// mismatched-grid stitching). Without one, a `nodata` value of the dataset replaces alpha
    /// ([`TileNodata::replaces_alpha`]).
    #[inline]
    pub fn validity_sidecar(&self, apply_mask: bool, nodata: TileNodata) -> ValiditySidecar<'_> {
        if !apply_mask {
            return ValiditySidecar::None;
        }
        if let Some(mask_ifd) = self.usable_mask_ifd() {
            return ValiditySidecar::Mask(mask_ifd);
        }
        match self.planar_alpha_plane() {
            Some(ap) if !nodata.replaces_alpha(self.sample_type) => {
                ValiditySidecar::PlanarAlpha(ap)
            }
            _ => ValiditySidecar::None,
        }
    }

    /// Returns `true` when this IFD has a usable internal transparency mask IFD (non-zero grid).
    #[inline]
    pub fn has_usable_mask_ifd(&self) -> bool {
        self.usable_mask_ifd().is_some()
    }

    fn usable_mask_ifd(&self) -> Option<&MaskIfdMeta> {
        self.mask_ifd.as_deref().filter(|m| {
            m.tile_width > 0 && m.tile_height > 0 && m.tiles_across > 0 && m.tiles_down > 0
        })
    }
}

#[derive(Debug, Clone, Copy)]
enum BlockSidecarPlan<'a> {
    None(ValiditySidecar<'a>),
    Transparent {
        sidecar: ValiditySidecar<'a>,
        mismatched: bool,
    },
    MaskRange {
        mask_ifd: &'a MaskIfdMeta,
        range: ByteRange,
        mask_rows: u32,
    },
    AlphaRange {
        alpha_plane: usize,
        range: ByteRange,
    },
    Stitched {
        ifd: &'a IfdMeta,
        mask_ifd: &'a MaskIfdMeta,
        tile_idx: u32,
    },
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
    ifd_index: usize,
    coord: (u32, u32),
    band: BandIndex,
    range: ByteRange,
    ifd: &'a IfdMeta,
    stored_rows: u32,
    nodata: Option<SampleValue>,
    mode: TileDecodeMode,
    sidecar: BlockSidecarPlan<'a>,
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
        match self.sidecar {
            BlockSidecarPlan::MaskRange { range, .. } => Some(range),
            _ => None,
        }
    }

    /// Governing [`ValiditySidecar`] selected for this block's IFD.
    #[inline]
    pub const fn validity_sidecar(&self) -> ValiditySidecar<'a> {
        match self.sidecar {
            BlockSidecarPlan::None(sidecar) | BlockSidecarPlan::Transparent { sidecar, .. } => {
                sidecar
            }
            BlockSidecarPlan::MaskRange { mask_ifd, .. }
            | BlockSidecarPlan::Stitched { mask_ifd, .. } => ValiditySidecar::Mask(mask_ifd),
            BlockSidecarPlan::AlphaRange { alpha_plane, .. } => {
                ValiditySidecar::PlanarAlpha(alpha_plane)
            }
        }
    }

    /// Resolved [`SidecarTileRange`] for this block (present, sparse transparent, or not applicable).
    #[inline]
    pub const fn sidecar_range(&self) -> SidecarTileRange {
        match self.sidecar {
            BlockSidecarPlan::MaskRange { range, .. }
            | BlockSidecarPlan::AlphaRange { range, .. } => SidecarTileRange::Present {
                offset: range.start,
                len: (range.end - range.start) as u32,
            },
            BlockSidecarPlan::Transparent { .. } => SidecarTileRange::SparseTransparent,
            BlockSidecarPlan::None(_) | BlockSidecarPlan::Stitched { .. } => {
                SidecarTileRange::NotApplicable
            }
        }
    }

    /// Codec layout of this tile or strip.
    #[inline]
    pub const fn layout(&self) -> &'a BlockLayout {
        &self.ifd.layout
    }

    /// Codec layout of the paired internal transparency mask IFD, if any.
    #[inline]
    pub const fn mask_layout(&self) -> Option<&'a MaskBlockLayout> {
        match self.validity_sidecar() {
            ValiditySidecar::Mask(mask_ifd) => Some(&mask_ifd.layout),
            ValiditySidecar::None | ValiditySidecar::PlanarAlpha(_) => None,
        }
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
    /// When an internal transparency mask IFD or a dataset nodata value governs validity, chunky
    /// alpha masking is disabled so conflicting alpha values have no say.
    #[inline]
    pub const fn decode_options(&self) -> BlockDecodeOptions {
        let mut opts = BlockDecodeOptions::new(self.stored_rows);
        if let Some(nd) = self.nodata {
            opts = opts.with_nodata(nd);
        }
        if matches!(self.mode, TileDecodeMode::IgnoreAlpha) {
            opts = opts.with_apply_alpha_mask(false);
        }
        opts
    }

    /// Resolve the [`MaskBlockPlan`] for this block if it is governed by an internal transparency
    /// mask IFD (`ValiditySidecar::Mask`).
    #[inline]
    pub fn mask_block_plan(&self) -> Option<MaskBlockPlan> {
        match self.sidecar {
            BlockSidecarPlan::None(ValiditySidecar::Mask(_))
            | BlockSidecarPlan::Transparent {
                sidecar: ValiditySidecar::Mask(_),
                mismatched: false,
            }
            | BlockSidecarPlan::MaskRange { .. } => {
                Some(MaskBlockPlan::SameGrid(self.sidecar_range()))
            }
            BlockSidecarPlan::Transparent {
                sidecar: ValiditySidecar::Mask(_),
                mismatched: true,
            } => Some(MaskBlockPlan::SparseTransparent),
            BlockSidecarPlan::Stitched {
                ifd,
                mask_ifd,
                tile_idx,
            } => ValiditySidecar::Mask(mask_ifd).mask_block_plan(ifd, tile_idx),
            _ => None,
        }
    }

    fn finish_decode(
        &self,
        sample_bytes: &[u8],
        validity: DecodedValidity,
    ) -> Result<DecodedTiffBand, CodecError> {
        let block = decode_block(sample_bytes, self.layout(), &self.decode_options())?;
        let block_band = match self.layout().planar_config {
            PlanarConfig::Chunky => self.band,
            PlanarConfig::Planar => BandIndex::new(1)
                .ok_or_else(|| CodecError::Unsupported("invalid planar block band index".into()))?,
        };
        Ok(DecodedTiffBand {
            block,
            block_band,
            validity,
        })
    }

    /// Decode this block from externally fetched `sample_bytes` (for [`Self::range`]) and
    /// externally fetched mismatched-grid internal mask piece bytes (aligned 1-to-1 with
    /// `MaskBlockPlan::Stitched::pieces` from [`Self::mask_block_plan`]).
    pub fn decode_with_mask_pieces(
        &self,
        sample_bytes: &[u8],
        piece_bytes: &[&[u8]],
    ) -> Result<DecodedTiffBand, CodecError> {
        let validity = match self.sidecar {
            BlockSidecarPlan::Stitched {
                ifd,
                mask_ifd,
                tile_idx,
            } => match ValiditySidecar::Mask(mask_ifd).mask_block_plan(ifd, tile_idx) {
                Some(MaskBlockPlan::Stitched {
                    dst_width,
                    dst_height,
                    pieces,
                }) => DecodedValidity::Mask(MaskBlockPlan::decode_stitched(
                    mask_ifd,
                    dst_width,
                    dst_height,
                    &pieces,
                    piece_bytes,
                )?),
                _ => DecodedValidity::AllInvalid,
            },
            BlockSidecarPlan::Transparent {
                sidecar: ValiditySidecar::Mask(_),
                mismatched: false,
            }
            | BlockSidecarPlan::MaskRange { .. }
            | BlockSidecarPlan::None(ValiditySidecar::Mask(_)) => {
                return Err(CodecError::Unsupported(
                    "same-grid internal mask block; use decode() with single mask_bytes".into(),
                ));
            }
            BlockSidecarPlan::Transparent { .. } => DecodedValidity::AllInvalid,
            BlockSidecarPlan::AlphaRange { .. } => {
                return Err(CodecError::Unsupported(
                    "block has a planar alpha validity sidecar; use decode() with sidecar bytes from sidecar_range()"
                        .into(),
                ));
            }
            BlockSidecarPlan::None(_) => DecodedValidity::Inherit,
        };
        self.finish_decode(sample_bytes, validity)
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
        let validity = match (self.sidecar, mask_bytes) {
            (BlockSidecarPlan::Stitched { .. }, _) => {
                return Err(CodecError::Unsupported(
                    "block has a mismatched-grid internal transparency mask; use decode_from_slice() or decode_with_mask_pieces()"
                        .into(),
                ));
            }
            (
                BlockSidecarPlan::MaskRange {
                    mask_ifd,
                    mask_rows,
                    ..
                },
                Some(mbytes),
            ) => DecodedValidity::Mask(decode_mask_tile_rows(mbytes, &mask_ifd.layout, mask_rows)?),
            (BlockSidecarPlan::MaskRange { .. }, None) => {
                return Err(CodecError::Unsupported(
                    "block has an internal transparency mask; pass mask bytes from mask_range()"
                        .into(),
                ));
            }
            (BlockSidecarPlan::AlphaRange { .. }, Some(abytes)) => {
                // Sidecar bytes are raw opacity samples and carry no dataset nodata.
                let (nodata, mode) =
                    self.ifd
                        .tile_decode_policy(None, TileNodata::default(), false);
                let alpha_tile = decode_tile_rows_with_mode(
                    abytes,
                    self.layout(),
                    nodata,
                    self.stored_rows as usize,
                    mode,
                )?;
                let alpha_band = alpha_tile.bands.first().ok_or_else(|| {
                    CodecError::Unsupported("decoded planar alpha tile has no bands".into())
                })?;
                let validity = (0..alpha_band.data.len())
                    .map(|i| {
                        let a = alpha_band.data.get_f32(i);
                        if !a.is_nan() && a > 0.0 { 255u8 } else { 0u8 }
                    })
                    .collect();
                DecodedValidity::Mask(validity)
            }
            (BlockSidecarPlan::AlphaRange { .. }, None) => {
                return Err(CodecError::Unsupported(
                    "block has a planar alpha validity sidecar; pass sidecar bytes from sidecar_range()"
                        .into(),
                ));
            }
            (BlockSidecarPlan::Transparent { .. }, _) => DecodedValidity::AllInvalid,
            (BlockSidecarPlan::None(_), _) => DecodedValidity::Inherit,
        };
        self.finish_decode(sample_bytes, validity)
    }

    /// Resolve [`Self::range`] (and [`Self::sidecar_range`] when present) from a contiguous
    /// in-memory TIFF buffer and decode via [`Self::decode`].
    ///
    /// Returns [`TiffError::NeedMoreBytes`] if `bytes` is truncated before the end of the sample
    /// or sidecar byte range.
    pub fn decode_from_slice(&self, bytes: &[u8]) -> Result<DecodedTiffBand, TiffError> {
        let slice = |r: ByteRange| {
            r.slice(bytes).ok_or(TiffError::NeedMoreBytes {
                required: r.end,
                available: bytes.len() as u64,
            })
        };
        let sample_bytes = slice(self.range)?;
        match self.sidecar {
            BlockSidecarPlan::Stitched {
                ifd,
                mask_ifd,
                tile_idx,
            } => {
                if let Some(MaskBlockPlan::Stitched {
                    dst_width,
                    dst_height,
                    pieces,
                }) = ValiditySidecar::Mask(mask_ifd).mask_block_plan(ifd, tile_idx)
                {
                    let mut piece_slices = Vec::with_capacity(pieces.len());
                    for piece in &pieces {
                        let srange = ByteRange::from_offset_len(piece.offset, u64::from(piece.len))
                            .ok_or(TiffError::Corrupt("sidecar tile byte range overflows u64"))?;
                        piece_slices.push(slice(srange)?);
                    }
                    let mask = MaskBlockPlan::decode_stitched(
                        mask_ifd,
                        dst_width,
                        dst_height,
                        &pieces,
                        &piece_slices,
                    )?;
                    self.finish_decode(sample_bytes, DecodedValidity::Mask(mask))
                        .map_err(TiffError::from)
                } else {
                    self.finish_decode(sample_bytes, DecodedValidity::AllInvalid)
                        .map_err(TiffError::from)
                }
            }
            BlockSidecarPlan::MaskRange { range, .. }
            | BlockSidecarPlan::AlphaRange { range, .. } => self
                .decode(sample_bytes, Some(slice(range)?))
                .map_err(TiffError::from),
            BlockSidecarPlan::Transparent { .. } | BlockSidecarPlan::None(_) => {
                self.decode(sample_bytes, None).map_err(TiffError::from)
            }
        }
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
    validity: DecodedValidity,
}

#[derive(Debug)]
enum DecodedValidity {
    Inherit,
    AllInvalid,
    Mask(Vec<u8>),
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
        sample.valid &= match &self.validity {
            DecodedValidity::Inherit => true,
            DecodedValidity::AllInvalid => false,
            DecodedValidity::Mask(mask) => mask.get(index).copied().unwrap_or(0) != 0,
        };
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
    /// Resolve `GDAL_NODATA` as an exact [`cogzilla_raster::ScalarValue`] preserving full
    /// 64-bit integer precision above `2^53` without lossy `f64` narrowing (#3304).
    pub fn scalar_nodata(&self) -> Option<cogzilla_raster::ScalarValue> {
        if let Some(v) = self.nodata_i64 {
            return Some(cogzilla_raster::ScalarValue::I64(v));
        }
        if let Some(v) = self.nodata_u64 {
            return Some(cogzilla_raster::ScalarValue::U64(v));
        }
        if let Some(v) = self.nodata_f64 {
            return Some(cogzilla_raster::ScalarValue::F64(v));
        }
        self.nodata
            .map(|v| cogzilla_raster::ScalarValue::F64(f64::from(v)))
    }

    /// The `GDAL_NODATA` value in the form tile decoding takes.
    pub fn tile_nodata(&self) -> TileNodata {
        TileNodata {
            f64: self.nodata_f64,
            i64: self.nodata_i64.or_else(|| {
                self.nodata_f64
                    .and_then(cogzilla_raster::exact_i64_from_f64)
            }),
            u64: self.nodata_u64.or_else(|| {
                self.nodata_f64
                    .and_then(cogzilla_raster::exact_u64_from_f64)
            }),
        }
    }

    /// Resolve the `GDAL_NODATA` sentinel as an exact typed [`SampleValue`] for `sample_type`,
    /// preserving full integer precision without lossy `f32` rounding.
    pub fn typed_nodata(&self, sample_type: SampleType) -> Option<SampleValue> {
        let exact_u64 = || {
            self.nodata_u64.or_else(|| {
                self.nodata_f64
                    .and_then(cogzilla_raster::exact_u64_from_f64)
            })
        };
        let exact_i64 = || {
            self.nodata_i64.or_else(|| {
                self.nodata_f64
                    .and_then(cogzilla_raster::exact_i64_from_f64)
            })
        };
        let as_f32 = || self.nodata.or_else(|| self.nodata_f64.map(|v| v as f32));
        let as_f64 = || self.nodata_f64.or_else(|| self.nodata.map(f64::from));

        match sample_type {
            SampleType::Bool | SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint8 => {
                u8::try_from(exact_u64()?).ok().map(SampleValue::U8)
            }
            SampleType::Int8 => i8::try_from(exact_i64()?).ok().map(SampleValue::I8),
            SampleType::Uint12 | SampleType::Uint16 => {
                u16::try_from(exact_u64()?).ok().map(SampleValue::U16)
            }
            SampleType::Int16 => i16::try_from(exact_i64()?).ok().map(SampleValue::I16),
            SampleType::Uint32 => u32::try_from(exact_u64()?).ok().map(SampleValue::U32),
            SampleType::Int32 => i32::try_from(exact_i64()?).ok().map(SampleValue::I32),
            SampleType::Uint64 => exact_u64().map(SampleValue::U64),
            SampleType::Int64 => exact_i64().map(SampleValue::I64),
            SampleType::Float16 => {
                as_f32().map(|v| SampleValue::F32(cogzilla_codec::quantize_f16_nodata(v)))
            }
            SampleType::Float32 => as_f32().map(SampleValue::F32),
            SampleType::Float64 => as_f64().map(SampleValue::F64),
            SampleType::CInt16 => i16::try_from(exact_i64()?)
                .ok()
                .map(|v| SampleValue::ComplexF32(f32::from(v), 0.0)),
            SampleType::CFloat32 => as_f32().map(|v| SampleValue::ComplexF32(v, 0.0)),
            SampleType::CInt32 => i32::try_from(exact_i64()?)
                .ok()
                .map(|v| SampleValue::ComplexF64(f64::from(v), 0.0)),
            SampleType::CFloat64 => as_f64().map(|v| SampleValue::ComplexF64(v, 0.0)),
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

        let tile_idx = ifd.tile_index(tx, ty, band_zero);
        // GDAL ignores the file's nodata beside a mask.
        let masked = ifd.has_usable_mask_ifd();
        let typed = self.typed_nodata(ifd.sample_type).filter(|_| !masked);
        let (nodata, mode) = ifd.tile_decode_policy(Some(tile_idx), typed, true);
        // The typed value is absent for some nodata that still replaces alpha, such as fractions.
        let tile_nodata = if masked {
            TileNodata::default()
        } else {
            self.tile_nodata()
        };
        let mode = if tile_nodata.replaces_alpha(ifd.sample_type) {
            TileDecodeMode::IgnoreAlpha
        } else {
            mode
        };
        let tile_idx = tile_idx as u32;
        let stored_rows = ifd.block_height(tile_idx);

        let checked_range = |offset, len| {
            ByteRange::from_offset_len(offset, u64::from(len))
                .ok_or(TiffError::Corrupt("sidecar tile byte range overflows u64"))
        };
        let sidecar = match ifd.validity_sidecar(true, tile_nodata) {
            sidecar @ ValiditySidecar::Mask(mask_ifd) if !mask_grid_matches_ifd(ifd, mask_ifd) => {
                match sidecar.mask_block_plan(ifd, tile_idx) {
                    Some(MaskBlockPlan::SparseTransparent) => BlockSidecarPlan::Transparent {
                        sidecar,
                        mismatched: true,
                    },
                    Some(MaskBlockPlan::Stitched { pieces, .. }) => {
                        for piece in &pieces {
                            checked_range(piece.offset, piece.len)?;
                        }
                        BlockSidecarPlan::Stitched {
                            ifd,
                            mask_ifd,
                            tile_idx,
                        }
                    }
                    _ => BlockSidecarPlan::None(sidecar),
                }
            }
            sidecar => match (sidecar, sidecar.tile_range(ifd, tile_idx)) {
                (ValiditySidecar::Mask(mask_ifd), SidecarTileRange::Present { offset, len }) => {
                    let per_plane =
                        ((ifd.tiles_across as usize) * (ifd.tiles_down as usize)).max(1);
                    BlockSidecarPlan::MaskRange {
                        mask_ifd,
                        range: checked_range(offset, len)?,
                        mask_rows: mask_ifd.block_height((tile_idx as usize) % per_plane),
                    }
                }
                (
                    ValiditySidecar::PlanarAlpha(alpha_plane),
                    SidecarTileRange::Present { offset, len },
                ) => BlockSidecarPlan::AlphaRange {
                    alpha_plane,
                    range: checked_range(offset, len)?,
                },
                (_, SidecarTileRange::SparseTransparent) => BlockSidecarPlan::Transparent {
                    sidecar,
                    mismatched: false,
                },
                (_, SidecarTileRange::NotApplicable) | (ValiditySidecar::None, _) => {
                    BlockSidecarPlan::None(sidecar)
                }
            },
        };
        Ok(Some(TiffBlock {
            ifd_index,
            coord,
            band,
            range,
            ifd,
            stored_rows,
            nodata,
            mode,
            sidecar,
        }))
    }
}

#[cfg(test)]
mod tests;
