use thiserror::Error;

pub use cogzilla_codec::ErrorKind;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TiffError {
    #[error("truncated or need more bytes: required offset {required} exceeds available {available}")]
    NeedMoreBytes { required: u64, available: u64 },
    #[error("need byte range [{offset}..{end}) to parse TIFF metadata")]
    NeedRange { offset: u64, end: u64 },
    #[error("invalid TIFF header magic or byte order")]
    InvalidHeader,
    #[error("unsupported sample format: cogzilla supports u1, u4, u8, i8, u12, u16, i16, u32, i32, u64, i64, f16, f32, f64, got format={format}, bits={bits}")]
    UnsupportedSampleFormat { format: u16, bits: u16 },
    #[error("unsupported compression code: {0}")]
    UnsupportedCompression(u16),
    #[error("unsupported predictor code: {0}")]
    UnsupportedPredictor(u16),
    #[error("unsupported TIFF predictor {predictor} ({predictor_name}) for sample type {sample_type}")]
    UnsupportedPredictorForSampleType {
        predictor: u16,
        predictor_name: &'static str,
        sample_type: &'static str,
    },
    #[error("unsupported photometric interpretation: {name} (code {code})")]
    UnsupportedPhotometric { code: u16, name: &'static str },
    #[error("TIFF is not tiled (missing TileWidth/TileLength/TileOffsets)")]
    NotTiled,
    #[error("missing georeferencing tags (ModelPixelScale/Tiepoint or ModelTransformation)")]
    MissingGeoTransform,
    #[error("file is georeferenced by {0} ground control points (GCPs), which is not supported yet")]
    UnsupportedGcpGeoreferencing(usize),
    #[error("corrupt TIFF structure: {0}")]
    Corrupt(&'static str),
    #[error(
        "tile coordinates out of range: tx={tx} (across={tiles_across}), ty={ty} (down={tiles_down}), band={band} (bands={bands})"
    )]
    TileOutOfRange {
        tx: u32,
        ty: u32,
        band: u16,
        tiles_across: u32,
        tiles_down: u32,
        bands: u16,
    },
    #[error(transparent)]
    Codec(#[from] cogzilla_codec::CodecError),
}

impl TiffError {
    /// Classify this error into a high-level [`ErrorKind`] cause.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::UnsupportedSampleFormat { .. }
            | Self::UnsupportedCompression(_)
            | Self::UnsupportedPredictor(_)
            | Self::UnsupportedPredictorForSampleType { .. }
            | Self::UnsupportedPhotometric { .. }
            | Self::NotTiled
            | Self::MissingGeoTransform
            | Self::UnsupportedGcpGeoreferencing(_) => ErrorKind::Unsupported,
            Self::TileOutOfRange { .. } => ErrorKind::OutOfBounds,
            Self::Codec(err) => err.kind(),
            Self::NeedMoreBytes { .. }
            | Self::NeedRange { .. }
            | Self::InvalidHeader
            | Self::Corrupt(_) => ErrorKind::Corrupt,
        }
    }
}

/// Human-readable TIFF specification name for a `PhotometricInterpretation` (tag 262) code.
pub const fn photometric_name(code: u16) -> &'static str {
    match code {
        0 => "MinIsWhite",
        1 => "MinIsBlack",
        2 => "RGB",
        3 => "Palette",
        4 => "TransparencyMask",
        5 => "CMYK",
        6 => "YCbCr",
        8 => "CIELab",
        9 => "ICCLab",
        10 => "ITULab",
        32803 => "CFA",
        32844 => "LogL",
        32845 => "LogLuv",
        34892 => "LinearRaw",
        _ => "Unknown",
    }
}

/// Location of a tile within a TIFF/COG byte stream, returned by [`IfdMeta::tile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileLocation {
    /// Tile has stored compressed bytes at `[offset .. offset + len)`.
    Data { offset: u64, len: u32 },
    /// Tile coordinates are valid, but the tile is sparse (`byte_count == 0`, all nodata).
    Sparse,
}

pub use cogzilla_codec::{
    BlockLayout, ByteOrder, Compression, MaskBlockLayout, PlanarConfig, Predictor,
};
pub use cogzilla_raster::{Affine2D, GcpPoly, GeoKeys, RpcCoeffs, SampleType};

/// Compact metadata for an internal transparency mask IFD (`NewSubfileType & 4 != 0`),
/// e.g. GDAL's 1-bit or 8-bit `GDAL_TIFF_INTERNAL_MASK` paired with JPEG/YCbCr COGs.
#[derive(Debug, Clone)]
pub struct MaskIfdMeta {
    pub width: u32,
    pub height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tiles_across: u32,
    pub tiles_down: u32,
    pub bits_per_sample: u16,
    pub compression: Compression,
    pub predictor: Predictor,
    pub is_stripped: bool,
    /// Prebuilt codec layout borrowed by `cogzilla_codec::decode_mask_tile*` with zero per-block copy.
    pub layout: MaskBlockLayout,
    pub tile_offsets: Box<[u64]>,
    pub tile_byte_counts: Box<[u32]>,
}

impl MaskIfdMeta {
    #[inline(always)]
    pub fn block_height(&self, mask_idx: usize) -> u32 {
        if !self.is_stripped || self.tiles_across == 0 {
            return self.tile_height;
        }
        let ty = (mask_idx as u32) / self.tiles_across;
        let row_start = ty.saturating_mul(self.tile_height);
        self.height.saturating_sub(row_start).min(self.tile_height).max(1)
    }

    #[inline(always)]
    pub fn tile_byte_range(&self, tile_idx: usize) -> Option<(u64, u32)> {
        let count = *self.tile_byte_counts.get(tile_idx)?;
        if count == 0 {
            return None;
        }
        let offset = *self.tile_offsets.get(tile_idx)?;
        Some((offset, count))
    }
}

/// Compact metadata for a single IFD (full resolution or overview) of a COG.
#[derive(Debug, Clone)]
pub struct IfdMeta {
    pub width: u32,
    pub height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tiles_across: u32,
    pub tiles_down: u32,
    pub sample_type: SampleType,
    pub samples_per_pixel: u16,
    pub planar_config: PlanarConfig,
    pub compression: Compression,
    pub predictor: Predictor,
    /// PhotometricInterpretation tag (262): 1=MinIsBlack, 2=RGB, 6=YCbCr, etc.
    pub photometric: u16,
    /// ExtraSamples tag (338): 1=AssociatedAlpha, 2=UnassociatedAlpha.
    pub extra_samples: Vec<u16>,
    /// Shared JPEG quantization/Huffman tables from tag 347 (`JPEGTables`) for abbreviated JPEG tiles.
    pub jpeg_tables: Option<Box<[u8]>>,
    /// Optional internal transparency mask IFD (`NewSubfileType & 4 != 0`) matching this IFD's dimensions.
    pub mask_ifd: Option<Box<MaskIfdMeta>>,
    /// True if this IFD is strip-organized (`StripOffsets`/`RowsPerStrip`) rather than tiled.
    pub is_stripped: bool,
    /// Prebuilt codec layout borrowed by `cogzilla_codec::decode_tile*` with zero per-block copy.
    pub layout: BlockLayout,
    pub pixel_to_crs: Affine2D,
    pub crs_to_pixel: Affine2D,
    /// Optional order 2–3 polynomial warp for nonlinear GCP-georeferenced files.
    /// Always `None` on normal geotransform COGs and affine-exact GCP files (zero hot-path overhead).
    pub gcp_poly: Option<Box<GcpPoly>>,
    /// Flat array of tile byte offsets.
    /// For Chunky: length = `tiles_across * tiles_down`.
    /// For Planar: length = `samples_per_pixel * tiles_across * tiles_down`.
    pub tile_offsets: Box<[u64]>,
    /// Flat array of compressed tile byte counts. `0` indicates a sparse all-nodata tile.
    pub tile_byte_counts: Box<[u32]>,
}

impl IfdMeta {
    /// Total heap bytes retained by this IFD's variable-length metadata tables (`tile_offsets`,
    /// `tile_byte_counts`, `extra_samples`, `jpeg_tables`, and their retained copies in `layout`).
    #[inline]
    pub fn retained_meta_bytes(&self) -> usize {
        self.tile_offsets
            .len()
            .saturating_mul(std::mem::size_of::<u64>())
            .saturating_add(
                self.tile_byte_counts
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.extra_samples
                    .len()
                    .saturating_mul(std::mem::size_of::<u16>()),
            )
            .saturating_add(
                self.layout
                    .extra_samples
                    .len()
                    .saturating_mul(std::mem::size_of::<u16>()),
            )
            .saturating_add(self.jpeg_tables.as_ref().map_or(0, |b| b.len()))
            .saturating_add(self.layout.jpeg_tables.as_ref().map_or(0, |b| b.len()))
    }

    /// Actual row count stored in block `tile_idx`.
    /// Tiled TIFFs always store `tile_height` rows per tile (padded on the bottom edge),
    /// whereas stripped TIFFs store `min(tile_height, height - strip_row * tile_height)`
    /// rows in the final strip of each plane.
    #[inline(always)]
    pub fn block_height(&self, tile_idx: u32) -> u32 {
        let tile_height = self.layout.tile_height;
        if !self.layout.is_stripped || self.tiles_across == 0 || self.tiles_down == 0 {
            return tile_height;
        }
        let per_plane = self.tiles_across * self.tiles_down;
        let xy = tile_idx % per_plane;
        let ty = xy / self.tiles_across;
        let y0 = ty.saturating_mul(tile_height);
        self.height.saturating_sub(y0).min(tile_height).max(1)
    }

    /// Tile linear index in `tile_offsets` / `tile_byte_counts`.
    /// For `Chunky`, `band` is ignored (all bands live in the same tile).
    /// For `Planar`, `band` is 0-based (`0..samples_per_pixel`).
    #[inline(always)]
    pub fn tile_index(&self, tx: u32, ty: u32, band: u16) -> usize {
        let per_plane = (self.tiles_across as usize) * (self.tiles_down as usize);
        let xy = (ty as usize) * (self.tiles_across as usize) + (tx as usize);
        match self.layout.planar_config {
            PlanarConfig::Chunky => xy,
            PlanarConfig::Planar => (band as usize) * per_plane + xy,
        }
    }

    /// Locate the byte range of tile `(tx, ty, band)` in the TIFF stream.
    ///
    /// Distinguishes out-of-range coordinates (`Err(TiffError::TileOutOfRange { .. })`) from a
    /// valid sparse tile (`Ok(TileLocation::Sparse)`) and a populated tile
    /// (`Ok(TileLocation::Data { offset, len })`).
    ///
    /// For [`PlanarConfig::Chunky`], all bands live in the same tile, so any valid `band` in
    /// `0..samples_per_pixel` resolves to that tile. For [`PlanarConfig::Planar`], `band` selects
    /// the 0-based band plane.
    #[inline]
    pub fn tile(&self, tx: u32, ty: u32, band: u16) -> Result<TileLocation, TiffError> {
        let out_of_range = || TiffError::TileOutOfRange {
            tx,
            ty,
            band,
            tiles_across: self.tiles_across,
            tiles_down: self.tiles_down,
            bands: self.samples_per_pixel,
        };
        if tx >= self.tiles_across || ty >= self.tiles_down || band >= self.samples_per_pixel {
            return Err(out_of_range());
        }
        let idx = self.tile_index(tx, ty, band);
        let count = *self.tile_byte_counts.get(idx).ok_or_else(out_of_range)?;
        let offset = *self.tile_offsets.get(idx).ok_or_else(out_of_range)?;
        if count == 0 {
            Ok(TileLocation::Sparse)
        } else {
            Ok(TileLocation::Data { offset, len: count })
        }
    }

    #[inline(always)]
    pub fn tile_byte_range(&self, tx: u32, ty: u32, band: u16) -> Option<(u64, u32)> {
        if tx >= self.tiles_across || ty >= self.tiles_down || band >= self.samples_per_pixel {
            return None;
        }
        let idx = self.tile_index(tx, ty, band);
        let count = *self.tile_byte_counts.get(idx)?;
        if count == 0 {
            return None;
        }
        let offset = *self.tile_offsets.get(idx)?;
        Some((offset, count))
    }

    /// Resolution magnitude in CRS units per pixel `(abs(scale_x), abs(scale_y))`.
    #[inline(always)]
    pub fn pixel_resolution(&self) -> (f64, f64) {
        let rx = (self.pixel_to_crs.a.powi(2) + self.pixel_to_crs.d.powi(2)).sqrt();
        let ry = (self.pixel_to_crs.b.powi(2) + self.pixel_to_crs.e.powi(2)).sqrt();
        (rx, ry)
    }

    /// Map pixel `(col, row)` to source CRS `(x, y)`, using the polynomial GCP warp when present.
    #[inline(always)]
    pub fn pixel_to_crs_pt(&self, col: f64, row: f64) -> (f64, f64) {
        if let Some(poly) = self.gcp_poly.as_deref() {
            poly.pixel_to_crs(col, row)
        } else {
            self.pixel_to_crs.forward(col, row)
        }
    }

    /// Map source CRS `(x, y)` to pixel `(col, row)`, using the polynomial GCP warp when present.
    #[inline(always)]
    pub fn crs_to_pixel_pt(&self, x: f64, y: f64) -> (f64, f64) {
        if let Some(poly) = self.gcp_poly.as_deref() {
            poly.crs_to_pixel(x, y)
        } else {
            self.crs_to_pixel.forward(x, y)
        }
    }
}

/// Complete parsed metadata index for a single Cloud Optimized GeoTIFF (COG).
#[derive(Debug, Clone)]
pub struct CogIndex {
    pub byte_order: ByteOrder,
    pub is_bigtiff: bool,
    /// False for ungeoreferenced TIFFs (no GeoTransform, GCPs, or valid RPCs).
    pub is_georeferenced: bool,
    /// True when the primary IFD has an explicit GeoTransform (`ModelPixelScale`/`ModelTiepoint` or
    /// `ModelTransformation`) or GCPs (`>= 3` tiepoints). False for RPC-only and ungeoreferenced TIFFs.
    pub has_geo_transform: bool,
    /// True when the primary IFD carries `RPCCoefficientTag` (TIFF tag 50844) or `GDAL_METADATA` `domain="RPC"`.
    pub has_rpc: bool,
    /// Parsed & validated RPC00B rational polynomial camera model (from Tag 50844, Tag 42112,
    /// `.RPB` sidecar, or STAC `rpc:*` fallback).
    pub rpc: Option<Box<crate::rpc::RpcCoeffs>>,
    /// Byte offset of the main (first) IFD read from the TIFF/BigTIFF header.
    pub main_ifd_offset: u64,
    /// Byte offsets of each image IFD corresponding 1:1 with `ifds`.
    pub ifd_offsets: Vec<u64>,
    /// Max pixel residual when georeferenced via Ground Control Points (`ModelTiepointTag`).
    pub gcp_residual_px: Option<f64>,
    /// `None` means no explicit GDAL_NODATA tag (NaN is still always treated as nodata).
    /// `Some(v)` where `v.is_nan()` means explicit NaN nodata; finite `v` means sentinel nodata.
    pub nodata: Option<f32>,
    /// Full-precision `f64` GDAL_NODATA value for wide sample types (`Uint32`/`Int32`/`Uint64`/`Int64`/`Float64`).
    pub nodata_f64: Option<f64>,
    /// Exact 64-bit signed integer `GDAL_NODATA` when the tag string parses cleanly as `i64`.
    pub nodata_i64: Option<i64>,
    /// Exact 64-bit unsigned integer `GDAL_NODATA` when the tag string parses cleanly as `u64`.
    pub nodata_u64: Option<u64>,
    /// Raw `GDAL_NODATA` tag string when present and non-empty but lacking any parseable numeric
    /// prefix (e.g. `"none"`), preserved so callers can inspect or report it instead of silently
    /// dropping it.
    pub nodata_raw: Option<String>,
    /// Per-band scale factors parsed from `GDAL_METADATA` (defaults to `1.0` per band).
    pub scales: Vec<f32>,
    /// Per-band additive offsets parsed from `GDAL_METADATA` (defaults to `0.0` per band).
    pub offsets: Vec<f32>,
    /// Full `f64` precision scale factors parsed from `GDAL_METADATA`.
    pub scales_f64: Vec<f64>,
    /// Full `f64` precision additive offsets parsed from `GDAL_METADATA`.
    pub offsets_f64: Vec<f64>,
    /// Per-band GDAL metadata key/value tags parsed from `GDAL_METADATA` (`sample="k"`).
    pub band_metadata: Vec<Vec<(String, String)>>,
    /// Optional per-band descriptions parsed from `GDAL_METADATA` (`name="DESCRIPTION"`).
    pub band_descriptions: Vec<String>,
    /// Optional embedded TIFF palette (Tag 320 `ColorMap`) as RGBA entries `[r, g, b, 255]`.
    pub color_map: Option<Vec<[u8; 4]>>,
    pub geo_keys: GeoKeys,
    /// IFDs sorted from highest resolution (index 0) to lowest resolution overview. Shared via
    /// `Arc` so cloning the index does not copy the tile tables.
    pub ifds: std::sync::Arc<[IfdMeta]>,
}

impl CogIndex {
    /// Canonical EPSG code from [`Self::geo_keys`], or `None` when the CRS is user-defined
    /// (`32767`), unspecified (`0` or absent), or a custom projection.
    ///
    /// When `projected_cs_type` is `Some(32767)` (user-defined projected CRS), returns `None`
    /// rather than falling back to `geographic_type`, which in GeoTIFF names only the base
    /// datum of the custom projection.
    #[inline]
    pub fn epsg(&self) -> Option<u16> {
        const USER_DEFINED: u16 = 32767;
        if let Some(pcs) = self.geo_keys.projected_cs_type {
            return (pcs != 0 && pcs != USER_DEFINED).then_some(pcs);
        }
        if self.geo_keys.model_type == Some(1) {
            return None;
        }
        self.geo_keys
            .geographic_type
            .filter(|&gcs| gcs != 0 && gcs != USER_DEFINED)
    }

    #[inline(always)]
    pub fn full_res(&self) -> &IfdMeta {
        &self.ifds[0]
    }

    /// Resolve the `f64` scale factor for 0-based `band`, using [`Self::scales_f64`] as the
    /// primary precision source.
    ///
    /// Preserves compatibility with callers that manually construct or mutate only
    /// [`Self::scales`]: falls back to `f64::from(self.scales[band])` when `scales_f64` has no
    /// entry for `band` or still holds the default `1.0` while `scales[band]` was set to a
    /// non-default value.
    #[inline]
    pub fn band_scale_f64(&self, band: usize) -> f64 {
        match (self.scales_f64.get(band).copied(), self.scales.get(band).copied()) {
            (Some(s64), Some(s32)) if s64 == 1.0 && s32 != 1.0 => f64::from(s32),
            (Some(s64), _) => s64,
            (None, Some(s32)) => f64::from(s32),
            (None, None) => 1.0,
        }
    }

    /// Resolve the `f64` additive offset for 0-based `band`, using [`Self::offsets_f64`] as the
    /// primary precision source.
    ///
    /// Preserves compatibility with callers that manually construct or mutate only
    /// [`Self::offsets`]: falls back to `f64::from(self.offsets[band])` when `offsets_f64` has no
    /// entry for `band` or still holds the default `0.0` while `offsets[band]` was set to a
    /// non-default value.
    #[inline]
    pub fn band_offset_f64(&self, band: usize) -> f64 {
        match (self.offsets_f64.get(band).copied(), self.offsets.get(band).copied()) {
            (Some(o64), Some(o32)) if o64 == 0.0 && o32 != 0.0 => f64::from(o32),
            (Some(o64), _) => o64,
            (None, Some(o32)) => f64::from(o32),
            (None, None) => 0.0,
        }
    }

    /// Select the best overview IFD for a target pixel resolution `(target_rx, target_ry)` in source CRS.
    /// Picks the coarsest overview whose resolution is `<= target * 1.05` (matching GDAL/rio-tiler
    /// so we never alias by picking an overly coarse overview, nor over-fetch full-res when zoomed out).
    pub fn select_ifd(&self, target_rx: f64, target_ry: f64) -> usize {
        let target = target_rx.min(target_ry);
        if !target.is_finite() || target <= 0.0 {
            return self.ifds.len().saturating_sub(1);
        }
        let mut best = 0usize;
        for (i, ifd) in self.ifds.iter().enumerate().skip(1) {
            let (rx, ry) = ifd.pixel_resolution();
            let res = rx.max(ry);
            if res <= target * 1.05 {
                best = i;
            } else {
                break;
            }
        }
        best
    }

    /// Attach or override `RpcCoeffs` (e.g. from STAC `rpc:*` metadata or a `.RPB` sidecar).
    /// When the TIFF has no GeoTransform/GCPs, promotes `is_georeferenced = true` and populates
    /// nominal degrees-per-pixel tangent transforms across IFDs so `select_ifd` picks overviews accurately.
    pub fn attach_rpc(&mut self, rpc: RpcCoeffs) {
        if !rpc.is_valid() {
            return;
        }
        self.has_rpc = true;
        if !self.has_geo_transform
            && let Some(base_aff) = rpc.nominal_tangent_affine()
            && !self.ifds.is_empty()
        {
            self.is_georeferenced = true;
            let bw = self.ifds[0].width.max(1) as f64;
            let bh = self.ifds[0].height.max(1) as f64;
            let mut updated: Vec<IfdMeta> = self.ifds.iter().cloned().collect();
            for ifd in &mut updated {
                let scale_x = bw / (ifd.width.max(1) as f64);
                let scale_y = bh / (ifd.height.max(1) as f64);
                let aff = Affine2D {
                    a: base_aff.a * scale_x,
                    b: base_aff.b * scale_y,
                    c: base_aff.c,
                    d: base_aff.d * scale_x,
                    e: base_aff.e * scale_y,
                    f: base_aff.f,
                };
                if let Some(inv) = aff.invert() {
                    ifd.pixel_to_crs = aff;
                    ifd.crs_to_pixel = inv;
                }
            }
            self.ifds = updated.into();
        }
        self.rpc = Some(Box::new(rpc));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_ifd(
        planar_config: PlanarConfig,
        samples_per_pixel: u16,
        tile_offsets: Vec<u64>,
        tile_byte_counts: Vec<u32>,
    ) -> IfdMeta {
        let identity = Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: 1.0,
            f: 0.0,
        };
        IfdMeta {
            width: 512,
            height: 512,
            tile_width: 256,
            tile_height: 256,
            tiles_across: 2,
            tiles_down: 2,
            sample_type: SampleType::Float32,
            samples_per_pixel,
            planar_config,
            compression: Compression::Deflate,
            predictor: Predictor::None,
            photometric: 1,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: false,
            layout: BlockLayout {
                tile_width: 256,
                tile_height: 256,
                sample_type: SampleType::Float32,
                samples_per_pixel,
                planar_config,
                compression: Compression::Deflate,
                predictor: Predictor::None,
                byte_order: ByteOrder::Little,
                photometric: 1,
                extra_samples: Vec::new(),
                jpeg_tables: None,
                is_stripped: false,
                ycbcr: None,
            },
            pixel_to_crs: identity,
            crs_to_pixel: identity,
            gcp_poly: None,
            tile_offsets: tile_offsets.into_boxed_slice(),
            tile_byte_counts: tile_byte_counts.into_boxed_slice(),
        }
    }

    fn index_with_geo_keys(geo_keys: GeoKeys) -> CogIndex {
        CogIndex {
            byte_order: ByteOrder::Little,
            is_bigtiff: false,
            is_georeferenced: true,
            has_geo_transform: true,
            has_rpc: false,
            rpc: None,
            main_ifd_offset: 8,
            ifd_offsets: vec![8],
            gcp_residual_px: None,
            nodata: None,
            nodata_f64: None,
            nodata_i64: None,
            nodata_u64: None,
            nodata_raw: None,
            scales: vec![1.0],
            offsets: vec![0.0],
            scales_f64: vec![1.0],
            offsets_f64: vec![0.0],
            band_metadata: vec![Vec::new()],
            band_descriptions: vec![String::new()],
            color_map: None,
            geo_keys,
            ifds: std::sync::Arc::from(Vec::new()),
        }
    }

    #[test]
    fn cog_index_epsg_standard_and_user_defined() {
        let utm = index_with_geo_keys(GeoKeys {
            model_type: Some(1),
            projected_cs_type: Some(32610),
            ..Default::default()
        });
        assert_eq!(utm.epsg(), Some(32610));

        let wgs84 = index_with_geo_keys(GeoKeys {
            model_type: Some(2),
            geographic_type: Some(4326),
            ..Default::default()
        });
        assert_eq!(wgs84.epsg(), Some(4326));

        // User-defined projected CRS (32767) with base geographic datum (4326) must return None,
        // NOT Some(32767) and NOT Some(4326).
        let custom_proj = index_with_geo_keys(GeoKeys {
            model_type: Some(1),
            projected_cs_type: Some(32767),
            geographic_type: Some(4326),
            ..Default::default()
        });
        assert_eq!(custom_proj.epsg(), None);

        // User-defined geographic CRS (32767) must return None.
        let custom_geog = index_with_geo_keys(GeoKeys {
            model_type: Some(2),
            geographic_type: Some(32767),
            ..Default::default()
        });
        assert_eq!(custom_geog.epsg(), None);

        // Projected model with omitted projected_cs_type must not fall back to base geographic_type.
        let omitted_pcs = index_with_geo_keys(GeoKeys {
            model_type: Some(1),
            projected_cs_type: None,
            geographic_type: Some(4326),
            ..Default::default()
        });
        assert_eq!(omitted_pcs.epsg(), None);

        // Zero / empty GeoKeys return None.
        let zero_pcs = index_with_geo_keys(GeoKeys {
            projected_cs_type: Some(0),
            ..Default::default()
        });
        assert_eq!(zero_pcs.epsg(), None);
        assert_eq!(index_with_geo_keys(GeoKeys::default()).epsg(), None);
    }

    #[test]
    fn ifd_tile_distinguishes_data_sparse_and_out_of_range() {
        // 2x2 tile grid, Chunky 3-band: tile (1, 0) is sparse (byte_count == 0).
        let chunky = sample_ifd(
            PlanarConfig::Chunky,
            3,
            vec![100, 0, 300, 500],
            vec![128, 0, 200, 256],
        );
        assert_eq!(
            chunky.tile(0, 0, 0).unwrap(),
            TileLocation::Data { offset: 100, len: 128 }
        );
        assert_eq!(
            chunky.tile(0, 0, 2).unwrap(),
            TileLocation::Data { offset: 100, len: 128 }
        );
        assert_eq!(chunky.tile(1, 0, 0).unwrap(), TileLocation::Sparse);
        assert!(matches!(
            chunky.tile(2, 0, 0),
            Err(TiffError::TileOutOfRange { tx: 2, ty: 0, band: 0, .. })
        ));
        assert!(matches!(
            chunky.tile(0, 2, 0),
            Err(TiffError::TileOutOfRange { tx: 0, ty: 2, band: 0, .. })
        ));
        assert!(matches!(
            chunky.tile(0, 0, 3),
            Err(TiffError::TileOutOfRange { tx: 0, ty: 0, band: 3, .. })
        ));

        // 2x2 tile grid, Planar 2-band: band 1 tile (0, 0) is sparse, band 1 tile (1, 1) has data.
        let planar = sample_ifd(
            PlanarConfig::Planar,
            2,
            vec![10, 20, 30, 40, 0, 60, 70, 80],
            vec![11, 22, 33, 44, 0, 66, 77, 88],
        );
        assert_eq!(
            planar.tile(1, 0, 0).unwrap(),
            TileLocation::Data { offset: 20, len: 22 }
        );
        assert_eq!(planar.tile(0, 0, 1).unwrap(), TileLocation::Sparse);
        assert_eq!(
            planar.tile(1, 1, 1).unwrap(),
            TileLocation::Data { offset: 80, len: 88 }
        );
        assert!(matches!(
            planar.tile(0, 0, 2),
            Err(TiffError::TileOutOfRange { band: 2, bands: 2, .. })
        ));
    }

    #[test]
    fn tiff_error_kind_classifies_every_variant() {
        let cases: &[(TiffError, ErrorKind)] = &[
            (
                TiffError::NeedMoreBytes {
                    required: 128,
                    available: 64,
                },
                ErrorKind::Corrupt,
            ),
            (
                TiffError::NeedRange {
                    offset: 1024,
                    end: 2048,
                },
                ErrorKind::Corrupt,
            ),
            (TiffError::InvalidHeader, ErrorKind::Corrupt),
            (
                TiffError::UnsupportedSampleFormat { format: 9, bits: 32 },
                ErrorKind::Unsupported,
            ),
            (
                TiffError::UnsupportedCompression(999),
                ErrorKind::Unsupported,
            ),
            (TiffError::UnsupportedPredictor(99), ErrorKind::Unsupported),
            (
                TiffError::UnsupportedPredictorForSampleType {
                    predictor: 3,
                    predictor_name: "FloatingPoint",
                    sample_type: "uint8",
                },
                ErrorKind::Unsupported,
            ),
            (
                TiffError::UnsupportedPhotometric {
                    code: 8,
                    name: "CIELab",
                },
                ErrorKind::Unsupported,
            ),
            (TiffError::NotTiled, ErrorKind::Unsupported),
            (TiffError::MissingGeoTransform, ErrorKind::Unsupported),
            (
                TiffError::UnsupportedGcpGeoreferencing(4),
                ErrorKind::Unsupported,
            ),
            (TiffError::Corrupt("IFD cycle"), ErrorKind::Corrupt),
            (
                TiffError::TileOutOfRange {
                    tx: 4,
                    ty: 0,
                    band: 0,
                    tiles_across: 4,
                    tiles_down: 4,
                    bands: 1,
                },
                ErrorKind::OutOfBounds,
            ),
            (
                TiffError::Codec(cogzilla_codec::CodecError::Unsupported(
                    "jxl disabled".into(),
                )),
                ErrorKind::Unsupported,
            ),
            (
                TiffError::Codec(cogzilla_codec::CodecError::OutputLimitExceeded {
                    limit: 4096,
                }),
                ErrorKind::LimitExceeded,
            ),
            (
                TiffError::Codec(cogzilla_codec::CodecError::Lzw("bad table")),
                ErrorKind::Corrupt,
            ),
        ];

        for (err, expected) in cases {
            assert_eq!(err.kind(), *expected, "unexpected kind for {err:?}");
        }
        // Crate-root re-export matches types::ErrorKind.
        let root_kind: crate::ErrorKind = ErrorKind::OutOfBounds;
        assert_eq!(root_kind, ErrorKind::OutOfBounds);
    }
}
