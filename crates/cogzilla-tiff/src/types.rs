use thiserror::Error;

pub use cogzilla_codec::ErrorKind;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TiffError {
    #[error(
        "truncated or need more bytes: required offset {required} exceeds available {available}"
    )]
    NeedMoreBytes { required: u64, available: u64 },
    #[error("need byte range [{offset}..{end}) to parse TIFF metadata")]
    NeedRange { offset: u64, end: u64 },
    #[error("invalid TIFF header magic or byte order")]
    InvalidHeader,
    #[error(
        "unsupported sample format: cogzilla supports u1, u4, u8, i8, u12, u16, i16, u32, i32, u64, i64, f16, f32, f64, got format={format}, bits={bits}"
    )]
    UnsupportedSampleFormat { format: u16, bits: u16 },
    #[error("unsupported compression code: {0}")]
    UnsupportedCompression(u16),
    #[error("unsupported predictor code: {0}")]
    UnsupportedPredictor(u16),
    #[error(
        "unsupported TIFF predictor {predictor} ({predictor_name}) for sample type {sample_type}"
    )]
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
    #[error(
        "file is georeferenced by {0} ground control points (GCPs), which is not supported yet"
    )]
    UnsupportedGcpGeoreferencing(usize),
    #[error("TIFF {limit} ({actual}) exceeds maximum ({max})")]
    LimitExceeded {
        limit: &'static str,
        actual: u64,
        max: u64,
    },
    #[error("unsupported TIFF feature: {0}")]
    Unsupported(&'static str),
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
            Self::LimitExceeded { .. } => ErrorKind::LimitExceeded,
            Self::Unsupported(_)
            | Self::UnsupportedSampleFormat { .. }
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

impl TileLocation {
    /// Return the half-open [`ByteRange`](cogzilla_raster::ByteRange) when `self` is [`Self::Data`] and `offset + len` does
    /// not overflow `u64`.
    #[inline]
    pub const fn byte_range(self) -> Option<cogzilla_raster::ByteRange> {
        match self {
            Self::Data { offset, len } => {
                cogzilla_raster::ByteRange::from_offset_len(offset, len as u64)
            }
            Self::Sparse => None,
        }
    }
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
        self.height
            .saturating_sub(row_start)
            .min(self.tile_height)
            .max(1)
    }

    /// Return `(offset, len)` for a populated mask tile, or `None` when out of bounds or sparse.
    ///
    /// Prefer [`Self::tile_byte_range_checked`] for a typed half-open [`cogzilla_raster::ByteRange`].
    #[inline(always)]
    pub fn tile_byte_range(&self, tile_idx: usize) -> Option<(u64, u32)> {
        let count = *self.tile_byte_counts.get(tile_idx)?;
        if count == 0 {
            return None;
        }
        let offset = *self.tile_offsets.get(tile_idx)?;
        Some((offset, count))
    }

    /// Return the checked half-open [`cogzilla_raster::ByteRange`] for a populated mask tile,
    /// or `None` when out of bounds, sparse (`byte_count == 0`), or `offset + len` overflows `u64`.
    #[inline]
    pub fn tile_byte_range_checked(&self, tile_idx: usize) -> Option<cogzilla_raster::ByteRange> {
        let (offset, len) = self.tile_byte_range(tile_idx)?;
        cogzilla_raster::ByteRange::from_offset_len(offset, u64::from(len))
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
        let idx = self
            .checked_tile_index(tx, ty, band)
            .ok_or_else(out_of_range)?;
        let count = *self.tile_byte_counts.get(idx).ok_or_else(out_of_range)?;
        let offset = *self.tile_offsets.get(idx).ok_or_else(out_of_range)?;
        if count == 0 {
            Ok(TileLocation::Sparse)
        } else {
            Ok(TileLocation::Data { offset, len: count })
        }
    }

    /// Checked linear tile index in `tile_offsets` / `tile_byte_counts`, returning `None` if
    /// intermediate `usize` arithmetic overflows (e.g. large planar grids on 32-bit targets).
    #[inline]
    fn checked_tile_index(&self, tx: u32, ty: u32, band: u16) -> Option<usize> {
        let tiles_across = usize::try_from(self.tiles_across).ok()?;
        let tiles_down = usize::try_from(self.tiles_down).ok()?;
        let tx = usize::try_from(tx).ok()?;
        let ty = usize::try_from(ty).ok()?;
        let xy = ty.checked_mul(tiles_across)?.checked_add(tx)?;
        match self.layout.planar_config {
            PlanarConfig::Chunky => Some(xy),
            PlanarConfig::Planar => {
                let per_plane = tiles_across.checked_mul(tiles_down)?;
                usize::from(band).checked_mul(per_plane)?.checked_add(xy)
            }
        }
    }

    /// Return `(offset, len)` for a populated tile `(tx, ty, band)` (0-based `band`), or `None`
    /// when out of bounds or sparse (`byte_count == 0`).
    ///
    /// Prefer [`Self::tile_byte_range_checked`] or [`Self::tile`] + [`TileLocation::byte_range`]
    /// for a typed half-open [`cogzilla_raster::ByteRange`].
    #[inline(always)]
    pub fn tile_byte_range(&self, tx: u32, ty: u32, band: u16) -> Option<(u64, u32)> {
        if tx >= self.tiles_across || ty >= self.tiles_down || band >= self.samples_per_pixel {
            return None;
        }
        let idx = self.checked_tile_index(tx, ty, band)?;
        let count = *self.tile_byte_counts.get(idx)?;
        if count == 0 {
            return None;
        }
        let offset = *self.tile_offsets.get(idx)?;
        Some((offset, count))
    }

    /// Return the checked half-open [`cogzilla_raster::ByteRange`] for a populated tile
    /// `(tx, ty, band)` (0-based `band`), or `None` when out of bounds, sparse, or when tile-index
    /// or `offset + len` arithmetic overflows.
    #[inline]
    pub fn tile_byte_range_checked(
        &self,
        tx: u32,
        ty: u32,
        band: u16,
    ) -> Option<cogzilla_raster::ByteRange> {
        let (offset, len) = self.tile_byte_range(tx, ty, band)?;
        cogzilla_raster::ByteRange::from_offset_len(offset, u64::from(len))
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

/// Source of the primary image's georeferencing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Georef {
    Affine,
    /// Maximum pixel residual of the ground control point fit.
    Gcp {
        residual_px: f64,
    },
    RpcOnly,
    /// Whether RPC metadata was present but could not georeference the image.
    None {
        rpc_unusable: bool,
    },
}

/// Complete parsed metadata index for a single Cloud Optimized GeoTIFF (COG).
#[derive(Debug, Clone)]
pub struct CogIndex {
    pub byte_order: ByteOrder,
    pub is_bigtiff: bool,
    pub georef: Georef,
    /// Parsed & validated RPC00B rational polynomial camera model (from Tag 50844, Tag 42112,
    /// `.RPB` sidecar, or STAC `rpc:*` fallback).
    pub rpc: Option<Box<crate::rpc::RpcCoeffs>>,
    /// Byte offset of the main (first) IFD read from the TIFF/BigTIFF header.
    pub main_ifd_offset: u64,
    /// GDAL marked the original COG layout as invalidated by a later edit.
    pub known_incompatible_edition: bool,
    /// Byte offsets of each image IFD corresponding 1:1 with `ifds`.
    pub ifd_offsets: Vec<u64>,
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
    /// Role-less items, including one named `COLORINTERP`, are plain metadata here.
    pub band_metadata: Vec<Vec<(String, String)>>,
    /// Per-band `GDAL_METADATA` `role="colorinterp"` value as written, which overrides the
    /// colour interpretation inferred from Photometric/ExtraSamples (GDAL `OpenOffset`).
    pub band_color_interp: Vec<Option<String>>,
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
    pub fn georef(&self) -> Georef {
        self.georef
    }

    pub fn is_georeferenced(&self) -> bool {
        !matches!(self.georef, Georef::None { .. })
    }

    pub fn has_geo_transform(&self) -> bool {
        matches!(self.georef, Georef::Affine | Georef::Gcp { .. })
    }

    pub fn gcp_residual_px(&self) -> Option<f64> {
        match self.georef {
            Georef::Gcp { residual_px } => Some(residual_px),
            _ => None,
        }
    }

    pub fn has_unusable_rpc(&self) -> bool {
        matches!(self.georef, Georef::None { rpc_unusable: true })
    }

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
        if self.geo_keys.geographic_type == Some(4326) && self.geo_keys.vertical_type == Some(4979)
        {
            return Some(4979);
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
        match (
            self.scales_f64.get(band).copied(),
            self.scales.get(band).copied(),
        ) {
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
        match (
            self.offsets_f64.get(band).copied(),
            self.offsets.get(band).copied(),
        ) {
            (Some(o64), Some(o32)) if o64 == 0.0 && o32 != 0.0 => f64::from(o32),
            (Some(o64), _) => o64,
            (None, Some(o32)) => f64::from(o32),
            (None, None) => 0.0,
        }
    }

    /// Select the overview IFD for target pixel spacing `(target_rx, target_ry)` given nominal
    /// full-resolution spacing `(base_rx, base_ry)` in the same coordinate units.
    /// `is_nearest` is as for [`Self::select_ifd`].
    pub fn select_ifd_for_base_resolution(
        &self,
        base_rx: f64,
        base_ry: f64,
        target_rx: f64,
        target_ry: f64,
        is_nearest: bool,
    ) -> usize {
        if !(valid_spacing(target_rx) && valid_spacing(target_ry)) {
            return self.ifds.len().saturating_sub(1);
        }
        self.overview_for_factors(target_rx / base_rx, target_ry / base_ry, is_nearest)
    }

    /// Select the overview IFD for a north-up output grid with pixel spacing
    /// `(target_rx, target_ry)` in source CRS units.
    ///
    /// Follows GDAL's `GDALBandGetBestOverviewLevel2`: the most downsampled overview whose factor
    /// is below `desired * threshold + 0.1`, where `desired` is the number of source pixels per
    /// output pixel on the least reduced axis. The threshold is `1.2` for nearest resampling
    /// (`is_nearest`) and `1.0` for every other method, mode included. Unlike GDAL 3.12, a
    /// 1-pixel source axis is ignored (#3285).
    pub fn select_ifd(&self, target_rx: f64, target_ry: f64, is_nearest: bool) -> usize {
        if !(valid_spacing(target_rx) && valid_spacing(target_ry)) {
            return self.ifds.len().saturating_sub(1);
        }
        self.select_ifd_for_steps((target_rx, 0.0), (0.0, target_ry), is_nearest)
    }

    /// [`Self::select_ifd`] for a rotated or sheared output grid, described by the source CRS
    /// vectors `(dx, dy)` spanned by one output column and one output row. The vectors are
    /// measured in source pixels, so sheared and rotated sources are handled too.
    pub fn select_ifd_for_steps(
        &self,
        col_step: (f64, f64),
        row_step: (f64, f64),
        is_nearest: bool,
    ) -> usize {
        let col_len = col_step.0.hypot(col_step.1);
        let row_len = row_step.0.hypot(row_step.1);
        if !(valid_spacing(col_len) && valid_spacing(row_len)) {
            return self.ifds.len().saturating_sub(1);
        }
        let full = self.full_res();
        let Some(inv) = full.pixel_to_crs.invert() else {
            let (rx, ry) = full.pixel_resolution();
            return self.overview_for_factors(col_len / rx, row_len / ry, is_nearest);
        };
        // Output steps in source pixel coordinates.
        let to_px = |(x, y): (f64, f64)| (inv.a * x + inv.b * y, inv.d * x + inv.e * y);
        let (col, row) = (to_px(col_step), to_px(row_step));
        // With a 1-pixel source axis, only the extent along the other one counts.
        let (dx, dy) = if full.height <= 1 {
            let along_x = col.0.abs().max(row.0.abs());
            (along_x, along_x)
        } else if full.width <= 1 {
            let along_y = col.1.abs().max(row.1.abs());
            (along_y, along_y)
        } else {
            (col.0.hypot(col.1), row.0.hypot(row.1))
        };
        self.overview_for_factors(dx, dy, is_nearest)
    }

    /// Overview for `dx` and `dy` source pixels per output pixel.
    fn overview_for_factors(&self, dx: f64, dy: f64, is_nearest: bool) -> usize {
        let full = self.full_res();
        let use_x = full.height <= 1;
        let use_y = !use_x && full.width <= 1;
        let desired = if use_x {
            dx
        } else if use_y {
            dy
        } else {
            dx.min(dy)
        };
        self.best_overview(desired, use_x, use_y, is_nearest)
    }

    /// The overview search of `GDALBandGetBestOverviewLevel2` for `desired` source pixels per
    /// output pixel, reading overview factors from the x axis (`use_x`), the y axis (`use_y`),
    /// or else the less reduced of the two.
    fn best_overview(&self, desired: f64, use_x: bool, use_y: bool, is_nearest: bool) -> usize {
        const EPSILON: f64 = 0.1;
        let threshold = if is_nearest { 1.2 } else { 1.0 };
        let full = self.full_res();
        let (w, h) = (f64::from(full.width), f64::from(full.height));
        let mut best = 0;
        let mut best_ratio = 0.0;
        for (i, ifd) in self.ifds.iter().enumerate().skip(1) {
            let rx_ratio = w / f64::from(ifd.width.max(1));
            let ry_ratio = h / f64::from(ifd.height.max(1));
            let ratio = if use_x {
                rx_ratio
            } else if use_y {
                ry_ratio
            } else {
                rx_ratio.min(ry_ratio)
            };
            if ratio < desired * threshold + EPSILON && ratio > best_ratio {
                best = i;
                best_ratio = ratio;
                if (desired - ratio).abs() < EPSILON {
                    break;
                }
            }
        }
        best
    }

    /// Choose a full-image overview by pixel dimensions, even for identity transforms.
    /// Returns the IFD index and requested pixel resolutions in source CRS.
    pub fn select_preview_ifd(
        &self,
        width: usize,
        height: usize,
        is_nearest: bool,
    ) -> (usize, f64, f64) {
        let full = self.full_res();
        let (w, h) = (f64::from(full.width), f64::from(full.height));
        let (dx, dy) = (w / width as f64, h / height as f64);
        // GDALBandGetBestOverviewLevel2 uses the least reduced axis except for 1-pixel axes (#3285).
        // Prioritize source-intrinsic 1-pixel axes before target 1-pixel axes so a 1x1024 raster
        // reduced to 1x1 uses dy (1024) rather than dx (1).
        let use_x = full.height <= 1 || (full.width > 1 && height == 1 && width > 1);
        let use_y = !use_x && (full.width <= 1 || width == 1);
        let desired = if use_x {
            dx
        } else if use_y {
            dy
        } else {
            dx.min(dy)
        };
        let best = self.best_overview(desired, use_x, use_y, is_nearest);
        let (rx, ry) = full.pixel_resolution();
        (best, rx * dx, ry * dy)
    }

    /// Attach or override `RpcCoeffs` (e.g. from STAC `rpc:*` metadata or a `.RPB` sidecar).
    /// Without a GeoTransform or GCPs, use the RPC tangent for overview selection.
    pub fn attach_rpc(&mut self, rpc: RpcCoeffs) {
        let valid = rpc.is_valid();
        if self.has_geo_transform() {
            if valid {
                self.rpc = Some(Box::new(rpc));
            }
            return;
        }

        let Some(base_aff) = valid.then(|| rpc.nominal_tangent_affine()).flatten() else {
            if matches!(self.georef, Georef::None { .. }) {
                self.georef = Georef::None { rpc_unusable: true };
            }
            return;
        };
        self.georef = Georef::RpcOnly;
        self.rpc = Some(Box::new(rpc));
        if !self.ifds.is_empty() {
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
    }
}

/// Whether `v` is a usable output pixel size.
fn valid_spacing(v: f64) -> bool {
    v.is_finite() && v > 0.0
}

#[cfg(test)]
mod tests;
