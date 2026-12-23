//! The GeoTIFF / Cloud Optimized GeoTIFF (COG) writer behind every `.tif` response.
//!
//! Unparameterized requests default to [`GeoTiffWriteOptions::default`], writing an uncompressed,
//! single-strip Classic TIFF (`II*\0`) via a zero-scratch direct `BytesMut` path. With
//! [`GeoTiffWriteOptions`], the same [`GeoTiffSpec`] / `IfdBuilder` pipeline emits DEFLATE
//! (`Compression = 8`, RFC 1950 zlib) or ZSTD (`Compression = 50000`) with SIMD forward
//! Predictors 2 & 3, tiled COG layouts (e.g. `256×256` / `512×512`) with edge padding and
//! optional `2×` downsampled overview IFDs, and automatic BigTIFF (`43`) upgrade past 4 GiB.

use std::cell::RefCell;

mod rewrite_tags;
use rewrite_tags::RewriteTags;
mod validity_plan;
use cogzilla_raster::{BandValidityRule, NodataFill, NumericEligibility, Opacity, SampleValidity};
use validity_plan::{MaskPlacement, OutputEncoding, OverviewValidity, TiffValidityPlan};

use bytes::{BufMut, Bytes, BytesMut};

use crate::tags::{
    TAG_BITS_PER_SAMPLE, TAG_COLOR_MAP, TAG_COMPRESSION, TAG_EXTRA_SAMPLES, TAG_GDAL_METADATA,
    TAG_GDAL_NODATA, TAG_GEO_KEY_DIRECTORY, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH,
    TAG_MODEL_PIXEL_SCALE, TAG_MODEL_TIEPOINT, TAG_MODEL_TRANSFORMATION, TAG_NEW_SUBFILE_TYPE,
    TAG_PHOTOMETRIC, TAG_PLANAR_CONFIG, TAG_PREDICTOR, TAG_ROWS_PER_STRIP, TAG_SAMPLE_FORMAT,
    TAG_SAMPLES_PER_PIXEL, TAG_STRIP_BYTE_COUNTS, TAG_STRIP_OFFSETS, TAG_TILE_BYTE_COUNTS,
    TAG_TILE_LENGTH, TAG_TILE_OFFSETS, TAG_TILE_WIDTH, TYPE_ASCII, TYPE_DOUBLE, TYPE_LONG,
    TYPE_LONG8, TYPE_SHORT,
};
use crate::{ByteOrder, Compression, Predictor, TiffError};

/// Sample type of every band (`BitsPerSample` + `SampleFormat`). Samples are little-endian.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeoTiffSample {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
}

impl GeoTiffSample {
    /// `BitsPerSample` (tag 258).
    pub const fn bits(self) -> u16 {
        match self {
            Self::U8 | Self::I8 => 8,
            Self::U16 | Self::I16 => 16,
            Self::U32 | Self::I32 | Self::F32 => 32,
            Self::U64 | Self::I64 | Self::F64 => 64,
        }
    }

    /// Bytes per single band sample.
    pub const fn byte_width(self) -> usize {
        (self.bits() as usize) / 8
    }

    /// `SampleFormat` (tag 339): 1 unsigned integer, 2 signed integer, 3 IEEE float.
    pub const fn format(self) -> u16 {
        match self {
            Self::U8 | Self::U16 | Self::U32 | Self::U64 => 1,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 => 2,
            Self::F32 | Self::F64 => 3,
        }
    }

    /// Whether this sample type is floating-point (`F32` / `F64`).
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }
}

/// How the pixel bytes handed to [`write_geotiff`] are ordered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeoTiffLayout {
    /// Pixel-interleaved (`b0 b1 .. bn` per pixel): `PlanarConfiguration = 1`.
    Chunky,
    /// Band-major (all of band 0, then band 1, ..): `PlanarConfiguration = 2`.
    /// A single band is the same bytes either way and is written as `PlanarConfiguration = 1`.
    Planar,
}

/// `PhotometricInterpretation` (tag 262).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeoTiffPhotometric {
    /// First band is gray; every further band must be described by `extra_samples`.
    MinIsBlack = 1,
    /// First three bands are red, green, blue; every further band must be described by
    /// `extra_samples`.
    Rgb = 2,
}

/// Controls Classic TIFF (`42`) vs BigTIFF (`43`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BigTiffMode {
    /// Use Classic TIFF unless estimated output exceeds the 4 GiB Classic TIFF offset limit.
    #[default]
    Auto,
    /// Always emit BigTIFF (`version = 43`, 8-byte offsets/counts).
    Force,
}

/// Typed validation error for [`GeoTiffWriteOptions::validate_tile_size`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileSizeError {
    ExceedsMax { tile_size: u32, max: u32 },
    NotMultipleOf16 { tile_size: u32 },
}

impl std::fmt::Display for TileSizeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::ExceedsMax { tile_size, max } => write!(
                f,
                "TIFF tile_size {tile_size} exceeds maximum allowed tile_size ({max})"
            ),
            Self::NotMultipleOf16 { tile_size } => write!(
                f,
                "invalid TIFF tile_size {tile_size}: must be a positive multiple of 16 (or None/0 for stripped)"
            ),
        }
    }
}

impl std::error::Error for TileSizeError {}

/// Options controlling compression, predictor, tiling, overviews, and BigTIFF output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeoTiffWriteOptions {
    /// TIFF `Compression` tag (259): the writer supports [`Compression::None`],
    /// [`Compression::Deflate`], and [`Compression::Zstd`].
    /// Convenience encoders fall back from Zstd to Deflate to uncompressed when
    /// unavailable. See [`Self::require_compression`].
    pub compression: Compression,
    /// TIFF `Predictor` tag (317): `None` selects the smart default (`HorizontalInt` for integers
    /// and `FloatingPoint` for floats when compressed; omitted when uncompressed).
    pub predictor: Option<Predictor>,
    /// `Some(tile_size)` emits a tiled COG (`TileWidth = TileLength = tile_size`); `None` emits a single strip.
    /// Per TIFF 6.0 §15, `tile_size` must be a positive multiple of 16.
    pub tile_size: Option<u32>,
    /// Emit `2×` downsampled overview IFDs when tiled.
    pub overviews: bool,
    /// Zstd compression level (default `3`).
    pub zstd_level: i32,
    pub bigtiff: BigTiffMode,
}

impl Default for GeoTiffWriteOptions {
    fn default() -> Self {
        Self {
            compression: Compression::None,
            predictor: None,
            tile_size: None,
            overviews: false,
            zstd_level: 3,
            bigtiff: BigTiffMode::Auto,
        }
    }
}

impl GeoTiffWriteOptions {
    /// Check the requested codec before passing these options to a convenience encoder.
    /// Returns the unchanged options or [`TiffError::UnsupportedCompression`]. Zstd encoding
    /// requires native `zstd` and `c-codecs` support. Deflate requires `deflate`.
    pub fn require_compression(self) -> Result<Self, TiffError> {
        match self.compression {
            Compression::None => Ok(self),
            Compression::Zstd if ZSTD_WRITE_SUPPORTED => Ok(self),
            Compression::Deflate if DEFLATE_WRITE_SUPPORTED => Ok(self),
            other => Err(TiffError::UnsupportedCompression(other.tiff_code())),
        }
    }

    /// True when the options request the legacy uncompressed Classic single-strip fast path.
    #[inline]
    pub const fn is_uncompressed_strip(self) -> bool {
        matches!(self.compression, Compression::None)
            && self.tile_size.is_none()
            && matches!(self.bigtiff, BigTiffMode::Auto)
    }

    /// Canonical parser for TIFF compression names shared across HTTP, Python, WASM, and ML.
    pub fn parse_compression(s: &str) -> Result<Compression, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "uncompressed" => Ok(Compression::None),
            "deflate" | "zlib" => Ok(Compression::Deflate),
            "zstd" => Ok(Compression::Zstd),
            other => Err(format!(
                "unsupported TIFF compression '{other}' (expected none, deflate, or zstd)"
            )),
        }
    }

    /// Canonical parser for TIFF predictor strings (`auto`/`0`, `1`/`none`, `2`/`horizontal`,
    /// `3`/`floating_point`/`fp`).
    pub fn parse_predictor_str(s: &str) -> Result<Option<Predictor>, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "0" => Ok(None),
            "1" | "none" => Ok(Some(Predictor::None)),
            "2" | "horizontal" => Ok(Some(Predictor::HorizontalInt)),
            "3" | "floating_point" | "fp" => Ok(Some(Predictor::FloatingPoint)),
            other => Err(format!(
                "unsupported TIFF predictor '{other}' (expected auto/0, 1/none, 2/horizontal, or 3/floating_point)"
            )),
        }
    }

    /// Canonical parser for numeric TIFF predictor codes (`0` = auto, `1` = none, `2` = horizontal,
    /// `3` = floating point).
    pub fn parse_predictor_code(code: u16) -> Result<Option<Predictor>, String> {
        match code {
            0 => Ok(None),
            1 => Ok(Some(Predictor::None)),
            2 => Ok(Some(Predictor::HorizontalInt)),
            3 => Ok(Some(Predictor::FloatingPoint)),
            other => Err(format!(
                "unsupported TIFF predictor {other} (expected 0/auto, 1, 2, or 3)"
            )),
        }
    }

    /// Validate a GeoTIFF tile size: `None` or `Some(0)` selects stripped output; otherwise the
    /// size must be a positive multiple of 16 and (when `max_tile_size` is given) at most `max`.
    pub fn validate_tile_size(
        tile_size: Option<u32>,
        max_tile_size: Option<u32>,
    ) -> Result<Option<u32>, TileSizeError> {
        match tile_size {
            None | Some(0) => Ok(None),
            Some(ts) if max_tile_size.is_some_and(|max| ts > max) => {
                Err(TileSizeError::ExceedsMax {
                    tile_size: ts,
                    max: max_tile_size.unwrap_or(0),
                })
            }
            Some(ts) if ts.is_multiple_of(16) => Ok(Some(ts)),
            Some(ts) => Err(TileSizeError::NotMultipleOf16 { tile_size: ts }),
        }
    }

    /// True when tile/strip payloads are already compressed (HTTP middleware should skip gzip/br).
    #[inline]
    pub const fn is_compressed(self) -> bool {
        !matches!(self.compression, Compression::None)
    }

    /// Resolve the TIFF Predictor tag value (`None` when uncompressed).
    pub const fn resolved_predictor(self, sample: GeoTiffSample) -> Option<u16> {
        if !self.is_compressed() {
            return None;
        }
        match self.predictor {
            Some(Predictor::None) => Some(Predictor::None.tiff_code()),
            None => Some(if sample.is_float() {
                Predictor::FloatingPoint.tiff_code()
            } else {
                Predictor::HorizontalInt.tiff_code()
            }),
            Some(Predictor::HorizontalInt) => Some(Predictor::HorizontalInt.tiff_code()),
            Some(Predictor::FloatingPoint) => Some(if sample.is_float() {
                Predictor::FloatingPoint.tiff_code()
            } else {
                Predictor::HorizontalInt.tiff_code()
            }),
        }
    }
}

/// Everything about a GeoTIFF except its pixel bytes.
#[derive(Clone, Copy, Debug)]
pub struct GeoTiffSpec<'a> {
    /// `ImageWidth`, at least 1. Not clamped here.
    pub width: u32,
    /// `ImageLength`, at least 1. Not clamped here.
    pub height: u32,
    /// `SamplesPerPixel`, at least 1, including any mask / alpha band.
    pub bands: u16,
    /// Type of every band.
    pub sample: GeoTiffSample,
    /// Write the `SampleFormat` tag (339). Readers default to unsigned integer without it, so
    /// only `U8` / `U16` / `U32` may leave it out.
    pub sample_format_tag: bool,
    pub layout: GeoTiffLayout,
    pub photometric: GeoTiffPhotometric,
    /// `ExtraSamples` (tag 338), one value per band beyond the photometric ones: `0` unspecified
    /// data, `1` associated alpha, `2` unassociated alpha (a validity mask). Empty writes no tag.
    pub extra_samples: &'a [u16],
    /// `GDAL_NODATA` (tag 42113) text without the trailing NUL, e.g. `"nan"`. `None` writes no tag.
    pub nodata: Option<&'a str>,
    /// `[min_x, min_y, max_x, max_y]` of the image in `epsg` units. A geographic bbox whose
    /// `max_x < min_x` crosses the antimeridian and is unwrapped for the pixel scale.
    pub bbox: [f64; 4],
    /// EPSG code for the GeoKey directory: written as `GeographicTypeGeoKey` when
    /// [`cogzilla_raster::is_geographic_epsg`] knows the code as geographic, as
    /// `ProjectedCSTypeGeoKey` otherwise. Zero omits the directory for a grid without a CRS.
    pub epsg: u16,
}

impl GeoTiffSpec<'_> {
    /// Exact number of pixel bytes the full-resolution image holds:
    /// `width * height * bands * bytes-per-sample`.
    pub fn pixel_bytes(&self) -> usize {
        (self.width as usize)
            * (self.height as usize)
            * (self.bands as usize)
            * self.sample.byte_width()
    }

    fn pixel_size_and_corner(&self) -> ([f64; 2], [f64; 2]) {
        let is_geographic = cogzilla_raster::is_geographic_epsg(u32::from(self.epsg));
        let bbox = self.bbox;
        let span_x = if is_geographic && bbox[2] < bbox[0] {
            // Geographic axes in grads (EPSG unit 9105) span 400 units per turn.
            let turn = match self.epsg {
                4807 | 4810 | 4811 | 4816 | 4819 | 4821 | 4901 | 4902 => 400.0,
                _ => 360.0,
            };
            (bbox[2] + turn) - bbox[0]
        } else {
            (bbox[2] - bbox[0]).abs()
        };
        let dx = (span_x / f64::from(self.width.max(1))).max(1e-12);
        let dy = ((bbox[3] - bbox[1]).abs() / f64::from(self.height.max(1))).max(1e-12);
        ([dx, dy], [bbox[0], bbox[3]])
    }
}

/// A single IFD tag entry before serialization.
enum TagData {
    Inline([u8; 8]),
    OutOfLine(Vec<u8>),
    /// Placeholder array of `count` offsets/bytecounts (4B Classic or 8B BigTIFF) to back-patch.
    PatchSlots {
        elem_bytes: usize,
        count: usize,
        kind: PatchKind,
    },
}

#[derive(Clone, Copy)]
enum PatchKind {
    Offsets,
    ByteCounts,
}

struct IfdEntry {
    tag: u16,
    ty: u16,
    count: u64,
    data: TagData,
}

/// Planned IFD layout supporting both Classic TIFF (`42`) and BigTIFF (`43`) with
/// strictly ascending numeric tag order and exact back-patch locations for offsets/bytecounts.
struct IfdBuilder {
    is_bigtiff: bool,
    entries: Vec<IfdEntry>,
}

struct WrittenIfdPatches {
    offsets_at: u64,
    counts_at: u64,
    elem_bytes: usize,
    count: usize,
}

impl WrittenIfdPatches {
    fn backpatch(
        &self,
        buf: &mut [u8],
        chunks: &[(u64, u64)],
    ) -> Result<(), cogzilla_codec::CodecError> {
        debug_assert_eq!(chunks.len(), self.count);
        backpatch_u64s(
            buf,
            self.offsets_at,
            self.elem_bytes,
            chunks.iter().map(|&(offset, _)| offset),
        )?;
        backpatch_u64s(
            buf,
            self.counts_at,
            self.elem_bytes,
            chunks.iter().map(|&(_, count)| count),
        )
    }
}

impl IfdBuilder {
    fn new(is_bigtiff: bool) -> Self {
        Self {
            is_bigtiff,
            entries: Vec::with_capacity(20),
        }
    }

    fn inline_limit(&self) -> usize {
        if self.is_bigtiff { 8 } else { 4 }
    }

    fn alignment(&self) -> usize {
        if self.is_bigtiff { 8 } else { 2 }
    }

    fn padded_table_bytes(&self) -> usize {
        if self.is_bigtiff {
            (8 + 20 * self.entries.len() + 8).next_multiple_of(self.alignment())
        } else {
            2 + 12 * self.entries.len() + 4
        }
    }

    #[inline]
    fn put_word(&self, buf: &mut BytesMut, v: u64) {
        if self.is_bigtiff {
            buf.put_u64_le(v);
        } else {
            buf.put_u32_le(v as u32);
        }
    }

    fn push_raw(&mut self, tag: u16, ty: u16, count: u64, payload: Vec<u8>) {
        debug_assert!(
            self.entries.last().is_none_or(|prev| prev.tag < tag),
            "IFD tags must be strictly ascending: prev {:?}, next {tag}",
            self.entries.last().map(|e| e.tag)
        );
        let inline_limit = self.inline_limit();
        let data = if payload.len() <= inline_limit {
            let mut arr = [0u8; 8];
            arr[..payload.len()].copy_from_slice(&payload);
            TagData::Inline(arr)
        } else {
            TagData::OutOfLine(payload)
        };
        self.entries.push(IfdEntry {
            tag,
            ty,
            count,
            data,
        });
    }

    fn push_short(&mut self, tag: u16, v: u16) {
        self.push_raw(tag, TYPE_SHORT, 1, v.to_le_bytes().to_vec());
    }

    fn push_shorts(&mut self, tag: u16, vals: &[u16]) {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.push_raw(tag, TYPE_SHORT, vals.len() as u64, bytes);
    }

    fn push_long(&mut self, tag: u16, v: u32) {
        self.push_raw(tag, TYPE_LONG, 1, v.to_le_bytes().to_vec());
    }

    fn push_doubles(&mut self, tag: u16, vals: &[f64]) {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.push_raw(tag, TYPE_DOUBLE, vals.len() as u64, bytes);
    }

    fn push_ascii(&mut self, tag: u16, text: &str) {
        let mut bytes = Vec::with_capacity(text.len() + 1);
        bytes.extend_from_slice(text.as_bytes());
        bytes.push(0);
        let count = bytes.len() as u64;
        self.push_raw(tag, TYPE_ASCII, count, bytes);
    }

    fn push_patch_table(&mut self, tag: u16, count: usize, kind: PatchKind) {
        debug_assert!(
            self.entries.last().is_none_or(|prev| prev.tag < tag),
            "IFD tags must be strictly ascending: prev {:?}, next {tag}",
            self.entries.last().map(|e| e.tag)
        );
        let (ty, elem_bytes) = if self.is_bigtiff {
            (TYPE_LONG8, 8usize)
        } else {
            (TYPE_LONG, 4usize)
        };
        self.entries.push(IfdEntry {
            tag,
            ty,
            count: count as u64,
            data: TagData::PatchSlots {
                elem_bytes,
                count,
                kind,
            },
        });
    }

    /// Total serialized byte footprint of this IFD (entry table + next-IFD pointer + out-of-line
    /// values, padded so the following section starts on the required TIFF boundary).
    fn serialized_bytes(&self) -> usize {
        let inline_limit = self.inline_limit();
        let mut ool = 0usize;
        for e in &self.entries {
            match &e.data {
                TagData::Inline(..) => {}
                TagData::OutOfLine(bytes) => {
                    ool += bytes.len().next_multiple_of(self.alignment());
                }
                TagData::PatchSlots {
                    elem_bytes, count, ..
                } => {
                    let total = elem_bytes * count;
                    if total > inline_limit {
                        ool += total.next_multiple_of(self.alignment());
                    }
                }
            }
        }
        self.padded_table_bytes() + ool
    }

    /// Write this IFD and its out-of-line payload starting at `buf.len()`, returning patch
    /// coordinates for offsets, byte counts, and `next_ifd`.
    fn write_into(&self, buf: &mut BytesMut, next_ifd: u64) -> WrittenIfdPatches {
        let ifd_start = buf.len() as u64;
        let inline_limit = self.inline_limit();
        let mut ool_cursor = ifd_start + self.padded_table_bytes() as u64;

        if self.is_bigtiff {
            buf.put_u64_le(self.entries.len() as u64);
        } else {
            buf.put_u16_le(self.entries.len() as u16);
        }

        let mut offsets_at = 0u64;
        let mut counts_at = 0u64;
        let mut patch_elem_bytes = inline_limit;
        let mut patch_count = 0usize;

        for e in &self.entries {
            buf.put_u16_le(e.tag);
            buf.put_u16_le(e.ty);
            self.put_word(buf, e.count);
            let val_field_at = buf.len() as u64;
            match &e.data {
                TagData::Inline(arr) => {
                    buf.put_slice(&arr[..inline_limit]);
                }
                TagData::OutOfLine(bytes) => {
                    self.put_word(buf, ool_cursor);
                    ool_cursor += bytes.len().next_multiple_of(self.alignment()) as u64;
                }
                TagData::PatchSlots {
                    elem_bytes,
                    count,
                    kind,
                } => {
                    let total = elem_bytes * count;
                    patch_elem_bytes = *elem_bytes;
                    patch_count = *count;
                    let target_at = if total <= inline_limit {
                        buf.put_slice(&[0u8; 8][..inline_limit]);
                        val_field_at
                    } else {
                        let at = ool_cursor;
                        self.put_word(buf, at);
                        ool_cursor += total.next_multiple_of(self.alignment()) as u64;
                        at
                    };
                    match kind {
                        PatchKind::Offsets => offsets_at = target_at,
                        PatchKind::ByteCounts => counts_at = target_at,
                    }
                }
            }
        }

        self.put_word(buf, next_ifd);

        buf.resize(buf.len().next_multiple_of(self.alignment()), 0);
        for e in &self.entries {
            match &e.data {
                TagData::Inline(..) => {}
                TagData::OutOfLine(bytes) => {
                    buf.put_slice(bytes);
                    buf.resize(buf.len().next_multiple_of(self.alignment()), 0);
                }
                TagData::PatchSlots {
                    elem_bytes, count, ..
                } => {
                    let total = elem_bytes * count;
                    if total > inline_limit {
                        let padded = total.next_multiple_of(self.alignment());
                        buf.resize(buf.len() + padded, 0);
                    }
                }
            }
        }
        debug_assert_eq!(buf.len() as u64, ool_cursor);

        WrittenIfdPatches {
            offsets_at,
            counts_at,
            elem_bytes: patch_elem_bytes,
            count: patch_count,
        }
    }
}

fn backpatch_u64s(
    buf: &mut [u8],
    at: u64,
    elem_bytes: usize,
    values: impl Iterator<Item = u64>,
) -> Result<(), cogzilla_codec::CodecError> {
    let start = at as usize;
    for (idx, v) in values.enumerate() {
        let pos = start + idx * elem_bytes;
        if elem_bytes == 8 {
            buf[pos..pos + 8].copy_from_slice(&v.to_le_bytes());
        } else {
            let v32 = u32::try_from(v).map_err(|_| {
                cogzilla_codec::CodecError::Unsupported(
                    "Classic TIFF offset/bytecount exceeded u32::MAX".into(),
                )
            })?;
            buf[pos..pos + 4].copy_from_slice(&v32.to_le_bytes());
        }
    }
    Ok(())
}

/// Write the GeoKey directory for a PixelIsArea raster.
fn push_geokey_directory(b: &mut IfdBuilder, epsg: u16, point: bool) {
    if epsg == 0 {
        return;
    }
    let raster = if point { 2 } else { 1 };
    if epsg == 4979 {
        b.push_shorts(
            TAG_GEO_KEY_DIRECTORY,
            &[
                1, 1, 1, 4, // GeoTIFF 1.1
                1024, 0, 1, 2, 1025, 0, 1, raster, 2048, 0, 1, 4326, // horizontal WGS 84
                4096, 0, 1, 4979, // ellipsoidal height
            ],
        );
        return;
    }
    let (model, key) = if cogzilla_raster::is_geographic_epsg(u32::from(epsg)) {
        (2, 2048)
    } else {
        (1, 3072)
    };
    b.push_shorts(
        TAG_GEO_KEY_DIRECTORY,
        &[
            1, 1, 0, 3, 1024, 0, 1, model, 1025, 0, 1, raster, key, 0, 1, epsg,
        ],
    );
}

#[derive(Debug, Clone, Copy)]
enum GeoTiffPlacement {
    /// Axis-aligned north-up georeferencing written via `ModelPixelScaleTag` + `ModelTiepointTag`.
    ScaleTiepoint {
        pixel_size: [f64; 2],
        corner: [f64; 2],
    },
    /// General 6-parameter affine `[a, b, c, d, e, f]` written via `ModelTransformationTag` (34264).
    Affine([f64; 6]),
}

impl GeoTiffPlacement {
    /// North-up placement of `spec.bbox`.
    fn for_spec(spec: &GeoTiffSpec<'_>) -> Self {
        let (pixel_size, corner) = spec.pixel_size_and_corner();
        Self::ScaleTiepoint { pixel_size, corner }
    }

    /// Convert a 6-parameter affine `[a, b, c, d, e, f]` into `ScaleTiepoint` when strictly
    /// north-up axis-aligned (`b == 0 && d == 0 && a > 0 && e < 0`), or `Affine` otherwise.
    #[inline]
    fn from_affine(affine: [f64; 6]) -> Self {
        let [a, b, c, d, e, f] = affine;
        if b == 0.0 && d == 0.0 && a > 0.0 && e < 0.0 {
            Self::ScaleTiepoint {
                pixel_size: [a, -e],
                corner: [c, f],
            }
        } else {
            Self::Affine(affine)
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct RasterIfdParams<'a> {
    is_bigtiff: bool,
    is_overview: bool,
    width: u32,
    height: u32,
    spec: &'a GeoTiffSpec<'a>,
    tags: RewriteTags<'a>,
    options: GeoTiffWriteOptions,
    placement: GeoTiffPlacement,
    tile_dims: Option<(u32, u32)>,
}

/// Populate an [`IfdBuilder`] in strictly ascending TIFF tag order.
fn build_raster_ifd(p: RasterIfdParams<'_>) -> IfdBuilder {
    let RasterIfdParams {
        is_bigtiff,
        is_overview,
        width,
        height,
        spec,
        options,
        placement,
        tile_dims,
        tags,
    } = p;
    let bands = spec.bands as usize;
    let planar = spec.layout == GeoTiffLayout::Planar && bands > 1;
    let bits = spec.sample.bits();
    let format = spec.sample.format();

    let mut b = IfdBuilder::new(is_bigtiff);
    if is_overview {
        b.push_long(TAG_NEW_SUBFILE_TYPE, 1); // reduced-resolution overview
    }
    b.push_long(TAG_IMAGE_WIDTH, width);
    b.push_long(TAG_IMAGE_LENGTH, height);
    b.push_shorts(TAG_BITS_PER_SAMPLE, &vec![bits; bands]);
    b.push_short(TAG_COMPRESSION, options.compression.tiff_code());
    b.push_short(
        TAG_PHOTOMETRIC,
        if tags.palette {
            3
        } else {
            spec.photometric as u16
        },
    );
    if let Some((tw, th)) = tile_dims {
        let tiles_across = width.div_ceil(tw) as usize;
        let tiles_down = height.div_ceil(th) as usize;
        let planes = if planar { bands } else { 1 };
        let total_tiles = tiles_across * tiles_down * planes;
        b.push_short(TAG_SAMPLES_PER_PIXEL, spec.bands);
        b.push_short(TAG_PLANAR_CONFIG, if planar { 2 } else { 1 });
        if let Some(pred) = options.resolved_predictor(spec.sample) {
            b.push_short(TAG_PREDICTOR, pred);
        }
        tags.push_colors(&mut b);
        b.push_long(TAG_TILE_WIDTH, tw);
        b.push_long(TAG_TILE_LENGTH, th);
        b.push_patch_table(TAG_TILE_OFFSETS, total_tiles, PatchKind::Offsets);
        b.push_patch_table(TAG_TILE_BYTE_COUNTS, total_tiles, PatchKind::ByteCounts);
    } else {
        let n_strips = if planar { bands } else { 1 };
        b.push_patch_table(TAG_STRIP_OFFSETS, n_strips, PatchKind::Offsets);
        b.push_short(TAG_SAMPLES_PER_PIXEL, spec.bands);
        b.push_long(TAG_ROWS_PER_STRIP, height);
        b.push_patch_table(TAG_STRIP_BYTE_COUNTS, n_strips, PatchKind::ByteCounts);
        b.push_short(TAG_PLANAR_CONFIG, if planar { 2 } else { 1 });
        if let Some(pred) = options.resolved_predictor(spec.sample) {
            b.push_short(TAG_PREDICTOR, pred);
        }
        tags.push_colors(&mut b);
    }

    if !spec.extra_samples.is_empty() {
        b.push_shorts(TAG_EXTRA_SAMPLES, spec.extra_samples);
    }
    if spec.sample_format_tag {
        b.push_shorts(TAG_SAMPLE_FORMAT, &vec![format; bands]);
    }
    if !is_overview {
        match placement {
            GeoTiffPlacement::ScaleTiepoint { pixel_size, corner } => {
                b.push_doubles(TAG_MODEL_PIXEL_SCALE, &[pixel_size[0], pixel_size[1], 0.0]);
                b.push_doubles(
                    TAG_MODEL_TIEPOINT,
                    &[0.0, 0.0, 0.0, corner[0], corner[1], 0.0],
                );
            }
            GeoTiffPlacement::Affine([a, b_coef, c, d, e, f]) => {
                b.push_doubles(
                    TAG_MODEL_TRANSFORMATION,
                    &[
                        a, b_coef, 0.0, c, d, e, 0.0, f, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                    ],
                );
            }
        }
        push_geokey_directory(&mut b, spec.epsg, tags.point);
        if let Some(xml) = tags.xml {
            b.push_raw(
                TAG_GDAL_METADATA,
                TYPE_ASCII,
                xml.len() as u64,
                xml.to_vec(),
            );
        }
    }
    if let Some(nodata) = spec.nodata {
        b.push_ascii(TAG_GDAL_NODATA, nodata);
    }
    b
}

/// Populate a TIFF 6.0 §14 / GDAL internal 1-bit transparency mask IFD
/// (`NewSubfileType = 4` for full-res, `5` for overviews; `Photometric = 4` TransparencyMask;
/// `SamplesPerPixel = 1`, `BitsPerSample = 1`, no predictor).
fn build_mask_ifd(
    is_bigtiff: bool,
    is_overview: bool,
    width: u32,
    height: u32,
    compression: Compression,
    tile_dims: Option<(u32, u32)>,
) -> IfdBuilder {
    let mut b = IfdBuilder::new(is_bigtiff);
    b.push_long(TAG_NEW_SUBFILE_TYPE, if is_overview { 5 } else { 4 });
    b.push_long(TAG_IMAGE_WIDTH, width);
    b.push_long(TAG_IMAGE_LENGTH, height);
    b.push_short(TAG_BITS_PER_SAMPLE, 1);
    b.push_short(TAG_COMPRESSION, compression.tiff_code());
    b.push_short(TAG_PHOTOMETRIC, 4); // TransparencyMask
    if let Some((tw, th)) = tile_dims {
        let tiles_across = width.div_ceil(tw) as usize;
        let tiles_down = height.div_ceil(th) as usize;
        let total_tiles = tiles_across * tiles_down;
        b.push_short(TAG_SAMPLES_PER_PIXEL, 1);
        b.push_short(TAG_PLANAR_CONFIG, 1);
        b.push_long(TAG_TILE_WIDTH, tw);
        b.push_long(TAG_TILE_LENGTH, th);
        b.push_patch_table(TAG_TILE_OFFSETS, total_tiles, PatchKind::Offsets);
        b.push_patch_table(TAG_TILE_BYTE_COUNTS, total_tiles, PatchKind::ByteCounts);
    } else {
        b.push_patch_table(TAG_STRIP_OFFSETS, 1, PatchKind::Offsets);
        b.push_short(TAG_SAMPLES_PER_PIXEL, 1);
        b.push_long(TAG_ROWS_PER_STRIP, height);
        b.push_patch_table(TAG_STRIP_BYTE_COUNTS, 1, PatchKind::ByteCounts);
        b.push_short(TAG_PLANAR_CONFIG, 1);
    }
    b
}

/// Pack a row-major `width × height` byte validity mask (`0` = invalid, non-zero = valid)
/// into 1-bit-per-pixel MSB-first rows (`width.div_ceil(8) * height` bytes, TIFF 6.0 §14).
fn pack_1bit_mask_rows(mask: &[u8], width: usize, height: usize) -> Vec<u8> {
    let row_bytes = width.div_ceil(8);
    let mut out = vec![0u8; row_bytes * height];
    for r in 0..height {
        let src_row = &mask[r * width..(r + 1) * width];
        let dst_row = &mut out[r * row_bytes..(r + 1) * row_bytes];
        for (c, &v) in src_row.iter().enumerate() {
            if v != 0 {
                dst_row[c >> 3] |= 1u8 << (7 - (c & 7));
            }
        }
    }
    out
}

/// Visit each overview pixel and its source pixels with integer overlap areas.
fn overview_footprints(
    w: usize,
    h: usize,
    palette: bool,
    mut visit: impl FnMut(usize, &[(usize, u64)]),
) {
    let (dw, dh) = (w.div_ceil(2), h.div_ceil(2));
    if w.is_multiple_of(2) && h.is_multiple_of(2) {
        for y in 0..dh {
            for x in 0..dw {
                let i = 2 * (y * w + x);
                visit(
                    y * dw + x,
                    &[(i, 1), (i + 1, 1), (i + w, 1), (i + w + 1, 1)],
                );
            }
        }
        return;
    }

    // Express edges in units of 1/dst source pixels. The common denominator
    // cancels in the weighted mean, including after excluding nodata.
    let overlaps = |i: usize, src: usize, dst: usize| {
        let dst = dst as u64;
        // Palette indices use disjoint 2x2 blocks, clipped at odd edges.
        let span = if palette { 2 * dst } else { src as u64 };
        let left = i as u64 * span;
        let right = (left + span).min(src as u64 * dst);
        (left / dst..right.div_ceil(dst))
            .map(move |j| (j as usize, right.min((j + 1) * dst) - left.max(j * dst)))
    };
    for y in 0..dh {
        for x in 0..dw {
            let mut taps = [(0, 0); 9]; // each axis can touch up to three source pixels
            let mut count = 0;
            for (sy, wy) in overlaps(y, h, dh) {
                for (sx, wx) in overlaps(x, w, dw) {
                    taps[count] = (sy * w + sx, wx * wy);
                    count += 1;
                }
            }
            visit(y * dw + x, &taps[..count]);
        }
    }
}

/// An overview mask pixel is valid if any overlapping source pixel is valid.
fn downsample_2x_mask(src: &[u8], src_w: usize, src_h: usize, palette: bool) -> Vec<u8> {
    let mut dst = vec![0; src_w.div_ceil(2) * src_h.div_ceil(2)];
    overview_footprints(src_w, src_h, palette, |i, taps| {
        dst[i] = u8::from(taps.iter().any(|&(j, _)| src[j] != 0));
    });
    dst
}

/// Compress (without predictor) and append a raw strip or tile payload into `out_buf`.
fn compress_and_append_chunk(
    packed: &[u8],
    options: GeoTiffWriteOptions,
    comp_scratch: &mut Vec<u8>,
    out_buf: &mut BytesMut,
) -> Result<(u64, u64), cogzilla_codec::CodecError> {
    let offset = out_buf.len() as u64;
    match options.compression {
        Compression::None => {
            out_buf.put_slice(packed);
            Ok((offset, packed.len() as u64))
        }
        Compression::Deflate => {
            cogzilla_codec::compress_zlib_into(packed, comp_scratch)?;
            out_buf.put_slice(comp_scratch);
            Ok((offset, comp_scratch.len() as u64))
        }
        Compression::Zstd => {
            cogzilla_codec::compress_zstd_into(packed, options.zstd_level, comp_scratch)?;
            out_buf.put_slice(comp_scratch);
            Ok((offset, comp_scratch.len() as u64))
        }
        other => Err(cogzilla_codec::CodecError::Unsupported(format!(
            "GeoTIFF writer does not support compression {other:?}"
        ))),
    }
}

/// Write a Classic or BigTIFF header (`II`, version `42` or `43`, first IFD offset).
fn write_tiff_header(buf: &mut BytesMut, is_bigtiff: bool) {
    buf.put_slice(b"II");
    if is_bigtiff {
        buf.put_u16_le(43);
        buf.put_u16_le(8);
        buf.put_u16_le(0);
        buf.put_u64_le(16);
    } else {
        buf.put_u16_le(42);
        buf.put_u32_le(8);
    }
}

/// Dimensions, band count, and sample format of a strip or tile chunk being encoded.
#[derive(Clone, Copy)]
struct ChunkLayout {
    width: u32,
    height: u32,
    bands: usize,
    sample: GeoTiffSample,
}

/// Apply forward TIFF Predictor 2/3 (if configured) and compress `tile_buf` into `out_buf`
/// (appending to `out_buf`), reusing `comp_scratch`. Returns `(tile_offset, tile_byte_count)`.
fn encode_and_append_chunk(
    tile_buf: &mut [u8],
    layout: ChunkLayout,
    options: GeoTiffWriteOptions,
    comp_scratch: &mut Vec<u8>,
    out_buf: &mut BytesMut,
) -> Result<(u64, u64), cogzilla_codec::CodecError> {
    let ChunkLayout {
        width: tile_w,
        height: tile_h,
        bands: bands_in_tile,
        sample,
    } = layout;
    let bw = sample.byte_width();
    if let Some(pred) = options.resolved_predictor(sample) {
        match pred {
            2 => cogzilla_codec::predictor::encode_predictor2_le(
                tile_buf,
                tile_w,
                tile_h,
                bands_in_tile,
                bw,
            )?,
            3 => match sample {
                GeoTiffSample::F32 => cogzilla_codec::predictor::encode_predictor3_f32(
                    tile_buf,
                    tile_w,
                    tile_h,
                    bands_in_tile,
                )?,
                GeoTiffSample::F64 => cogzilla_codec::predictor::encode_predictor3_f64(
                    tile_buf,
                    tile_w,
                    tile_h,
                    bands_in_tile,
                )?,
                _ => {}
            },
            _ => {}
        }
    }

    compress_and_append_chunk(tile_buf, options, comp_scratch, out_buf)
}

fn fill_pad_buffer(buf: &mut [u8], pad_sample: &[u8; 8], sample_bytes: usize) {
    if pad_sample[..sample_bytes].iter().all(|&b| b == 0) {
        buf.fill(0);
    } else {
        for chunk in buf.chunks_exact_mut(sample_bytes) {
            chunk.copy_from_slice(&pad_sample[..sample_bytes]);
        }
    }
}

thread_local! {
    static TILE_STAGE: RefCell<Vec<u8>> = RefCell::new(Vec::with_capacity(512 * 512 * 4));
    static COMP_SCRATCH: RefCell<Vec<u8>> = RefCell::new(Vec::with_capacity(512 * 512 * 4));
}

fn with_tile_scratch<R>(f: impl FnOnce(&mut Vec<u8>, &mut Vec<u8>) -> R) -> R {
    struct ShrinkGuard<'a>(&'a mut Vec<u8>);
    impl Drop for ShrinkGuard<'_> {
        fn drop(&mut self) {
            self.0.clear();
            if self.0.capacity() > 8 * 1024 * 1024 {
                *self.0 = Vec::with_capacity(512 * 512 * 4);
            }
        }
    }
    TILE_STAGE.with(|tc| {
        COMP_SCRATCH.with(|cc| {
            if let (Ok(mut tb), Ok(mut cb)) = (tc.try_borrow_mut(), cc.try_borrow_mut()) {
                let g1 = ShrinkGuard(&mut tb);
                let g2 = ShrinkGuard(&mut cb);
                f(g1.0, g2.0)
            } else {
                let mut local_tb = Vec::new();
                let mut local_cb = Vec::new();
                f(&mut local_tb, &mut local_cb)
            }
        })
    })
}

/// Whether this build can encode Zstd tiles (`zstd` + `c-codecs`, not `wasm32`).
pub(crate) const ZSTD_WRITE_SUPPORTED: bool = cfg!(all(
    feature = "zstd",
    feature = "c-codecs",
    not(target_arch = "wasm32")
));

/// Whether this build can encode Deflate tiles (`deflate`).
pub(crate) const DEFLATE_WRITE_SUPPORTED: bool = cfg!(feature = "deflate");

/// Replace compression codecs this build cannot encode so the legacy infallible
/// `Bytes`-returning wrappers never panic: `Zstd` falls back to `Deflate` (or `None` without
/// the `deflate` feature), and `Deflate` falls back to `None` without the `deflate` feature.
#[inline]
pub(crate) fn downgrade_unsupported_compression(
    options: GeoTiffWriteOptions,
) -> GeoTiffWriteOptions {
    let mut effective = options;
    if effective.compression == Compression::Zstd && !ZSTD_WRITE_SUPPORTED {
        effective.compression = Compression::Deflate;
    }
    if effective.compression == Compression::Deflate && !DEFLATE_WRITE_SUPPORTED {
        effective.compression = Compression::None;
    }
    effective
}

/// Write an uncompressed Classic GeoTIFF described by `spec` (preserves legacy byte-exact default).
pub fn write_geotiff(spec: &GeoTiffSpec<'_>, write_pixels: impl FnOnce(&mut BytesMut)) -> Bytes {
    write_geotiff_with_options(spec, GeoTiffWriteOptions::default(), write_pixels)
}

/// Fallible uncompressed Classic GeoTIFF writer described by `spec`, taking pixel bytes from
/// `write_pixels` (in `spec.layout` order, exact length `spec.pixel_bytes()`).
///
/// Returns `Err(CodecError::SizeMismatch { expected, got })` if `write_pixels` writes fewer or
/// more bytes than `spec.pixel_bytes()`.
pub fn try_write_geotiff(
    spec: &GeoTiffSpec<'_>,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Result<Bytes, cogzilla_codec::CodecError> {
    try_write_geotiff_with_options(spec, GeoTiffWriteOptions::default(), write_pixels)
}

/// Validate that a TIFF tile dimension obeys TIFF 6.0 §15 (positive multiple of 16).
fn validate_tile_size(tile_size: u32) -> Result<u32, cogzilla_codec::CodecError> {
    if tile_size == 0 || !tile_size.is_multiple_of(16) {
        return Err(cogzilla_codec::CodecError::Unsupported(format!(
            "invalid TIFF tile_size {tile_size}: tile width and height must be a positive multiple of 16 (TIFF 6.0 section 15)"
        )));
    }
    Ok(tile_size)
}

/// Fallible GeoTIFF writer described by `spec` and `options`, taking pixel bytes from
/// `write_pixels` (in `spec.layout` order, exact length `spec.pixel_bytes()`).
///
/// Returns `Err(CodecError::SizeMismatch { expected, got })` when `write_pixels` writes fewer or
/// more bytes than `spec.pixel_bytes()`, and `Err(CodecError::Unsupported(_))` when
/// `Compression::Zstd` is requested without the `zstd` and `c-codecs` features (or on `wasm32`),
/// when `Compression::Deflate` is requested without the `deflate` feature, or when
/// `options.tile_size` is `Some(ts)` with `ts == 0` or `ts % 16 != 0` (TIFF 6.0 §15).
pub fn try_write_geotiff_with_options(
    spec: &GeoTiffSpec<'_>,
    options: GeoTiffWriteOptions,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Result<Bytes, cogzilla_codec::CodecError> {
    try_write_geotiff_placed_with_options_and_mask(
        &TiffValidityPlan::declared(spec),
        GeoTiffPlacement::for_spec(spec),
        options,
        OverviewValidity::default(),
        None,
        write_pixels,
    )
}

/// Fallible GeoTIFF writer with an explicit 6-parameter affine transform `[a, b, c, d, e, f]`
/// (`x = a*col + b*row + c`, `y = d*col + e*row + f`).
///
/// North-up axis-aligned affines (`b == 0 && d == 0 && a > 0 && e < 0`) emit standard
/// `ModelPixelScaleTag` + `ModelTiepointTag`; rotated, sheared, or flipped affines emit
/// `ModelTransformationTag` (tag 34264). `spec.bbox` is ignored in favor of `affine`.
pub fn try_write_geotiff_affine_with_options(
    spec: &GeoTiffSpec<'_>,
    affine: [f64; 6],
    options: GeoTiffWriteOptions,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Result<Bytes, cogzilla_codec::CodecError> {
    try_write_geotiff_affine_with_options_and_mask(spec, affine, options, None, write_pixels)
}

/// Like [`try_write_geotiff_affine_with_options`], with optional row-major dataset validity
/// (one byte per pixel, zero = invalid). An explicit mask replaces `spec.nodata` and is
/// stored in an internal 1-bit mask IFD at each resolution, without adding a data band.
pub fn try_write_geotiff_affine_with_options_and_mask(
    spec: &GeoTiffSpec<'_>,
    affine: [f64; 6],
    options: GeoTiffWriteOptions,
    mask: Option<Vec<u8>>,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Result<Bytes, cogzilla_codec::CodecError> {
    let mut spec = *spec;
    if mask.is_some() {
        spec.nodata = None;
    }
    try_write_geotiff_affine_with_metadata(&spec, affine, options, mask, None, write_pixels)
}

/// Like [`try_write_geotiff_affine_with_options_and_mask`], with an optional `GDAL_METADATA` XML
/// document (tag 42112, without a trailing NUL).
///
/// Writes `spec.nodata` even beside a mask. GDAL then reads validity from the mask alone, so the
/// caller must make sure that no valid sample equals the nodata value.
pub fn try_write_geotiff_affine_with_metadata(
    spec: &GeoTiffSpec<'_>,
    affine: [f64; 6],
    options: GeoTiffWriteOptions,
    mask: Option<Vec<u8>>,
    gdal_metadata: Option<&str>,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Result<Bytes, cogzilla_codec::CodecError> {
    let xml = gdal_metadata.map(|text| [text.as_bytes(), b"\0"].concat());
    let mut plan = TiffValidityPlan::declared(spec);
    plan.tags.xml = xml.as_deref();
    try_write_geotiff_placed_with_options_and_mask(
        &plan,
        GeoTiffPlacement::from_affine(affine),
        options,
        OverviewValidity::default(),
        mask,
        write_pixels,
    )
}

/// Write a GeoTIFF described by `spec` and `options`, taking pixel bytes from `write_pixels`
/// (in `spec.layout` order, exact length `spec.pixel_bytes()`).
///
/// On builds that cannot encode Zstd (`zstd` + `c-codecs`, not `wasm32`), `Compression::Zstd`
/// safely downgrades to `Compression::Deflate`, and without the `deflate` feature both
/// downgrade to `Compression::None`. Use [`try_write_geotiff_with_options`] to receive an
/// explicit `CodecError::Unsupported` instead.
pub fn write_geotiff_with_options(
    spec: &GeoTiffSpec<'_>,
    options: GeoTiffWriteOptions,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Bytes {
    write_geotiff_placed_with_options_and_mask(
        &TiffValidityPlan::declared(spec),
        GeoTiffPlacement::for_spec(spec),
        options,
        OverviewValidity::default(),
        None,
        write_pixels,
    )
}

/// Sizes of the full-resolution image followed by every `2×` overview the tiled writer emits:
/// halve (rounding up) until a level fits in one `tile_size` tile.
fn pyramid_dims(width: u32, height: u32, tile_size: u32, overviews: bool) -> Vec<(u32, u32)> {
    let tile_size = tile_size.max(1);
    let (mut w, mut h) = (width, height);
    let mut dims = vec![(w, h)];
    while overviews && (w > tile_size || h > tile_size) {
        w = w.div_ceil(2).max(1);
        h = h.div_ceil(2).max(1);
        dims.push((w, h));
    }
    dims
}

/// Upper bound on the bytes of a Classic TIFF holding `levels` (`(width, height, has_mask)` per
/// image IFD), laid out as `tile_size` square tiles or, for `None`, as strips.
///
/// Counts every level's padded payload, its internal 1-bit mask payload, the IFDs and their
/// offset / byte-count tables, plus an allowance for incompressible data growing when compressed.
/// `u128` cannot overflow here: the largest level is below `2^86` bytes.
fn worst_case_classic_bytes(
    spec: &GeoTiffSpec<'_>,
    options: GeoTiffWriteOptions,
    tile_size: Option<u32>,
    levels: impl IntoIterator<Item = (u32, u32, bool)>,
) -> u128 {
    // Bounds on a Classic IFD without its chunk tables: at most 20 entries (246 bytes), a
    // 128-byte transformation matrix, a 40-byte GeoKey directory, and the per-band arrays.
    const RASTER_IFD_BYTES: u128 = 512;
    const MASK_IFD_BYTES: u128 = 256;
    // Offset + byte count, 4 bytes each.
    const CHUNK_TABLE_BYTES: u128 = 8;
    // Fixed cost of a deflate / zstd frame around a chunk that does not compress.
    const COMPRESSED_CHUNK_BYTES: u128 = 64;

    let bands = u128::from(spec.bands);
    let planes = if spec.layout == GeoTiffLayout::Planar {
        bands
    } else {
        1
    };
    let pixel_bytes = bands * spec.sample.byte_width() as u128;
    let raster_ifd_bytes =
        RASTER_IFD_BYTES + 8 * bands + spec.nodata.map_or(0, |nd| nd.len() as u128);

    let (mut payload, mut chunks, mut ifds) = (0u128, 0u128, 0u128);
    for (width, height, has_mask) in levels {
        let (width, height) = (u128::from(width), u128::from(height));
        // Chunks per plane, and the pixel size each one is stored at.
        let (n, chunk_w, chunk_h) = match tile_size {
            Some(ts) => {
                let ts = u128::from(ts.max(1));
                (width.div_ceil(ts) * height.div_ceil(ts), ts, ts)
            }
            None => (1, width, height),
        };
        payload = payload.saturating_add(n * chunk_w * chunk_h * pixel_bytes);
        chunks = chunks.saturating_add(n * planes);
        ifds = ifds.saturating_add(raster_ifd_bytes);
        if has_mask {
            payload = payload.saturating_add(n * chunk_w.div_ceil(8) * chunk_h);
            chunks = chunks.saturating_add(n);
            ifds = ifds.saturating_add(MASK_IFD_BYTES);
        }
    }

    let per_chunk = if options.is_compressed() {
        CHUNK_TABLE_BYTES + COMPRESSED_CHUNK_BYTES
    } else {
        CHUNK_TABLE_BYTES
    };
    8u128
        .saturating_add(ifds)
        .saturating_add(chunks.saturating_mul(per_chunk))
        .saturating_add(payload)
        .saturating_add(payload / 100)
}

/// Whether a file of up to `worst_case_bytes` must be BigTIFF under `mode`.
fn bigtiff_for_size(mode: BigTiffMode, worst_case_bytes: u128) -> bool {
    mode == BigTiffMode::Force || worst_case_bytes >= u128::from(u32::MAX) - 65_536
}

/// Upper bound on the Classic TIFF bytes the raw-pixel writer produces for `spec` and `options`:
/// the full-resolution image, the overview pyramid when tiled with `options.overviews`, and an
/// internal mask IFD on every level when `has_mask`.
fn planned_classic_bytes(
    spec: &GeoTiffSpec<'_>,
    options: GeoTiffWriteOptions,
    has_mask: bool,
) -> u128 {
    let dims = match options.tile_size {
        Some(ts) => pyramid_dims(spec.width, spec.height, ts, options.overviews),
        None => vec![(spec.width, spec.height)],
    };
    worst_case_classic_bytes(
        spec,
        options,
        options.tile_size,
        dims.into_iter().map(|(w, h)| (w, h, has_mask)),
    )
}

fn should_use_bigtiff(
    plan: &TiffValidityPlan<'_>,
    options: GeoTiffWriteOptions,
    has_mask: bool,
) -> bool {
    bigtiff_for_size(
        options.bigtiff,
        planned_classic_bytes(&plan.spec, options, has_mask)
            .saturating_add(plan.tags.payload_bytes(1)),
    )
}

/// How internal GeoTIFF write helpers handle pixel callbacks whose byte count differs from
/// `spec.pixel_bytes()`: fallible `try_write_*` entry points enforce exact length (`Strict`),
/// while legacy infallible `write_*` / `encode_*` wrappers preserve zero-fill/truncation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PayloadLengthPolicy {
    Strict,
    PadOrTruncate,
}

/// Write a GeoTIFF using explicit [`GeoTiffPlacement`] georeferencing and [`GeoTiffWriteOptions`],
/// downgrading codecs this build cannot encode (see [`downgrade_unsupported_compression`]).
///
/// Accepts an optional per-sample validity mask (packed band-major, independent of
/// `spec.layout`) for overview downsampling and an optional per-pixel validity mask
/// (`w * h`, `0` = invalid, non-zero = valid) written as a TIFF 6.0 §14 internal 1-bit
/// transparency mask IFD (`NewSubfileType = 4` / `5`, `Photometric = 4`).
fn write_geotiff_placed_with_options_and_mask(
    plan: &TiffValidityPlan<'_>,
    placement: GeoTiffPlacement,
    options: GeoTiffWriteOptions,
    overview_validity: OverviewValidity,
    internal_mask: Option<Vec<u8>>,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Bytes {
    let effective = downgrade_unsupported_compression(options);
    #[allow(clippy::expect_used)]
    // documented panicking convenience wrapper; see try_write_geotiff_with_options
    try_write_geotiff_placed_with_options_and_mask_inner(
        plan,
        placement,
        effective,
        overview_validity,
        internal_mask,
        PayloadLengthPolicy::PadOrTruncate,
        write_pixels,
    )
    .expect("geotiff compression")
}

/// Fallible GeoTIFF writer with an optional per-sample validity mask (`1` = valid, `0` = invalid)
/// used when building `2×` downsampled overview IFDs, and an optional per-pixel validity mask
/// emitted as a TIFF 6.0 §14 internal 1-bit transparency mask IFD (`NewSubfileType = 4` / `5`).
fn try_write_geotiff_placed_with_options_and_mask(
    plan: &TiffValidityPlan<'_>,
    placement: GeoTiffPlacement,
    options: GeoTiffWriteOptions,
    overview_validity: OverviewValidity,
    internal_mask: Option<Vec<u8>>,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Result<Bytes, cogzilla_codec::CodecError> {
    try_write_geotiff_placed_with_options_and_mask_inner(
        plan,
        placement,
        options,
        overview_validity,
        internal_mask,
        PayloadLengthPolicy::Strict,
        write_pixels,
    )
}

fn try_write_geotiff_placed_with_options_and_mask_inner(
    plan: &TiffValidityPlan<'_>,
    placement: GeoTiffPlacement,
    options: GeoTiffWriteOptions,
    overview_validity: OverviewValidity,
    internal_mask: Option<Vec<u8>>,
    length_policy: PayloadLengthPolicy,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Result<Bytes, cogzilla_codec::CodecError> {
    let spec = &plan.spec;
    if options.compression == Compression::Zstd && !ZSTD_WRITE_SUPPORTED {
        return Err(cogzilla_codec::CodecError::Unsupported(
            "zstd compression requires the `zstd` and `c-codecs` features (unavailable on wasm32)"
                .into(),
        ));
    }
    if options.compression == Compression::Deflate && !DEFLATE_WRITE_SUPPORTED {
        return Err(cogzilla_codec::CodecError::Unsupported(
            "deflate compression requires the `deflate` feature".into(),
        ));
    }

    if spec.width == 0 || spec.height == 0 || spec.bands == 0 {
        return Err(cogzilla_codec::CodecError::Unsupported(format!(
            "geotiff dimensions and band count must be non-zero (width={}, height={}, bands={})",
            spec.width, spec.height, spec.bands
        )));
    }
    let photo_bands: usize = match spec.photometric {
        GeoTiffPhotometric::Rgb => 3,
        GeoTiffPhotometric::MinIsBlack => 1,
    };
    let bands = usize::from(spec.bands);
    if bands < photo_bands {
        return Err(cogzilla_codec::CodecError::Unsupported(format!(
            "geotiff band count ({bands}) is smaller than photometric band count ({photo_bands})"
        )));
    }
    let expected_extra = bands - photo_bands;
    if !spec.extra_samples.is_empty() && spec.extra_samples.len() != expected_extra {
        return Err(cogzilla_codec::CodecError::Unsupported(format!(
            "geotiff ExtraSamples length ({}) does not match bands - photometric ({expected_extra})",
            spec.extra_samples.len()
        )));
    }

    let validated_tile_size = options.tile_size.map(validate_tile_size).transpose()?;

    let pixels = (spec.width as usize)
        .checked_mul(spec.height as usize)
        .ok_or_else(|| {
            cogzilla_codec::CodecError::Unsupported(format!(
                "geotiff pixel count overflows usize (width={}, height={})",
                spec.width, spec.height
            ))
        })?;
    let pixel_bytes = pixels
        .checked_mul(bands)
        .and_then(|n| n.checked_mul(spec.sample.byte_width()))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| {
            cogzilla_codec::CodecError::Unsupported(format!(
                "geotiff pixel byte count overflows usize (width={}, height={}, bands={}, bw={})",
                spec.width,
                spec.height,
                spec.bands,
                spec.sample.byte_width()
            ))
        })?;
    let planar = spec.layout == GeoTiffLayout::Planar && bands > 1;
    if let Some(mask) = &internal_mask
        && mask.len() != pixels
    {
        return Err(cogzilla_codec::CodecError::SizeMismatch {
            expected: pixels,
            got: mask.len(),
        });
    }
    let fast_uncompressed_strip = options.is_uncompressed_strip()
        && internal_mask.is_none()
        && !should_use_bigtiff(plan, options, false);

    // Zero-scratch fast path for default uncompressed Classic single-strip TIFFs.
    if fast_uncompressed_strip {
        return try_write_geotiff_placed(plan, placement, length_policy, write_pixels);
    }

    // Reserve before invoking the callback. Unique Bytes converts to BytesMut in place.
    let mut base = Vec::new();
    base.try_reserve_exact(pixel_bytes).map_err(|err| {
        cogzilla_codec::CodecError::Unsupported(format!("cannot allocate TIFF base image: {err}"))
    })?;
    let mut raw_pixels = BytesMut::from(Bytes::from(base));
    write_pixels(&mut raw_pixels);
    match length_policy {
        PayloadLengthPolicy::Strict => {
            if raw_pixels.len() != pixel_bytes {
                return Err(cogzilla_codec::CodecError::SizeMismatch {
                    expected: pixel_bytes,
                    got: raw_pixels.len(),
                });
            }
        }
        PayloadLengthPolicy::PadOrTruncate => {
            if raw_pixels.len() < pixel_bytes {
                raw_pixels.resize(pixel_bytes, 0);
            } else if raw_pixels.len() > pixel_bytes {
                raw_pixels.truncate(pixel_bytes);
            }
        }
    }

    if let Some(ts) = validated_tile_size {
        let bw = spec.sample.byte_width();
        let sample_bytes = if planar { bw } else { bands * bw };

        // Optional 2x downsampled overviews when `options.overviews` is enabled.
        let mut levels = vec![PyramidLevel {
            width: spec.width,
            height: spec.height,
            mask: internal_mask,
        }];
        let mut pixels = vec![raw_pixels.freeze()];
        let overview_dims = pyramid_dims(spec.width, spec.height, ts, options.overviews);
        if overview_dims.len() > 1 {
            let mut prev_valid = overview_validity;
            let alpha = AlphaReduction::for_pixels(&pixels[0], plan);
            for (i, &(next_w, next_h)) in overview_dims[1..].iter().enumerate() {
                let PyramidLevel {
                    width,
                    height,
                    mask,
                } = &levels[i];
                let (next_buf, next_valid) = downsample_2x_raw(
                    &pixels[i],
                    prev_valid.view(bands, *width as usize * *height as usize, mask.as_deref()),
                    Downsample2xParams {
                        src_w: *width as usize,
                        src_h: *height as usize,
                        plan,
                        alpha,
                    },
                );
                levels.push(PyramidLevel {
                    width: next_w,
                    height: next_h,
                    mask: mask.as_deref().map(|m| {
                        downsample_2x_mask(
                            m,
                            *width as usize,
                            *height as usize,
                            plan.tags.colors.is_some(),
                        )
                    }),
                });
                pixels.push(Bytes::from(next_buf));
                prev_valid = next_valid;
            }
        }

        let fill_level_tile = |level: usize, tx: u32, ty: u32, band: u16, dst: &mut [u8]| {
            let lw = levels[level].width as usize;
            let lh = levels[level].height as usize;
            let src = &pixels[level];
            let x0 = (tx as usize) * (ts as usize);
            let y0 = (ty as usize) * (ts as usize);
            let valid_w = lw.saturating_sub(x0).min(ts as usize);
            let valid_h = lh.saturating_sub(y0).min(ts as usize);
            let tile_row_bytes = (ts as usize) * sample_bytes;
            let copy_bytes = valid_w * sample_bytes;
            let plane_off = if planar {
                (band as usize) * lw * lh * bw
            } else {
                0
            };
            let lrow_bytes = lw * sample_bytes;
            for row in 0..valid_h {
                let src_off = plane_off + (y0 + row) * lrow_bytes + x0 * sample_bytes;
                let dst_off = row * tile_row_bytes;
                dst[dst_off..dst_off + copy_bytes]
                    .copy_from_slice(&src[src_off..src_off + copy_bytes]);
            }
        };

        return try_write_geotiff_tiled_levels(
            plan,
            placement,
            options,
            &levels,
            ts,
            fill_level_tile,
        );
    }

    // Single-strip (or planar per-band strips) with compression / predictor / BigTIFF / internal mask IFD.
    let n_strips = if planar { bands } else { 1 };
    let strip_bytes = pixel_bytes / n_strips;
    let is_bigtiff = should_use_bigtiff(plan, options, internal_mask.is_some());
    let ifd = build_raster_ifd(RasterIfdParams {
        is_bigtiff,
        is_overview: false,
        width: spec.width,
        height: spec.height,
        spec,
        options,
        placement,
        tags: plan.tags,
        tile_dims: None,
    });
    let mask_ifd = internal_mask.as_ref().map(|_| {
        build_mask_ifd(
            is_bigtiff,
            false,
            spec.width,
            spec.height,
            options.compression,
            None,
        )
    });
    let header_len = if is_bigtiff { 16 } else { 8 };
    let ifds_bytes =
        ifd.serialized_bytes() + mask_ifd.as_ref().map_or(0, IfdBuilder::serialized_bytes);
    let mut out =
        BytesMut::with_capacity(header_len + ifds_bytes + pixel_bytes.min(16 * 1024 * 1024));
    write_tiff_header(&mut out, is_bigtiff);
    let next_ifd = if mask_ifd.is_some() {
        (out.len() + ifd.serialized_bytes()) as u64
    } else {
        0
    };
    let patches = ifd.write_into(&mut out, next_ifd);
    let mask_patches = mask_ifd.as_ref().map(|m| m.write_into(&mut out, 0));

    let bands_in_strip = if planar { 1 } else { bands };
    let mut chunks = Vec::with_capacity(n_strips);
    let mut mask_loc: Option<(u64, u64)> = None;

    with_tile_scratch(|stage, comp| -> Result<(), cogzilla_codec::CodecError> {
        for s in 0..n_strips {
            let src = &raw_pixels[s * strip_bytes..(s + 1) * strip_bytes];
            stage.clear();
            stage.extend_from_slice(src);
            let chunk = encode_and_append_chunk(
                stage,
                ChunkLayout {
                    width: spec.width,
                    height: spec.height,
                    bands: bands_in_strip,
                    sample: spec.sample,
                },
                options,
                comp,
                &mut out,
            )?;
            chunks.push(chunk);
        }
        if let Some(ref mask_px) = internal_mask {
            let packed = pack_1bit_mask_rows(mask_px, spec.width as usize, spec.height as usize);
            mask_loc = Some(compress_and_append_chunk(&packed, options, comp, &mut out)?);
        }
        Ok(())
    })?;

    patches.backpatch(&mut out, &chunks)?;
    if let (Some(mp), Some(chunk)) = (mask_patches, mask_loc) {
        mp.backpatch(&mut out, &[chunk])?;
    }
    Ok(out.freeze())
}

fn checked_tile_bytes(
    tile_size: u32,
    bands_in_tile: usize,
    bw: usize,
) -> Result<usize, cogzilla_codec::CodecError> {
    (tile_size as usize)
        .checked_mul(tile_size as usize)
        .and_then(|n| n.checked_mul(bands_in_tile))
        .and_then(|n| n.checked_mul(bw))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| {
            cogzilla_codec::CodecError::Unsupported(format!(
                "geotiff tile byte size overflows usize or exceeds isize::MAX (tile_size={tile_size}, bands={bands_in_tile}, bw={bw})"
            ))
        })
}

/// Fallible tiled COG writer where `fill_tile(tx, ty, band, tile_buf)` populates the valid
/// pixels of each tile directly into the reusable `tile_buf` (pre-padded with nodata/zero).
///
/// When overviews are needed, the writer buffers the base image and its pyramid to
/// emit coarsest tiles first, calling the producer only once per base tile and plane.
/// Otherwise tiles stream directly to the encoder.
///
/// Returns `Err(CodecError::Unsupported(_))` when `Compression::Zstd` is requested
/// without the `zstd` and `c-codecs` features (or on `wasm32`), when `Compression::Deflate`
/// is requested without the `deflate` feature, when `options.tile_size` is not a
/// positive multiple of 16 (TIFF 6.0 §15), or if tile byte dimensions overflow or
/// compression fails.
pub fn try_write_geotiff_tiled_with_options<F>(
    spec: &GeoTiffSpec<'_>,
    options: GeoTiffWriteOptions,
    fill_tile: F,
) -> Result<Bytes, cogzilla_codec::CodecError>
where
    F: FnMut(u32, u32, u16, &mut [u8]),
{
    let ts = validate_tile_size(options.tile_size.unwrap_or(256))?;
    let mut fill = fill_tile;
    if options.overviews && (spec.width > ts || spec.height > ts) {
        let planar = spec.layout == GeoTiffLayout::Planar;
        let planes = if planar { spec.bands } else { 1 };
        let bands = if planar { 1 } else { usize::from(spec.bands) };
        let bw = spec.sample.byte_width();
        let stride = bands * bw;
        let tile_bytes = checked_tile_bytes(ts, bands, bw)?;
        let mut tile = Vec::new();
        tile.try_reserve_exact(tile_bytes).map_err(|err| {
            cogzilla_codec::CodecError::Unsupported(format!("cannot allocate TIFF tile: {err}"))
        })?;
        let pad = TiffValidityPlan::declared(spec).pad_sample();
        return try_write_geotiff_with_options(
            spec,
            GeoTiffWriteOptions {
                tile_size: Some(ts),
                ..options
            },
            |raw| {
                raw.resize(spec.pixel_bytes(), 0);
                tile.resize(tile_bytes, 0);
                let width = spec.width as usize;
                let height = spec.height as usize;
                let side = ts as usize;
                for band in 0..planes {
                    for ty in 0..spec.height.div_ceil(ts) {
                        for tx in 0..spec.width.div_ceil(ts) {
                            let x = tx as usize * side;
                            let y = ty as usize * side;
                            let rows = (height - y).min(side);
                            let bytes = (width - x).min(side) * stride;
                            fill_pad_buffer(&mut tile, &pad, bw);
                            fill(tx, ty, band, &mut tile);
                            // Discard edge padding before footprint-weighted downsampling.
                            for row in 0..rows {
                                let start =
                                    ((band as usize * height + y + row) * width + x) * stride;
                                let src = row * side * stride;
                                raw[start..start + bytes].copy_from_slice(&tile[src..src + bytes]);
                            }
                        }
                    }
                }
            },
        );
    }
    try_write_geotiff_tiled_levels(
        &TiffValidityPlan::declared(spec),
        GeoTiffPlacement::for_spec(spec),
        options,
        &[PyramidLevel {
            width: spec.width,
            height: spec.height,
            mask: None,
        }],
        ts,
        |level, tx, ty, band, dst| {
            debug_assert_eq!(level, 0);
            fill(tx, ty, band, dst);
        },
    )
}

/// Write a tiled COG (optionally BigTIFF) where
/// `fill_tile(tx, ty, band, tile_buf)` populates the valid pixels of each tile directly
/// into the reusable `tile_buf` (pre-padded with nodata/zero).
///
/// On builds that cannot encode Zstd (`zstd` + `c-codecs`, not `wasm32`), `Compression::Zstd`
/// safely downgrades to `Compression::Deflate`, and without the `deflate` feature both
/// downgrade to `Compression::None`. Use [`try_write_geotiff_tiled_with_options`] to handle
/// compression or dimension errors without panicking.
///
/// # Panics
///
/// Panics if tile byte dimensions overflow or the underlying compressor returns an error.
pub fn write_geotiff_tiled_with_options<F>(
    spec: &GeoTiffSpec<'_>,
    options: GeoTiffWriteOptions,
    fill_tile: F,
) -> Bytes
where
    F: FnMut(u32, u32, u16, &mut [u8]),
{
    let effective = downgrade_unsupported_compression(options);
    #[allow(clippy::expect_used)]
    // documented panicking convenience wrapper; see try_write_geotiff_tiled_with_options
    try_write_geotiff_tiled_with_options(spec, effective, fill_tile)
        .expect("geotiff tiled compression")
}

struct PyramidLevel {
    width: u32,
    height: u32,
    mask: Option<Vec<u8>>,
}

fn try_write_geotiff_tiled_levels<F>(
    plan: &TiffValidityPlan<'_>,
    placement: GeoTiffPlacement,
    options: GeoTiffWriteOptions,
    levels: &[PyramidLevel],
    tile_size: u32,
    mut fill_tile: F,
) -> Result<Bytes, cogzilla_codec::CodecError>
where
    F: FnMut(usize, u32, u32, u16, &mut [u8]),
{
    let spec = &plan.spec;
    let tile_size = validate_tile_size(tile_size)?;
    let bands = spec.bands as usize;
    let planar = spec.layout == GeoTiffLayout::Planar && bands > 1;
    let planes = if planar { bands } else { 1 };
    let bands_in_tile = if planar { 1 } else { bands };
    let bw = spec.sample.byte_width();
    let tile_bytes = checked_tile_bytes(tile_size, bands_in_tile, bw)?;
    let mut total_tiles_all = 0;
    for level in levels {
        let tiles = u64::from(level.width.div_ceil(tile_size))
            * u64::from(level.height.div_ceil(tile_size));
        total_tiles_all += tiles * planes as u64;
    }
    let is_bigtiff = bigtiff_for_size(
        options.bigtiff,
        worst_case_classic_bytes(
            spec,
            options,
            Some(tile_size),
            levels.iter().map(|l| (l.width, l.height, l.mask.is_some())),
        )
        .saturating_add(plan.tags.payload_bytes(levels.len())),
    );

    let est_data_cap = if options.is_compressed() {
        (spec.pixel_bytes() / 2).clamp(64 * 1024, 32 * 1024 * 1024)
    } else {
        (total_tiles_all as usize)
            .saturating_mul(tile_bytes)
            .min(64 * 1024 * 1024)
    };
    let mut out = BytesMut::new();
    write_tiff_header(&mut out, is_bigtiff);

    // Emit all IFDs and their out-of-line tables upfront at the head of the file (COG order).
    let mut emit = |ifd: IfdBuilder, last: bool| {
        let next = if last {
            0
        } else {
            (out.len() + ifd.serialized_bytes()) as u64
        };
        ifd.write_into(&mut out, next)
    };
    let mut patches = Vec::with_capacity(levels.len());
    for (i, level) in levels.iter().enumerate() {
        let last = i + 1 == levels.len();
        let data_ifd = build_raster_ifd(RasterIfdParams {
            is_bigtiff,
            is_overview: i > 0,
            width: level.width,
            height: level.height,
            spec,
            options,
            placement,
            tags: plan.tags,
            tile_dims: Some((tile_size, tile_size)),
        });
        let data = emit(data_ifd, last && level.mask.is_none());
        let mask = level.mask.as_deref().map(|pixels| {
            let ifd = build_mask_ifd(
                is_bigtiff,
                i > 0,
                level.width,
                level.height,
                options.compression,
                Some((tile_size, tile_size)),
            );
            (pixels, emit(ifd, last))
        });
        patches.push((level, data, mask));
    }
    out.reserve(est_data_cap);

    let pad_sample = plan.pad_sample();
    let ts_us = tile_size as usize;

    with_tile_scratch(
        |tile_buf, comp_buf| -> Result<(), cogzilla_codec::CodecError> {
            tile_buf.try_reserve_exact(tile_bytes).map_err(|err| {
                cogzilla_codec::CodecError::Unsupported(format!(
                    "cannot allocate {tile_bytes} bytes for TIFF tile: {err}"
                ))
            })?;
            tile_buf.resize(tile_bytes, 0);
            // Write tile payloads coarsest-overview-first -> full-res-last (COG standard).
            for (level, (dims, data_patch, mask)) in patches.into_iter().enumerate().rev() {
                let (lw, lh) = (dims.width, dims.height);
                let tiles_across = lw.div_ceil(tile_size);
                let tiles_down = lh.div_ceil(tile_size);
                let total_tiles = (tiles_across as usize) * (tiles_down as usize) * planes;
                let mut chunks = Vec::with_capacity(total_tiles);

                for band in 0..planes {
                    for ty in 0..tiles_down {
                        for tx in 0..tiles_across {
                            let x0 = (tx as usize) * ts_us;
                            let y0 = (ty as usize) * ts_us;
                            let is_edge = x0 + ts_us > (lw as usize) || y0 + ts_us > (lh as usize);
                            if is_edge {
                                fill_pad_buffer(tile_buf, &pad_sample, bw);
                            }
                            fill_tile(level, tx, ty, band as u16, tile_buf);
                            let chunk = encode_and_append_chunk(
                                tile_buf,
                                ChunkLayout {
                                    width: tile_size,
                                    height: tile_size,
                                    bands: bands_in_tile,
                                    sample: spec.sample,
                                },
                                options,
                                comp_buf,
                                &mut out,
                            )?;
                            chunks.push(chunk);
                        }
                    }
                }

                data_patch.backpatch(&mut out, &chunks)?;

                if let Some((level_mask, mask_patch)) = mask {
                    let mask_tile_count = (tiles_across as usize) * (tiles_down as usize);
                    let mut mask_chunks = Vec::with_capacity(mask_tile_count);
                    let mut tile_mask_px = vec![0u8; ts_us * ts_us];
                    for ty in 0..tiles_down {
                        for tx in 0..tiles_across {
                            tile_mask_px.fill(0);
                            let x0 = (tx as usize) * ts_us;
                            let y0 = (ty as usize) * ts_us;
                            let valid_w = (lw as usize).saturating_sub(x0).min(ts_us);
                            let valid_h = (lh as usize).saturating_sub(y0).min(ts_us);
                            for row in 0..valid_h {
                                let src_off = (y0 + row) * (lw as usize) + x0;
                                let dst_off = row * ts_us;
                                tile_mask_px[dst_off..dst_off + valid_w]
                                    .copy_from_slice(&level_mask[src_off..src_off + valid_w]);
                            }
                            let packed = pack_1bit_mask_rows(&tile_mask_px, ts_us, ts_us);
                            let chunk =
                                compress_and_append_chunk(&packed, options, comp_buf, &mut out)?;
                            mask_chunks.push(chunk);
                        }
                    }
                    mask_patch.backpatch(&mut out, &mask_chunks)?;
                }
            }
            Ok(())
        },
    )?;

    Ok(out.freeze())
}

/// Return the band index of the first alpha/validity mask band declared in `spec.extra_samples`
/// (`ExtraSamples` value `1` = associated alpha, `2` = unassociated alpha / mask), delegating
/// to `cogzilla_codec::alpha_channel`.
fn alpha_band_index(spec: &GeoTiffSpec<'_>) -> Option<usize> {
    cogzilla_codec::alpha_channel(usize::from(spec.bands), spec.extra_samples).map(|(idx, _)| idx)
}

#[derive(Debug, Clone, Copy)]
struct Downsample2xParams<'a> {
    src_w: usize,
    src_h: usize,
    plan: &'a TiffValidityPlan<'a>,
    alpha: AlphaReduction,
}

/// How an overview pixel combines the alpha of its footprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AlphaReduction {
    /// Alpha is a validity mask: transparent pixels do not count, and any opaque one wins.
    Mask,
    /// Alpha is opacity: average it over the footprint, transparent pixels included. Straight
    /// colors are weighted by it, premultiplied ones already are.
    Opacity { premultiplied: bool },
}

impl AlphaReduction {
    /// Decide from the full-resolution samples, so that every level is reduced alike.
    fn for_pixels(src: &[u8], plan: &TiffValidityPlan<'_>) -> Self {
        let spec = &plan.spec;
        let bands = usize::from(spec.bands);
        let alpha = cogzilla_codec::alpha_channel(bands, spec.extra_samples);
        // Palette indices cannot be blended.
        let Some((band, kind)) = alpha.filter(|_| plan.tags.colors.is_none()) else {
            return Self::Mask;
        };
        let width = spec.sample.byte_width();
        let (start, step) = if spec.layout == GeoTiffLayout::Planar {
            (src.len() / width / bands * band, 1)
        } else {
            (band, bands)
        };
        let end = if step == 1 {
            start + src.len() / width / bands
        } else {
            src.len() / width
        };
        let opacities = (start..end).step_by(step).map(|i| {
            let s = &src[i * width..][..width];
            match *s {
                [a] if spec.sample == GeoTiffSample::I8 => f64::from(a as i8),
                [a] => f64::from(a),
                [a, b] if spec.sample == GeoTiffSample::I16 => {
                    f64::from(i16::from_le_bytes([a, b]))
                }
                [a, b] => f64::from(u16::from_le_bytes([a, b])),
                [a, b, c, d] => {
                    let raw = [a, b, c, d];
                    match spec.sample {
                        GeoTiffSample::F32 => f64::from(f32::from_le_bytes(raw)),
                        GeoTiffSample::I32 => f64::from(i32::from_le_bytes(raw)),
                        _ => f64::from(u32::from_le_bytes(raw)),
                    }
                }
                _ => {
                    let mut raw = [0; 8];
                    raw.copy_from_slice(s);
                    match spec.sample {
                        GeoTiffSample::F64 => f64::from_le_bytes(raw),
                        GeoTiffSample::I64 => i64::from_le_bytes(raw) as f64,
                        _ => u64::from_le_bytes(raw) as f64,
                    }
                }
            }
        });
        // Only these types have an agreed full opacity. Elsewhere one constant is a mask.
        let mut opaque = match spec.sample {
            GeoTiffSample::U8 => Some(f64::from(u8::MAX)),
            GeoTiffSample::U16 => Some(f64::from(u16::MAX)),
            _ => None,
        };
        for alpha in opacities.filter(|&a| a > 0.0 && a.is_finite()) {
            if *opaque.get_or_insert(alpha) != alpha {
                return Self::Opacity {
                    premultiplied: kind == cogzilla_codec::AlphaKind::Associated,
                };
            }
        }
        Self::Mask
    }
}

/// Exact integer mean rounded to nearest, with ties away from zero.
fn integer_mean(samples: impl Iterator<Item = (i128, u64)>) -> Option<i128> {
    let (mut sum, mut total) = (0, 0);
    for (value, weight) in samples {
        sum += value * i128::from(weight);
        total += i128::from(weight);
    }
    (total > 0).then(|| (sum + sum.signum() * (total / 2)) / total)
}

fn float_mean(samples: &[(f64, u64)]) -> f64 {
    let &[(first, _), ..] = samples else {
        return f64::NAN;
    };
    if samples.len() == 1 {
        return first;
    }
    let total: u64 = samples.iter().map(|&(_, w)| w).sum();
    let sum = samples.iter().fold(0.0, |acc, &(v, w)| acc + v * w as f64);
    if sum.is_finite() {
        return sum / total as f64;
    }
    if samples.iter().all(|&(v, _)| v == first) {
        return first;
    }
    // Scale each weight by the same power of two to avoid intermediate overflow.
    let scale = total.next_power_of_two() as f64;
    samples
        .iter()
        .fold(0.0, |acc, &(v, w)| acc + v * (w as f64 / scale))
        / (total as f64 / scale)
}

/// 2x box downsample of a raw pixel buffer (`src_w × src_h` -> `dst_w × dst_h`), honoring
/// alpha/mask bands, declared nodata values, and an optional external per-sample validity mask.
fn downsample_2x_raw(
    src: &[u8],
    src_valid: SampleValidity<'_>,
    p: Downsample2xParams<'_>,
) -> (Vec<u8>, OverviewValidity) {
    let Downsample2xParams {
        src_w,
        src_h,
        plan,
        alpha: alpha_reduction,
    } = p;
    let sample = plan.spec.sample;
    let bands = usize::from(plan.spec.bands);
    let planar = plan.spec.layout == GeoTiffLayout::Planar;
    let alpha_band = plan.alpha_band;
    let int_nodata = plan.int_nodata;
    let float_nodata = plan.float_nodata;
    let bw = sample.byte_width();
    let dst_plane_px = src_w.div_ceil(2) * src_h.div_ceil(2);
    let dst_samples = dst_plane_px * bands;
    let mut dst = vec![0u8; dst_samples * bw];
    let mut dst_valid = OverviewValidity::default();
    let src_plane_px = src_w * src_h;

    let src_c2 = src.as_chunks::<2>().0;
    let src_c4 = src.as_chunks::<4>().0;
    let src_c8 = src.as_chunks::<8>().0;
    let read_float = |i| match sample {
        GeoTiffSample::F32 => f64::from(f32::from_le_bytes(src_c4[i])),
        GeoTiffSample::F64 => f64::from_le_bytes(src_c8[i]),
        _ => unreachable!(),
    };
    let read_int = |i: usize| match sample {
        GeoTiffSample::U8 => i128::from(src[i]),
        GeoTiffSample::I8 => i128::from(src[i] as i8),
        GeoTiffSample::U16 => i128::from(u16::from_le_bytes(src_c2[i])),
        GeoTiffSample::I16 => i128::from(i16::from_le_bytes(src_c2[i])),
        GeoTiffSample::U32 => i128::from(u32::from_le_bytes(src_c4[i])),
        GeoTiffSample::I32 => i128::from(i32::from_le_bytes(src_c4[i])),
        GeoTiffSample::U64 => i128::from(u64::from_le_bytes(src_c8[i])),
        GeoTiffSample::I64 => i128::from(i64::from_le_bytes(src_c8[i])),
        _ => unreachable!(),
    };
    let idx_of = |pixel, band, plane| {
        if planar {
            band * plane + pixel
        } else {
            pixel * bands + band
        }
    };

    let palette = plan.tags.colors.is_some();
    overview_footprints(src_w, src_h, palette, |pixel, taps| {
        let mut alpha_valid = [true; 9];
        // Color weights relative to the most opaque pixel, exact for 8- and 16-bit alpha.
        let mut opacity = [1u64; 9];
        if let Some(ab) = alpha_band {
            for (k, &(i, _)) in taps.iter().enumerate() {
                let idx = idx_of(i, ab, src_plane_px);
                alpha_valid[k] = if sample.is_float() {
                    let v = read_float(idx);
                    v.is_finite() && v > 0.0
                } else {
                    read_int(idx) > 0
                };
            }
            if alpha_reduction
                == (AlphaReduction::Opacity {
                    premultiplied: false,
                })
            {
                let mut alphas = [0.0f64; 9];
                for (k, &(i, _)) in taps.iter().enumerate().filter(|&(k, _)| alpha_valid[k]) {
                    let idx = idx_of(i, ab, src_plane_px);
                    alphas[k] = if sample.is_float() {
                        read_float(idx)
                    } else {
                        read_int(idx) as f64
                    };
                }
                let peak = alphas.iter().copied().fold(0.0, f64::max);
                let uniform = alphas.iter().all(|&a| a == 0.0 || a == peak);
                if !uniform {
                    let narrow = matches!(sample, GeoTiffSample::U8 | GeoTiffSample::U16);
                    let scale = if narrow { 1.0 } else { 65_535.0 / peak };
                    opacity = alphas.map(|a| ((a * scale).round() as u64).max(1));
                }
            }
        }
        // Premultiplied transparent pixels add nothing to the color, but count in its average.
        let transparent: u64 = match alpha_reduction {
            AlphaReduction::Opacity {
                premultiplied: true,
            } => {
                let clear = taps.iter().enumerate().filter(|&(k, _)| !alpha_valid[k]);
                clear.map(|(_, &(_, w))| w).sum()
            }
            _ => 0,
        };
        for b in 0..bands {
            let dst_idx = idx_of(pixel, b, dst_plane_px);
            let mut indices = taps.iter().map(|&(i, w)| (idx_of(i, b, src_plane_px), w));
            let valid = indices.clone().enumerate().filter_map(|(k, (i, w))| {
                (alpha_valid[k] && src_valid.is_sample_valid(b, taps[k].0))
                    .then_some((i, w * opacity[k]))
            });
            let is_alpha = alpha_band == Some(b);
            let any_valid;
            let out = &mut dst[dst_idx * bw..][..bw];
            if sample.is_float() {
                let value = if is_alpha && alpha_reduction != AlphaReduction::Mask {
                    let mut values = [(0.0, 0); 9];
                    for (slot, (i, w)) in values.iter_mut().zip(indices) {
                        let v = read_float(i);
                        *slot = (if v.is_finite() { v.max(0.0) } else { 0.0 }, w);
                    }
                    let mean = float_mean(&values[..taps.len()]);
                    any_valid = mean > 0.0;
                    mean
                } else if is_alpha {
                    let max = indices
                        .map(|(i, _)| read_float(i))
                        .filter(|v| v.is_finite())
                        .fold(0.0, f64::max);
                    any_valid = max > 0.0;
                    max
                } else {
                    let mut values = [(0.0, 0); 10];
                    let mut count = 0;
                    for (i, w) in valid {
                        let v = read_float(i);
                        if !v.is_nan() && Some(v) != float_nodata {
                            values[count] = (v, w);
                            count += 1;
                        }
                    }
                    any_valid = count != 0;
                    if any_valid {
                        if transparent > 0 {
                            values[count] = (0.0, transparent);
                            count += 1;
                        }
                        let mean = float_mean(&values[..count]);
                        // Float32 averages use a positive-zero accumulator.
                        let mean = if sample == GeoTiffSample::F32 {
                            mean + 0.0
                        } else {
                            mean
                        };
                        plan.float_output(mean)
                    } else {
                        float_nodata.unwrap_or_else(|| {
                            if indices.all(|(i, _)| read_float(i).is_nan()) {
                                f64::NAN
                            } else {
                                0.0
                            }
                        })
                    }
                };
                if sample == GeoTiffSample::F32 {
                    out.copy_from_slice(&(value as f32).to_le_bytes());
                } else {
                    out.copy_from_slice(&value.to_le_bytes());
                }
            } else {
                let value = if is_alpha {
                    // Keep the largest positive alpha, or the lowest signed invalid sentinel.
                    let mut max = 0;
                    let mut min = 0;
                    for (i, _) in indices {
                        let v = read_int(i);
                        max = max.max(v);
                        min = min.min(v);
                    }
                    any_valid = max > 0;
                    if any_valid && alpha_reduction != AlphaReduction::Mask {
                        let alphas = taps
                            .iter()
                            .map(|&(i, w)| (read_int(idx_of(i, b, src_plane_px)).max(0), w));
                        // A faint footprint still holds data.
                        integer_mean(alphas).map_or(max, |mean| mean.max(1))
                    } else if any_valid {
                        max
                    } else {
                        min
                    }
                } else {
                    let values = valid.map(|(i, w)| (read_int(i), w));
                    let mut values = values.filter(|&(v, _)| Some(v) != int_nodata);
                    let value = if palette {
                        values.next().map(|(v, _)| v)
                    } else {
                        let mut values = values.peekable();
                        let clear = values.peek().map(|_| (0, transparent));
                        integer_mean(values.chain(clear))
                    };
                    any_valid = value.is_some();
                    plan.integer_output(value)
                };
                out.copy_from_slice(&value.to_le_bytes()[..bw]);
            }
            if !any_valid {
                dst_valid.invalidate(bands, dst_plane_px, b, pixel);
            }
        }
    });
    (dst, dst_valid)
}

/// Check whether a finished `.tif` payload uses TIFF compression (`Compression != 1`),
/// so HTTP compression middleware can skip redundant gzip/brotli passes.
pub fn is_geotiff_compressed(bytes: &[u8]) -> bool {
    let u16_at = |at: usize| {
        bytes
            .get(at..at + 2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
    };
    let u32_at = |at: usize| {
        bytes
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let u64_at = |at: usize| {
        bytes
            .get(at..at + 8)
            .and_then(|b| <[u8; 8]>::try_from(b).ok())
            .map(u64::from_le_bytes)
    };
    let Some(magic) = bytes.get(..4) else {
        return false;
    };
    let (is_big, ifd_at) = match magic {
        b"II*\0" => (false, u32_at(4).map(u64::from)),
        b"II+\0" => (true, u64_at(8)),
        _ => return false,
    };
    let Some(ifd) = ifd_at.map(|v| v as usize) else {
        return false;
    };
    let (n, entries_start, stride) = if is_big {
        let Some(cnt) = u64_at(ifd) else { return false };
        (cnt.min(64) as usize, ifd + 8, 20usize)
    } else {
        let Some(cnt) = u16_at(ifd) else { return false };
        (usize::from(cnt).min(64), ifd + 2, 12usize)
    };
    for i in 0..n {
        let at = entries_start + i * stride;
        let Some(tag) = u16_at(at) else { break };
        if tag == TAG_COMPRESSION {
            let val_at = if is_big { at + 12 } else { at + 8 };
            return u16_at(val_at).is_some_and(|c| c != Compression::None.tiff_code());
        }
        if tag > TAG_COMPRESSION {
            break;
        }
    }
    false
}

/// [`try_write_geotiff`] with explicit [`GeoTiffPlacement`] georeferencing (`spec.bbox` is not read).
fn try_write_geotiff_placed(
    plan: &TiffValidityPlan<'_>,
    placement: GeoTiffPlacement,
    length_policy: PayloadLengthPolicy,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Result<Bytes, cogzilla_codec::CodecError> {
    let spec = &plan.spec;
    let bands = spec.bands as usize;
    let pixel_bytes = spec.pixel_bytes();
    let planar = spec.layout == GeoTiffLayout::Planar && bands > 1;
    let n_strips = if planar { bands } else { 1 };
    let strip_bytes = pixel_bytes / n_strips;
    debug_assert!(spec.width >= 1 && spec.height >= 1 && bands >= 1);
    debug_assert!(spec.sample_format_tag || spec.sample.format() == 1);

    let ifd = build_raster_ifd(RasterIfdParams {
        is_bigtiff: false,
        is_overview: false,
        width: spec.width,
        height: spec.height,
        spec,
        options: GeoTiffWriteOptions::default(),
        placement,
        tags: plan.tags,
        tile_dims: None,
    });
    let pixel_off = 8 + ifd.serialized_bytes();
    let file_len = pixel_off + pixel_bytes;

    let mut buf = BytesMut::with_capacity(file_len);
    write_tiff_header(&mut buf, false);
    let patches = ifd.write_into(&mut buf, 0);
    debug_assert_eq!(buf.len(), pixel_off);

    let chunks: Vec<_> = (0..n_strips)
        .map(|band| ((pixel_off + band * strip_bytes) as u64, strip_bytes as u64))
        .collect();
    #[allow(clippy::expect_used)]
    // invariant: Classic TIFF fast path fits strip offsets/bytecounts in u32::MAX
    patches
        .backpatch(&mut buf, &chunks)
        .expect("invariant: Classic TIFF strip offsets/bytecounts fit in u32");

    let before_pixels = buf.len();
    write_pixels(&mut buf);
    let written = buf.len().saturating_sub(before_pixels);
    match length_policy {
        PayloadLengthPolicy::Strict => {
            if written != pixel_bytes {
                return Err(cogzilla_codec::CodecError::SizeMismatch {
                    expected: pixel_bytes,
                    got: written,
                });
            }
        }
        PayloadLengthPolicy::PadOrTruncate => {
            debug_assert!(buf.len() <= file_len, "pixel writer overran the strip data");
            buf.resize(file_len, 0);
        }
    }
    Ok(buf.freeze())
}

/// The sample type of a raw-array GeoTIFF of `kind`.
pub fn geotiff_sample(kind: cogzilla_raster::SampleType) -> GeoTiffSample {
    use cogzilla_raster::SampleType as T;
    match kind {
        T::Bool | T::Uint1 | T::Uint4 | T::Uint8 => GeoTiffSample::U8,
        T::Int8 => GeoTiffSample::I8,
        T::Uint12 | T::Uint16 => GeoTiffSample::U16,
        T::Int16 => GeoTiffSample::I16,
        T::Uint32 => GeoTiffSample::U32,
        T::Int32 => GeoTiffSample::I32,
        T::Uint64 => GeoTiffSample::U64,
        T::Int64 => GeoTiffSample::I64,
        T::Float16 | T::Float32 | T::CInt16 | T::CFloat32 => GeoTiffSample::F32,
        T::Float64 | T::CInt32 | T::CFloat64 => GeoTiffSample::F64,
    }
}

/// Whether the sample type always requires an internal mask IFD. For U8 and U16
/// the output plan also checks the number of data bands and photometric layout.
#[inline]
pub fn uses_internal_mask_ifd(sample: GeoTiffSample) -> bool {
    !matches!(sample, GeoTiffSample::U8 | GeoTiffSample::U16)
}

/// Origin of the samples fed to [`write_typed_sample_stream`], fixing its NaN and mask
/// conventions: `Gridded` maps integer NaN to 0 with binary mask samples; `Retyped` and
/// `ChwAlphaMask` write continuous alpha mask samples; `ChwBinaryMask` writes binary ones.
#[derive(Debug, Clone, Copy)]
enum SampleSource {
    Retyped,
    Gridded,
    ChwBinaryMask,
    ChwAlphaMask,
}

/// Configuration for [`write_typed_sample_stream`].
#[derive(Clone, Copy)]
struct TypedSampleStreamConfig<'a> {
    total_samples: usize,
    kind: cogzilla_raster::SampleType,
    mask: bool,
    nodata_fill: NodataFill<'a>,
    source: SampleSource,
}

/// Unified typed sample writer: converts `cfg.total_samples` float values (accessed via
/// `read_sample` + optional `read_mask_for`) into `cfg.kind`'s little-endian representation and
/// appends them to `buf`.
fn write_typed_sample_stream(
    buf: &mut BytesMut,
    cfg: TypedSampleStreamConfig<'_>,
    band_of: impl Fn(usize) -> usize,
    is_mask: impl Fn(usize) -> bool,
    read_mask_for: impl Fn(usize) -> f64,
    read_sample: impl Fn(usize) -> f64,
    prepare: impl Fn(usize, f64) -> f64,
) {
    let TypedSampleStreamConfig {
        total_samples,
        kind,
        mask,
        nodata_fill,
        source,
    } = cfg;
    let nan_to_zero_for_int = matches!(source, SampleSource::Gridded);
    let continuous_mask = matches!(source, SampleSource::Retyped | SampleSource::ChwAlphaMask);
    let is_float = matches!(
        kind,
        cogzilla_raster::SampleType::Float16
            | cogzilla_raster::SampleType::Float32
            | cogzilla_raster::SampleType::Float64
            | cogzilla_raster::SampleType::CFloat32
            | cogzilla_raster::SampleType::CFloat64
    );
    macro_rules! put_samples {
        ($t:ty, $cast:expr $(, $mask_cast:expr)?) => {{
            let cast = $cast;
            for i in 0..total_samples {
                let v = read_sample(i);
                let x: $t = if !is_mask(i) {
                    let val = if v.is_nan() {
                        nodata_fill.missing(band_of(i), mask.then(|| read_mask_for(i)))
                    } else {
                        v
                    };
                    let val = if nan_to_zero_for_int && !is_float && val.is_nan() { 0.0 } else { val };
                    cast(prepare(i, val))
                } else {
                    #[allow(unused_mut)]
                    let mut out = if cogzilla_raster::is_valid_mask_sample(v) {
                        <$t>::MAX
                    } else {
                        <$t>::MIN
                    };
                    $(
                        if continuous_mask {
                            out = ($mask_cast)(v);
                        }
                    )?
                    out
                };
                buf.put_slice(&x.to_le_bytes());
            }
        }};
    }

    use cogzilla_raster::SampleType as T;
    match kind {
        T::Bool | T::Uint1 | T::Uint4 => put_samples!(u8, |v: f64| v as u8),
        T::Uint8 => put_samples!(u8, |v: f64| v as u8, |v: f64| {
            if !v.is_finite() || v <= 0.0 {
                0u8
            } else if v >= 255.0 {
                255u8
            } else {
                v.round() as u8
            }
        }),
        T::Int8 => put_samples!(i8, |v: f64| v as i8),
        T::Uint12 => put_samples!(u16, |v: f64| v as u16),
        T::Uint16 => put_samples!(u16, |v: f64| v as u16, |v: f64| {
            if !v.is_finite() || v <= 0.0 {
                0u16
            } else if v >= 255.0 {
                u16::MAX
            } else {
                (v * (f64::from(u16::MAX) / 255.0)).round() as u16
            }
        }),
        T::Int16 => put_samples!(i16, |v: f64| v as i16),
        T::Uint32 => put_samples!(u32, |v: f64| v as u32),
        T::Int32 => put_samples!(i32, |v: f64| v as i32),
        T::Uint64 => put_samples!(u64, |v: f64| v as u64),
        T::Int64 => put_samples!(i64, |v: f64| v as i64),
        T::Float16 | T::Float32 | T::CInt16 | T::CFloat32 => put_samples!(f32, |v: f64| v as f32),
        T::Float64 | T::CInt32 | T::CFloat64 => put_samples!(f64, |v: f64| v),
    }
}

/// Decode a stripped or tiled internal transparency mask IFD into a row-major `width * height`
/// byte buffer (`0` = invalid, `255` = valid).
fn decode_mask_ifd_pixels(tif: &[u8], mask_ifd: &crate::MaskIfdMeta) -> Option<Vec<u8>> {
    let w = mask_ifd.width as usize;
    let h = mask_ifd.height as usize;
    let pixels = w.checked_mul(h)?;
    let mut out = vec![0u8; pixels];
    let ta = mask_ifd.tiles_across as usize;
    let tw = mask_ifd.tile_width as usize;
    let th = mask_ifd.tile_height as usize;
    for ty in 0..mask_ifd.tiles_down as usize {
        for tx in 0..ta {
            let idx = ty * ta + tx;
            let start = usize::try_from(*mask_ifd.tile_offsets.get(idx)?).ok()?;
            let end = start.checked_add(*mask_ifd.tile_byte_counts.get(idx)? as usize)?;
            let slice = tif.get(start..end)?;
            let x0 = tx * tw;
            let y0 = ty * th;
            let vw = w.saturating_sub(x0).min(tw);
            let vh = h.saturating_sub(y0).min(th);
            let actual_rows = if mask_ifd.is_stripped {
                vh as u32
            } else {
                mask_ifd.tile_height
            };
            let decoded =
                cogzilla_codec::decode_mask_tile_rows(slice, &mask_ifd.layout, actual_rows).ok()?;
            for ry in 0..vh {
                let src_off = ry * tw;
                let dst_off = (y0 + ry) * w + x0;
                out[dst_off..dst_off + vw].copy_from_slice(&decoded[src_off..src_off + vw]);
            }
        }
    }
    Some(out)
}

// Only an actual affine can be serialized as one. The parser also provides a
// placeholder or approximation for ungeoreferenced, RPC and GCP images.
fn rewrite_georeferencing(index: &crate::CogIndex) -> Result<(GeoTiffPlacement, u16), TiffError> {
    let t = index.full_res().pixel_to_crs;
    if index.georef() != crate::Georef::Affine || t.invert().is_none() {
        return Err(TiffError::Unsupported(
            "expected an invertible affine geotransform",
        ));
    }
    // The parser normalizes point coordinates to the upper-left pixel corner.
    let (mut c, mut f) = (t.c, t.f);
    if index.geo_keys.raster_type == Some(2) {
        c += 0.5 * (t.a + t.b);
        f += 0.5 * (t.d + t.e);
    }
    let placement = GeoTiffPlacement::from_affine([t.a, t.b, c, t.d, t.e, f]);
    let keys = &index.geo_keys;
    if *keys == crate::GeoKeys::default() {
        return Ok((placement, 0));
    }
    // A geographic code may describe only the base datum of a custom projection.
    if keys.projected_cs_type.is_none()
        && (keys.model_type.is_some_and(|model| model != 2)
            || keys.projection_code.is_some()
            || keys.proj_coord_trans.is_some()
            || keys.proj_linear_units.is_some()
            || keys.pcs_citation.is_some())
    {
        return Err(TiffError::Unsupported("custom projected TIFF CRS"));
    }
    let epsg = index
        .epsg()
        .ok_or(TiffError::Unsupported("unknown or custom TIFF CRS"))?;
    Ok((placement, epsg))
}

/// Best-effort final encoding of a staging TIFF. Returns the original bytes on failure.
/// Unavailable Zstd falls back to Deflate, then to uncompressed if necessary.
/// Use [`try_reencode_staged_geotiff_if_needed`] to report errors and require the requested codec.
pub fn reencode_staged_geotiff_if_needed(data: Bytes, options: GeoTiffWriteOptions) -> Bytes {
    try_reencode_staged_geotiff_if_needed(data.clone(), downgrade_unsupported_compression(options))
        .unwrap_or(data)
}

/// Apply final encoding without converting samples. Uncompressed strip requests pass
/// through unchanged. Otherwise require a little-endian, uncompressed staging TIFF with
/// one strip per plane, no predictor, directly writable samples and an affine transform.
/// Absent CRS stays absent. Unsupported codecs, custom CRSs, invalid input and encoding
/// failures are reported to the caller.
pub fn try_reencode_staged_geotiff_if_needed(
    data: Bytes,
    options: GeoTiffWriteOptions,
) -> Result<Bytes, TiffError> {
    if options.is_uncompressed_strip() {
        return Ok(data);
    }
    options.require_compression()?;
    let tif = data.as_ref();
    let index = crate::parse_cog(tif)?;
    let ifd = index.full_res();
    if !tif.starts_with(b"II") || !ifd.is_stripped || ifd.compression != Compression::None {
        return Err(TiffError::Unsupported(
            "expected little-endian uncompressed staging strips",
        ));
    }
    if ifd.predictor != Predictor::None {
        return Err(TiffError::UnsupportedPredictor(ifd.predictor.tiff_code()));
    }
    // geotiff_sample also maps unpacked or converted arrays to wider scalar types.
    // Those conversions cannot be performed by copying raw strips.
    use cogzilla_raster::SampleType as T;
    if !matches!(
        ifd.sample_type,
        T::Uint8
            | T::Int8
            | T::Uint16
            | T::Int16
            | T::Uint32
            | T::Int32
            | T::Uint64
            | T::Int64
            | T::Float32
            | T::Float64
    ) {
        return Err(TiffError::Unsupported("staging samples require conversion"));
    }
    let (placement, epsg) = rewrite_georeferencing(&index)?;
    let sample = geotiff_sample(ifd.sample_type);
    let planar = ifd.planar_config == crate::PlanarConfig::Planar;
    let planes = if planar {
        usize::from(ifd.samples_per_pixel)
    } else {
        1
    };
    if ifd.tile_offsets.len() != planes || ifd.tile_byte_counts.len() != planes || planes == 0 {
        return Err(TiffError::Unsupported(
            "expected one staging strip per plane",
        ));
    }
    let strip_len = (ifd.width as usize)
        .checked_mul(ifd.height as usize)
        .and_then(|n| n.checked_mul(usize::from(ifd.samples_per_pixel) / planes))
        .and_then(|n| n.checked_mul(sample.byte_width()))
        .ok_or(TiffError::Corrupt("staging strip size overflow"))?;
    let mut strips = Vec::with_capacity(planes);
    for (&offset, &count) in ifd.tile_offsets.iter().zip(&ifd.tile_byte_counts) {
        if count as usize != strip_len {
            return Err(TiffError::Corrupt("incorrect staging strip length"));
        }
        let strip = usize::try_from(offset)
            .ok()
            .and_then(|start| tif.get(start..))
            .and_then(|tail| tail.get(..strip_len))
            .ok_or(TiffError::Corrupt("staging strip outside file"))?;
        strips.push(strip);
    }
    let nodata = crate::parser::read_nodata_tag(tif)?;
    let spec = GeoTiffSpec {
        width: ifd.width,
        height: ifd.height,
        bands: ifd.samples_per_pixel,
        sample,
        sample_format_tag: true,
        layout: if planar {
            GeoTiffLayout::Planar
        } else {
            GeoTiffLayout::Chunky
        },
        photometric: match ifd.photometric {
            1 | 3 => GeoTiffPhotometric::MinIsBlack,
            2 => GeoTiffPhotometric::Rgb,
            code => {
                return Err(TiffError::UnsupportedPhotometric {
                    code,
                    name: crate::photometric_name(code),
                });
            }
        },
        extra_samples: &ifd.extra_samples,
        nodata: nodata.as_deref(),
        bbox: [0.0; 4],
        epsg,
    };
    let mask = match ifd.mask_ifd.as_deref() {
        Some(m) => {
            Some(decode_mask_ifd_pixels(tif, m).ok_or(TiffError::Corrupt("invalid staging mask"))?)
        }
        None => None,
    };
    let mut plan = TiffValidityPlan::declared(&spec);
    plan.tags = RewriteTags::read(tif, &index)?;
    try_write_geotiff_placed_with_options_and_mask(
        &plan,
        placement,
        options,
        OverviewValidity::default(),
        mask,
        |out| {
            for strip in strips {
                out.extend_from_slice(strip);
            }
        },
    )
    .map_err(TiffError::from)
}

/// A float32 GeoTIFF rewritten in the sample type of `kind` and emitted with `options`, each
/// sample (not the mask) passed through `prepare` before it is cast. `nodata_fill` is
/// substituted for per-band `NaN`s on pixels whose dataset mask is valid (#636).
///
/// Reads Classic/BigTIFF, stripped/tiled, and uncompressed/DEFLATE/ZSTD + Predictor 1/2/3
/// sources. Preserves an absent CRS. Custom CRSs and inputs without an affine transform return
/// `None`.
///
/// Unavailable Zstd falls back to Deflate, then to uncompressed. To require the
/// requested codec, call [`GeoTiffWriteOptions::require_compression`] first.
pub fn retype_f32_geotiff_with_options<'a>(
    tif: &[u8],
    kind: cogzilla_raster::SampleType,
    mask: bool,
    nodata_fill: impl Into<NodataFill<'a>>,
    prepare: impl Fn(f64) -> f64,
    options: GeoTiffWriteOptions,
) -> Option<Bytes> {
    retype_f32_geotiff_by_band(tif, kind, mask, nodata_fill, |_, v| prepare(v), options)
}

/// As in [`retype_f32_geotiff_with_options`], with the zero-based data band
/// passed to the preparation callback for independent per-band scaling.
pub fn retype_f32_geotiff_by_band<'a>(
    tif: &[u8],
    kind: cogzilla_raster::SampleType,
    mask: bool,
    nodata_fill: impl Into<NodataFill<'a>>,
    prepare: impl Fn(usize, f64) -> f64,
    options: GeoTiffWriteOptions,
) -> Option<Bytes> {
    retype_by_band(tif, kind, mask, nodata_fill.into(), prepare, options, false)
}

/// Rescale expression outputs, zeroing the entire pixel on missing input
/// when the staged array carries validity only through nonfinite samples.
pub fn rescale_f32_expression_geotiff(
    tif: &[u8],
    mask: bool,
    prepare: impl Fn(usize, f64) -> f64,
    options: GeoTiffWriteOptions,
) -> Option<Bytes> {
    retype_by_band(
        tif,
        cogzilla_raster::SampleType::Uint8,
        mask,
        NodataFill::Uniform(None),
        prepare,
        options,
        !mask,
    )
}

fn retype_by_band(
    tif: &[u8],
    kind: cogzilla_raster::SampleType,
    mask: bool,
    nodata_fill: NodataFill<'_>,
    prepare: impl Fn(usize, f64) -> f64,
    options: GeoTiffWriteOptions,
    shared_validity: bool,
) -> Option<Bytes> {
    let index = crate::parse_cog(tif).ok()?;
    let ifd = index.full_res();
    let width = ifd.width;
    let height = ifd.height;
    let bands = ifd.samples_per_pixel;
    let bands_us = usize::from(bands);
    let src_mask_ifd = if mask { ifd.mask_ifd.as_deref() } else { None };
    let input_alpha = mask
        && (src_mask_ifd.is_none()
            || ifd
                .alpha_channel()
                .is_some_and(|(idx, _)| idx + 1 == bands_us));
    if width == 0 || height == 0 || bands == 0 || (input_alpha && bands < 2) {
        return None;
    }
    let is_f32 = matches!(ifd.sample_type, cogzilla_raster::SampleType::Float32);
    let is_f64 = matches!(ifd.sample_type, cogzilla_raster::SampleType::Float64);
    if !is_f32 && !is_f64 {
        return None;
    }
    if !matches!(ifd.photometric, 1 | 2) {
        return None;
    }
    let data_bands = if input_alpha { bands - 1 } else { bands };
    let encoding = OutputEncoding::typed(data_bands, kind, mask, nodata_fill.uniform());
    let mask_placement = encoding.placement;
    let out_bands_us = usize::from(encoding.out_bands);
    let nodata_fill = match nodata_fill {
        NodataFill::Uniform(_) => NodataFill::Uniform(encoding.fill),
        per_band => per_band,
    };
    let planar = matches!(ifd.planar_config, crate::PlanarConfig::Planar);
    let layout = if planar {
        GeoTiffLayout::Planar
    } else {
        GeoTiffLayout::Chunky
    };
    let (placement, epsg) = rewrite_georeferencing(&index).ok()?;
    let pixels = (width as usize).checked_mul(height as usize)?;
    let out_bytes = out_bands_us
        .checked_mul(pixels)?
        .checked_mul(kind.bytes_per_sample())?;
    if options.bigtiff == BigTiffMode::Auto
        && options.tile_size.is_none()
        && options.compression == Compression::None
        && mask_placement != MaskPlacement::InternalIfd
        && out_bytes > (u32::MAX as usize) - 4096
    {
        return None;
    }

    let decoded_src_mask_ifd: Option<Vec<u8>> = match src_mask_ifd {
        Some(m) => Some(decode_mask_ifd_pixels(tif, m)?),
        None => None,
    };

    let mut plan = encoding.plan(width, height, layout, [0.0; 4], epsg);
    plan.tags = RewriteTags::read(tif, &index).ok()?;
    // Retyped values may already be rescaled. Source SCALE/OFFSET no longer apply.
    plan.tags.xml = None;

    let band_of_out = |i: usize| if planar { i / pixels } else { i % out_bands_us };
    let px_of_out = |i: usize| if planar { i % pixels } else { i / out_bands_us };
    let is_mask = |i: usize| mask_placement.is_alpha_sample(band_of_out(i), out_bands_us);
    let total_out_samples = out_bands_us * pixels;
    // A macro rather than a `&dyn Fn` closure so each source path keeps its sample readers
    // monomorphized and inlined into the per-sample loop.
    macro_rules! emit_retype {
        ($read_out_data:expr, $read_mask_px:expr) => {{
            let read_out_data = $read_out_data;
            let valid = shared_validity.then(|| {
                (0..pixels)
                    .map(|px| {
                        (0..bands_us).all(|b| {
                            read_out_data(if planar {
                                b * pixels + px
                            } else {
                                px * bands_us + b
                            })
                            .is_finite()
                        })
                    })
                    .collect::<Vec<_>>()
            });
            let read_alpha = $read_mask_px;
            let read_mask_px = |px: usize| {
                if decoded_src_mask_ifd.as_ref().is_some_and(|m| m[px] == 0) {
                    0.0
                } else if input_alpha {
                    read_alpha(px)
                } else {
                    255.0
                }
            };
            let internal_mask = (mask_placement == MaskPlacement::InternalIfd).then(|| {
                (0..pixels)
                    .map(|px| u8::from(cogzilla_raster::is_valid_mask_sample(read_mask_px(px))))
                    .collect::<Vec<u8>>()
            });
            let overview_validity =
                OverviewValidity::collect((width, height), options, out_bands_us, |b, px| {
                    // Synthetic alpha may have no corresponding plane in the source.
                    mask_placement.is_alpha_sample(b, out_bands_us)
                        || !read_out_data(if planar {
                            b * pixels + px
                        } else {
                            px * out_bands_us + b
                        })
                        .is_nan()
                });
            let effective = downgrade_unsupported_compression(options);
            try_write_geotiff_placed_with_options_and_mask(
                &plan,
                placement,
                effective,
                overview_validity,
                internal_mask,
                |buf| {
                    write_typed_sample_stream(
                        buf,
                        TypedSampleStreamConfig {
                            total_samples: total_out_samples,
                            kind,
                            mask,
                            nodata_fill,
                            source: SampleSource::Retyped,
                        },
                        band_of_out,
                        is_mask,
                        |i| read_mask_px(px_of_out(i)),
                        |i| {
                            if is_mask(i) {
                                read_mask_px(px_of_out(i))
                            } else {
                                read_out_data(i)
                            }
                        },
                        |i, v| {
                            if valid.as_ref().is_some_and(|m| !m[px_of_out(i)]) {
                                0.0
                            } else {
                                prepare(band_of_out(i), v)
                            }
                        },
                    );
                },
            )
            .ok()
        }};
    }

    // Fast path for uncompressed single-strip Classic/BigTIFF source: zero intermediate decode.
    if ifd.compression == Compression::None
        && ifd.predictor == Predictor::None
        && index.byte_order == crate::ByteOrder::Little
        && ifd.is_stripped
        && ifd.tile_offsets.len() == 1
    {
        let src_bytes_per_sample = if is_f64 { 8usize } else { 4usize };
        let in_bytes = bands_us
            .checked_mul(pixels)?
            .checked_mul(src_bytes_per_sample)?;
        let start = *ifd.tile_offsets.first()? as usize;
        let samples = tif.get(start..start.checked_add(in_bytes)?)?;
        let (samples_f64, _) = samples.as_chunks::<8>();
        let (samples_f32, _) = samples.as_chunks::<4>();
        let read_src = |idx: usize| -> f64 {
            match (is_f64, index.byte_order) {
                (true, ByteOrder::Little) => f64::from_le_bytes(samples_f64[idx]),
                (true, ByteOrder::Big) => f64::from_be_bytes(samples_f64[idx]),
                (false, ByteOrder::Little) => f64::from(f32::from_le_bytes(samples_f32[idx])),
                (false, ByteOrder::Big) => f64::from(f32::from_be_bytes(samples_f32[idx])),
            }
        };
        let read_out_data = |i: usize| {
            let src_idx = if out_bands_us == bands_us || planar {
                i
            } else {
                (i / out_bands_us) * bands_us + (i % out_bands_us)
            };
            read_src(src_idx)
        };
        let read_mask_px = |px: usize| {
            let idx = if planar {
                (bands_us - 1) * pixels + px
            } else {
                px * bands_us + (bands_us - 1)
            };
            read_src(idx)
        };
        return emit_retype!(read_out_data, read_mask_px);
    }

    // General path: decode any compressed / tiled / Predictor source via `cogzilla-codec`.
    let mut decoded_planes: Vec<Vec<f64>> = vec![vec![0.0f64; pixels]; bands_us];
    let planes_in_layout = if planar { bands_us } else { 1 };
    for plane in 0..planes_in_layout {
        for ty in 0..ifd.tiles_down {
            for tx in 0..ifd.tiles_across {
                let (off, cnt) = ifd.tile_byte_range(tx, ty, plane as u16)?;
                let start = usize::try_from(off).ok()?;
                let end = start.checked_add(cnt as usize)?;
                let compressed = tif.get(start..end)?;
                let tile_idx = ifd.tile_index(tx, ty, plane as u16);
                let tile_h = ifd.block_height(tile_idx as u32);
                let decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(
                    compressed,
                    &ifd.layout,
                    None,
                    tile_h,
                )
                .ok()?;
                let x0 = (tx as usize) * (ifd.tile_width as usize);
                let y0 = (ty as usize) * (ifd.tile_height as usize);
                let valid_w = (width as usize)
                    .saturating_sub(x0)
                    .min(ifd.tile_width as usize);
                let valid_h = (height as usize).saturating_sub(y0).min(tile_h as usize);
                for (b_local, db) in decoded.bands.iter().enumerate() {
                    let b_global = if planar { plane } else { b_local };
                    for ry in 0..valid_h {
                        for rx in 0..valid_w {
                            let src_idx = ry * (ifd.tile_width as usize) + rx;
                            let dst_idx = (y0 + ry) * (width as usize) + (x0 + rx);
                            decoded_planes[b_global][dst_idx] = db.data.get_f64(src_idx);
                        }
                    }
                }
            }
        }
    }

    let read_out_data = |i: usize| {
        if planar {
            decoded_planes[i / pixels][i % pixels]
        } else {
            decoded_planes[i % out_bands_us][i / out_bands_us]
        }
    };
    let read_mask_px = |px: usize| decoded_planes[bands_us - 1][px];
    emit_retype!(read_out_data, read_mask_px)
}

/// Grid dimensions, georeferencing, mask flag, and write options for typed GeoTIFF encoders.
#[derive(Debug, Clone, Copy)]
pub struct GeoTiffGridSpec {
    /// Raster width in pixels.
    pub width: u32,
    /// Raster height in pixels.
    pub height: u32,
    /// Bounding box `[west, south, east, north]` in `epsg` CRS units.
    pub bbox: [f64; 4],
    /// EPSG spatial reference code.
    pub epsg: u16,
    /// Whether to encode dataset validity using alpha or an internal mask IFD.
    pub return_mask: bool,
    /// Compression, predictor, tiling, and overview write options.
    pub options: GeoTiffWriteOptions,
}

impl GeoTiffGridSpec {
    /// Convenience constructor for an uncompressed GeoTIFF grid with default write options.
    pub fn uncompressed(
        width: u32,
        height: u32,
        bbox: [f64; 4],
        epsg: u16,
        return_mask: bool,
    ) -> Self {
        Self {
            width,
            height,
            bbox,
            epsg,
            return_mask,
            options: GeoTiffWriteOptions::default(),
        }
    }
}

/// Write a band-major CHW `f64` array directly as an uncompressed GeoTIFF in `kind`
/// (preserving exact `uint32`/`int32`/`int64` up to ±2^53 and 17-digit `float64` without `f32` quantization).
pub fn write_geotiff_typed_f64(
    values: &[f64],
    bands: usize,
    kind: cogzilla_raster::SampleType,
    grid: GeoTiffGridSpec,
) -> Bytes {
    write_geotiff_typed_f64_with_options(
        values,
        bands,
        kind,
        GeoTiffGridSpec {
            options: GeoTiffWriteOptions::default(),
            ..grid
        },
    )
}

/// Like [`write_geotiff_typed_f64`] with [`GeoTiffWriteOptions`].
///
/// Unavailable Zstd falls back to Deflate, then to uncompressed. To require the
/// requested codec, call [`GeoTiffWriteOptions::require_compression`] first.
pub fn write_geotiff_typed_f64_with_options(
    values: &[f64],
    bands: usize,
    kind: cogzilla_raster::SampleType,
    grid: GeoTiffGridSpec,
) -> Bytes {
    write_geotiff_typed_f64_with_nodata_and_options(values, bands, kind, None, grid)
}

/// Substitute a storable `nodata` for `NaN` samples. Compute validity before
/// substitution and declare `GDAL_NODATA` only for unmasked output. Unstorable
/// sentinels are ignored for both sample conversion and metadata.
///
/// Unavailable Zstd falls back to Deflate, then to uncompressed. To require the
/// requested codec, call [`GeoTiffWriteOptions::require_compression`] first.
pub fn write_geotiff_typed_f64_with_nodata_and_options(
    values: &[f64],
    bands: usize,
    kind: cogzilla_raster::SampleType,
    nodata: Option<f64>,
    grid: GeoTiffGridSpec,
) -> Bytes {
    write_geotiff_typed_f64_affine_with_options(values, bands, kind, nodata, grid, None)
}

/// Like [`write_geotiff_typed_f64_with_nodata_and_options`] with an optional pixel-to-CRS
/// affine `[a, b, c, d, e, f]`. When supplied, the affine takes precedence over `grid.bbox`.
///
/// Unavailable Zstd falls back to Deflate, then to uncompressed. To require the
/// requested codec, call [`GeoTiffWriteOptions::require_compression`] first.
pub fn write_geotiff_typed_f64_affine_with_options(
    values: &[f64],
    bands: usize,
    kind: cogzilla_raster::SampleType,
    nodata: Option<f64>,
    grid: GeoTiffGridSpec,
    affine: Option<[f64; 6]>,
) -> Bytes {
    let GeoTiffGridSpec {
        width,
        height,
        bbox,
        epsg,
        return_mask,
        options,
    } = grid;
    let pixels = (width as usize) * (height as usize);
    let Ok(data_bands) = u16::try_from(bands) else {
        panic!("geotiff band count exceeds TIFF limit")
    };
    let encoding = OutputEncoding::typed(data_bands, kind, return_mask, nodata);
    let mask_placement = encoding.placement;
    let total_bands = encoding.out_bands;
    let nodata = encoding.fill;
    let plan = encoding.plan(width, height, GeoTiffLayout::Planar, bbox, epsg);
    let data = &values[..(bands * pixels).min(values.len())];
    let total_samples = (total_bands as usize) * pixels;
    let sample_valid = |b: usize, px: usize| {
        data.get(b * pixels + px)
            .is_some_and(|v| NumericEligibility::NonNan.is_eligible_f64(*v))
    };
    let px_valid = |px: usize| BandValidityRule::Any.evaluate(bands, |b| sample_valid(b, px));
    let internal_mask = (mask_placement == MaskPlacement::InternalIfd).then(|| {
        (0..pixels)
            .map(|px| u8::from(px_valid(px)))
            .collect::<Vec<u8>>()
    });
    let overview_validity = OverviewValidity::collect(
        (width, height),
        options,
        usize::from(total_bands),
        |b, px| b == bands || sample_valid(b, px),
    );
    let placement = affine
        .map(GeoTiffPlacement::from_affine)
        .unwrap_or_else(|| GeoTiffPlacement::for_spec(&plan.spec));
    let is_mask = |i: usize| mask_placement == MaskPlacement::AlphaBand && i >= bands * pixels;
    write_geotiff_placed_with_options_and_mask(
        &plan,
        placement,
        options,
        overview_validity,
        internal_mask,
        |buf| {
            write_typed_sample_stream(
                buf,
                TypedSampleStreamConfig {
                    total_samples,
                    kind,
                    mask: return_mask,
                    nodata_fill: nodata.into(),
                    source: SampleSource::Gridded,
                },
                |i| i / pixels,
                is_mask,
                |i| if px_valid(i % pixels) { 255.0 } else { 0.0 },
                |i| {
                    if is_mask(i) {
                        let px = i - bands * pixels;
                        if px_valid(px) { 255.0 } else { 0.0 }
                    } else {
                        let v = data.get(i).copied().unwrap_or(f64::NAN);
                        if v.is_nan() { nodata.unwrap_or(v) } else { v }
                    }
                },
                |_, v| v,
            );
        },
    )
}

/// Single-pass CHW `f32` encoder directly into `kind` with [`GeoTiffWriteOptions`], avoiding an
/// intermediate uncompressed `f32` strip round-trip.
///
/// Unavailable Zstd falls back to Deflate, then to uncompressed. To require the
/// requested codec, call [`GeoTiffWriteOptions::require_compression`] first.
pub fn write_geotiff_typed_f32_chw_with_options(
    raw_f32_chw: &[u8],
    kind: cogzilla_raster::SampleType,
    alpha_mask: Option<&[f32]>,
    nodata_fill: Option<f64>,
    prepare: impl Fn(f64) -> f64,
    mut grid: GeoTiffGridSpec,
) -> Bytes {
    grid.options = downgrade_unsupported_compression(grid.options);
    #[allow(clippy::expect_used)]
    // documented panicking convenience wrapper; see try_write_geotiff_typed_f32_chw_affine_with_options
    try_write_geotiff_typed_f32_chw_placed_with_options(
        raw_f32_chw,
        kind,
        alpha_mask,
        nodata_fill,
        prepare,
        grid,
        None,
    )
    .expect("geotiff compression")
}

/// Fallible variant of [`write_geotiff_typed_f32_chw_with_options`] that georeferences the output
/// with an explicit 6-parameter affine `[a, b, c, d, e, f]` (`ModelPixelScaleTag` +
/// `ModelTiepointTag` when strictly north-up, `ModelTransformationTag` for rotated, sheared, or
/// south-up grids), preserving internal 1-bit transparency mask IFDs and overview downsampling.
///
/// Returns an error instead of panicking on invalid [`GeoTiffWriteOptions`] (e.g. a non-multiple-of-16
/// `tile_size`).
pub fn try_write_geotiff_typed_f32_chw_affine_with_options(
    raw_f32_chw: &[u8],
    kind: cogzilla_raster::SampleType,
    alpha_mask: Option<&[f32]>,
    nodata_fill: Option<f64>,
    prepare: impl Fn(f64) -> f64,
    grid: GeoTiffGridSpec,
    affine: [f64; 6],
) -> Result<Bytes, cogzilla_codec::CodecError> {
    try_write_geotiff_typed_f32_chw_placed_with_options(
        raw_f32_chw,
        kind,
        alpha_mask,
        nodata_fill,
        prepare,
        grid,
        Some(GeoTiffPlacement::from_affine(affine)),
    )
}

fn try_write_geotiff_typed_f32_chw_placed_with_options(
    raw_f32_chw: &[u8],
    kind: cogzilla_raster::SampleType,
    alpha_mask: Option<&[f32]>,
    nodata_fill: Option<f64>,
    prepare: impl Fn(f64) -> f64,
    grid: GeoTiffGridSpec,
    placement_override: Option<GeoTiffPlacement>,
) -> Result<Bytes, cogzilla_codec::CodecError> {
    let GeoTiffGridSpec {
        width,
        height,
        bbox,
        epsg,
        return_mask,
        options,
    } = grid;
    let width = width.max(1);
    let height = height.max(1);
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| {
            cogzilla_codec::CodecError::Unsupported(format!(
                "geotiff pixel count overflows usize (width={width}, height={height})"
            ))
        })?;
    let plane_bytes = pixels.checked_mul(4).ok_or_else(|| {
        cogzilla_codec::CodecError::Unsupported(format!(
            "geotiff f32 plane byte count overflows usize (width={width}, height={height})"
        ))
    })?;
    let raw_bands = if raw_f32_chw.len() >= plane_bytes {
        raw_f32_chw.len() / plane_bytes
    } else {
        1
    };
    let data_spp = u16::try_from(raw_bands).map_err(|_| cogzilla_codec::CodecError::Unsupported(format!(
        "geotiff band count ({raw_bands}, return_mask={return_mask}) exceeds TIFF u16 SamplesPerPixel limit"
    )))?;
    let encoding = OutputEncoding::typed(data_spp, kind, return_mask, nodata_fill);
    let mask_placement = encoding.placement;
    let data_spp_us = usize::from(data_spp);
    let spp_us = usize::from(encoding.out_bands);
    let nodata_fill = encoding.fill;
    let plan = encoding.plan(width, height, GeoTiffLayout::Chunky, bbox, epsg);
    let alpha_plane = alpha_mask.filter(|a| a.len() >= pixels);
    let total_samples = spp_us * pixels;
    let plane_bytes = pixels * 4;
    let read_chw_f32 = |band: usize, px: usize| -> f64 {
        let off = band * plane_bytes + px * 4;
        if off + 4 <= raw_f32_chw.len() {
            f64::from(f32::from_le_bytes([
                raw_f32_chw[off],
                raw_f32_chw[off + 1],
                raw_f32_chw[off + 2],
                raw_f32_chw[off + 3],
            ]))
        } else {
            f64::NAN
        }
    };
    let opacity = alpha_plane.map_or(Opacity::Opaque, Opacity::F32);
    let read_px_mask = |px: usize| -> f64 {
        if opacity.is_positive(px)
            && BandValidityRule::Any.evaluate(data_spp_us, |b| {
                NumericEligibility::Finite.is_eligible_f64(read_chw_f32(b, px))
            })
        {
            f64::from(opacity.as_f32(px).min(255.0))
        } else {
            0.0
        }
    };
    let internal_mask = (mask_placement == MaskPlacement::InternalIfd).then(|| {
        (0..pixels)
            .map(|px| u8::from(cogzilla_raster::is_valid_mask_sample(read_px_mask(px))))
            .collect::<Vec<u8>>()
    });
    let overview_validity = OverviewValidity::collect((width, height), options, spp_us, |b, px| {
        b == data_spp_us
            || (opacity.is_positive(px)
                && NumericEligibility::Finite.is_eligible_f64(read_chw_f32(b, px)))
    });
    let placement = placement_override.unwrap_or_else(|| GeoTiffPlacement::for_spec(&plan.spec));
    let is_mask = |i: usize| mask_placement.is_alpha_sample(i % spp_us, spp_us);
    try_write_geotiff_placed_with_options_and_mask_inner(
        &plan,
        placement,
        options,
        overview_validity,
        internal_mask,
        PayloadLengthPolicy::PadOrTruncate,
        |buf| {
            write_typed_sample_stream(
                buf,
                TypedSampleStreamConfig {
                    total_samples,
                    kind,
                    mask: return_mask,
                    nodata_fill: nodata_fill.into(),
                    source: if alpha_plane.is_some() {
                        SampleSource::ChwAlphaMask
                    } else {
                        SampleSource::ChwBinaryMask
                    },
                },
                |i| i % spp_us,
                is_mask,
                |i| read_px_mask(i / spp_us),
                |i| {
                    let px = i / spp_us;
                    let band = i % spp_us;
                    if mask_placement.is_alpha_sample(band, spp_us) {
                        read_px_mask(px)
                    } else {
                        read_chw_f32(band, px)
                    }
                },
                |_, v| prepare(v),
            );
        },
    )
}

/// Encode an RGBA buffer as a spec-compliant uncompressed Classic GeoTIFF (`EPSG:3857` or `EPSG:4326`).
pub fn encode_geotiff_rgba(
    width: u32,
    height: u32,
    rgba: &[u8],
    bbox: [f64; 4],
    epsg: u16,
    return_mask: bool,
) -> Bytes {
    encode_geotiff_rgba_with_options(
        width,
        height,
        rgba,
        bbox,
        epsg,
        return_mask,
        GeoTiffWriteOptions::default(),
    )
}

/// Like [`encode_geotiff_rgba`], supporting [`GeoTiffWriteOptions`] and unclamped dimensions.
///
/// Unavailable Zstd falls back to Deflate, then to uncompressed. To require the
/// requested codec, call [`GeoTiffWriteOptions::require_compression`] first.
pub fn encode_geotiff_rgba_with_options(
    width: u32,
    height: u32,
    rgba: &[u8],
    bbox: [f64; 4],
    epsg: u16,
    return_mask: bool,
    options: GeoTiffWriteOptions,
) -> Bytes {
    let width = width.max(1);
    let height = height.max(1);
    let Some(n_px) = (width as usize).checked_mul(height as usize) else {
        panic!("geotiff rgba pixel count overflows usize (width={width}, height={height})");
    };
    let mut has_opaque = false;
    let mut all_gray = true;
    for px in rgba.chunks_exact(4).take(n_px) {
        if px[3] > 0 {
            has_opaque = true;
            if px[0] != px[1] || px[1] != px[2] {
                all_gray = false;
                break;
            }
        }
    }
    let is_gray = has_opaque && all_gray;
    let spp: u16 = if is_gray {
        if return_mask { 2 } else { 1 }
    } else if return_mask {
        4
    } else {
        3
    };
    let spec = GeoTiffSpec {
        width,
        height,
        bands: spp,
        sample: GeoTiffSample::U8,
        // 8-bit unsigned is the TIFF default, and GDAL's own byte GeoTIFFs carry no SampleFormat.
        sample_format_tag: false,
        layout: GeoTiffLayout::Chunky,
        photometric: if is_gray {
            GeoTiffPhotometric::MinIsBlack
        } else {
            GeoTiffPhotometric::Rgb
        },
        extra_samples: if return_mask { &[2] } else { &[] }, // UnassociatedAlpha
        nodata: None,
        bbox,
        epsg,
    };
    let overview_validity =
        OverviewValidity::collect((width, height), options, usize::from(spp), |_, px| {
            return_mask || rgba.get(px * 4 + 3).is_some_and(|&a| a > 0)
        });
    write_geotiff_placed_with_options_and_mask(
        &TiffValidityPlan::declared(&spec),
        GeoTiffPlacement::for_spec(&spec),
        options,
        overview_validity,
        None,
        |buf| {
            if is_gray {
                if return_mask {
                    for px in rgba.chunks_exact(4).take(n_px) {
                        buf.put_u8(px[0]);
                        buf.put_u8(px[3]);
                    }
                } else {
                    for px in rgba.chunks_exact(4).take(n_px) {
                        buf.put_u8(px[0]);
                    }
                }
            } else if return_mask {
                let take = (n_px * 4).min(rgba.len());
                buf.put_slice(&rgba[..take]);
            } else {
                for px in rgba.chunks_exact(4).take(n_px) {
                    buf.put_u8(px[0]);
                    buf.put_u8(px[1]);
                    buf.put_u8(px[2]);
                }
            }
        },
    )
}

/// Encode a CHW `f32` little-endian buffer as a spec-compliant uncompressed Classic IEEE Float32
/// GeoTIFF. With `return_mask`, writes a 1-bit internal dataset mask. Otherwise
/// declares `GDAL_NODATA="nan"`. Per-band NaNs remain in the floating-point payload.
pub fn encode_geotiff_f32(
    width: u32,
    height: u32,
    raw_f32_chw: &[u8],
    bbox: [f64; 4],
    epsg: u16,
    return_mask: bool,
) -> Bytes {
    encode_geotiff_f32_with_options(
        width,
        height,
        raw_f32_chw,
        bbox,
        epsg,
        return_mask,
        GeoTiffWriteOptions::default(),
    )
}

/// Like [`encode_geotiff_f32`] with [`GeoTiffWriteOptions`] and unclamped dimensions.
///
/// Unavailable Zstd falls back to Deflate, then to uncompressed. To require the
/// requested codec, call [`GeoTiffWriteOptions::require_compression`] first.
pub fn encode_geotiff_f32_with_options(
    width: u32,
    height: u32,
    raw_f32_chw: &[u8],
    bbox: [f64; 4],
    epsg: u16,
    return_mask: bool,
    options: GeoTiffWriteOptions,
) -> Bytes {
    encode_geotiff_f32_with_alpha_mask_options(
        raw_f32_chw,
        None,
        GeoTiffGridSpec {
            width,
            height,
            bbox,
            epsg,
            return_mask,
            options,
        },
    )
}

/// Like [`encode_geotiff_f32_with_options`], but when `alpha_mask` is `Some(alpha)` (values in
/// `0.0..=255.0`, length >= `width * height`), preserves continuous opacity separately from
/// dataset validity.
///
/// Unavailable Zstd falls back to Deflate, then to uncompressed. To require the
/// requested codec, call [`GeoTiffWriteOptions::require_compression`] first.
pub fn encode_geotiff_f32_with_alpha_mask_options(
    raw_f32_chw: &[u8],
    alpha_mask: Option<&[f32]>,
    grid: GeoTiffGridSpec,
) -> Bytes {
    let GeoTiffGridSpec {
        width,
        height,
        bbox,
        epsg,
        return_mask,
        options,
    } = grid;
    let width = width.max(1);
    let height = height.max(1);
    let Some(n_px) = (width as usize).checked_mul(height as usize) else {
        panic!("geotiff f32 pixel count overflows usize (width={width}, height={height})");
    };
    let Some(plane_bytes) = n_px.checked_mul(4) else {
        panic!("geotiff f32 plane byte count overflows usize (width={width}, height={height})");
    };
    let raw_bands = if raw_f32_chw.len() >= plane_bytes {
        raw_f32_chw.len() / plane_bytes
    } else {
        1
    };
    let opacity = alpha_mask
        .filter(|a| return_mask && a.len() >= n_px)
        .map_or(Opacity::Opaque, Opacity::F32);
    // The internal mask carries binary validity. Preserve an explicitly supplied
    // alpha plane deterministically (never data-dependently) for lossless retyping,
    // and never synthesize an extra float alpha band when no alpha plane was given.
    let continuous = matches!(opacity, Opacity::F32(_));
    let Ok(spp) = u16::try_from(raw_bands + usize::from(continuous)) else {
        panic!(
            "geotiff f32 band count ({raw_bands}, return_mask={return_mask}) exceeds TIFF u16 SamplesPerPixel limit"
        )
    };
    let mut extra = vec![0; raw_bands - 1];
    if continuous {
        extra.push(2);
    }
    let spec = GeoTiffSpec {
        width,
        height,
        bands: spp,
        sample: GeoTiffSample::F32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &extra,
        nodata: (!return_mask).then_some("nan"),
        bbox,
        epsg,
    };
    let plan = TiffValidityPlan::declared(&spec);
    let samples = raw_f32_chw.as_chunks::<4>().0;
    let read = |b: usize, px: usize| {
        samples
            .get(b * n_px + px)
            .copied()
            .unwrap_or(f32::NAN.to_le_bytes())
    };
    let mask = return_mask.then(|| {
        (0..n_px)
            .map(|px| {
                u8::from(
                    opacity.is_positive(px)
                        && BandValidityRule::Any.evaluate(raw_bands, |b| {
                            NumericEligibility::Finite
                                .is_eligible_f32(f32::from_le_bytes(read(b, px)))
                        }),
                )
            })
            .collect::<Vec<_>>()
    });
    write_geotiff_placed_with_options_and_mask(
        &plan,
        GeoTiffPlacement::for_spec(&spec),
        options,
        OverviewValidity::default(),
        mask,
        |buf| {
            if spp == 1 {
                let take = plane_bytes.min(samples.len() * 4);
                buf.put_slice(&raw_f32_chw[..take]);
                for _ in take / 4..n_px {
                    buf.put_f32_le(f32::NAN);
                }
            } else {
                for px in 0..n_px {
                    for b in 0..raw_bands {
                        buf.put_slice(&read(b, px));
                    }
                    if continuous {
                        buf.put_f32_le(if opacity.is_positive(px) {
                            opacity.as_f32(px).min(255.0)
                        } else {
                            0.0
                        });
                    }
                }
            }
        },
    )
}

/// C-order inputs borrow the payload. Fortran order varies the band first,
/// then row, then column. Transpose whole samples before splitting off alpha.
fn npy_planar<'a>(
    hdr: &cogzilla_raster::NpyHeader<'_>,
    data: &'a [u8],
    bw: usize,
) -> Option<(usize, usize, usize, std::borrow::Cow<'a, [u8]>)> {
    let (bands, h, w) = match hdr.shape[..] {
        [h, w] => (1, h, w),
        [bands, h, w] => (bands, h, w),
        _ => return None,
    };
    if data.is_empty() || data.len() != bands.checked_mul(h)?.checked_mul(w)?.checked_mul(bw)? {
        return None;
    }
    let body = if hdr.fortran_order {
        let mut out = Vec::with_capacity(data.len());
        for b in 0..bands {
            for y in 0..h {
                for x in 0..w {
                    let off = ((x * h + y) * bands + b) * bw;
                    out.extend_from_slice(&data[off..off + bw]);
                }
            }
        }
        std::borrow::Cow::Owned(out)
    } else {
        std::borrow::Cow::Borrowed(data)
    };
    Some((bands, h, w, body))
}

/// Encode a CHW `.npy` payload (any of the 10 numeric NumPy dtypes including `|u8`/`<u8`/`<i8`)
/// as a GeoTIFF using [`GeoTiffWriteOptions`], automatically upgrading to BigTIFF past 4 GiB.
///
/// Unavailable Zstd falls back to Deflate, then to uncompressed. To require the
/// requested codec, call [`GeoTiffWriteOptions::require_compression`] first.
pub fn encode_geotiff_from_npy_with_options(
    npy: &[u8],
    bounds: [f64; 4],
    epsg: u16,
    mask: bool,
    options: GeoTiffWriteOptions,
) -> Option<Bytes> {
    encode_geotiff_from_npy_with_nodata_and_options(npy, bounds, epsg, mask, None, options)
}

/// Like [`encode_geotiff_from_npy_with_options`], preserving an explicit `GDAL_NODATA` string
/// (including exact 64-bit integer sentinels `> 2^53`) when `mask` is `false`.
///
/// Unavailable Zstd falls back to Deflate, then to uncompressed. To require the
/// requested codec, call [`GeoTiffWriteOptions::require_compression`] first.
pub fn encode_geotiff_from_npy_with_nodata_and_options(
    npy: &[u8],
    bounds: [f64; 4],
    epsg: u16,
    mask: bool,
    nodata: Option<&str>,
    options: GeoTiffWriteOptions,
) -> Option<Bytes> {
    let hdr = cogzilla_raster::parse_npy_header(npy)?;
    let data = npy.get(hdr.data_offset..)?;
    let sample = match hdr.descr {
        "|u1" | "<u1" | ">u1" | "|b1" => GeoTiffSample::U8,
        "|i1" | "<i1" | ">i1" => GeoTiffSample::I8,
        "<u2" => GeoTiffSample::U16,
        "<i2" => GeoTiffSample::I16,
        "<u4" => GeoTiffSample::U32,
        "<i4" => GeoTiffSample::I32,
        "|u8" | "<u8" => GeoTiffSample::U64,
        "|i8" | "<i8" => GeoTiffSample::I64,
        "<f4" => GeoTiffSample::F32,
        "<f8" => GeoTiffSample::F64,
        _ => return None,
    };
    let (bands, height, width, data) = npy_planar(&hdr, data, sample.byte_width())?;
    let strip = width * height * sample.byte_width();
    let has_mask_plane = mask && bands > 1;
    let data_bands = bands - usize::from(has_mask_plane);
    let encoding = OutputEncoding::npy(
        u16::try_from(data_bands).ok()?,
        sample,
        has_mask_plane,
        nodata.filter(|_| !mask),
    );
    let plan = encoding.plan(
        u32::try_from(width).ok()?,
        u32::try_from(height).ok()?,
        GeoTiffLayout::Planar,
        bounds,
        epsg,
    );
    let out_bands = usize::from(encoding.out_bands);
    let mask_placement = encoding.placement;
    let internal_mask = (mask_placement == MaskPlacement::InternalIfd).then(|| {
        let mask_plane = &data[(bands - 1) * strip..bands * strip];
        let bw = sample.byte_width();
        mask_plane
            .chunks_exact(bw)
            .map(|c| {
                let valid = match sample {
                    GeoTiffSample::U8 => c[0] != 0,
                    GeoTiffSample::I8 => (c[0] as i8) > 0,
                    GeoTiffSample::U16 => u16::from_le_bytes([c[0], c[1]]) != 0,
                    GeoTiffSample::I16 => i16::from_le_bytes([c[0], c[1]]) > 0,
                    GeoTiffSample::U32 => u32::from_le_bytes([c[0], c[1], c[2], c[3]]) != 0,
                    GeoTiffSample::I32 => i32::from_le_bytes([c[0], c[1], c[2], c[3]]) > 0,
                    GeoTiffSample::U64 => {
                        u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) != 0
                    }
                    GeoTiffSample::I64 => {
                        i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) > 0
                    }
                    GeoTiffSample::F32 => {
                        cogzilla_raster::is_valid_mask_sample(f64::from(f32::from_le_bytes([
                            c[0], c[1], c[2], c[3],
                        ])))
                    }
                    GeoTiffSample::F64 => {
                        cogzilla_raster::is_valid_mask_sample(f64::from_le_bytes([
                            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                        ]))
                    }
                };
                u8::from(valid)
            })
            .collect::<Vec<u8>>()
    });
    let effective = downgrade_unsupported_compression(options);
    try_write_geotiff_placed_with_options_and_mask(
        &plan,
        GeoTiffPlacement::for_spec(&plan.spec),
        effective,
        OverviewValidity::default(),
        internal_mask,
        |out| {
            out.extend_from_slice(&data[..out_bands * strip]);
        },
    )
    .ok()
}

/// Encode a CHW `f32` `.npy` array whose last plane is a continuous `0..=255` alpha mask
/// (as produced by `wrap_raw_f32_as_npy_with_alpha_mask` when `return_mask == true`) into a
/// Float32 GeoTIFF preserving that continuous mask band.
pub fn encode_geotiff_from_f32_npy(
    npy: &[u8],
    bbox: [f64; 4],
    epsg: u16,
    return_mask: bool,
) -> Option<Bytes> {
    encode_geotiff_from_f32_npy_with_options(
        npy,
        bbox,
        epsg,
        return_mask,
        GeoTiffWriteOptions::default(),
    )
}

///
/// Unavailable Zstd falls back to Deflate, then to uncompressed. To require the
/// requested codec, call [`GeoTiffWriteOptions::require_compression`] first.
pub fn encode_geotiff_from_f32_npy_with_options(
    npy: &[u8],
    bbox: [f64; 4],
    epsg: u16,
    return_mask: bool,
    options: GeoTiffWriteOptions,
) -> Option<Bytes> {
    let hdr = cogzilla_raster::parse_npy_header(npy)?;
    if hdr.descr != "<f4" {
        return None;
    }
    let (planes, height, width, body) = npy_planar(&hdr, npy.get(hdr.data_offset..)?, 4)?;
    let n_px = height * width;
    let w = u32::try_from(width).ok()?;
    let h = u32::try_from(height).ok()?;
    u16::try_from(planes).ok()?;
    if return_mask && planes >= 2 {
        let data_bytes = (planes - 1).checked_mul(n_px)?.checked_mul(4)?;
        let raw_data = &body[..data_bytes];
        let alpha_plane: Vec<f32> = body[data_bytes..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Some(encode_geotiff_f32_with_alpha_mask_options(
            raw_data,
            Some(&alpha_plane),
            GeoTiffGridSpec {
                width: w,
                height: h,
                bbox,
                epsg,
                return_mask: true,
                options,
            },
        ))
    } else {
        Some(encode_geotiff_f32_with_options(
            w,
            h,
            &body,
            bbox,
            epsg,
            return_mask,
            options,
        ))
    }
}

#[cfg(test)]
mod golden_tests;

#[cfg(test)]
mod writer_tests;

#[cfg(test)]
mod retype_tests;

#[cfg(test)]
mod cog_compressed_tests;

#[cfg(test)]
mod compression_feature_tests;
