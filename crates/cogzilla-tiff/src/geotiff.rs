//! The GeoTIFF / Cloud Optimized GeoTIFF (COG) writer behind every `.tif` response.
//!
//! Unparameterized requests default to [`GeoTiffWriteOptions::default`], writing an uncompressed,
//! single-strip Classic TIFF (`II*\0`) via a zero-scratch direct `BytesMut` path. With
//! [`GeoTiffWriteOptions`], the same [`GeoTiffSpec`] / `IfdBuilder` pipeline emits DEFLATE
//! (`Compression = 8`, RFC 1950 zlib) or ZSTD (`Compression = 50000`) with SIMD forward
//! Predictors 2 & 3, tiled COG layouts (e.g. `256×256` / `512×512`) with edge padding and
//! optional `2×` downsampled overview IFDs, and automatic BigTIFF (`43`) upgrade past 4 GiB.

use std::cell::RefCell;

use bytes::{BufMut, Bytes, BytesMut};

use crate::tags::{
    TAG_BITS_PER_SAMPLE, TAG_COMPRESSION, TAG_EXTRA_SAMPLES, TAG_GDAL_NODATA,
    TAG_GEO_KEY_DIRECTORY, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH, TAG_MODEL_PIXEL_SCALE,
    TAG_MODEL_TIEPOINT, TAG_MODEL_TRANSFORMATION, TAG_NEW_SUBFILE_TYPE, TAG_PHOTOMETRIC,
    TAG_PLANAR_CONFIG, TAG_PREDICTOR, TAG_ROWS_PER_STRIP, TAG_SAMPLE_FORMAT,
    TAG_SAMPLES_PER_PIXEL, TAG_STRIP_BYTE_COUNTS, TAG_STRIP_OFFSETS, TAG_TILE_BYTE_COUNTS,
    TAG_TILE_LENGTH, TAG_TILE_OFFSETS, TAG_TILE_WIDTH, TYPE_ASCII, TYPE_DOUBLE, TYPE_LONG,
    TYPE_LONG8, TYPE_SHORT,
};
use crate::{Compression, Predictor};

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

/// Options controlling compression, predictor, tiling, overviews, and BigTIFF output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeoTiffWriteOptions {
    /// TIFF `Compression` tag (259): the writer supports [`Compression::None`],
    /// [`Compression::Deflate`], and [`Compression::Zstd`].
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
    /// True when the options request the legacy uncompressed Classic single-strip fast path.
    #[inline]
    pub const fn is_uncompressed_strip(self) -> bool {
        matches!(self.compression, Compression::None)
            && self.tile_size.is_none()
            && matches!(self.bigtiff, BigTiffMode::Auto)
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
    /// `ProjectedCSTypeGeoKey` otherwise.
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

    /// Total pixel bytes as `u64` without 32-bit overflow.
    pub fn pixel_bytes_u64(&self) -> u64 {
        u64::from(self.width)
            * u64::from(self.height)
            * u64::from(self.bands)
            * (self.sample.byte_width() as u64)
    }

    fn pixel_size_and_corner(&self) -> ([f64; 2], [f64; 2]) {
        let is_geographic = cogzilla_raster::is_geographic_epsg(self.epsg);
        let bbox = self.bbox;
        let span_x = if is_geographic && bbox[2] < bbox[0] {
            (bbox[2] + 360.0) - bbox[0]
        } else {
            (bbox[2] - bbox[0]).abs()
        };
        let dx = (span_x / f64::from(self.width.max(1))).max(1e-12);
        let dy = ((bbox[3] - bbox[1]).abs() / f64::from(self.height.max(1))).max(1e-12);
        ([dx, dy], [bbox[0], bbox[3]])
    }
}

const fn tiff_type_size(ty: u16) -> u64 {
    match ty {
        TYPE_ASCII => 1,
        TYPE_SHORT => 2,
        TYPE_LONG => 4,
        TYPE_DOUBLE | TYPE_LONG8 => 8,
        _ => 0,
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
        let _ = tiff_type_size(ty);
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
    /// values, padded so the following section starts on an even word boundary).
    fn serialized_bytes(&self) -> usize {
        let header_bytes = if self.is_bigtiff {
            8 + 20 * self.entries.len() + 8
        } else {
            2 + 12 * self.entries.len() + 4
        };
        let inline_limit = self.inline_limit();
        let mut ool = 0usize;
        for e in &self.entries {
            match &e.data {
                TagData::Inline(..) => {}
                TagData::OutOfLine(bytes) => {
                    ool += bytes.len().next_multiple_of(2);
                }
                TagData::PatchSlots {
                    elem_bytes, count, ..
                } => {
                    let total = elem_bytes * count;
                    if total > inline_limit {
                        ool += total.next_multiple_of(2);
                    }
                }
            }
        }
        header_bytes + ool
    }

    /// Write this IFD and its out-of-line payload starting at `buf.len()`, returning patch
    /// coordinates for offsets, byte counts, and `next_ifd`.
    fn write_into(&self, buf: &mut BytesMut, next_ifd: u64) -> WrittenIfdPatches {
        let ifd_start = buf.len() as u64;
        let inline_limit = self.inline_limit();
        let entry_size = if self.is_bigtiff { 20usize } else { 12usize };
        let table_bytes = if self.is_bigtiff {
            8 + entry_size * self.entries.len() + 8
        } else {
            2 + entry_size * self.entries.len() + 4
        };
        let mut ool_cursor = ifd_start + table_bytes as u64;

        if self.is_bigtiff {
            buf.put_u64_le(self.entries.len() as u64);
        } else {
            buf.put_u16_le(self.entries.len() as u16);
        }

        let mut offsets_at = 0u64;
        let mut counts_at = 0u64;
        let mut patch_elem_bytes = if self.is_bigtiff { 8 } else { 4 };
        let mut patch_count = 0usize;

        for e in &self.entries {
            buf.put_u16_le(e.tag);
            buf.put_u16_le(e.ty);
            if self.is_bigtiff {
                buf.put_u64_le(e.count);
            } else {
                buf.put_u32_le(e.count as u32);
            }
            let val_field_at = buf.len() as u64;
            match &e.data {
                TagData::Inline(arr) => {
                    buf.put_slice(&arr[..inline_limit]);
                }
                TagData::OutOfLine(bytes) => {
                    if self.is_bigtiff {
                        buf.put_u64_le(ool_cursor);
                    } else {
                        buf.put_u32_le(ool_cursor as u32);
                    }
                    ool_cursor += bytes.len().next_multiple_of(2) as u64;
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
                        buf.extend_from_slice(&vec![0u8; inline_limit]);
                        val_field_at
                    } else {
                        let at = ool_cursor;
                        if self.is_bigtiff {
                            buf.put_u64_le(at);
                        } else {
                            buf.put_u32_le(at as u32);
                        }
                        ool_cursor += total.next_multiple_of(2) as u64;
                        at
                    };
                    match kind {
                        PatchKind::Offsets => offsets_at = target_at,
                        PatchKind::ByteCounts => counts_at = target_at,
                    }
                }
            }
        }

        if self.is_bigtiff {
            buf.put_u64_le(next_ifd);
        } else {
            buf.put_u32_le(next_ifd as u32);
        }

        // Write out-of-line tag payloads (word-aligned).
        for e in &self.entries {
            match &e.data {
                TagData::Inline(..) => {}
                TagData::OutOfLine(bytes) => {
                    buf.put_slice(bytes);
                    if bytes.len() % 2 != 0 {
                        buf.put_u8(0);
                    }
                }
                TagData::PatchSlots {
                    elem_bytes, count, ..
                } => {
                    let total = elem_bytes * count;
                    if total > inline_limit {
                        let padded = total.next_multiple_of(2);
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
    values: &[u64],
) -> Result<(), cogzilla_codec::CodecError> {
    let start = at as usize;
    for (idx, &v) in values.iter().enumerate() {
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

/// Build the `GeoKeyDirectory` `[u16; 16]` for `epsg`.
fn build_geokey_directory(epsg: u16) -> [u16; 16] {
    let is_geographic = cogzilla_raster::is_geographic_epsg(epsg);
    let (model_type, crs_key): (u16, u16) = if is_geographic {
        (2, 2048) // ModelTypeGeographic, GeographicTypeGeoKey
    } else {
        (1, 3072) // ModelTypeProjected, ProjectedCSTypeGeoKey
    };
    [
        1, 1, 0, 3, // version 1.1.0, 3 keys
        1024, 0, 1, model_type, // GTModelTypeGeoKey
        1025, 0, 1, 1, // GTRasterTypeGeoKey = PixelIsArea
        crs_key, 0, 1, epsg, // EPSG code
    ]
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
    b.push_short(TAG_PHOTOMETRIC, spec.photometric as u16);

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
                b.push_doubles(TAG_MODEL_TIEPOINT, &[0.0, 0.0, 0.0, corner[0], corner[1], 0.0]);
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
        b.push_shorts(TAG_GEO_KEY_DIRECTORY, &build_geokey_directory(spec.epsg));
        if let Some(nodata) = spec.nodata {
            b.push_ascii(TAG_GDAL_NODATA, nodata);
        }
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

/// Downsample a `src_w × src_h` per-pixel validity mask (`0` = invalid, non-zero = valid) by 2×:
/// an overview pixel is valid iff any of its contributing 2×2 source pixels is valid.
fn downsample_2x_mask(src: &[u8], src_w: usize, src_h: usize) -> Vec<u8> {
    let dst_w = src_w.div_ceil(2).max(1);
    let dst_h = src_h.div_ceil(2).max(1);
    let mut dst = vec![0u8; dst_w * dst_h];
    for dy in 0..dst_h {
        let sy0 = dy * 2;
        let sy1 = (sy0 + 1).min(src_h - 1);
        for dx in 0..dst_w {
            let sx0 = dx * 2;
            let sx1 = (sx0 + 1).min(src_w - 1);
            let any_valid = src[sy0 * src_w + sx0] != 0
                || src[sy0 * src_w + sx1] != 0
                || src[sy1 * src_w + sx0] != 0
                || src[sy1 * src_w + sx1] != 0;
            dst[dy * dst_w + dx] = u8::from(any_valid);
        }
    }
    dst
}

/// Compress (without predictor) and append a packed 1-bit mask strip or tile into `out_buf`.
fn encode_and_append_mask_chunk(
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

    let offset = out_buf.len() as u64;
    match options.compression {
        Compression::None => {
            out_buf.put_slice(tile_buf);
            Ok((offset, tile_buf.len() as u64))
        }
        Compression::Deflate => {
            cogzilla_codec::compress_zlib_into(tile_buf, comp_scratch)?;
            out_buf.put_slice(comp_scratch);
            Ok((offset, comp_scratch.len() as u64))
        }
        Compression::Zstd => {
            cogzilla_codec::compress_zstd_into(tile_buf, options.zstd_level, comp_scratch)?;
            out_buf.put_slice(comp_scratch);
            Ok((offset, comp_scratch.len() as u64))
        }
        other => Err(cogzilla_codec::CodecError::Unsupported(format!(
            "GeoTIFF writer does not support compression {other:?}"
        ))),
    }
}

/// Sample pad bytes (up to 8 bytes) for right/bottom partial-tile padding.
fn nodata_pad_sample(spec: &GeoTiffSpec<'_>) -> [u8; 8] {
    let Some(nd) = spec.nodata else {
        return [0u8; 8];
    };
    let trimmed = nd.trim();
    if trimmed.eq_ignore_ascii_case("nan") {
        return match spec.sample {
            GeoTiffSample::F32 => {
                let b = f32::NAN.to_le_bytes();
                [b[0], b[1], b[2], b[3], 0, 0, 0, 0]
            }
            GeoTiffSample::F64 => f64::NAN.to_le_bytes(),
            _ => [0u8; 8],
        };
    }
    let mut out = [0u8; 8];
    match spec.sample {
        GeoTiffSample::U8 => {
            if let Ok(v) = trimmed.parse::<u8>() {
                out[0] = v;
            }
        }
        GeoTiffSample::I8 => {
            if let Ok(v) = trimmed.parse::<i8>() {
                out[0] = v as u8;
            }
        }
        GeoTiffSample::U16 => {
            if let Ok(v) = trimmed.parse::<u16>() {
                out[..2].copy_from_slice(&v.to_le_bytes());
            }
        }
        GeoTiffSample::I16 => {
            if let Ok(v) = trimmed.parse::<i16>() {
                out[..2].copy_from_slice(&v.to_le_bytes());
            }
        }
        GeoTiffSample::U32 => {
            if let Ok(v) = trimmed.parse::<u32>() {
                out[..4].copy_from_slice(&v.to_le_bytes());
            }
        }
        GeoTiffSample::I32 => {
            if let Ok(v) = trimmed.parse::<i32>() {
                out[..4].copy_from_slice(&v.to_le_bytes());
            }
        }
        GeoTiffSample::U64 => {
            if let Ok(v) = trimmed.parse::<u64>() {
                out.copy_from_slice(&v.to_le_bytes());
            }
        }
        GeoTiffSample::I64 => {
            if let Ok(v) = trimmed.parse::<i64>() {
                out.copy_from_slice(&v.to_le_bytes());
            }
        }
        GeoTiffSample::F32 => {
            if let Ok(v) = trimmed.parse::<f32>() {
                out[..4].copy_from_slice(&v.to_le_bytes());
            }
        }
        GeoTiffSample::F64 => {
            if let Ok(v) = trimmed.parse::<f64>() {
                out.copy_from_slice(&v.to_le_bytes());
            }
        }
    }
    out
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

/// Downgrade `Compression::Zstd` to `Compression::Deflate` when `c-codecs` is
/// disabled (or on `wasm32`), so legacy infallible `Bytes`-returning wrappers never panic.
#[inline]
fn downgrade_unsupported_compression(options: GeoTiffWriteOptions) -> GeoTiffWriteOptions {
    #[cfg(not(all(feature = "c-codecs", not(target_arch = "wasm32"))))]
    if options.compression == Compression::Zstd {
        let mut downgraded = options;
        downgraded.compression = Compression::Deflate;
        return downgraded;
    }
    options
}

/// Write an uncompressed Classic GeoTIFF described by `spec` (preserves legacy byte-exact default).
pub fn write_geotiff(
    spec: &GeoTiffSpec<'_>,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Bytes {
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
/// `Compression::Zstd` is requested without the `c-codecs` feature (or on `wasm32`), or when
/// `options.tile_size` is `Some(ts)` with `ts == 0` or `ts % 16 != 0` (TIFF 6.0 §15).
pub fn try_write_geotiff_with_options(
    spec: &GeoTiffSpec<'_>,
    options: GeoTiffWriteOptions,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Result<Bytes, cogzilla_codec::CodecError> {
    let (pixel_size, corner) = spec.pixel_size_and_corner();
    try_write_geotiff_placed_with_options(
        spec,
        GeoTiffPlacement::ScaleTiepoint { pixel_size, corner },
        options,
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
    try_write_geotiff_placed_with_options(
        spec,
        GeoTiffPlacement::from_affine(affine),
        options,
        write_pixels,
    )
}

/// Write a GeoTIFF described by `spec` and `options`, taking pixel bytes from `write_pixels`
/// (in `spec.layout` order, exact length `spec.pixel_bytes()`).
///
/// On builds without `c-codecs` (or on `wasm32`), `Compression::Zstd` safely downgrades
/// to `Compression::Deflate`. Use [`try_write_geotiff_with_options`] to receive an
/// explicit `CodecError::Unsupported` instead.
pub fn write_geotiff_with_options(
    spec: &GeoTiffSpec<'_>,
    options: GeoTiffWriteOptions,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Bytes {
    let (pixel_size, corner) = spec.pixel_size_and_corner();
    write_geotiff_placed_with_options(
        spec,
        GeoTiffPlacement::ScaleTiepoint { pixel_size, corner },
        options,
        write_pixels,
    )
}

fn should_use_bigtiff(
    spec: &GeoTiffSpec<'_>,
    options: GeoTiffWriteOptions,
    ifd_bytes: u64,
) -> bool {
    if options.bigtiff == BigTiffMode::Force {
        return true;
    }
    let pixel_u64 = spec.pixel_bytes_u64();
    let padded_u64 = if let Some(ts) = options.tile_size {
        let ts = ts.max(1);
        let tw = u64::from(spec.width.div_ceil(ts)) * u64::from(ts);
        let th = u64::from(spec.height.div_ceil(ts)) * u64::from(ts);
        tw * th * u64::from(spec.bands) * (spec.sample.byte_width() as u64)
    } else {
        pixel_u64
    };
    let worst_case = 16 + ifd_bytes + padded_u64.saturating_add(padded_u64 / 100);
    worst_case >= (u32::MAX as u64) - 65_536
}

/// Write a GeoTIFF using explicit [`GeoTiffPlacement`] georeferencing and [`GeoTiffWriteOptions`],
/// downgrading `Zstd` to `Deflate` when `c-codecs` is unavailable.
fn write_geotiff_placed_with_options(
    spec: &GeoTiffSpec<'_>,
    placement: GeoTiffPlacement,
    options: GeoTiffWriteOptions,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Bytes {
    write_geotiff_placed_with_options_and_mask(spec, placement, options, None, None, write_pixels)
}

/// How internal GeoTIFF write helpers handle pixel callbacks whose byte count differs from
/// `spec.pixel_bytes()`: fallible `try_write_*` entry points enforce exact length (`Strict`),
/// while legacy infallible `write_*` / `encode_*` wrappers preserve zero-fill/truncation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PayloadLengthPolicy {
    Strict,
    PadOrTruncate,
}

/// Like [`write_geotiff_placed_with_options`], accepting an optional per-sample validity mask
/// (`1` = valid, `0` = nodata/fill, in `spec.layout` sample order) for overview downsampling and
/// an optional per-pixel validity mask (`w * h`, `0` = invalid, non-zero = valid) written as a
/// TIFF 6.0 §14 internal 1-bit transparency mask IFD (`NewSubfileType = 4` / `5`, `Photometric = 4`).
fn write_geotiff_placed_with_options_and_mask(
    spec: &GeoTiffSpec<'_>,
    placement: GeoTiffPlacement,
    options: GeoTiffWriteOptions,
    overview_validity: Option<Vec<u8>>,
    internal_mask: Option<Vec<u8>>,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Bytes {
    let effective = downgrade_unsupported_compression(options);
    #[allow(clippy::expect_used)] // documented panicking convenience wrapper; see try_write_geotiff_with_options
    try_write_geotiff_placed_with_options_and_mask_inner(
        spec,
        placement,
        effective,
        overview_validity,
        internal_mask,
        PayloadLengthPolicy::PadOrTruncate,
        write_pixels,
    )
    .expect("geotiff compression")
}

/// Fallible GeoTIFF writer using explicit [`GeoTiffPlacement`] georeferencing and [`GeoTiffWriteOptions`].
fn try_write_geotiff_placed_with_options(
    spec: &GeoTiffSpec<'_>,
    placement: GeoTiffPlacement,
    options: GeoTiffWriteOptions,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Result<Bytes, cogzilla_codec::CodecError> {
    try_write_geotiff_placed_with_options_and_mask(spec, placement, options, None, None, write_pixels)
}

/// Expand a per-pixel (`w * h`) validity mask into `spec.layout` sample order (`w * h * bands`)
/// for overview downsampling when an internal transparency mask IFD is attached.
fn expand_pixel_mask_to_samples(mask_px: &[u8], bands: usize, planar: bool) -> Vec<u8> {
    let pixels = mask_px.len();
    let mut out = Vec::with_capacity(pixels * bands);
    if planar {
        for _ in 0..bands {
            out.extend(mask_px.iter().map(|&v| u8::from(v != 0)));
        }
    } else {
        for &v in mask_px {
            let ok = u8::from(v != 0);
            for _ in 0..bands {
                out.push(ok);
            }
        }
    }
    out
}

/// Fallible GeoTIFF writer with an optional per-sample validity mask (`1` = valid, `0` = invalid)
/// used when building `2×` downsampled overview IFDs, and an optional per-pixel validity mask
/// emitted as a TIFF 6.0 §14 internal 1-bit transparency mask IFD (`NewSubfileType = 4` / `5`).
fn try_write_geotiff_placed_with_options_and_mask(
    spec: &GeoTiffSpec<'_>,
    placement: GeoTiffPlacement,
    options: GeoTiffWriteOptions,
    overview_validity: Option<Vec<u8>>,
    internal_mask: Option<Vec<u8>>,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Result<Bytes, cogzilla_codec::CodecError> {
    try_write_geotiff_placed_with_options_and_mask_inner(
        spec,
        placement,
        options,
        overview_validity,
        internal_mask,
        PayloadLengthPolicy::Strict,
        write_pixels,
    )
}

fn try_write_geotiff_placed_with_options_and_mask_inner(
    spec: &GeoTiffSpec<'_>,
    placement: GeoTiffPlacement,
    options: GeoTiffWriteOptions,
    overview_validity: Option<Vec<u8>>,
    internal_mask: Option<Vec<u8>>,
    length_policy: PayloadLengthPolicy,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Result<Bytes, cogzilla_codec::CodecError> {
    #[cfg(not(all(feature = "c-codecs", not(target_arch = "wasm32"))))]
    if options.compression == Compression::Zstd {
        return Err(cogzilla_codec::CodecError::Unsupported(
            "zstd compression requires the `c-codecs` feature (unavailable on wasm32)".into(),
        ));
    }

    let validated_tile_size = options.tile_size.map(validate_tile_size).transpose()?;

    let bands = spec.bands as usize;
    let pixel_bytes = spec.pixel_bytes();
    let planar = spec.layout == GeoTiffLayout::Planar && bands > 1;
    let pixels = (spec.width as usize) * (spec.height as usize);
    let internal_mask = internal_mask.filter(|m| m.len() == pixels);
    let fast_uncompressed_strip = options.is_uncompressed_strip()
        && internal_mask.is_none()
        && !should_use_bigtiff(spec, options, 512);

    // Zero-scratch fast path for default uncompressed Classic single-strip TIFFs.
    if fast_uncompressed_strip {
        return try_write_geotiff_placed(spec, placement, length_policy, write_pixels);
    }

    let mut raw_pixels = BytesMut::with_capacity(pixel_bytes);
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
        let w = spec.width as usize;
        let h = spec.height as usize;
        let bw = spec.sample.byte_width();
        let sample_bytes = if planar { bw } else { bands * bw };

        // Optional 2x downsampled overviews when `options.overviews` is enabled.
        let mut overview_buffers: Vec<(u32, u32, Vec<u8>)> = Vec::new();
        let mut mask_levels: Option<Vec<Vec<u8>>> = internal_mask.map(|m| vec![m]);
        if options.overviews && (spec.width > ts || spec.height > ts) {
            let alpha_band = alpha_band_index(spec);
            let nodata = parse_overview_nodata(spec.sample, spec.nodata);
            let mut prev_w = spec.width;
            let mut prev_h = spec.height;
            let mut prev_valid = overview_validity
                .filter(|v| v.len() == w * h * bands)
                .or_else(|| {
                    mask_levels
                        .as_deref()
                        .and_then(|lvls| lvls.first())
                        .map(|m| expand_pixel_mask_to_samples(m, bands, planar))
                });
            while prev_w > ts || prev_h > ts {
                let prev_data: &[u8] = match overview_buffers.last() {
                    Some((_, _, buf)) => buf.as_slice(),
                    None => &raw_pixels,
                };
                let next_w = prev_w.div_ceil(2).max(1);
                let next_h = prev_h.div_ceil(2).max(1);
                let (next_buf, next_valid) = downsample_2x_raw(
                    prev_data,
                    prev_valid.as_deref(),
                    Downsample2xParams {
                        src_w: prev_w as usize,
                        src_h: prev_h as usize,
                        dst_w: next_w as usize,
                        dst_h: next_h as usize,
                        bands,
                        sample: spec.sample,
                        planar,
                        alpha_band,
                        nodata,
                    },
                );
                overview_buffers.push((next_w, next_h, next_buf));
                if let Some(ref mut lvls) = mask_levels
                    && let Some(prev_mask) = lvls.last()
                {
                    let next_mask = downsample_2x_mask(prev_mask, prev_w as usize, prev_h as usize);
                    lvls.push(next_mask);
                }
                prev_valid = next_valid;
                prev_w = next_w;
                prev_h = next_h;
            }
        }

        let level_dims: Vec<(u32, u32)> = std::iter::once((spec.width, spec.height))
            .chain(overview_buffers.iter().map(|(w, h, _)| (*w, *h)))
            .collect();

        let fill_level_tile = |level: usize, tx: u32, ty: u32, band: u16, dst: &mut [u8]| {
            let (lw, lh, src): (usize, usize, &[u8]) = if level == 0 {
                (w, h, &raw_pixels)
            } else {
                let (ow, oh, ref obuf) = overview_buffers[level - 1];
                (ow as usize, oh as usize, obuf.as_slice())
            };
            let x0 = (tx as usize) * (ts as usize);
            let y0 = (ty as usize) * (ts as usize);
            let valid_w = lw.saturating_sub(x0).min(ts as usize);
            let valid_h = lh.saturating_sub(y0).min(ts as usize);
            let tile_row_bytes = (ts as usize) * sample_bytes;
            let copy_bytes = valid_w * sample_bytes;
            if planar {
                let lp_stride = lw * lh * bw;
                let plane_off = (band as usize) * lp_stride;
                let lrow_bytes = lw * bw;
                for row in 0..valid_h {
                    let src_off = plane_off + (y0 + row) * lrow_bytes + x0 * bw;
                    let dst_off = row * tile_row_bytes;
                    dst[dst_off..dst_off + copy_bytes]
                        .copy_from_slice(&src[src_off..src_off + copy_bytes]);
                }
            } else {
                let lrow_bytes = lw * bands * bw;
                for row in 0..valid_h {
                    let src_off = (y0 + row) * lrow_bytes + x0 * sample_bytes;
                    let dst_off = row * tile_row_bytes;
                    dst[dst_off..dst_off + copy_bytes]
                        .copy_from_slice(&src[src_off..src_off + copy_bytes]);
                }
            }
        };

        return try_write_geotiff_tiled_levels(
            spec,
            placement,
            options,
            &level_dims,
            ts,
            mask_levels.as_deref(),
            fill_level_tile,
        );
    }

    // Single-strip (or planar per-band strips) with compression / predictor / BigTIFF / internal mask IFD.
    let n_strips = if planar { bands } else { 1 };
    let strip_bytes = pixel_bytes / n_strips;
    let mask_extra_bytes = internal_mask.as_ref().map_or(0u64, |_| {
        512 + u64::from(spec.width.div_ceil(8)) * u64::from(spec.height)
    });
    let is_bigtiff = should_use_bigtiff(spec, options, 512 + mask_extra_bytes);
    let ifd = build_raster_ifd(RasterIfdParams {
        is_bigtiff,
        is_overview: false,
        width: spec.width,
        height: spec.height,
        spec,
        options,
        placement,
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
    let ifds_bytes = ifd.serialized_bytes()
        + mask_ifd.as_ref().map_or(0, IfdBuilder::serialized_bytes);
    let mut out = BytesMut::with_capacity(
        header_len + ifds_bytes + pixel_bytes.min(16 * 1024 * 1024),
    );
    write_tiff_header(&mut out, is_bigtiff);
    let next_ifd = if mask_ifd.is_some() {
        (out.len() + ifd.serialized_bytes()) as u64
    } else {
        0
    };
    let patches = ifd.write_into(&mut out, next_ifd);
    let mask_patches = mask_ifd.as_ref().map(|m| m.write_into(&mut out, 0));

    let bands_in_strip = if planar { 1 } else { bands };
    let mut offsets = Vec::with_capacity(n_strips);
    let mut counts = Vec::with_capacity(n_strips);
    let mut mask_loc: Option<(u64, u64)> = None;

    with_tile_scratch(|stage, comp| -> Result<(), cogzilla_codec::CodecError> {
        for s in 0..n_strips {
            let src = &raw_pixels[s * strip_bytes..(s + 1) * strip_bytes];
            stage.clear();
            stage.extend_from_slice(src);
            let (off, cnt) = encode_and_append_chunk(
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
            offsets.push(off);
            counts.push(cnt);
        }
        if let Some(ref mask_px) = internal_mask {
            let packed = pack_1bit_mask_rows(mask_px, spec.width as usize, spec.height as usize);
            mask_loc = Some(encode_and_append_mask_chunk(&packed, options, comp, &mut out)?);
        }
        Ok(())
    })?;

    backpatch_u64s(&mut out, patches.offsets_at, patches.elem_bytes, &offsets)?;
    backpatch_u64s(&mut out, patches.counts_at, patches.elem_bytes, &counts)?;
    if let (Some(mp), Some((moff, mcnt))) = (mask_patches, mask_loc) {
        backpatch_u64s(&mut out, mp.offsets_at, mp.elem_bytes, &[moff])?;
        backpatch_u64s(&mut out, mp.counts_at, mp.elem_bytes, &[mcnt])?;
    }
    let _ = (plane_stride_hint(spec), row_stride_hint(spec));
    Ok(out.freeze())
}

#[inline]
const fn plane_stride_hint(_spec: &GeoTiffSpec<'_>) -> usize {
    0
}

#[inline]
const fn row_stride_hint(_spec: &GeoTiffSpec<'_>) -> usize {
    0
}

/// Fallible tiled COG writer where `fill_tile(tx, ty, band, tile_buf)` populates the valid
/// pixels of each tile directly into the reusable `tile_buf` (pre-padded with nodata/zero).
///
/// Returns `Err(CodecError::Unsupported(_))` when `Compression::Zstd` is requested
/// without the `c-codecs` feature (or on `wasm32`), when `options.tile_size` is not a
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
    let (pixel_size, corner) = spec.pixel_size_and_corner();
    let ts = validate_tile_size(options.tile_size.unwrap_or(256))?;
    let mut fill = fill_tile;
    try_write_geotiff_tiled_levels(
        spec,
        GeoTiffPlacement::ScaleTiepoint { pixel_size, corner },
        options,
        &[(spec.width, spec.height)],
        ts,
        None,
        |level, tx, ty, band, dst| {
            debug_assert_eq!(level, 0);
            fill(tx, ty, band, dst);
        },
    )
}

/// Write a tiled COG (optionally with multiple `level_dims` overview IFDs and BigTIFF) where
/// `fill_tile(tx, ty, band, tile_buf)` populates the valid pixels of each tile directly
/// into the reusable `tile_buf` (pre-padded with nodata/zero).
///
/// On builds without `c-codecs` (or on `wasm32`), `Compression::Zstd` safely downgrades
/// to `Compression::Deflate`. Use [`try_write_geotiff_tiled_with_options`] to handle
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
    #[allow(clippy::expect_used)] // documented panicking convenience wrapper; see try_write_geotiff_tiled_with_options
    try_write_geotiff_tiled_with_options(spec, effective, fill_tile)
        .expect("geotiff tiled compression")
}

fn try_write_geotiff_tiled_levels<F>(
    spec: &GeoTiffSpec<'_>,
    placement: GeoTiffPlacement,
    options: GeoTiffWriteOptions,
    level_dims: &[(u32, u32)],
    tile_size: u32,
    mask_levels: Option<&[Vec<u8>]>,
    mut fill_tile: F,
) -> Result<Bytes, cogzilla_codec::CodecError>
where
    F: FnMut(usize, u32, u32, u16, &mut [u8]),
{
    let tile_size = validate_tile_size(tile_size)?;
    let bands = spec.bands as usize;
    let planar = spec.layout == GeoTiffLayout::Planar && bands > 1;
    let planes = if planar { bands } else { 1 };
    let bands_in_tile = if planar { 1 } else { bands };
    let bw = spec.sample.byte_width();
    let tile_bytes = (tile_size as usize)
        .checked_mul(tile_size as usize)
        .and_then(|n| n.checked_mul(bands_in_tile))
        .and_then(|n| n.checked_mul(bw))
        .ok_or_else(|| {
            cogzilla_codec::CodecError::Unsupported(format!(
                "geotiff tile byte size overflows usize (tile_size={tile_size}, bands={bands_in_tile}, bw={bw})"
            ))
        })?;
    let mask_levels = mask_levels.filter(|lvls| lvls.len() == level_dims.len());

    // Estimate total IFD metadata bytes to decide Classic vs BigTIFF cleanly upfront.
    let total_tiles_all: u64 = level_dims
        .iter()
        .map(|&(w, h)| {
            u64::from(w.div_ceil(tile_size))
                * u64::from(h.div_ceil(tile_size))
                * (planes as u64)
        })
        .sum();
    let total_mask_tiles: u64 = if mask_levels.is_some() {
        level_dims
            .iter()
            .map(|&(w, h)| u64::from(w.div_ceil(tile_size)) * u64::from(h.div_ceil(tile_size)))
            .sum()
    } else {
        0
    };
    let ifd_count = level_dims.len() * if mask_levels.is_some() { 2 } else { 1 };
    let est_ifd_bytes = (ifd_count as u64) * 512 + (total_tiles_all + total_mask_tiles) * 16;
    let is_bigtiff = should_use_bigtiff(spec, options, est_ifd_bytes);

    // Build all IFDs in COG order: [IFD0_data, (IFD0_mask), OVR1_data, (OVR1_mask), ...].
    let mut ifds: Vec<IfdBuilder> = Vec::with_capacity(ifd_count);
    for (level, &(w, h)) in level_dims.iter().enumerate() {
        ifds.push(build_raster_ifd(RasterIfdParams {
            is_bigtiff,
            is_overview: level > 0,
            width: w,
            height: h,
            spec,
            options,
            placement,
            tile_dims: Some((tile_size, tile_size)),
        }));
        if mask_levels.is_some() {
            ifds.push(build_mask_ifd(
                is_bigtiff,
                level > 0,
                w,
                h,
                options.compression,
                Some((tile_size, tile_size)),
            ));
        }
    }

    let header_len = if is_bigtiff { 16 } else { 8 };
    let all_ifd_bytes: usize = ifds.iter().map(IfdBuilder::serialized_bytes).sum();
    let est_data_cap = if options.is_compressed() {
        (spec.pixel_bytes() / 2).clamp(64 * 1024, 32 * 1024 * 1024)
    } else {
        (total_tiles_all as usize)
            .saturating_mul(tile_bytes)
            .min(64 * 1024 * 1024)
    };
    let mut out = BytesMut::with_capacity(header_len + all_ifd_bytes + est_data_cap);
    write_tiff_header(&mut out, is_bigtiff);

    // Emit all IFDs and their out-of-line tables upfront at the head of the file (COG order).
    let mut patches_all: Vec<WrittenIfdPatches> = Vec::with_capacity(ifds.len());
    for (idx, ifd) in ifds.iter().enumerate() {
        let next_ifd = if idx + 1 < ifds.len() {
            (out.len() + ifd.serialized_bytes()) as u64
        } else {
            0
        };
        let p = ifd.write_into(&mut out, next_ifd);
        patches_all.push(p);
    }

    let pad_sample = nodata_pad_sample(spec);
    let ts_us = tile_size as usize;

    with_tile_scratch(|tile_buf, comp_buf| -> Result<(), cogzilla_codec::CodecError> {
        tile_buf.resize(tile_bytes, 0);
        // Write tile payloads coarsest-overview-first -> full-res-last (COG standard).
        for level in (0..level_dims.len()).rev() {
            let (lw, lh) = level_dims[level];
            let tiles_across = lw.div_ceil(tile_size);
            let tiles_down = lh.div_ceil(tile_size);
            let total_tiles = (tiles_across as usize) * (tiles_down as usize) * planes;
            let mut offsets = Vec::with_capacity(total_tiles);
            let mut counts = Vec::with_capacity(total_tiles);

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
                        let (off, cnt) = encode_and_append_chunk(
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
                        offsets.push(off);
                        counts.push(cnt);
                    }
                }
            }

            let data_patch_idx = if mask_levels.is_some() { level * 2 } else { level };
            let patches = &patches_all[data_patch_idx];
            debug_assert_eq!(offsets.len(), patches.count);
            backpatch_u64s(&mut out, patches.offsets_at, patches.elem_bytes, &offsets)?;
            backpatch_u64s(&mut out, patches.counts_at, patches.elem_bytes, &counts)?;

            if let Some(masks) = mask_levels {
                let level_mask = &masks[level];
                let mask_tile_count = (tiles_across as usize) * (tiles_down as usize);
                let mut m_offsets = Vec::with_capacity(mask_tile_count);
                let mut m_counts = Vec::with_capacity(mask_tile_count);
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
                        let (off, cnt) =
                            encode_and_append_mask_chunk(&packed, options, comp_buf, &mut out)?;
                        m_offsets.push(off);
                        m_counts.push(cnt);
                    }
                }
                let m_patches = &patches_all[data_patch_idx + 1];
                debug_assert_eq!(m_offsets.len(), m_patches.count);
                backpatch_u64s(&mut out, m_patches.offsets_at, m_patches.elem_bytes, &m_offsets)?;
                backpatch_u64s(&mut out, m_patches.counts_at, m_patches.elem_bytes, &m_counts)?;
            }
        }
        Ok(())
    })?;

    Ok(out.freeze())
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum OverviewNodata {
    None,
    Nan,
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
}

/// Return the band index of the first alpha/validity mask band declared in `spec.extra_samples`
/// (`ExtraSamples` value `1` = associated alpha, `2` = unassociated alpha / mask).
fn alpha_band_index(spec: &GeoTiffSpec<'_>) -> Option<usize> {
    let photo_bands = match spec.photometric {
        GeoTiffPhotometric::MinIsBlack => 1usize,
        GeoTiffPhotometric::Rgb => 3usize,
    };
    spec.extra_samples.iter().enumerate().find_map(|(i, &es)| {
        if es == 1 || es == 2 {
            let b = photo_bands + i;
            (b < spec.bands as usize).then_some(b)
        } else {
            None
        }
    })
}

/// Parse `spec.nodata` into a sample-type-native representation for exact overview nodata skipping.
fn parse_overview_nodata(sample: GeoTiffSample, nodata: Option<&str>) -> OverviewNodata {
    let Some(raw) = nodata else {
        return OverviewNodata::None;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return OverviewNodata::None;
    }
    if trimmed.eq_ignore_ascii_case("nan") {
        return if sample.is_float() {
            OverviewNodata::Nan
        } else {
            OverviewNodata::None
        };
    }

    let parse_u64_exact = || -> Option<u64> {
        if let Ok(v) = trimmed.parse::<u64>() {
            return Some(v);
        }
        let f = crate::parse_gdal_nodata(trimmed)?;
        if f.is_finite() && f.fract() == 0.0 && (0.0..18_446_744_073_709_551_616.0).contains(&f) {
            Some(f as u64)
        } else {
            None
        }
    };
    let parse_i64_exact = || -> Option<i64> {
        if let Ok(v) = trimmed.parse::<i64>() {
            return Some(v);
        }
        let f = crate::parse_gdal_nodata(trimmed)?;
        if f.is_finite()
            && f.fract() == 0.0
            && ((i64::MIN as f64)..9_223_372_036_854_775_808.0).contains(&f)
        {
            Some(f as i64)
        } else {
            None
        }
    };

    match sample {
        GeoTiffSample::U8 => parse_u64_exact()
            .filter(|&v| v <= u64::from(u8::MAX))
            .map_or(OverviewNodata::None, OverviewNodata::U64),
        GeoTiffSample::U16 => parse_u64_exact()
            .filter(|&v| v <= u64::from(u16::MAX))
            .map_or(OverviewNodata::None, OverviewNodata::U64),
        GeoTiffSample::U32 => parse_u64_exact()
            .filter(|&v| v <= u64::from(u32::MAX))
            .map_or(OverviewNodata::None, OverviewNodata::U64),
        GeoTiffSample::U64 => {
            parse_u64_exact().map_or(OverviewNodata::None, OverviewNodata::U64)
        }
        GeoTiffSample::I8 => parse_i64_exact()
            .filter(|&v| (i64::from(i8::MIN)..=i64::from(i8::MAX)).contains(&v))
            .map_or(OverviewNodata::None, OverviewNodata::I64),
        GeoTiffSample::I16 => parse_i64_exact()
            .filter(|&v| (i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&v))
            .map_or(OverviewNodata::None, OverviewNodata::I64),
        GeoTiffSample::I32 => parse_i64_exact()
            .filter(|&v| (i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&v))
            .map_or(OverviewNodata::None, OverviewNodata::I64),
        GeoTiffSample::I64 => {
            parse_i64_exact().map_or(OverviewNodata::None, OverviewNodata::I64)
        }
        GeoTiffSample::F32 => trimmed
            .parse::<f32>()
            .ok()
            .or_else(|| crate::parse_gdal_nodata(trimmed).map(|v| v as f32))
            .map_or(OverviewNodata::None, |v| {
                if v.is_nan() {
                    OverviewNodata::Nan
                } else {
                    OverviewNodata::F32(v)
                }
            }),
        GeoTiffSample::F64 => trimmed
            .parse::<f64>()
            .ok()
            .or_else(|| crate::parse_gdal_nodata(trimmed))
            .map_or(OverviewNodata::None, |v| {
                if v.is_nan() {
                    OverviewNodata::Nan
                } else {
                    OverviewNodata::F64(v)
                }
            }),
    }
}

#[derive(Debug, Clone, Copy)]
struct Downsample2xParams {
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    bands: usize,
    sample: GeoTiffSample,
    planar: bool,
    alpha_band: Option<usize>,
    nodata: OverviewNodata,
}

/// Exact `1..=4`-sample `u64` mean in `u128`, rounding halves away from zero (matching `f64::round`).
#[inline]
fn mean_u64_slice(vals: &[u64]) -> u64 {
    let cnt = vals.len() as u128;
    let sum: u128 = vals.iter().copied().map(u128::from).sum();
    ((sum + cnt / 2) / cnt) as u64
}

/// Exact 4-sample `u64` mean in `u128`, rounding halves away from zero (matching `f64::round`).
#[cfg(test)]
#[inline]
fn mean_u64_4(vals: [u64; 4]) -> u64 {
    mean_u64_slice(&vals)
}

/// Exact `1..=4`-sample `i64` mean in `i128`, rounding halves away from zero (matching `f64::round`).
#[inline]
fn mean_i64_slice(vals: &[i64]) -> i64 {
    let cnt = vals.len() as i128;
    let half = cnt / 2;
    let sum: i128 = vals.iter().copied().map(i128::from).sum();
    let rounded = if sum >= 0 {
        (sum + half) / cnt
    } else {
        (sum - half) / cnt
    };
    rounded as i64
}

/// Exact 4-sample `i64` mean in `i128`, rounding halves away from zero (matching `f64::round`).
#[cfg(test)]
#[inline]
fn mean_i64_4(vals: [i64; 4]) -> i64 {
    mean_i64_slice(&vals)
}

/// Overflow-safe mean of `1..=4` non-NaN `f64` samples.
#[inline]
fn mean_f64_slice(slice: &[f64]) -> f64 {
    if slice.is_empty() {
        return f64::NAN;
    }
    if slice.len() == 1 {
        return slice[0];
    }
    let cnt = slice.len();
    // Fast path: direct sum when it stays finite (preserves subnormals and avoids extra scaling).
    let mut sum = 0.0f64;
    for &v in slice {
        sum += v;
    }
    if sum.is_finite() {
        return sum / (cnt as f64);
    }
    // Preserve any constant value (including large finite values like 1e308 or f64::MAX) exactly.
    if slice.iter().all(|&v| v == slice[0]) {
        return slice[0];
    }
    // Overflow-safe scaled fallback: 0.25 is an exact power-of-two shift and 4 * (f64::MAX * 0.25) == f64::MAX.
    let mut scaled_sum = 0.0f64;
    for &v in slice {
        scaled_sum += v * 0.25;
    }
    scaled_sum / ((cnt as f64) * 0.25)
}

/// NaN-skipping 4-sample `f64` mean that avoids intermediate overflow when the mean is finite.
#[cfg(test)]
#[inline]
fn mean_f64_4(vals: [f64; 4]) -> f64 {
    let mut valid = [0.0f64; 4];
    let mut cnt = 0usize;
    for v in vals {
        if !v.is_nan() {
            valid[cnt] = v;
            cnt += 1;
        }
    }
    mean_f64_slice(&valid[..cnt])
}

/// 2x box downsample of a raw pixel buffer (`src_w × src_h` -> `dst_w × dst_h`), honoring
/// alpha/mask bands, declared nodata values, and an optional external per-sample validity mask.
fn downsample_2x_raw(
    src: &[u8],
    src_valid: Option<&[u8]>,
    p: Downsample2xParams,
) -> (Vec<u8>, Option<Vec<u8>>) {
    let Downsample2xParams {
        src_w,
        src_h,
        dst_w,
        dst_h,
        bands,
        sample,
        planar,
        alpha_band,
        nodata,
    } = p;
    let bw = sample.byte_width();
    let dst_samples = dst_w * dst_h * bands;
    let mut dst = vec![0u8; dst_samples * bw];
    let mut dst_valid = src_valid.map(|_| vec![0u8; dst_samples]);
    let src_plane_px = src_w * src_h;
    let dst_plane_px = dst_w * dst_h;

    let (src_c4, _) = src.as_chunks::<4>();
    let (src_c8, _) = src.as_chunks::<8>();
    let read_f64 = |idx: usize| -> f64 {
        let off = idx * bw;
        match sample {
            GeoTiffSample::U8 => f64::from(src[off]),
            GeoTiffSample::I8 => f64::from(src[off] as i8),
            GeoTiffSample::U16 => f64::from(u16::from_le_bytes([src[off], src[off + 1]])),
            GeoTiffSample::I16 => f64::from(i16::from_le_bytes([src[off], src[off + 1]])),
            GeoTiffSample::U32 => f64::from(u32::from_le_bytes(src_c4[idx])),
            GeoTiffSample::I32 => f64::from(i32::from_le_bytes(src_c4[idx])),
            GeoTiffSample::U64 => u64::from_le_bytes(src_c8[idx]) as f64,
            GeoTiffSample::I64 => i64::from_le_bytes(src_c8[idx]) as f64,
            GeoTiffSample::F32 => f64::from(f32::from_le_bytes(src_c4[idx])),
            GeoTiffSample::F64 => f64::from_le_bytes(src_c8[idx]),
        }
    };
    let write_f64 = |dst: &mut [u8], idx: usize, v: f64| {
        let off = idx * bw;
        match sample {
            GeoTiffSample::U8 => dst[off] = v.round().clamp(0.0, 255.0) as u8,
            GeoTiffSample::I8 => dst[off] = (v.round().clamp(-128.0, 127.0) as i8) as u8,
            GeoTiffSample::U16 => dst[off..off + 2].copy_from_slice(&(v.round().clamp(0.0, 65535.0) as u16).to_le_bytes()),
            GeoTiffSample::I16 => dst[off..off + 2].copy_from_slice(&(v.round().clamp(-32768.0, 32767.0) as i16).to_le_bytes()),
            GeoTiffSample::U32 => dst[off..off + 4].copy_from_slice(&(v.round().clamp(0.0, u32::MAX as f64) as u32).to_le_bytes()),
            GeoTiffSample::I32 => dst[off..off + 4].copy_from_slice(&(v.round().clamp(i32::MIN as f64, i32::MAX as f64) as i32).to_le_bytes()),
            GeoTiffSample::U64 => dst[off..off + 8].copy_from_slice(&(v.round().max(0.0) as u64).to_le_bytes()),
            GeoTiffSample::I64 => dst[off..off + 8].copy_from_slice(&(v.round() as i64).to_le_bytes()),
            GeoTiffSample::F32 => dst[off..off + 4].copy_from_slice(&(v as f32).to_le_bytes()),
            GeoTiffSample::F64 => dst[off..off + 8].copy_from_slice(&v.to_le_bytes()),
        }
    };
    let is_alpha_valid = |idx: usize| -> bool {
        match sample {
            GeoTiffSample::U64 => u64::from_le_bytes(src_c8[idx]) > 0,
            GeoTiffSample::I64 => i64::from_le_bytes(src_c8[idx]) > 0,
            GeoTiffSample::F64 => {
                let v = f64::from_le_bytes(src_c8[idx]);
                v.is_finite() && v > 0.0
            }
            GeoTiffSample::F32 => {
                let v = f32::from_le_bytes(src_c4[idx]);
                v.is_finite() && v > 0.0
            }
            _ => read_f64(idx) > 0.0,
        }
    };
    let is_signed_int = matches!(
        sample,
        GeoTiffSample::I8 | GeoTiffSample::I16 | GeoTiffSample::I32 | GeoTiffSample::I64
    );
    let idx_of = |b: usize, x: usize, y: usize| -> usize {
        if planar {
            b * src_plane_px + y * src_w + x
        } else {
            (y * src_w + x) * bands + b
        }
    };

    for dy in 0..dst_h {
        let sy0 = dy * 2;
        let sy1 = (sy0 + 1).min(src_h - 1);
        for dx in 0..dst_w {
            let sx0 = dx * 2;
            let sx1 = (sx0 + 1).min(src_w - 1);
            let pixel_alpha_valid = if let Some(ab) = alpha_band {
                [
                    is_alpha_valid(idx_of(ab, sx0, sy0)),
                    is_alpha_valid(idx_of(ab, sx1, sy0)),
                    is_alpha_valid(idx_of(ab, sx0, sy1)),
                    is_alpha_valid(idx_of(ab, sx1, sy1)),
                ]
            } else {
                [true; 4]
            };

            for b in 0..bands {
                let dst_idx = if planar {
                    b * dst_plane_px + dy * dst_w + dx
                } else {
                    (dy * dst_w + dx) * bands + b
                };
                let idxs = [
                    idx_of(b, sx0, sy0),
                    idx_of(b, sx1, sy0),
                    idx_of(b, sx0, sy1),
                    idx_of(b, sx1, sy1),
                ];

                if alpha_band == Some(b) {
                    // Reduce mask/alpha band as a validity mask: max valid value if any
                    // contributing sample is valid, else 0 (or invalid signed sentinel).
                    match sample {
                        GeoTiffSample::U64 => {
                            let out_val = idxs
                                .into_iter()
                                .map(|i| u64::from_le_bytes(src_c8[i]))
                                .filter(|&v| v > 0)
                                .max()
                                .unwrap_or(0);
                            let off = dst_idx * 8;
                            dst[off..off + 8].copy_from_slice(&out_val.to_le_bytes());
                        }
                        GeoTiffSample::I64 => {
                            let vals = idxs.map(|i| i64::from_le_bytes(src_c8[i]));
                            let out_val = vals
                                .into_iter()
                                .filter(|&v| v > 0)
                                .max()
                                .unwrap_or_else(|| vals.into_iter().min().unwrap_or(0));
                            let off = dst_idx * 8;
                            dst[off..off + 8].copy_from_slice(&out_val.to_le_bytes());
                        }
                        GeoTiffSample::F64 => {
                            let out_val = idxs
                                .into_iter()
                                .map(|i| f64::from_le_bytes(src_c8[i]))
                                .filter(|v| v.is_finite() && *v > 0.0)
                                .fold(None, |acc: Option<f64>, v| {
                                    Some(acc.map_or(v, |a| a.max(v)))
                                })
                                .unwrap_or(0.0);
                            let off = dst_idx * 8;
                            dst[off..off + 8].copy_from_slice(&out_val.to_le_bytes());
                        }
                        GeoTiffSample::F32 => {
                            let out_val = idxs
                                .into_iter()
                                .map(|i| f32::from_le_bytes(src_c4[i]))
                                .filter(|v| v.is_finite() && *v > 0.0)
                                .fold(None, |acc: Option<f32>, v| {
                                    Some(acc.map_or(v, |a| a.max(v)))
                                })
                                .unwrap_or(0.0);
                            let off = dst_idx * 4;
                            dst[off..off + 4].copy_from_slice(&out_val.to_le_bytes());
                        }
                        _ => {
                            let vals = idxs.map(read_f64);
                            let out_val = vals
                                .into_iter()
                                .filter(|&v| v.is_finite() && v > 0.0)
                                .fold(None, |acc: Option<f64>, v| {
                                    Some(acc.map_or(v, |a| a.max(v)))
                                })
                                .unwrap_or_else(|| {
                                    if is_signed_int {
                                        vals.into_iter().fold(f64::INFINITY, f64::min)
                                    } else {
                                        0.0
                                    }
                                });
                            write_f64(&mut dst, dst_idx, out_val);
                        }
                    }
                    if let Some(ref mut dv) = dst_valid {
                        dv[dst_idx] = u8::from(pixel_alpha_valid.iter().any(|&v| v));
                    }
                    continue;
                }

                let base_valid = [
                    pixel_alpha_valid[0] && src_valid.is_none_or(|m| m[idxs[0]] != 0),
                    pixel_alpha_valid[1] && src_valid.is_none_or(|m| m[idxs[1]] != 0),
                    pixel_alpha_valid[2] && src_valid.is_none_or(|m| m[idxs[2]] != 0),
                    pixel_alpha_valid[3] && src_valid.is_none_or(|m| m[idxs[3]] != 0),
                ];

                let had_valid = match sample {
                    GeoTiffSample::U64 => {
                        let nd = match nodata {
                            OverviewNodata::U64(v) => Some(v),
                            _ => None,
                        };
                        let mut valid = [0u64; 4];
                        let mut cnt = 0usize;
                        for (k, i) in idxs.into_iter().enumerate() {
                            let v = u64::from_le_bytes(src_c8[i]);
                            if base_valid[k] && nd.is_none_or(|n| v != n) {
                                valid[cnt] = v;
                                cnt += 1;
                            }
                        }
                        let out_val = if cnt > 0 {
                            mean_u64_slice(&valid[..cnt])
                        } else {
                            nd.unwrap_or(0)
                        };
                        let off = dst_idx * 8;
                        dst[off..off + 8].copy_from_slice(&out_val.to_le_bytes());
                        cnt > 0
                    }
                    GeoTiffSample::I64 => {
                        let nd = match nodata {
                            OverviewNodata::I64(v) => Some(v),
                            _ => None,
                        };
                        let mut valid = [0i64; 4];
                        let mut cnt = 0usize;
                        for (k, i) in idxs.into_iter().enumerate() {
                            let v = i64::from_le_bytes(src_c8[i]);
                            if base_valid[k] && nd.is_none_or(|n| v != n) {
                                valid[cnt] = v;
                                cnt += 1;
                            }
                        }
                        let out_val = if cnt > 0 {
                            mean_i64_slice(&valid[..cnt])
                        } else {
                            nd.unwrap_or(0)
                        };
                        let off = dst_idx * 8;
                        dst[off..off + 8].copy_from_slice(&out_val.to_le_bytes());
                        cnt > 0
                    }
                    GeoTiffSample::F64 => {
                        let nd = match nodata {
                            OverviewNodata::F64(v) => Some(v),
                            _ => None,
                        };
                        let mut valid = [0.0f64; 4];
                        let mut cnt = 0usize;
                        let mut any_non_nan = false;
                        for (k, i) in idxs.into_iter().enumerate() {
                            let v = f64::from_le_bytes(src_c8[i]);
                            if !v.is_nan() {
                                any_non_nan = true;
                            }
                            if base_valid[k] && !v.is_nan() && nd.is_none_or(|n| v != n) {
                                valid[cnt] = v;
                                cnt += 1;
                            }
                        }
                        let out_val = if cnt > 0 {
                            mean_f64_slice(&valid[..cnt])
                        } else {
                            match nodata {
                                OverviewNodata::F64(v) => v,
                                OverviewNodata::Nan => f64::NAN,
                                _ => {
                                    if any_non_nan {
                                        0.0
                                    } else {
                                        f64::NAN
                                    }
                                }
                            }
                        };
                        let off = dst_idx * 8;
                        dst[off..off + 8].copy_from_slice(&out_val.to_le_bytes());
                        cnt > 0
                    }
                    GeoTiffSample::F32 => {
                        let nd = match nodata {
                            OverviewNodata::F32(v) => Some(v),
                            _ => None,
                        };
                        let mut sum = 0.0f64;
                        let mut cnt = 0usize;
                        let mut any_non_nan = false;
                        for (k, i) in idxs.into_iter().enumerate() {
                            let v = f32::from_le_bytes(src_c4[i]);
                            if !v.is_nan() {
                                any_non_nan = true;
                            }
                            if base_valid[k] && !v.is_nan() && nd.is_none_or(|n| v != n) {
                                sum += f64::from(v);
                                cnt += 1;
                            }
                        }
                        let out_val = if cnt > 0 {
                            (sum / (cnt as f64)) as f32
                        } else {
                            match nodata {
                                OverviewNodata::F32(v) => v,
                                OverviewNodata::Nan => f32::NAN,
                                _ => {
                                    if any_non_nan {
                                        0.0
                                    } else {
                                        f32::NAN
                                    }
                                }
                            }
                        };
                        let off = dst_idx * 4;
                        dst[off..off + 4].copy_from_slice(&out_val.to_le_bytes());
                        cnt > 0
                    }
                    _ => {
                        let nd_f64 = match nodata {
                            OverviewNodata::U64(v) => Some(v as f64),
                            OverviewNodata::I64(v) => Some(v as f64),
                            _ => None,
                        };
                        let mut sum = 0.0f64;
                        let mut cnt = 0usize;
                        for (k, i) in idxs.into_iter().enumerate() {
                            let v = read_f64(i);
                            if base_valid[k] && !v.is_nan() && nd_f64.is_none_or(|n| v != n) {
                                sum += v;
                                cnt += 1;
                            }
                        }
                        let out_val = if cnt > 0 {
                            sum / (cnt as f64)
                        } else {
                            nd_f64.unwrap_or(0.0)
                        };
                        write_f64(&mut dst, dst_idx, out_val);
                        cnt > 0
                    }
                };
                if let Some(ref mut dv) = dst_valid {
                    dv[dst_idx] = u8::from(had_valid);
                }
            }
        }
    }
    (dst, dst_valid)
}

/// Check whether a finished `.tif` payload uses TIFF compression (`Compression != 1`),
/// so HTTP compression middleware can skip redundant gzip/brotli passes.
pub fn is_geotiff_compressed(bytes: &[u8]) -> bool {
    let u16_at = |at: usize| bytes.get(at..at + 2).map(|b| u16::from_le_bytes([b[0], b[1]]));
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
    spec: &GeoTiffSpec<'_>,
    placement: GeoTiffPlacement,
    length_policy: PayloadLengthPolicy,
    write_pixels: impl FnOnce(&mut BytesMut),
) -> Result<Bytes, cogzilla_codec::CodecError> {
    let bands = spec.bands as usize;
    let pixel_bytes = spec.pixel_bytes();
    let planar = spec.layout == GeoTiffLayout::Planar && bands > 1;
    let n_strips = if planar { bands } else { 1 };
    let strip_bytes = pixel_bytes / n_strips;
    let n_extra = spec.extra_samples.len();
    let nodata_count = spec.nodata.map_or(0, |s| s.len() + 1);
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
        tile_dims: None,
    });
    let pixel_off = 8 + ifd.serialized_bytes();
    let file_len = pixel_off + pixel_bytes;

    let mut buf = BytesMut::with_capacity(file_len);
    write_tiff_header(&mut buf, false);
    let patches = ifd.write_into(&mut buf, 0);
    debug_assert_eq!(buf.len(), pixel_off);

    let offsets: Vec<u64> = (0..n_strips)
        .map(|band| (pixel_off + band * strip_bytes) as u64)
        .collect();
    let counts = vec![strip_bytes as u64; n_strips];
    #[allow(clippy::expect_used)] // invariant: Classic TIFF fast path fits strip offsets/bytecounts in u32::MAX
    backpatch_u64s(&mut buf, patches.offsets_at, patches.elem_bytes, &offsets)
        .and_then(|()| backpatch_u64s(&mut buf, patches.counts_at, patches.elem_bytes, &counts))
        .expect("invariant: Classic TIFF strip offsets/bytecounts fit in u32");
    let _ = (n_extra, nodata_count);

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

/// Returns `true` when `sample` should represent `return_mask=true` as a TIFF 6.0 §14
/// internal 1-bit transparency mask IFD (`NewSubfileType = 4`, `Photometric = 4`) instead of
/// an `ExtraSamples = 2` alpha band.
///
/// GDAL and Rasterio only expose `ExtraSamples` alpha bands as dataset validity masks on
/// `uint8` and `uint16` rasters; for signed integer, wide unsigned (`uint32`/`uint64`),
/// and floating-point GeoTIFFs, an `ExtraSamples` band is ignored by `read_masks()` /
/// `dataset_mask()` (reporting all pixels valid).
#[inline]
pub fn uses_internal_mask_ifd(sample: GeoTiffSample) -> bool {
    !matches!(sample, GeoTiffSample::U8 | GeoTiffSample::U16)
}

/// Derive GDAL-matching photometric interpretation and `ExtraSamples` for `(data_bands, kind, mask)`.
fn derive_photometric_and_extra(
    data_bands: u16,
    total_bands: u16,
    kind: cogzilla_raster::SampleType,
    mask: bool,
) -> (GeoTiffPhotometric, Vec<u16>) {
    let is_rgb = data_bands == 3 && matches!(kind, cogzilla_raster::SampleType::Uint8);
    let photometric = if is_rgb {
        GeoTiffPhotometric::Rgb
    } else {
        GeoTiffPhotometric::MinIsBlack
    };
    let photo_bands = if is_rgb { 3u16 } else { 1u16 };
    let extra = (photo_bands..total_bands)
        .map(|b| if mask && b + 1 == total_bands { 2 } else { 0 })
        .collect();
    (photometric, extra)
}

/// Configuration for [`write_typed_sample_stream`].
#[derive(Clone, Copy)]
struct TypedSampleStreamConfig {
    total_samples: usize,
    kind: cogzilla_raster::SampleType,
    mask: bool,
    nodata_fill: Option<f64>,
    nan_to_zero_for_int: bool,
    continuous_mask: bool,
}

/// Unified typed sample writer: converts `cfg.total_samples` float values (accessed via
/// `read_sample` + optional `read_mask_for`) into `cfg.kind`'s little-endian representation and
/// appends them to `buf`.
fn write_typed_sample_stream(
    buf: &mut BytesMut,
    cfg: TypedSampleStreamConfig,
    is_mask: impl Fn(usize) -> bool,
    read_mask_for: impl Fn(usize) -> f64,
    read_sample: impl Fn(usize) -> f64,
    prepare: impl Fn(f64) -> f64,
) {
    let TypedSampleStreamConfig {
        total_samples,
        kind,
        mask,
        nodata_fill,
        nan_to_zero_for_int,
        continuous_mask,
    } = cfg;
    let is_float = matches!(
        kind,
        cogzilla_raster::SampleType::Float16
            | cogzilla_raster::SampleType::Float32
            | cogzilla_raster::SampleType::Float64
            | cogzilla_raster::SampleType::CFloat32
            | cogzilla_raster::SampleType::CFloat64
    );
    macro_rules! put_binary_mask {
        ($t:ty, $cast:expr) => {{
            let cast = $cast;
            for i in 0..total_samples {
                let v = read_sample(i);
                let x: $t = if !is_mask(i) {
                    let val = if !mask && v.is_nan() {
                        nodata_fill.unwrap_or(v)
                    } else {
                        let mask_sample = (mask && v.is_nan()).then(|| read_mask_for(i));
                        cogzilla_raster::retype_value_with_mask(v, mask_sample, nodata_fill)
                    };
                    let val = if nan_to_zero_for_int && !is_float && val.is_nan() {
                        0.0
                    } else {
                        val
                    };
                    cast(prepare(val))
                } else if cogzilla_raster::is_valid_mask_sample(v) {
                    <$t>::MAX
                } else {
                    <$t>::MIN
                };
                buf.put_slice(&x.to_le_bytes());
            }
        }};
    }
    macro_rules! put_continuous_mask {
        ($t:ty, $cast:expr, $mask_cast:expr) => {{
            let cast = $cast;
            let mask_cast = $mask_cast;
            for i in 0..total_samples {
                let v = read_sample(i);
                let x: $t = if !is_mask(i) {
                    let val = if !mask && v.is_nan() {
                        nodata_fill.unwrap_or(v)
                    } else {
                        let mask_sample = (mask && v.is_nan()).then(|| read_mask_for(i));
                        cogzilla_raster::retype_value_with_mask(v, mask_sample, nodata_fill)
                    };
                    let val = if nan_to_zero_for_int && !is_float && val.is_nan() {
                        0.0
                    } else {
                        val
                    };
                    cast(prepare(val))
                } else if continuous_mask {
                    mask_cast(v)
                } else if cogzilla_raster::is_valid_mask_sample(v) {
                    <$t>::MAX
                } else {
                    <$t>::MIN
                };
                buf.put_slice(&x.to_le_bytes());
            }
        }};
    }

    use cogzilla_raster::SampleType as T;
    match kind {
        T::Bool | T::Uint1 | T::Uint4 => put_binary_mask!(u8, |v: f64| v as u8),
        T::Uint8 => put_continuous_mask!(
            u8,
            |v: f64| v as u8,
            |v: f64| {
                if !v.is_finite() || v <= 0.0 {
                    0u8
                } else if v >= 255.0 {
                    255u8
                } else {
                    v.round() as u8
                }
            }
        ),
        T::Int8 => put_binary_mask!(i8, |v: f64| v as i8),
        T::Uint12 => put_binary_mask!(u16, |v: f64| v as u16),
        T::Uint16 => put_continuous_mask!(
            u16,
            |v: f64| v as u16,
            |v: f64| {
                if !v.is_finite() || v <= 0.0 {
                    0u16
                } else if v >= 255.0 {
                    u16::MAX
                } else {
                    (v * (f64::from(u16::MAX) / 255.0)).round() as u16
                }
            }
        ),
        T::Int16 => put_binary_mask!(i16, |v: f64| v as i16),
        T::Uint32 => put_binary_mask!(u32, |v: f64| v as u32),
        T::Int32 => put_binary_mask!(i32, |v: f64| v as i32),
        T::Uint64 => put_binary_mask!(u64, |v: f64| v as u64),
        T::Int64 => put_binary_mask!(i64, |v: f64| v as i64),
        T::Float16 | T::Float32 | T::CInt16 | T::CFloat32 => put_binary_mask!(f32, |v: f64| v as f32),
        T::Float64 | T::CInt32 | T::CFloat64 => put_binary_mask!(f64, |v: f64| v),
    }
}

/// A float32 GeoTIFF that [`write_geotiff`] made, rewritten in the sample type of `kind`, or
/// `None` when `tif` is not such a file.
pub fn retype_f32_geotiff(tif: &[u8], kind: cogzilla_raster::SampleType, mask: bool) -> Option<Bytes> {
    retype_f32_geotiff_with(tif, kind, mask, None, |v| v)
}

/// [`retype_f32_geotiff`], each sample (not the mask) passed through `prepare` before it is
/// cast, as `crate::retype_f32_npy_with` does. `nodata_fill` is substituted for
/// per-band `NaN`s on pixels whose dataset mask is valid (#636).
pub fn retype_f32_geotiff_with(
    tif: &[u8],
    kind: cogzilla_raster::SampleType,
    mask: bool,
    nodata_fill: Option<f64>,
    prepare: impl Fn(f64) -> f64,
) -> Option<Bytes> {
    retype_f32_geotiff_with_options(
        tif,
        kind,
        mask,
        nodata_fill,
        prepare,
        GeoTiffWriteOptions::default(),
    )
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

/// [`retype_f32_geotiff_with`] supporting Classic/BigTIFF, stripped/tiled, and
/// uncompressed/DEFLATE/ZSTD + Predictor 1/2/3 source GeoTIFFs, emitting with `options`.
pub fn retype_f32_geotiff_with_options(
    tif: &[u8],
    kind: cogzilla_raster::SampleType,
    mask: bool,
    nodata_fill: Option<f64>,
    prepare: impl Fn(f64) -> f64,
    options: GeoTiffWriteOptions,
) -> Option<Bytes> {
    let index = crate::parse_cog(tif).ok()?;
    let ifd = index.full_res();
    let width = ifd.width;
    let height = ifd.height;
    let bands = ifd.samples_per_pixel;
    let bands_us = usize::from(bands);
    let src_mask_ifd = if mask {
        ifd.mask_ifd.as_deref()
    } else {
        None
    };
    let input_has_mask_ifd = src_mask_ifd.is_some();
    if width == 0 || height == 0 || bands == 0 || (mask && !input_has_mask_ifd && bands < 2) {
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
    let sample = geotiff_sample(kind);
    let use_internal_mask = mask && uses_internal_mask_ifd(sample);
    let extra_alpha_band = mask && !use_internal_mask;
    let data_bands = if mask && !input_has_mask_ifd {
        bands - 1
    } else {
        bands
    };
    let out_bands = data_bands + u16::from(extra_alpha_band);
    let out_bands_us = usize::from(out_bands);
    let (photometric, extra) =
        derive_photometric_and_extra(data_bands, out_bands, kind, extra_alpha_band);
    let planar = matches!(ifd.planar_config, crate::PlanarConfig::Planar);
    let layout = if planar { GeoTiffLayout::Planar } else { GeoTiffLayout::Chunky };
    let epsg = index
        .geo_keys
        .projected_cs_type
        .or(index.geo_keys.geographic_type)
        .unwrap_or(4326);
    let t = ifd.pixel_to_crs;
    let placement = GeoTiffPlacement::from_affine([t.a, t.b, t.c, t.d, t.e, t.f]);
    let pixels = (width as usize).checked_mul(height as usize)?;
    let out_bytes = out_bands_us
        .checked_mul(pixels)?
        .checked_mul(kind.bytes_per_sample())?;
    if options.bigtiff == BigTiffMode::Auto
        && options.tile_size.is_none()
        && options.compression == Compression::None
        && !use_internal_mask
        && out_bytes > (u32::MAX as usize) - 4096
    {
        return None;
    }

    let decoded_src_mask_ifd: Option<Vec<u8>> = match src_mask_ifd {
        Some(m) => Some(decode_mask_ifd_pixels(tif, m)?),
        None => None,
    };

    let nodata_fill = nodata_fill.filter(|&v| {
        kind.storable_range()
            .is_none_or(|(lo, hi)| v.is_finite() && v >= lo && v <= hi)
    });
    let nodata_str = (!mask)
        .then_some(nodata_fill)
        .flatten()
        .map(|v| format!("{v}"));
    let spec = GeoTiffSpec {
        width,
        height,
        bands: out_bands,
        sample,
        sample_format_tag: true,
        layout,
        photometric,
        extra_samples: &extra,
        nodata: nodata_str.as_deref(),
        bbox: [0.0; 4],
        epsg,
    };

    let band_of_out = |i: usize| if planar { i / pixels } else { i % out_bands_us };
    let px_of_out = |i: usize| if planar { i % pixels } else { i / out_bands_us };
    let is_mask = |i: usize| extra_alpha_band && band_of_out(i) + 1 == out_bands_us;
    let src_index_of_out_data = |i: usize| {
        if out_bands_us == bands_us || planar {
            i
        } else {
            let px = i / out_bands_us;
            let b = i % out_bands_us;
            px * bands_us + b
        }
    };
    let src_mask_index_of_px = |px: usize| {
        if planar {
            (bands_us - 1) * pixels + px
        } else {
            px * bands_us + (bands_us - 1)
        }
    };

    // Fast path for uncompressed single-strip Classic/BigTIFF source: zero intermediate decode.
    if ifd.compression == Compression::None && ifd.is_stripped && ifd.tile_offsets.len() == 1 {
        let src_bytes_per_sample = if is_f64 { 8usize } else { 4usize };
        let in_bytes = bands_us.checked_mul(pixels)?.checked_mul(src_bytes_per_sample)?;
        let start = *ifd.tile_offsets.first()? as usize;
        let samples = tif.get(start..start.checked_add(in_bytes)?)?;
        let (samples_f64, _) = samples.as_chunks::<8>();
        let (samples_f32, _) = samples.as_chunks::<4>();
        let read_src = |idx: usize| -> f64 {
            if is_f64 {
                f64::from_le_bytes(samples_f64[idx])
            } else {
                f64::from(f32::from_le_bytes(samples_f32[idx]))
            }
        };
        let read_mask_px = |px: usize| -> f64 {
            if let Some(ref m) = decoded_src_mask_ifd {
                f64::from(m[px])
            } else {
                read_src(src_mask_index_of_px(px))
            }
        };
        let total_out_samples = out_bands_us * pixels;
        let internal_mask = use_internal_mask.then(|| {
            if let Some(ref m) = decoded_src_mask_ifd {
                m.clone()
            } else {
                (0..pixels)
                    .map(|px| u8::from(cogzilla_raster::is_valid_mask_sample(read_mask_px(px))))
                    .collect::<Vec<u8>>()
            }
        });
        let overview_validity = (options.overviews && options.tile_size.is_some() && !mask).then(|| {
            (0..total_out_samples)
                .map(|i| u8::from(!read_src(i).is_nan()))
                .collect::<Vec<u8>>()
        });
        let effective = downgrade_unsupported_compression(options);
        return try_write_geotiff_placed_with_options_and_mask(
            &spec,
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
                        nan_to_zero_for_int: false,
                        continuous_mask: true,
                    },
                    is_mask,
                    |i| read_mask_px(px_of_out(i)),
                    |i| {
                        if is_mask(i) && input_has_mask_ifd {
                            read_mask_px(px_of_out(i))
                        } else {
                            read_src(src_index_of_out_data(i))
                        }
                    },
                    &prepare,
                );
            },
        )
        .ok();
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
                let valid_w = (width as usize).saturating_sub(x0).min(ifd.tile_width as usize);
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

    let read_mask_px = |px: usize| -> f64 {
        if let Some(ref m) = decoded_src_mask_ifd {
            f64::from(m[px])
        } else {
            decoded_planes[bands_us - 1][px]
        }
    };
    let total_out_samples = out_bands_us * pixels;
    let internal_mask = use_internal_mask.then(|| {
        if let Some(ref m) = decoded_src_mask_ifd {
            m.clone()
        } else {
            (0..pixels)
                .map(|px| u8::from(cogzilla_raster::is_valid_mask_sample(read_mask_px(px))))
                .collect::<Vec<u8>>()
        }
    });
    let overview_validity = (options.overviews && options.tile_size.is_some() && !mask).then(|| {
        (0..total_out_samples)
            .map(|i| {
                let v = if planar {
                    decoded_planes[i / pixels][i % pixels]
                } else {
                    decoded_planes[i % out_bands_us][i / out_bands_us]
                };
                u8::from(!v.is_nan())
            })
            .collect::<Vec<u8>>()
    });
    let effective = downgrade_unsupported_compression(options);
    try_write_geotiff_placed_with_options_and_mask(
        &spec,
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
                    nan_to_zero_for_int: false,
                    continuous_mask: true,
                },
                is_mask,
                |i| read_mask_px(px_of_out(i)),
                |i| {
                    if is_mask(i) && input_has_mask_ifd {
                        read_mask_px(px_of_out(i))
                    } else if planar {
                        decoded_planes[i / pixels][i % pixels]
                    } else {
                        decoded_planes[i % out_bands_us][i / out_bands_us]
                    }
                },
                &prepare,
            );
        },
    )
    .ok()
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
    /// Whether to append an alpha/validity mask band.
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
pub fn write_geotiff_typed_f64_with_options(
    values: &[f64],
    bands: usize,
    kind: cogzilla_raster::SampleType,
    grid: GeoTiffGridSpec,
) -> Bytes {
    write_geotiff_typed_f64_with_nodata_and_options(values, bands, kind, None, grid)
}

/// Like [`write_geotiff_typed_f64_with_options`], substituting `nodata` for `NaN` samples
/// (preserving validity masks computed from the original `NaN` sentinel and emitting the
/// `GDAL_NODATA` tag when no mask band is present).
pub fn write_geotiff_typed_f64_with_nodata_and_options(
    values: &[f64],
    bands: usize,
    kind: cogzilla_raster::SampleType,
    nodata: Option<f64>,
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
    let pixels = (width as usize) * (height as usize);
    let sample = geotiff_sample(kind);
    let use_internal_mask = return_mask && uses_internal_mask_ifd(sample);
    let extra_alpha_band = return_mask && !use_internal_mask;
    let total_bands = (bands + usize::from(extra_alpha_band)) as u16;
    let (photometric, extra) =
        derive_photometric_and_extra(bands as u16, total_bands, kind, extra_alpha_band);
    let nodata_str = (!return_mask)
        .then_some(nodata)
        .flatten()
        .map(|v| format!("{v}"));
    let spec = GeoTiffSpec {
        width,
        height,
        bands: total_bands,
        sample,
        sample_format_tag: true,
        layout: GeoTiffLayout::Planar,
        photometric,
        extra_samples: &extra,
        nodata: nodata_str.as_deref(),
        bbox,
        epsg,
    };
    let data = &values[..(bands * pixels).min(values.len())];
    let total_samples = (total_bands as usize) * pixels;
    let px_valid = |px: usize| -> bool {
        (0..bands).any(|b| data.get(b * pixels + px).is_some_and(|v| !v.is_nan()))
    };
    let internal_mask = use_internal_mask.then(|| {
        (0..pixels)
            .map(|px| u8::from(px_valid(px)))
            .collect::<Vec<u8>>()
    });
    let overview_validity =
        (options.overviews && options.tile_size.is_some() && !return_mask).then(|| {
            (0..total_samples)
                .map(|i| u8::from(data.get(i).is_some_and(|v| !v.is_nan())))
                .collect::<Vec<u8>>()
        });
    let (pixel_size, corner) = spec.pixel_size_and_corner();
    write_geotiff_placed_with_options_and_mask(
        &spec,
        GeoTiffPlacement::ScaleTiepoint { pixel_size, corner },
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
                    nodata_fill: nodata,
                    nan_to_zero_for_int: true,
                    continuous_mask: false,
                },
                |i| extra_alpha_band && i >= bands * pixels,
                |i| if px_valid(i % pixels) { 255.0 } else { 0.0 },
                |i| {
                    if extra_alpha_band && i >= bands * pixels {
                        let px = i - bands * pixels;
                        if px_valid(px) { 255.0 } else { 0.0 }
                    } else {
                        let v = data.get(i).copied().unwrap_or(f64::NAN);
                        if v.is_nan() { nodata.unwrap_or(v) } else { v }
                    }
                },
                |v| v,
            );
        },
    )
}

/// Single-pass CHW `f32` encoder directly into `kind` with [`GeoTiffWriteOptions`], avoiding an
/// intermediate uncompressed `f32` strip round-trip.
pub fn write_geotiff_typed_f32_chw_with_options(
    raw_f32_chw: &[u8],
    kind: cogzilla_raster::SampleType,
    alpha_mask: Option<&[f32]>,
    nodata_fill: Option<f64>,
    prepare: impl Fn(f64) -> f64,
    grid: GeoTiffGridSpec,
) -> Bytes {
    write_geotiff_typed_f32_chw_placed_with_options(
        raw_f32_chw,
        kind,
        alpha_mask,
        nodata_fill,
        prepare,
        grid,
        None,
    )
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

fn write_geotiff_typed_f32_chw_placed_with_options(
    raw_f32_chw: &[u8],
    kind: cogzilla_raster::SampleType,
    alpha_mask: Option<&[f32]>,
    nodata_fill: Option<f64>,
    prepare: impl Fn(f64) -> f64,
    grid: GeoTiffGridSpec,
    placement_override: Option<GeoTiffPlacement>,
) -> Bytes {
    #[allow(clippy::expect_used)] // documented panicking convenience wrapper; see try_write_geotiff_typed_f32_chw_affine_with_options
    try_write_geotiff_typed_f32_chw_placed_with_options(
        raw_f32_chw,
        kind,
        alpha_mask,
        nodata_fill,
        prepare,
        grid,
        placement_override,
    )
    .expect("geotiff compression")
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
    let pixels = (width as usize) * (height as usize);
    let data_spp: u16 = if pixels > 0 && raw_f32_chw.len() >= pixels * 4 {
        (raw_f32_chw.len() / (pixels * 4)).clamp(1, 15) as u16
    } else {
        1
    };
    let sample = geotiff_sample(kind);
    let use_internal_mask = return_mask && uses_internal_mask_ifd(sample);
    let extra_alpha_band = return_mask && !use_internal_mask;
    let spp: u16 = if extra_alpha_band { data_spp + 1 } else { data_spp };
    let data_spp_us = data_spp as usize;
    let spp_us = spp as usize;
    let (photometric, extra) =
        derive_photometric_and_extra(data_spp, spp, kind, extra_alpha_band);
    let nodata_fill = nodata_fill.filter(|&v| {
        kind.storable_range()
            .is_none_or(|(lo, hi)| v.is_finite() && v >= lo && v <= hi)
    });
    let nodata_str = (!return_mask)
        .then_some(nodata_fill)
        .flatten()
        .map(|v| format!("{v}"));
    let spec = GeoTiffSpec {
        width,
        height,
        bands: spp,
        sample,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric,
        extra_samples: &extra,
        nodata: nodata_str.as_deref(),
        bbox,
        epsg,
    };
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
    let read_px_mask = |px: usize| -> f64 {
        let any_valid = (0..data_spp_us).any(|b| read_chw_f32(b, px).is_finite());
        if !any_valid {
            0.0
        } else if let Some(alpha) = alpha_plane {
            let a = f64::from(alpha[px]);
            if a.is_finite() && a > 0.0 {
                a.clamp(0.0, 255.0)
            } else {
                0.0
            }
        } else {
            255.0
        }
    };
    let internal_mask = use_internal_mask.then(|| {
        (0..pixels)
            .map(|px| u8::from(cogzilla_raster::is_valid_mask_sample(read_px_mask(px))))
            .collect::<Vec<u8>>()
    });
    let overview_validity =
        (options.overviews && options.tile_size.is_some() && !return_mask).then(|| {
            (0..total_samples)
                .map(|i| {
                    let px = i / spp_us;
                    let band = i % spp_us;
                    let alpha_ok = alpha_plane.is_none_or(|a| {
                        let av = f64::from(a[px]);
                        av.is_finite() && av > 0.0
                    });
                    u8::from(alpha_ok && !read_chw_f32(band, px).is_nan())
                })
                .collect::<Vec<u8>>()
        });
    let placement = placement_override.unwrap_or_else(|| {
        let (pixel_size, corner) = spec.pixel_size_and_corner();
        GeoTiffPlacement::ScaleTiepoint { pixel_size, corner }
    });
    let effective = downgrade_unsupported_compression(options);
    try_write_geotiff_placed_with_options_and_mask_inner(
        &spec,
        placement,
        effective,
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
                    nodata_fill,
                    nan_to_zero_for_int: false,
                    continuous_mask: alpha_plane.is_some(),
                },
                |i| extra_alpha_band && (i % spp_us) + 1 == spp_us,
                |i| read_px_mask(i / spp_us),
                |i| {
                    let px = i / spp_us;
                    let band = i % spp_us;
                    if extra_alpha_band && band + 1 == spp_us {
                        read_px_mask(px)
                    } else {
                        read_chw_f32(band, px)
                    }
                },
                &prepare,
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
        width.clamp(1, 4096),
        height.clamp(1, 4096),
        rgba,
        bbox,
        epsg,
        return_mask,
        GeoTiffWriteOptions::default(),
    )
}

/// Like [`encode_geotiff_rgba`], supporting [`GeoTiffWriteOptions`] and unclamped dimensions.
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
    let n_px = (width as usize) * (height as usize);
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
        photometric: if is_gray { GeoTiffPhotometric::MinIsBlack } else { GeoTiffPhotometric::Rgb },
        extra_samples: if return_mask { &[2] } else { &[] }, // UnassociatedAlpha
        nodata: None,
        bbox,
        epsg,
    };
    let spp_us = spp as usize;
    let overview_validity =
        (options.overviews && options.tile_size.is_some() && !return_mask).then(|| {
            let mut v = Vec::with_capacity(n_px * spp_us);
            for px in rgba.chunks_exact(4).take(n_px) {
                let ok = u8::from(px[3] > 0);
                for _ in 0..spp_us {
                    v.push(ok);
                }
            }
            v.resize(n_px * spp_us, 0);
            v
        });
    let (pixel_size, corner) = spec.pixel_size_and_corner();
    write_geotiff_placed_with_options_and_mask(
        &spec,
        GeoTiffPlacement::ScaleTiepoint { pixel_size, corner },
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
    })
}

/// Encode a CHW `f32` little-endian buffer as a spec-compliant uncompressed Classic IEEE Float32
/// GeoTIFF (`SampleFormat=3`, `BitsPerSample=32`, `GDAL_NODATA="nan"`). When `return_mask` is
/// `true`, appends an extra float32 validity mask band (`255.0` valid / `0.0` nodata) matching
/// TiTiler / `rio-tiler` GeoTIFF output.
pub fn encode_geotiff_f32(
    width: u32,
    height: u32,
    raw_f32_chw: &[u8],
    bbox: [f64; 4],
    epsg: u16,
    return_mask: bool,
) -> Bytes {
    encode_geotiff_f32_with_alpha_mask(width, height, raw_f32_chw, None, bbox, epsg, return_mask)
}

/// Like [`encode_geotiff_f32`] with [`GeoTiffWriteOptions`] and unclamped dimensions.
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

/// Like [`encode_geotiff_f32`], but when `alpha_mask` is `Some(alpha)` (values in `0.0..=255.0`,
/// length >= `width * height`), writes those continuous alpha values into the appended mask band
/// instead of a binary `255.0` / `0.0` mask.
pub fn encode_geotiff_f32_with_alpha_mask(
    width: u32,
    height: u32,
    raw_f32_chw: &[u8],
    alpha_mask: Option<&[f32]>,
    bbox: [f64; 4],
    epsg: u16,
    return_mask: bool,
) -> Bytes {
    encode_geotiff_f32_with_alpha_mask_options(
        raw_f32_chw,
        alpha_mask,
        GeoTiffGridSpec {
            width: width.clamp(1, 4096),
            height: height.clamp(1, 4096),
            bbox,
            epsg,
            return_mask,
            options: GeoTiffWriteOptions::default(),
        },
    )
}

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
    let n_px = (width as usize) * (height as usize);
    let data_spp: u16 = if n_px > 0 && raw_f32_chw.len() >= n_px * 4 {
        (raw_f32_chw.len() / (n_px * 4)).clamp(1, 15) as u16
    } else {
        1
    };
    let spp: u16 = if return_mask { data_spp + 1 } else { data_spp };
    let pixel_bytes = n_px * (spp as usize) * 4;
    let photometric = GeoTiffPhotometric::MinIsBlack;
    let extra_samples_count: u16 = spp.saturating_sub(1);
    let mut extra_samples = Vec::with_capacity(extra_samples_count as usize);
    for idx in 0..extra_samples_count {
        let is_mask = return_mask && idx + 1 == extra_samples_count;
        extra_samples.push(if is_mask { 2u16 } else { 0u16 });
    }
    let spec = GeoTiffSpec {
        width,
        height,
        bands: spp,
        sample: GeoTiffSample::F32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric,
        extra_samples: &extra_samples,
        nodata: Some("nan"),
        bbox,
        epsg,
    };
    let alpha_plane = alpha_mask.filter(|a| a.len() >= n_px);
    write_geotiff_with_options(&spec, options, |buf| {
        if spp == 1 && !return_mask {
            let take = (pixel_bytes.min(raw_f32_chw.len()) / 4) * 4;
            buf.put_slice(&raw_f32_chw[..take]);
            if take < pixel_bytes {
                let rem_f32 = (pixel_bytes - take) / 4;
                for _ in 0..rem_f32 {
                    buf.put_f32_le(f32::NAN);
                }
            }
        } else {
            let data_spp_us = data_spp as usize;
            let plane_bytes = n_px * 4;
            let valid_le = 255.0f32.to_le_bytes();
            let zero_le = 0.0f32.to_le_bytes();
            for px in 0..n_px {
                let px_off = px * 4;
                let mut any_valid = false;
                for b in 0..data_spp_us {
                    let off = b * plane_bytes + px_off;
                    if off + 4 <= raw_f32_chw.len() {
                        let sl = &raw_f32_chw[off..off + 4];
                        if return_mask
                            && !any_valid
                            && f32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]).is_finite()
                        {
                            any_valid = true;
                        }
                        buf.put_slice(sl);
                    } else {
                        buf.put_f32_le(f32::NAN);
                    }
                }
                if return_mask {
                    if let Some(alpha) = alpha_plane {
                        let a = alpha[px];
                        let m = if any_valid && a.is_finite() && a > 0.0 {
                            a.clamp(0.0, 255.0)
                        } else {
                            0.0
                        };
                        buf.put_f32_le(m);
                    } else {
                        buf.put_slice(if any_valid { &valid_le } else { &zero_le });
                    }
                }
            }
        }
    })
}

/// Encode a CHW `.npy` payload (any of the 10 numeric NumPy dtypes including `|u8`/`<u8`/`<i8`)
/// as a GeoTIFF using [`GeoTiffWriteOptions`], automatically upgrading to BigTIFF past 4 GiB.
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
pub fn encode_geotiff_from_npy_with_nodata_and_options(
    npy: &[u8],
    bounds: [f64; 4],
    epsg: u16,
    mask: bool,
    nodata: Option<&str>,
    options: GeoTiffWriteOptions,
) -> Option<Bytes> {
    if npy.get(..6)? != b"\x93NUMPY" {
        return None;
    }
    let major = *npy.get(6)?;
    let (hdr_off, head_len) = match major {
        1 => (10usize, usize::from(u16::from_le_bytes([*npy.get(8)?, *npy.get(9)?]))),
        2 | 3 => (
            12usize,
            u32::from_le_bytes([*npy.get(8)?, *npy.get(9)?, *npy.get(10)?, *npy.get(11)?]) as usize,
        ),
        _ => return None,
    };
    let head = std::str::from_utf8(npy.get(hdr_off..hdr_off.checked_add(head_len)?)?).ok()?;
    let data = npy.get(hdr_off + head_len..)?;
    let descr = head.split("'descr': '").nth(1)?.split('\'').next()?;
    let sample = match descr {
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
    let mut shape = head
        .split("'shape': (")
        .nth(1)?
        .split(')')
        .next()?
        .split(',')
        .filter_map(|n| n.trim().parse::<usize>().ok());
    let (bands, height, width) = (shape.next()?, shape.next()?, shape.next()?);
    let strip = width.checked_mul(height)?.checked_mul(sample.byte_width())?;
    if bands == 0 || bands > 64 || strip == 0 || data.len() != strip.checked_mul(bands)? {
        return None;
    }
    let has_mask_plane = mask && bands > 1;
    let use_internal_mask = has_mask_plane && uses_internal_mask_ifd(sample);
    let extra_alpha_band = has_mask_plane && !use_internal_mask;
    let data_bands = bands - usize::from(has_mask_plane);
    let out_bands = data_bands + usize::from(extra_alpha_band);
    let colour = data_bands == 3 && matches!(sample, GeoTiffSample::U8);
    let extra: Vec<u16> = (if colour { 3 } else { 1 }..out_bands)
        .map(|band| if extra_alpha_band && band + 1 == out_bands { 2 } else { 0 })
        .collect();
    let spec = GeoTiffSpec {
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        bands: out_bands as u16,
        sample,
        sample_format_tag: true,
        layout: GeoTiffLayout::Planar,
        photometric: if colour {
            GeoTiffPhotometric::Rgb
        } else {
            GeoTiffPhotometric::MinIsBlack
        },
        extra_samples: &extra,
        nodata: (!mask).then_some(nodata).flatten(),
        bbox: bounds,
        epsg,
    };
    let internal_mask = use_internal_mask.then(|| {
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
                    GeoTiffSample::F32 => cogzilla_raster::is_valid_mask_sample(f64::from(
                        f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    )),
                    GeoTiffSample::F64 => cogzilla_raster::is_valid_mask_sample(
                        f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]),
                    ),
                };
                u8::from(valid)
            })
            .collect::<Vec<u8>>()
    });
    let effective = downgrade_unsupported_compression(options);
    let (pixel_size, corner) = spec.pixel_size_and_corner();
    try_write_geotiff_placed_with_options_and_mask(
        &spec,
        GeoTiffPlacement::ScaleTiepoint { pixel_size, corner },
        effective,
        None,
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

pub fn encode_geotiff_from_f32_npy_with_options(
    npy: &[u8],
    bbox: [f64; 4],
    epsg: u16,
    return_mask: bool,
    options: GeoTiffWriteOptions,
) -> Option<Bytes> {
    let (shape, start) = cogzilla_raster::f32_npy_shape(npy)?;
    let [planes, height, width] = shape[..] else {
        return None;
    };
    let n_px = height.checked_mul(width)?;
    let body = npy.get(start..)?;
    if planes == 0 || body.len() != planes.checked_mul(n_px)?.checked_mul(4)? {
        return None;
    }
    let w = if options.is_uncompressed_strip() {
        (width as u32).clamp(1, 4096)
    } else {
        (width as u32).max(1)
    };
    let h = if options.is_uncompressed_strip() {
        (height as u32).clamp(1, 4096)
    } else {
        (height as u32).max(1)
    };
    if return_mask && planes >= 2 {
        let data_bytes = (planes - 1) * n_px * 4;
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
            body,
            bbox,
            epsg,
            return_mask,
            options,
        ))
    }
}


#[cfg(test)]
mod golden_tests {
    //! Byte-exact pins of `encode_geotiff_rgba` / `encode_geotiff_f32` output: every case records
    //! the exact length and a 128-bit FNV-1a digest of the encoded file.

    use super::{encode_geotiff_f32, encode_geotiff_rgba};
    use bytes::Bytes;

    
    const MERC: [f64; 4] = [-20037508.342789244, -7.081154551613622e-10, 0.0, 20037508.342789244];
    const UTM: [f64; 4] = [399960.0, 4890240.0, 509760.0, 5000040.0];
    const GEO: [f64; 4] = [8.25, 45.5, 9.75, 46.125];
    const ANTIMERIDIAN: [f64; 4] = [170.0, -10.5, -170.0, 10.25];

    fn fnv1a_128(bytes: &[u8]) -> u128 {
        let mut hash: u128 = 0x6c62272e07bb014262b821756295c58d;
        for &b in bytes {
            hash ^= u128::from(b);
            hash = hash.wrapping_mul(0x0000000001000000000000000000013b);
        }
        hash
    }

    /// Deterministic byte stream (64-bit LCG, high byte of each step).
    fn noise(seed: u64, len: usize) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (state >> 56) as u8
            })
            .collect()
    }

    #[derive(Clone, Copy)]
    enum Alpha {
        Opaque,
        Mixed,
        Clear,
    }

    fn rgba(seed: u64, w: usize, h: usize, gray: bool, alpha: Alpha) -> Vec<u8> {
        let mut px = noise(seed, w * h * 4);
        for (i, p) in px.chunks_exact_mut(4).enumerate() {
            if gray {
                p[1] = p[0];
                p[2] = p[0];
            }
            p[3] = match alpha {
                Alpha::Opaque => 255,
                Alpha::Mixed => [0, 255, 0, 128, 255][i % 5],
                Alpha::Clear => 0,
            };
        }
        px
    }

    /// Band-major little-endian `f32` planes; with `holes`, some pixels are NaN in every band
    /// (mask 0), some in one band only (mask stays valid), and one sample is infinite.
    fn f32_chw(seed: u64, w: usize, h: usize, bands: usize, holes: bool) -> Vec<u8> {
        let n_px = w * h;
        let raw = noise(seed, n_px * bands * 2);
        let mut out = Vec::with_capacity(n_px * bands * 4);
        for b in 0..bands {
            for px in 0..n_px {
                let i = (b * n_px + px) * 2;
                let mut v = f32::from(u16::from_le_bytes([raw[i], raw[i + 1]])) / 97.0 - 300.0;
                if holes {
                    if px % 4 == 1 || (px % 7 == 3 && b == 0) {
                        v = f32::NAN;
                    } else if px % 11 == 5 && b + 1 == bands {
                        v = f32::INFINITY;
                    }
                }
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    fn cases() -> Vec<(&'static str, Bytes)> {
        let mut out: Vec<(&'static str, Bytes)> = Vec::new();
        let mut rgba_case = |name, w: u32, h: u32, px: &[u8], bbox, epsg, mask| {
            out.push((name, encode_geotiff_rgba(w, h, px, bbox, epsg, mask)));
        };
        let colour = rgba(1, 8, 8, false, Alpha::Opaque);
        rgba_case("rgba colour opaque 8x8 3857", 8, 8, &colour, MERC, 3857, false);
        rgba_case("rgba colour opaque 8x8 3857 mask", 8, 8, &colour, MERC, 3857, true);
        let colour_holes = rgba(2, 8, 8, false, Alpha::Mixed);
        rgba_case("rgba colour transparent 8x8 3857", 8, 8, &colour_holes, MERC, 3857, false);
        rgba_case("rgba colour transparent 8x8 3857 mask", 8, 8, &colour_holes, MERC, 3857, true);
        let gray = rgba(3, 8, 8, true, Alpha::Opaque);
        rgba_case("rgba gray opaque 8x8 4326", 8, 8, &gray, GEO, 4326, false);
        rgba_case("rgba gray opaque 8x8 4326 mask", 8, 8, &gray, GEO, 4326, true);
        // Gray detection only looks at pixels with alpha > 0: colour under transparent pixels.
        let mut gray_holes = rgba(4, 8, 8, true, Alpha::Mixed);
        for p in gray_holes.chunks_exact_mut(4).filter(|p| p[3] == 0) {
            p[1] = p[0].wrapping_add(17);
        }
        rgba_case("rgba gray transparent 8x8 4326", 8, 8, &gray_holes, GEO, 4326, false);
        rgba_case("rgba gray transparent 8x8 4326 mask", 8, 8, &gray_holes, GEO, 4326, true);
        let clear = rgba(5, 8, 8, true, Alpha::Clear);
        rgba_case("rgba all transparent 8x8 3857", 8, 8, &clear, MERC, 3857, false);
        rgba_case("rgba all transparent 8x8 3857 mask", 8, 8, &clear, MERC, 3857, true);
        let wide = rgba(6, 7, 3, false, Alpha::Mixed);
        rgba_case("rgba colour 7x3 4326", 7, 3, &wide, GEO, 4326, false);
        rgba_case("rgba colour 7x3 4326 mask", 7, 3, &wide, GEO, 4326, true);
        rgba_case("rgba colour 7x3 antimeridian 4326 mask", 7, 3, &wide, ANTIMERIDIAN, 4326, true);
        rgba_case("rgba colour 7x3 antimeridian 3857 mask", 7, 3, &wide, ANTIMERIDIAN, 3857, true);
        rgba_case("rgba colour 7x3 32633", 7, 3, &wide, UTM, 32633, false);
        rgba_case("rgba colour 7x3 4269 geographic", 7, 3, &wide, GEO, 4269, false);
        rgba_case("rgba colour 7x3 unknown epsg", 7, 3, &wide, GEO, 1, true);
        let tall = rgba(7, 3, 9, true, Alpha::Mixed);
        rgba_case("rgba gray 3x9 3857 mask", 3, 9, &tall, MERC, 3857, true);
        // Buffer shorter than width*height*4: the strip is zero-padded.
        rgba_case("rgba colour short buffer", 8, 8, &colour[..100], MERC, 3857, false);
        rgba_case("rgba colour short buffer mask", 8, 8, &colour_holes[..101], MERC, 3857, true);
        rgba_case("rgba gray short buffer", 8, 8, &gray[..100], MERC, 3857, false);
        rgba_case("rgba gray short buffer mask", 8, 8, &gray[..102], MERC, 3857, true);
        // Buffer longer than width*height*4: the tail is ignored.
        rgba_case("rgba colour long buffer", 4, 8, &colour, MERC, 3857, false);
        rgba_case("rgba colour long buffer mask", 4, 8, &colour, MERC, 3857, true);
        rgba_case("rgba empty buffer", 2, 2, &[], MERC, 3857, true);
        // Dimensions clamp to 1..=4096.
        rgba_case("rgba zero width", 0, 4, &colour, MERC, 3857, false);
        rgba_case("rgba zero size mask", 0, 0, &colour, GEO, 4326, true);
        rgba_case("rgba 5000x2 clamps to 4096", 5000, 2, &colour, MERC, 3857, true);
        rgba_case("rgba 2x5000 clamps to 4096", 2, 5000, &gray, GEO, 4326, false);
        rgba_case("rgba degenerate bbox", 8, 8, &colour, [5.0, 5.0, 5.0, 5.0], 4326, false);

        let mut f32_case = |name, w: u32, h: u32, data: &[u8], bbox, epsg, mask| {
            out.push((name, encode_geotiff_f32(w, h, data, bbox, epsg, mask)));
        };
        let one = f32_chw(11, 8, 8, 1, false);
        f32_case("f32 1 band 8x8 3857", 8, 8, &one, MERC, 3857, false);
        f32_case("f32 1 band 8x8 3857 mask", 8, 8, &one, MERC, 3857, true);
        let one_holes = f32_chw(12, 8, 8, 1, true);
        f32_case("f32 1 band holes 8x8 4326", 8, 8, &one_holes, GEO, 4326, false);
        f32_case("f32 1 band holes 8x8 4326 mask", 8, 8, &one_holes, GEO, 4326, true);
        let two = f32_chw(13, 8, 8, 2, true);
        f32_case("f32 2 bands 8x8 3857", 8, 8, &two, MERC, 3857, false);
        f32_case("f32 2 bands 8x8 3857 mask", 8, 8, &two, MERC, 3857, true);
        let three = f32_chw(14, 7, 3, 3, true);
        f32_case("f32 3 bands 7x3 4326", 7, 3, &three, GEO, 4326, false);
        f32_case("f32 3 bands 7x3 4326 mask", 7, 3, &three, GEO, 4326, true);
        f32_case("f32 3 bands 7x3 antimeridian 4326", 7, 3, &three, ANTIMERIDIAN, 4326, false);
        f32_case("f32 3 bands 7x3 antimeridian 3857", 7, 3, &three, ANTIMERIDIAN, 3857, false);
        f32_case("f32 3 bands 7x3 32633 mask", 7, 3, &three, UTM, 32633, true);
        f32_case("f32 3 bands 7x3 4269 geographic", 7, 3, &three, GEO, 4269, false);
        f32_case("f32 3 bands 7x3 unknown epsg", 7, 3, &three, GEO, 1, true);
        let four = f32_chw(15, 3, 9, 4, true);
        f32_case("f32 4 bands 3x9 3857", 3, 9, &four, MERC, 3857, false);
        f32_case("f32 4 bands 3x9 3857 mask", 3, 9, &four, MERC, 3857, true);
        let five = f32_chw(16, 4, 4, 5, true);
        f32_case("f32 5 bands 4x4 3857", 4, 4, &five, MERC, 3857, false);
        f32_case("f32 5 bands 4x4 3857 mask", 4, 4, &five, MERC, 3857, true);
        // More than 15 planes: the band count clamps to 15.
        let many = f32_chw(17, 2, 2, 17, false);
        f32_case("f32 17 bands 2x2 clamps to 15", 2, 2, &many, MERC, 3857, false);
        f32_case("f32 17 bands 2x2 clamps to 15 mask", 2, 2, &many, MERC, 3857, true);
        // Buffer shorter than one plane: one band, NaN-padded.
        f32_case("f32 short buffer", 8, 8, &one[..100], MERC, 3857, false);
        f32_case("f32 short ragged buffer", 8, 8, &one[..103], MERC, 3857, false);
        f32_case("f32 short buffer mask", 8, 8, &one_holes[..100], MERC, 3857, true);
        f32_case("f32 empty buffer", 2, 2, &[], MERC, 3857, false);
        f32_case("f32 empty buffer mask", 2, 2, &[], GEO, 4326, true);
        // Trailing partial plane: the band count rounds down and the tail is ignored.
        f32_case("f32 2.5 planes", 8, 8, &two[..two.len() - 30], MERC, 3857, false);
        f32_case("f32 1 band ragged tail", 8, 8, &two[..one.len() + 6], MERC, 3857, false);
        f32_case("f32 2.5 planes mask", 4, 8, &two[..320], MERC, 3857, true);
        // Dimensions clamp to 1..=4096.
        f32_case("f32 zero width", 0, 4, &one, MERC, 3857, false);
        f32_case("f32 zero size mask", 0, 0, &one, GEO, 4326, true);
        f32_case("f32 5000x1 clamps to 4096", 5000, 1, &one, MERC, 3857, true);
        f32_case("f32 1x5000 clamps to 4096", 1, 5000, &one, GEO, 4326, false);
        f32_case("f32 degenerate bbox", 8, 8, &one, [5.0, 5.0, 5.0, 5.0], 4326, false);
        out
    }

    /// `(case, exact byte length, FNV-1a 128 of the bytes)`.
    #[rustfmt::skip]
    const GOLDEN: &[(&str, usize, u128)] = &[
        ("rgba colour opaque 8x8 3857", 472, 0x40b39d95e1dd8242cd4e61314b2c883e),
        ("rgba colour opaque 8x8 3857 mask", 550, 0xf2788e72fef190c2149992bd0ad51142),
        ("rgba colour transparent 8x8 3857", 472, 0x9ea75746088952c6fd1c2110644f8033),
        ("rgba colour transparent 8x8 3857 mask", 550, 0x0daaeb6cb274306c0bb60d18c0313598),
        ("rgba gray opaque 8x8 4326", 338, 0x2794fc34fb532e35d94759148881cdea),
        ("rgba gray opaque 8x8 4326 mask", 414, 0x8db51fc3e8a7f4d72a4c1972c2b997e4),
        ("rgba gray transparent 8x8 4326", 338, 0x7493896440638fc67fb76cef663c8efd),
        ("rgba gray transparent 8x8 4326 mask", 414, 0x9319f6be7aa1a7b185529ec0ac966d8e),
        ("rgba all transparent 8x8 3857", 472, 0x2b4daaa07709ef679a011a6f8c8bcc58),
        ("rgba all transparent 8x8 3857 mask", 550, 0xa94bbefbb0a18655d44f2a5190253fc6),
        ("rgba colour 7x3 4326", 343, 0x076b1662af032024a2adeb99dadc0ca5),
        ("rgba colour 7x3 4326 mask", 378, 0x1e3ca78cdc500be2e43a2db7d16c7e51),
        ("rgba colour 7x3 antimeridian 4326 mask", 378, 0x7978095b925f0cb102652db90ecc241e),
        ("rgba colour 7x3 antimeridian 3857 mask", 378, 0x6020e3a1afdc59f9484f145772bbb8b2),
        ("rgba colour 7x3 32633", 343, 0xe73936a6b077f9bd9848725a02c50344),
        ("rgba colour 7x3 4269 geographic", 343, 0x6a0ec148dad417d07ff62d403dc9a944),
        ("rgba colour 7x3 unknown epsg", 378, 0x590b512ee96a0a1eedb1333cfaf81a39),
        ("rgba gray 3x9 3857 mask", 340, 0xf88e601763d18fab5dd4cb008a765fd8),
        ("rgba colour short buffer", 472, 0xe1df2d707d22aaccc0a616b02d35bc34),
        ("rgba colour short buffer mask", 550, 0x41fc6a168ec981eae90169704fb6fd16),
        ("rgba gray short buffer", 338, 0x16b6a1de3f464a033cc7b15f5ec0a1c5),
        ("rgba gray short buffer mask", 414, 0x19d4b5c05f9ce6a4e6150105b0cf3c70),
        ("rgba colour long buffer", 376, 0x6dfd48bae9edc6882312c2e69452dd5d),
        ("rgba colour long buffer mask", 422, 0xcfdc98d6088fd5459184a0b51dc54faa),
        ("rgba empty buffer", 310, 0xaa88dbae3e02844be81b95f5a3674e63),
        ("rgba zero width", 292, 0xd385a0fd37e237113d972b6fdff74d24),
        ("rgba zero size mask", 298, 0x1c3546afc2f5571eed355c28ee240086),
        ("rgba 5000x2 clamps to 4096", 33062, 0x37a63c2171ea4e25e7c3486ea9dbbd1a),
        ("rgba 2x5000 clamps to 4096", 8466, 0x91a0617ef64144c3b603af220996a770),
        ("rgba degenerate bbox", 472, 0x3355ba441ba3ada133eafe2c30eba037),
        ("f32 1 band 8x8 3857", 554, 0xdde4d748674ef2bc81d021240a98ebcf),
        ("f32 1 band 8x8 3857 mask", 822, 0x08db91822f415632d017d03b0bdf0c44),
        ("f32 1 band holes 8x8 4326", 554, 0x73fa21f219cfcb212fd0c1e6cca7c510),
        ("f32 1 band holes 8x8 4326 mask", 822, 0xe58604386c30557b1ce5dbc5dfdfa66f),
        ("f32 2 bands 8x8 3857", 822, 0xfd4ce31b6df242eeb08d326262699eac),
        ("f32 2 bands 8x8 3857 mask", 1090, 0x11265b727a01fe9311caf16178e1ac38),
        ("f32 3 bands 7x3 4326", 574, 0x0c890f0aa9924e51f88e4f308d1348c2),
        ("f32 3 bands 7x3 4326 mask", 668, 0x8a401a604a138d3f2e1ec5dea40727fc),
        ("f32 3 bands 7x3 antimeridian 4326", 574, 0x95d0d5edc0507cd44bb6154c2b0c3cb1),
        ("f32 3 bands 7x3 antimeridian 3857", 574, 0xa89793beb7fec3fd6cffcda94e003f8d),
        ("f32 3 bands 7x3 32633 mask", 668, 0x4535b7b0062e7d069cecc358c66c4f4f),
        ("f32 3 bands 7x3 4269 geographic", 574, 0x5abb9c439762c34563b8bdedfd76d8d1),
        ("f32 3 bands 7x3 unknown epsg", 668, 0xdb6fe5cae20f1df19914485f82cae1ac),
        ("f32 4 bands 3x9 3857", 764, 0xc4bf027ac462ad26a47c425ad6cb078a),
        ("f32 4 bands 3x9 3857 mask", 878, 0x5cb9dbbfdb3238bd60657adf68bcb841),
        ("f32 5 bands 4x4 3857", 658, 0x205b3b62431759c71f590198d3831d3c),
        ("f32 5 bands 4x4 3857 mask", 728, 0x74f1828bfabd673cde86a4fc34f5d3ed),
        ("f32 17 bands 2x2 clamps to 15", 638, 0x2a738330881c87d8e93c49f6ade4e1e8),
        ("f32 17 bands 2x2 clamps to 15 mask", 660, 0x61e6dcc95dccf30856b256f2c8cc804a),
        ("f32 short buffer", 554, 0x1be98b50444e6b34ec3b712059699c72),
        ("f32 short ragged buffer", 554, 0x1be98b50444e6b34ec3b712059699c72),
        ("f32 short buffer mask", 822, 0xdafcc46b7bc612559c77c3783340626a),
        ("f32 empty buffer", 314, 0xa26b64f76a69388a8bcb8436089db1bf),
        ("f32 empty buffer mask", 342, 0xdde2eb1040e5b226fb4653f317f95ae7),
        ("f32 2.5 planes", 554, 0x0b296f29fb92d4025d623bdc68dca791),
        ("f32 1 band ragged tail", 554, 0x0b296f29fb92d4025d623bdc68dca791),
        ("f32 2.5 planes mask", 706, 0x15259173be79ae4d8dcd26193187e3ac),
        ("f32 zero width", 638, 0xe1a00199c0d3744b183d8994904236e8),
        ("f32 zero size mask", 468, 0x9a8bb8bbb1d3f5199de9019207180a83),
        ("f32 5000x1 clamps to 4096", 33078, 0xd67aadf53f8cbde3572bd480f11453c9),
        ("f32 1x5000 clamps to 4096", 16682, 0xc2d46d38acc6ae0e082da46b4bf4970b),
        ("f32 degenerate bbox", 554, 0x3b22078a2854a2e35ee1684eeb246636),
    ];

    #[test]
    fn existing_geotiff_encoders_are_byte_stable() {
        let cases = cases();
        if std::env::var_os("COGZILLA_PRINT_GEOTIFF_GOLDEN").is_some() {
            for (name, bytes) in &cases {
                println!("        ({name:?}, {}, 0x{:032x}),", bytes.len(), fnv1a_128(bytes));
            }
        }
        assert_eq!(cases.len(), GOLDEN.len(), "golden table and case list differ in length");
        for ((name, bytes), (want_name, want_len, want_hash)) in cases.iter().zip(GOLDEN) {
            assert_eq!(name, want_name, "golden table order");
            assert_eq!(bytes.len(), *want_len, "{name}: length changed");
            assert_eq!(fnv1a_128(bytes), *want_hash, "{name}: bytes changed");
        }
    }

    /// The digest is only a pin if it distinguishes neighbouring files.
    #[test]
    fn golden_digest_is_sensitive_to_single_bytes() {
        let a = noise(1, 512);
        let mut b = a.clone();
        b[511] ^= 1;
        assert_ne!(fnv1a_128(&a), fnv1a_128(&b));
        assert_eq!(fnv1a_128(b""), 0x6c62272e07bb014262b821756295c58d);
        assert_eq!(fnv1a_128(b"a"), 0xd228cb696f1a8caf78912b704e4a8964);
    }
}

#[cfg(test)]
mod writer_tests {
    //! Reads `write_geotiff` output back, both with a minimal IFD walker (tag order, counts,
    //! offsets inside the file) and with `cogzilla_tiff::parse_cog`.

    use bytes::BufMut;
    use cogzilla_raster::SampleType;
    use crate::{PlanarConfig, parse_cog};

    fn test_encode_npy_header(descr: &str, shape: &[usize]) -> Vec<u8> {
        let mut s = String::from("(");
        for (i, d) in shape.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(&d.to_string());
        }
        if shape.len() == 1 {
            s.push(',');
        }
        s.push(')');
        let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {s}, }}");
        let total_unpadded = 10 + dict.len() + 1;
        let pad = (64 - (total_unpadded % 64)) % 64;
        for _ in 0..pad {
            dict.push(' ');
        }
        dict.push('\n');
        let mut out = Vec::with_capacity(10 + dict.len());
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        out.extend_from_slice(dict.as_bytes());
        out
    }

    pub(super) fn test_encode_npy_f32_header(bands: usize, height: u32, width: u32) -> Vec<u8> {
        test_encode_npy_header("<f4", &[bands, height as usize, width as usize])
    }

    use super::*;

    const GEO: [f64; 4] = [8.0, 45.0, 9.0, 46.0];
    const MERC: [f64; 4] = [-1000.0, 2000.0, 3000.0, 5000.0];

    struct Entry {
        tag: u16,
        ty: u16,
        count: u32,
        value: [u8; 4],
    }

    struct Ifd<'a> {
        file: &'a [u8],
        entries: Vec<Entry>,
        /// End of the IFD itself (after the next-IFD pointer).
        end: usize,
    }

    fn u16_at(b: &[u8], at: usize) -> u16 {
        u16::from_le_bytes([b[at], b[at + 1]])
    }

    fn u32_at(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
    }

    /// Walk the single IFD, checking the header and that tags strictly ascend.
    fn read_ifd(file: &[u8]) -> Ifd<'_> {
        assert_eq!(&file[..4], b"II\x2a\x00", "little-endian Classic TIFF magic");
        let at = u32_at(file, 4) as usize;
        assert_eq!(at, 8);
        let n = u16_at(file, at) as usize;
        let entries: Vec<Entry> = (0..n)
            .map(|i| {
                let e = at + 2 + 12 * i;
                Entry {
                    tag: u16_at(file, e),
                    ty: u16_at(file, e + 2),
                    count: u32_at(file, e + 4),
                    value: [file[e + 8], file[e + 9], file[e + 10], file[e + 11]],
                }
            })
            .collect();
        assert!(entries.windows(2).all(|w| w[0].tag < w[1].tag), "tags strictly ascending");
        let end = at + 2 + 12 * n + 4;
        assert_eq!(u32_at(file, end - 4), 0, "no second IFD");
        Ifd { file, entries, end }
    }

    impl Ifd<'_> {
        fn tags(&self) -> Vec<u16> {
            self.entries.iter().map(|e| e.tag).collect()
        }

        fn entry(&self, tag: u16) -> &Entry {
            self.entries.iter().find(|e| e.tag == tag).unwrap_or_else(|| panic!("tag {tag} missing"))
        }

        fn has(&self, tag: u16) -> bool {
            self.entries.iter().any(|e| e.tag == tag)
        }

        /// File range of an out-of-line value, `None` when it sits in the entry.
        fn out_of_line(&self, e: &Entry) -> Option<std::ops::Range<usize>> {
            let size = match e.ty {
                2 => 1,
                3 => 2,
                4 => 4,
                12 => 8,
                other => panic!("unexpected field type {other} on tag {}", e.tag),
            } * e.count as usize;
            (size > 4).then(|| {
                let at = u32::from_le_bytes(e.value) as usize;
                assert_eq!(at % 2, 0, "tag {} value on a word boundary", e.tag);
                assert!(at >= self.end && at + size <= self.file.len(), "tag {} value in file", e.tag);
                at..at + size
            })
        }

        fn payload(&self, tag: u16, ty: u16) -> Vec<u8> {
            let e = self.entry(tag);
            assert_eq!(e.ty, ty, "field type of tag {tag}");
            match self.out_of_line(e) {
                Some(range) => self.file[range].to_vec(),
                None => {
                    let size = e.count as usize * if ty == 4 { 4 } else { ty as usize - 1 };
                    e.value[..size].to_vec()
                }
            }
        }

        fn shorts(&self, tag: u16) -> Vec<u16> {
            self.payload(tag, 3).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
        }

        fn longs(&self, tag: u16) -> Vec<u32> {
            self.payload(tag, 4).chunks_exact(4).map(|c| u32_at(c, 0)).collect()
        }

        fn doubles(&self, tag: u16) -> Vec<f64> {
            self.payload(tag, 12)
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect()
        }
    }

    fn sample_type(sample: GeoTiffSample) -> SampleType {
        match sample {
            GeoTiffSample::U8 => SampleType::Uint8,
            GeoTiffSample::I8 => SampleType::Int8,
            GeoTiffSample::U16 => SampleType::Uint16,
            GeoTiffSample::I16 => SampleType::Int16,
            GeoTiffSample::U32 => SampleType::Uint32,
            GeoTiffSample::I32 => SampleType::Int32,
            GeoTiffSample::U64 => SampleType::Uint64,
            GeoTiffSample::I64 => SampleType::Int64,
            GeoTiffSample::F32 => SampleType::Float32,
            GeoTiffSample::F64 => SampleType::Float64,
        }
    }

    /// Distinct bytes per position so a misplaced strip cannot go unnoticed.
    fn pixels(spec: &GeoTiffSpec<'_>) -> Vec<u8> {
        (0..spec.pixel_bytes()).map(|i| (i * 31 + 7) as u8).collect()
    }

    /// Write `spec` + `data` and check everything that must hold for any spec. Returns the file.
    fn write_and_check(spec: &GeoTiffSpec<'_>, data: &[u8]) -> Bytes {
        assert_eq!(data.len(), spec.pixel_bytes());
        let file = write_geotiff(spec, |buf| buf.put_slice(data));
        let ifd = read_ifd(&file);
        let bands = spec.bands as usize;
        let planar = spec.layout == GeoTiffLayout::Planar && bands > 1;

        let mut want_tags = vec![256, 257, 258, 259, 262, 273, 277, 278, 279, 284];
        if !spec.extra_samples.is_empty() {
            want_tags.push(338);
        }
        if spec.sample_format_tag {
            want_tags.push(339);
        }
        want_tags.extend([33550, 33922, 34735]);
        if spec.nodata.is_some() {
            want_tags.push(42113);
        }
        assert_eq!(ifd.tags(), want_tags);

        assert_eq!(ifd.longs(256), [spec.width]);
        assert_eq!(ifd.longs(257), [spec.height]);
        assert_eq!(ifd.shorts(258), vec![spec.sample.bits(); bands]);
        assert_eq!(ifd.shorts(259), [1]);
        assert_eq!(ifd.shorts(262), [spec.photometric as u16]);
        assert_eq!(ifd.shorts(277), [spec.bands]);
        assert_eq!(ifd.longs(278), [spec.height]);
        assert_eq!(ifd.shorts(284), [if planar { 2 } else { 1 }]);
        if !spec.extra_samples.is_empty() {
            assert_eq!(ifd.shorts(338), spec.extra_samples);
        }
        if spec.sample_format_tag {
            assert_eq!(ifd.shorts(339), vec![spec.sample.format(); bands]);
        }

        // Strips: after every tag value, back to back, ending exactly at end of file, and
        // holding the input bytes in order.
        let offsets = ifd.longs(273);
        let counts = ifd.longs(279);
        let n_strips = if planar { bands } else { 1 };
        assert_eq!(offsets.len(), n_strips);
        assert_eq!(counts.len(), n_strips);
        let meta_end = ifd
            .entries
            .iter()
            .filter_map(|e| ifd.out_of_line(e))
            .map(|r| r.end)
            .max()
            .unwrap();
        // (rounded up to a word boundary after odd-length GDAL_NODATA text)
        assert_eq!(
            offsets[0] as usize,
            meta_end.next_multiple_of(2),
            "pixels follow the last tag value"
        );
        let mut at = offsets[0] as usize;
        for (&off, &count) in offsets.iter().zip(&counts) {
            assert_eq!(off as usize, at);
            assert_eq!(count as usize, data.len() / n_strips);
            at += count as usize;
        }
        assert_eq!(at, file.len());
        assert_eq!(&file[offsets[0] as usize..], data);

        // Georeferencing tail.
        let dx = (spec.bbox[2] - spec.bbox[0]) / f64::from(spec.width);
        let dy = (spec.bbox[3] - spec.bbox[1]) / f64::from(spec.height);
        assert_eq!(ifd.doubles(33550), [dx, dy, 0.0]);
        assert_eq!(ifd.doubles(33922), [0.0, 0.0, 0.0, spec.bbox[0], spec.bbox[3], 0.0]);
        let (model, key) = if spec.epsg == 4326 { (2, 2048) } else { (1, 3072) };
        assert_eq!(
            ifd.shorts(34735),
            [1, 1, 0, 3, 1024, 0, 1, model, 1025, 0, 1, 1, key, 0, 1, spec.epsg]
        );
        if let Some(nodata) = spec.nodata {
            let mut want = nodata.as_bytes().to_vec();
            want.push(0);
            assert_eq!(ifd.payload(42113, 2), want);
        }

        // The repo's own reader agrees.
        let index = parse_cog(&file).expect("cogzilla-tiff opens the file");
        assert_eq!(index.ifds.len(), 1);
        assert!(index.is_georeferenced);
        let full = index.full_res();
        assert_eq!((full.width, full.height), (spec.width, spec.height));
        assert_eq!(full.samples_per_pixel, spec.bands);
        assert_eq!(full.sample_type, sample_type(spec.sample));
        assert_eq!(
            full.planar_config,
            if planar { PlanarConfig::Planar } else { PlanarConfig::Chunky }
        );
        assert!(full.is_stripped);
        assert_eq!((full.tile_width, full.tile_height), (spec.width, spec.height));
        assert_eq!(full.photometric, spec.photometric as u16);
        assert_eq!(full.extra_samples, spec.extra_samples);
        for band in 0..n_strips {
            assert_eq!(
                full.tile_byte_range(0, 0, band as u16),
                Some((u64::from(offsets[band]), counts[band]))
            );
        }
        assert_eq!(full.pixel_to_crs_pt(0.0, 0.0), (spec.bbox[0], spec.bbox[3]));
        let (x1, y1) = full.pixel_to_crs_pt(f64::from(spec.width), f64::from(spec.height));
        assert!((x1 - spec.bbox[2]).abs() < 1e-9 && (y1 - spec.bbox[1]).abs() < 1e-9);
        if spec.epsg == 4326 {
            assert_eq!(index.geo_keys.model_type, Some(2));
            assert_eq!(index.geo_keys.geographic_type, Some(4326));
        } else {
            assert_eq!(index.geo_keys.model_type, Some(1));
            assert_eq!(index.geo_keys.projected_cs_type, Some(spec.epsg));
        }
        match spec.nodata {
            None => assert_eq!(index.nodata, None),
            Some("nan") => assert!(index.nodata.is_some_and(f32::is_nan)),
            Some(text) => assert_eq!(index.nodata, text.parse::<f32>().ok()),
        }
        file
    }

    fn planar(
        sample: GeoTiffSample,
        bands: u16,
        photometric: GeoTiffPhotometric,
        extra_samples: &[u16],
    ) -> GeoTiffSpec<'_> {
        GeoTiffSpec {
            width: 5,
            height: 3,
            bands,
            sample,
            sample_format_tag: true,
            layout: GeoTiffLayout::Planar,
            photometric,
            extra_samples,
            nodata: None,
            bbox: GEO,
            epsg: 4326,
        }
    }

    #[test]
    fn planar_single_band_uint16_is_one_inline_strip() {
        let spec = planar(GeoTiffSample::U16, 1, GeoTiffPhotometric::MinIsBlack, &[]);
        let file = write_and_check(&spec, &pixels(&spec));
        let ifd = read_ifd(&file);
        // One band is written as chunky with StripOffsets / StripByteCounts in their entries.
        assert_eq!(ifd.shorts(284), [1]);
        assert_eq!(ifd.entry(273).count, 1);
        assert_eq!(ifd.longs(279), [5 * 3 * 2]);
        assert_eq!(ifd.shorts(258), [16]);
        assert_eq!(ifd.shorts(339), [1]);
        assert!(!ifd.has(338));
        // 14 entries, nothing out of line but the 104-byte geo tail.
        assert_eq!(file.len(), 8 + 2 + 12 * 14 + 4 + 104 + 30);
    }

    #[test]
    fn planar_rgb_uint8_with_mask_band() {
        let spec = planar(GeoTiffSample::U8, 4, GeoTiffPhotometric::Rgb, &[2]);
        let data = pixels(&spec);
        let file = write_and_check(&spec, &data);
        let ifd = read_ifd(&file);
        assert_eq!(ifd.shorts(262), [2]);
        assert_eq!(ifd.shorts(284), [2]);
        assert_eq!(ifd.shorts(338), [2]);
        assert_eq!(ifd.shorts(258), [8, 8, 8, 8]);
        let offsets = ifd.longs(273);
        assert_eq!(ifd.longs(279), [15, 15, 15, 15]);
        // Each strip is one whole band of the band-major input.
        for (band, &off) in offsets.iter().enumerate() {
            assert_eq!(&file[off as usize..off as usize + 15], &data[band * 15..(band + 1) * 15]);
        }
    }

    #[test]
    fn planar_two_band_int16() {
        let spec = planar(GeoTiffSample::I16, 2, GeoTiffPhotometric::MinIsBlack, &[0]);
        let file = write_and_check(&spec, &pixels(&spec));
        let ifd = read_ifd(&file);
        // Two SHORTs fit in the entry; two LONG strip offsets do not.
        assert!(ifd.out_of_line(ifd.entry(258)).is_none());
        assert!(ifd.out_of_line(ifd.entry(339)).is_none());
        assert!(ifd.out_of_line(ifd.entry(273)).is_some());
        assert!(ifd.out_of_line(ifd.entry(279)).is_some());
        assert_eq!(ifd.shorts(258), [16, 16]);
        assert_eq!(ifd.shorts(339), [2, 2]);
        assert_eq!(ifd.shorts(338), [0]);
        assert_eq!(ifd.longs(279), [30, 30]);
    }

    #[test]
    fn planar_float64() {
        let one = planar(GeoTiffSample::F64, 1, GeoTiffPhotometric::MinIsBlack, &[]);
        let file = write_and_check(&one, &pixels(&one));
        let ifd = read_ifd(&file);
        assert_eq!((ifd.shorts(258), ifd.shorts(339)), (vec![64], vec![3]));
        assert_eq!(ifd.longs(279), [5 * 3 * 8]);

        // Five data bands and a mask: every SHORT array is out of line.
        let six = planar(GeoTiffSample::F64, 6, GeoTiffPhotometric::MinIsBlack, &[0, 0, 0, 0, 2]);
        let file = write_and_check(&six, &pixels(&six));
        let ifd = read_ifd(&file);
        for tag in [258, 338, 339, 273, 279] {
            assert!(ifd.out_of_line(ifd.entry(tag)).is_some(), "tag {tag}");
        }
        assert_eq!(ifd.longs(279), [120; 6]);
    }

    #[test]
    fn non_uint8_three_band_geotiffs_use_minisblack_matching_gdal() {
        use cogzilla_raster::SampleType as T;
        let bbox = [0.0, 0.0, 2.0, 1.0];
        let f32s: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        // 3-band Float32 with mask -> MinIsBlack (1), ExtraSamples=[0, 0, 2]
        let f32_tif = encode_geotiff_f32(2, 1, &f32s, bbox, 4326, true);
        let ifd = read_ifd(&f32_tif);
        assert_eq!(ifd.shorts(262), [1]);
        assert_eq!(ifd.shorts(338), [0, 0, 2]);
        // 3-band Float64 with mask -> MinIsBlack (1), ExtraSamples=[0, 0] + internal 1-bit mask IFD (#1158)
        let f64_tif = write_geotiff_typed_f64(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            3,
            T::Float64,
            GeoTiffGridSpec::uncompressed(2, 1, bbox, 4326, true),
        );
        let idx_f64 = crate::parse_cog(&f64_tif).unwrap();
        let ifd_f64 = idx_f64.full_res();
        assert_eq!(ifd_f64.photometric, 1);
        assert_eq!(ifd_f64.samples_per_pixel, 3);
        assert_eq!(ifd_f64.extra_samples, vec![0, 0]);
        assert!(ifd_f64.mask_ifd.is_some(), "Float64 with mask must emit internal mask IFD");
        // 3-band Uint16 retyped from f32 with mask -> MinIsBlack (1), ExtraSamples=[0, 0, 2]
        let u16_tif = retype_f32_geotiff(&f32_tif, T::Uint16, true).unwrap();
        let ifd = read_ifd(&u16_tif);
        assert_eq!(ifd.shorts(262), [1]);
        assert_eq!(ifd.shorts(338), [0, 0, 2]);
        // 3-band Uint8 retyped from f32 with mask -> Rgb (2), ExtraSamples=[2]
        let u8_tif = retype_f32_geotiff(&f32_tif, T::Uint8, true).unwrap();
        let ifd = read_ifd(&u8_tif);
        assert_eq!(ifd.shorts(262), [2]);
        assert_eq!(ifd.shorts(338), [2]);
    }

    #[test]
    fn every_sample_type_in_both_layouts() {
        use GeoTiffSample::*;
        for sample in [U8, I8, U16, I16, U32, I32, F32, F64] {
            for layout in [GeoTiffLayout::Chunky, GeoTiffLayout::Planar] {
                for (bands, extra) in [(1u16, &[][..]), (2, &[2]), (3, &[0, 0]), (4, &[0, 0, 2])] {
                    let spec = GeoTiffSpec {
                        layout,
                        width: 3,
                        height: 7,
                        bbox: MERC,
                        epsg: 3857,
                        ..planar(sample, bands, GeoTiffPhotometric::MinIsBlack, extra)
                    };
                    write_and_check(&spec, &pixels(&spec));
                }
            }
        }
    }

    #[test]
    fn unsigned_samples_may_omit_sample_format() {
        for sample in [GeoTiffSample::U8, GeoTiffSample::U16, GeoTiffSample::U32] {
            let spec = GeoTiffSpec {
                sample_format_tag: false,
                ..planar(sample, 3, GeoTiffPhotometric::MinIsBlack, &[0, 0])
            };
            let file = write_and_check(&spec, &pixels(&spec));
            assert!(!read_ifd(&file).has(339));
        }
    }

    #[test]
    fn nodata_text_inline_and_out_of_line() {
        // Up to three characters and the NUL fit in the entry; longer text goes after the
        // GeoKey directory, padded so the pixels start on a word boundary.
        for (nodata, out_of_line) in [
            ("0", false),
            ("nan", false),
            ("-999", true),
            ("-32768", true),
            ("-9999.5", true),
        ] {
            for layout in [GeoTiffLayout::Chunky, GeoTiffLayout::Planar] {
                let spec = GeoTiffSpec {
                    nodata: Some(nodata),
                    layout,
                    ..planar(GeoTiffSample::F32, 3, GeoTiffPhotometric::MinIsBlack, &[0, 0])
                };
                let file = write_and_check(&spec, &pixels(&spec));
                let ifd = read_ifd(&file);
                let entry = ifd.entry(42113);
                assert_eq!(entry.count as usize, nodata.len() + 1);
                assert_eq!(ifd.out_of_line(entry).is_some(), out_of_line, "{nodata}");
                assert_eq!(ifd.longs(273)[0] % 2, 0);
            }
        }
    }

    #[test]
    fn pixel_writer_shortfall_is_zero_filled() {
        let spec = planar(GeoTiffSample::U16, 2, GeoTiffPhotometric::MinIsBlack, &[0]);
        let full = write_and_check(&spec, &pixels(&spec));
        let short = write_geotiff(&spec, |buf| buf.put_slice(&[9; 7]));
        assert_eq!(short.len(), full.len());
        let pixel_off = full.len() - spec.pixel_bytes();
        assert_eq!(short[..pixel_off], full[..pixel_off]);
        assert_eq!(short[pixel_off..pixel_off + 7], [9; 7]);
        assert!(short[pixel_off + 7..].iter().all(|&b| b == 0));
    }

    #[test]
    fn geographic_antimeridian_bbox_is_unwrapped() {
        let crossing = [170.0, -10.0, -170.0, 10.0];
        let spec = GeoTiffSpec {
            bbox: crossing,
            ..planar(GeoTiffSample::U8, 1, GeoTiffPhotometric::MinIsBlack, &[])
        };
        let file = write_geotiff(&spec, |buf| buf.put_slice(&pixels(&spec)));
        let ifd = read_ifd(&file);
        assert_eq!(ifd.doubles(33550), [20.0 / 5.0, 20.0 / 3.0, 0.0]);
        assert_eq!(ifd.doubles(33922), [0.0, 0.0, 0.0, 170.0, 10.0, 0.0]);
        // The same numbers in a projected CRS are not a wrap: |max_x - min_x|.
        let projected = GeoTiffSpec { epsg: 3857, ..spec };
        let file = write_geotiff(&projected, |buf| buf.put_slice(&pixels(&projected)));
        assert_eq!(read_ifd(&file).doubles(33550), [340.0 / 5.0, 20.0 / 3.0, 0.0]);
    }

    #[test]
    fn extended_shifted_geographic_fiji_antimeridian_geokeys_and_scale() {
        // Fiji 1986 (EPSG:4720) is a Helmert-shifted geographic CRS in SHIFTED_GCS that
        // naturally straddles the antimeridian. Verify GeoKeys (1024=2, 2048=4720) and
        // unwrapped 1.0 deg/px scale on a 2x1 [179°E..-179°W] raster.
        let spec = GeoTiffSpec {
            width: 2,
            height: 1,
            bbox: [179.0, -18.0, -179.0, -17.0],
            epsg: 4720,
            ..planar(GeoTiffSample::U8, 1, GeoTiffPhotometric::MinIsBlack, &[])
        };
        let file = write_geotiff(&spec, |buf| buf.put_slice(&[10, 20]));
        let ifd = read_ifd(&file);
        assert_eq!(ifd.doubles(33550), [1.0, 1.0, 0.0]);
        assert_eq!(ifd.doubles(33922), [0.0, 0.0, 0.0, 179.0, -17.0, 0.0]);
        let gkd = ifd.shorts(34735);
        // Header [1, 1, 0, num_keys], followed by 4-u16 key records.
        let pairs: Vec<(u16, u16)> = gkd[4..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|k| (k[0], k[3]))
            .collect();
        assert!(pairs.contains(&(1024, 2)), "expected GTModelTypeGeoKey=2 (Geographic), got {pairs:?}");
        assert!(pairs.contains(&(2048, 4720)), "expected GeographicTypeGeoKey=4720, got {pairs:?}");
    }
}

#[cfg(test)]
mod retype_tests {
    use super::*;
        use cogzilla_raster::SampleType as T;

    fn f32s(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// The file `write_geotiff` makes of these samples in this type, as the retyped one must be.
    fn made(sample: GeoTiffSample, bands: u16, extra: &[u16], bbox: [f64; 4], epsg: u16, pixels: &[u8]) -> Bytes {
        let photometric = if bands - extra.len() as u16 == 3 { GeoTiffPhotometric::Rgb } else { GeoTiffPhotometric::MinIsBlack };
        let spec = GeoTiffSpec {
            width: 2,
            height: 1,
            bands,
            sample,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric,
            extra_samples: extra,
            nodata: None,
            bbox,
            epsg,
        };
        write_geotiff(&spec, |buf| buf.put_slice(pixels))
    }

    #[test]
    fn a_float32_geotiff_is_rewritten_in_another_type() {
        let bbox = [-13_580_000.123_456_7, 4_540_000.987_654_3, -13_579_961.9, 4_540_019.1];
        // One band and its mask: a value, then a pixel that is not there.
        let f32_tif = encode_geotiff_f32(2, 1, &f32s(&[1.9, f32::NAN]), bbox, 3857, true);
        let u16_tif = retype_f32_geotiff(&f32_tif, T::Uint16, true).unwrap();
        let pixels: Vec<u8> = [1u16, u16::MAX, 0, u16::MIN].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(u16_tif, made(GeoTiffSample::U16, 2, &[2], bbox, 3857, &pixels));
        // Signed, and degrees: emits 1 data band + 1-bit internal transparency mask IFD (#1158).
        let f32_tif = encode_geotiff_f32(2, 1, &f32s(&[-2.5, f32::NAN]), [10.0, 40.0, 10.5, 40.25], 4326, true);
        let i16_tif = retype_f32_geotiff(&f32_tif, T::Int16, true).unwrap();
        let i16_idx = crate::parse_cog(&i16_tif).unwrap();
        let i16_ifd = i16_idx.full_res();
        assert_eq!(i16_ifd.sample_type, T::Int16);
        assert_eq!(i16_ifd.samples_per_pixel, 1);
        assert!(i16_ifd.extra_samples.is_empty());
        let i16_off = i16_ifd.tile_offsets[0] as usize;
        let i16_cnt = i16_ifd.tile_byte_counts[0] as usize;
        assert_eq!(
            &i16_tif[i16_off..i16_off + i16_cnt],
            [-2i16, 0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>().as_slice()
        );
        let i16_mask_ifd = i16_ifd.mask_ifd.as_ref().expect("Int16 internal mask IFD");
        assert_eq!(i16_mask_ifd.bits_per_sample, 1);
        let moff = i16_mask_ifd.tile_offsets[0] as usize;
        let mcnt = i16_mask_ifd.tile_byte_counts[0] as usize;
        let i16_mask = cogzilla_codec::decode_mask_tile_rows(
            &i16_tif[moff..moff + mcnt],
            &i16_mask_ifd.layout,
            1,
        )
        .unwrap();
        assert_eq!(i16_mask, vec![255, 0]);
        // Three bands and no mask: every band is data.
        let f32_tif = encode_geotiff_f32(2, 1, &f32s(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), bbox, 32610, false);
        let u8_tif = retype_f32_geotiff(&f32_tif, T::Uint8, false).unwrap();
        assert_eq!(u8_tif, made(GeoTiffSample::U8, 3, &[], bbox, 32610, &[1, 3, 5, 2, 4, 6]));
        // float32 stays float32 and loses its `nan` no-data; validity lives in internal mask IFD (#1158).
        let f32_tif = encode_geotiff_f32(2, 1, &f32s(&[0.5, 7.0]), bbox, 3857, true);
        let again = retype_f32_geotiff(&f32_tif, T::Float32, true).unwrap();
        let again_idx = crate::parse_cog(&again).unwrap();
        let again_ifd = again_idx.full_res();
        assert_eq!(again_ifd.sample_type, T::Float32);
        assert_eq!(again_ifd.samples_per_pixel, 1);
        assert!(again_ifd.extra_samples.is_empty());
        assert!(again_idx.nodata.is_none());
        let aoff = again_ifd.tile_offsets[0] as usize;
        let acnt = again_ifd.tile_byte_counts[0] as usize;
        assert_eq!(&again[aoff..aoff + acnt], f32s(&[0.5, 7.0]).as_slice());
        let again_mask_ifd = again_ifd.mask_ifd.as_ref().expect("Float32 internal mask IFD");
        let amoff = again_mask_ifd.tile_offsets[0] as usize;
        let amcnt = again_mask_ifd.tile_byte_counts[0] as usize;
        let again_mask = cogzilla_codec::decode_mask_tile_rows(
            &again[amoff..amoff + amcnt],
            &again_mask_ifd.layout,
            1,
        )
        .unwrap();
        assert_eq!(again_mask, vec![255, 255]);
        // NaN in the mask band maps to `<T>::MIN` (invalid), not `<T>::MAX`.
        let nan_mask_tif = made(GeoTiffSample::F32, 2, &[2], bbox, 3857, &f32s(&[5.0, f32::NAN, 6.0, 255.0]));
        let u16_nan = retype_f32_geotiff(&nan_mask_tif, T::Uint16, true).unwrap();
        let px_u16: Vec<u8> = [5u16, u16::MIN, 6, u16::MAX].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(u16_nan, made(GeoTiffSample::U16, 2, &[2], bbox, 3857, &px_u16));
    }

    #[test]
    fn what_is_not_a_float32_geotiff_is_left_alone() {
        let rgba = encode_geotiff_rgba(2, 1, &[1, 2, 3, 255, 4, 5, 6, 255], [0.0, 0.0, 2.0, 1.0], 3857, true);
        assert!(retype_f32_geotiff(&rgba, T::Uint16, true).is_none());
        let f32_tif = encode_geotiff_f32(2, 1, &f32s(&[1.0, 2.0]), [0.0, 0.0, 2.0, 1.0], 3857, false);
        assert!(retype_f32_geotiff(&f32_tif, T::Uint16, true).is_none());
        assert!(retype_f32_geotiff(&f32_tif[..f32_tif.len() - 1], T::Uint16, false).is_none());
        assert!(retype_f32_geotiff(b"II*\0 not a tiff at all", T::Uint16, false).is_none());
        assert!(retype_f32_geotiff(b"\x93NUMPY", T::Uint16, false).is_none());
    }

    #[test]
    fn retype_f32_geotiff_replaces_nan_with_zero_on_valid_masked_pixels() {
        let bbox = [0.0, 0.0, 2.0, 1.0];
        // 2-band CHW + mask (2x1): pixel 0 has band0=NaN, band1=100.0 (valid); pixel 1 has both NaN (masked).
        let f32_tif = encode_geotiff_f32(2, 1, &f32s(&[f32::NAN, f32::NAN, 100.0, f32::NAN]), bbox, 3857, true);
        let retyped = retype_f32_geotiff(&f32_tif, T::Float32, true).expect("retype f32 geotiff");
        let idx = crate::parse_cog(&retyped).unwrap();
        let ifd = idx.full_res();
        assert_eq!(ifd.samples_per_pixel, 2);
        assert_eq!(ifd.extra_samples, vec![0]);
        let off = ifd.tile_offsets[0] as usize;
        let cnt = ifd.tile_byte_counts[0] as usize;
        // Chunky data layout: [px0_b0, px0_b1, px1_b0, px1_b1]
        let got: Vec<f32> = retyped[off..off + cnt]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(got.len(), 4);
        assert_eq!(got[0], 0.0, "valid pixel band0 NaN must become 0.0");
        assert_eq!(got[1], 100.0);
        assert!(got[2].is_nan(), "masked pixel band0 stays NaN");
        assert!(got[3].is_nan(), "masked pixel band1 stays NaN");
        let mask_ifd = ifd.mask_ifd.as_ref().expect("Float32 internal mask IFD");
        let moff = mask_ifd.tile_offsets[0] as usize;
        let mcnt = mask_ifd.tile_byte_counts[0] as usize;
        let mask = cogzilla_codec::decode_mask_tile_rows(
            &retyped[moff..moff + mcnt],
            &mask_ifd.layout,
            1,
        )
        .unwrap();
        assert_eq!(mask, vec![255, 0]);
    }

    #[test]
    fn retype_npy_and_geotiff_agree_across_both_mask_conventions() {
        let bbox = [0.0, 0.0, 2.0, 1.0];
        // Both mask conventions: (255.0 / 0.0) and (f32::MAX / f32::MIN).
        for (valid_m, masked_m) in [(255.0f32, 0.0f32), (f32::MAX, f32::MIN)] {
            // 2-band 2x1 CHW + explicit mask plane:
            // px0: b0=NaN, b1=100.0, mask=valid_m -> b0 must become 0, b1=100, mask=valid
            // px1: b0=NaN, b1=NaN,   mask=masked_m -> b0/b1 stay absent (NaN for f32, 0 for int), mask=invalid
            // Chunky GeoTIFF with the exact same 2 pixels: [px0_b0, px0_b1, px0_m, px1_b0, px1_b1, px1_m].
            let chunky = [f32::NAN, 100.0, valid_m, f32::NAN, f32::NAN, masked_m];
            let tif_in = made(GeoTiffSample::F32, 3, &[0, 2], bbox, 3857, &f32s(&chunky));

            for kind in [T::Float32, T::Int16, T::Uint16] {
                let tif_out = retype_f32_geotiff(&tif_in, kind, true).expect("retype tif");
                let idx = crate::parse_cog(&tif_out).unwrap();
                let ifd = idx.full_res();
                let off = ifd.tile_offsets[0] as usize;
                let cnt = ifd.tile_byte_counts[0] as usize;
                let tif_body = &tif_out[off..off + cnt];

                match kind {
                    T::Float32 => {
                        assert_eq!(ifd.samples_per_pixel, 2);
                        let tf_chunky: Vec<f32> = tif_body.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                        assert_eq!(tf_chunky[0], 0.0);
                        assert_eq!(tf_chunky[1], 100.0);
                        assert!(tf_chunky[2].is_nan(), "masked px1 b0 must stay NaN under ({valid_m}, {masked_m})");
                        assert!(tf_chunky[3].is_nan(), "masked px1 b1 must stay NaN under ({valid_m}, {masked_m})");
                        let mask_ifd = ifd.mask_ifd.as_ref().expect("Float32 internal mask IFD");
                        let moff = mask_ifd.tile_offsets[0] as usize;
                        let mcnt = mask_ifd.tile_byte_counts[0] as usize;
                        let mask = cogzilla_codec::decode_mask_tile_rows(&tif_out[moff..moff + mcnt], &mask_ifd.layout, 1).unwrap();
                        assert_eq!(mask, vec![255, 0]);
                    }
                    T::Int16 => {
                        assert_eq!(ifd.samples_per_pixel, 2);
                        let tc: Vec<i16> = tif_body.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
                        assert_eq!(tc, vec![0, 100, 0, 0], "Int16 values must match under ({valid_m}, {masked_m})");
                        let mask_ifd = ifd.mask_ifd.as_ref().expect("Int16 internal mask IFD");
                        let moff = mask_ifd.tile_offsets[0] as usize;
                        let mcnt = mask_ifd.tile_byte_counts[0] as usize;
                        let mask = cogzilla_codec::decode_mask_tile_rows(&tif_out[moff..moff + mcnt], &mask_ifd.layout, 1).unwrap();
                        assert_eq!(mask, vec![255, 0]);
                    }
                    T::Uint16 => {
                        assert_eq!(ifd.samples_per_pixel, 3);
                        assert!(ifd.mask_ifd.is_none());
                        let tc: Vec<u16> = tif_body.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                        let tv = vec![tc[0], tc[3], tc[1], tc[4], tc[2], tc[5]];
                        assert_eq!(tv, vec![0, 0, 100, 0, u16::MAX, u16::MIN], "Uint16 values must match under ({valid_m}, {masked_m})");
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    #[test]
    fn retype_f32_geotiff_preserves_continuous_u8_and_u16_alpha() {
        let bbox = [0.0, 0.0, 6.0, 1.0];
        let u16_alphas: [u16; 6] = [0, 1, 16384, 32768, 65534, 65535];
        let f32_alpha: Vec<f32> = u16_alphas
            .iter()
            .map(|&a| f32::from(a) * (255.0 / 65535.0))
            .collect();
        let data_band: [f32; 6] = [f32::NAN, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0];
        let hdr = super::writer_tests::test_encode_npy_f32_header(2, 1, 6);
        let mut npy_in = Vec::with_capacity(hdr.len() + 12 * 4);
        npy_in.extend_from_slice(&hdr);
        for v in data_band.iter().chain(f32_alpha.iter()) {
            npy_in.extend_from_slice(&v.to_le_bytes());
        }
        let f32_tif =
            encode_geotiff_from_f32_npy(&npy_in, bbox, 4326, true).expect("encode from f32 npy");
        let u16_tif = retype_f32_geotiff(&f32_tif, T::Uint16, true).expect("retype u16");
        let u16_body = &u16_tif[u16_tif.len() - 6 * 2 * 2..];
        let u16_samples: Vec<u16> = u16_body
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let got_u16_alpha: Vec<u16> = u16_samples.iter().skip(1).step_by(2).copied().collect();
        assert_eq!(got_u16_alpha, u16_alphas, "uint16 GeoTIFF must preserve continuous 0..=65535 alpha");

        let u8_alphas: [u8; 6] = [0, 1, 64, 128, 254, 255];
        let f32_alpha_u8: Vec<f32> = u8_alphas.iter().map(|&a| f32::from(a)).collect();
        let mut npy_u8 = Vec::with_capacity(hdr.len() + 12 * 4);
        npy_u8.extend_from_slice(&hdr);
        for v in [f32::NAN, 10.0, 20.0, 30.0, 40.0, 50.0].iter().chain(f32_alpha_u8.iter()) {
            npy_u8.extend_from_slice(&v.to_le_bytes());
        }
        let f32_tif_u8 =
            encode_geotiff_from_f32_npy(&npy_u8, bbox, 4326, true).expect("encode u8 from f32 npy");
        let u8_tif = retype_f32_geotiff(&f32_tif_u8, T::Uint8, true).expect("retype u8");
        let u8_body = &u8_tif[u8_tif.len() - 6 * 2..];
        let got_u8_alpha: Vec<u8> = u8_body.iter().skip(1).step_by(2).copied().collect();
        assert_eq!(got_u8_alpha, u8_alphas, "uint8 GeoTIFF must preserve continuous 0..=255 alpha");
    }
}

#[cfg(test)]
mod cog_compressed_tests {
    use bytes::BufMut;
    use cogzilla_raster::SampleType;
    use crate::{Compression, PlanarConfig, Predictor, parse_cog};

    use super::*;

    fn test_encode_npy_header(descr: &str, shape: &[usize]) -> Vec<u8> {
        let mut s = String::from("(");
        for (i, d) in shape.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(&d.to_string());
        }
        if shape.len() == 1 {
            s.push(',');
        }
        s.push(')');
        let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {s}, }}");
        let total_unpadded = 10 + dict.len() + 1;
        let pad = (64 - (total_unpadded % 64)) % 64;
        for _ in 0..pad {
            dict.push(' ');
        }
        dict.push('\n');
        let mut out = Vec::with_capacity(10 + dict.len());
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        out.extend_from_slice(dict.as_bytes());
        out
    }

    fn walk_ifd_tags_ascending(file: &[u8]) -> (bool, Vec<(u16, Vec<u16>)>) {
        let u16_at = |at: usize| u16::from_le_bytes([file[at], file[at + 1]]);
        let u32_at = |at: usize| u32::from_le_bytes([file[at], file[at + 1], file[at + 2], file[at + 3]]);
        let u64_at = |at: usize| u64::from_le_bytes(file[at..at + 8].try_into().unwrap());
        let (is_big, mut next) = match &file[..4] {
            b"II*\0" => (false, u64::from(u32_at(4))),
            b"II+\0" => (true, u64_at(8)),
            other => panic!("unexpected TIFF magic: {other:?}"),
        };
        let mut all_ifds = Vec::new();
        while next != 0 {
            let at = next as usize;
            let (n, entries_start, stride) = if is_big {
                (u64_at(at) as usize, at + 8, 20usize)
            } else {
                (usize::from(u16_at(at)), at + 2, 12usize)
            };
            let mut tags = Vec::with_capacity(n);
            for i in 0..n {
                tags.push(u16_at(entries_start + i * stride));
            }
            assert!(
                tags.windows(2).all(|w| w[0] < w[1]),
                "IFD tags not strictly ascending: {tags:?}"
            );
            all_ifds.push((tags.len() as u16, tags));
            let next_ptr_at = entries_start + n * stride;
            next = if is_big {
                u64_at(next_ptr_at)
            } else {
                u64::from(u32_at(next_ptr_at))
            };
        }
        (is_big, all_ifds)
    }

    fn decode_full_res_pixels_f64(file: &[u8]) -> (crate::IfdMeta, Vec<Vec<f64>>) {
        let index = parse_cog(file).expect("parse_cog");
        let ifd = index.full_res().clone();
        let w = ifd.width as usize;
        let h = ifd.height as usize;
        let bands = usize::from(ifd.samples_per_pixel);
        let planar = matches!(ifd.planar_config, PlanarConfig::Planar);
        let planes = if planar { bands } else { 1 };
        let mut out = vec![vec![0.0f64; w * h]; bands];
        for plane in 0..planes {
            for ty in 0..ifd.tiles_down {
                for tx in 0..ifd.tiles_across {
                    let (off, cnt) = ifd.tile_byte_range(tx, ty, plane as u16).expect("tile range");
                    let tile_idx = ifd.tile_index(tx, ty, plane as u16);
                    let th = ifd.block_height(tile_idx as u32);
                    let decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(
                        &file[off as usize..off as usize + cnt as usize],
                        &ifd.layout,
                        None,
                        th,
                    )
                    .expect("decode tile");
                    let x0 = (tx as usize) * (ifd.tile_width as usize);
                    let y0 = (ty as usize) * (ifd.tile_height as usize);
                    let vw = w.saturating_sub(x0).min(ifd.tile_width as usize);
                    let vh = h.saturating_sub(y0).min(th as usize);
                    for (bi, db) in decoded.bands.iter().enumerate() {
                        let bg = if planar { plane } else { bi };
                        for ry in 0..vh {
                            for rx in 0..vw {
                                out[bg][(y0 + ry) * w + (x0 + rx)] =
                                    db.data.get_f64(ry * (ifd.tile_width as usize) + rx);
                            }
                        }
                    }
                }
            }
        }
        (ifd, out)
    }

    fn synth_sample_f64(sample: GeoTiffSample, idx: usize) -> f64 {
        match sample {
            GeoTiffSample::U8 => ((idx * 37 + 5) % 256) as f64,
            GeoTiffSample::I8 => (((idx * 29) % 200) as i32 - 100) as f64,
            GeoTiffSample::U16 => ((idx * 1009 + 13) % 65535) as f64,
            GeoTiffSample::I16 => (((idx * 757) % 60000) as i32 - 30000) as f64,
            GeoTiffSample::U32 => ((idx as u32).wrapping_mul(1_000_003) % 1_000_000_000) as f64,
            GeoTiffSample::I32 => (((idx as i32).wrapping_mul(999_983)) % 1_000_000_000) as f64,
            // Within exact IEEE-754 f64 53-bit integer range for lossless f64 round-trip comparison
            GeoTiffSample::U64 => ((idx as u64).wrapping_mul(1_000_000_007) % (1u64 << 50)) as f64,
            GeoTiffSample::I64 => (((idx as i64).wrapping_mul(1_000_000_007) % (1i64 << 49)) - (1i64 << 48)) as f64,
            GeoTiffSample::F32 => {
                if idx.is_multiple_of(19) {
                    f64::NAN
                } else {
                    f64::from((idx as f32) * 0.25 - 42.5)
                }
            }
            GeoTiffSample::F64 => {
                if idx.is_multiple_of(23) {
                    f64::NAN
                } else {
                    (idx as f64) * 0.125 - 1234.75
                }
            }
        }
    }

    fn write_sample_le(buf: &mut BytesMut, sample: GeoTiffSample, val: f64) {
        match sample {
            GeoTiffSample::U8 => buf.put_u8(val as u8),
            GeoTiffSample::I8 => buf.put_i8(val as i8),
            GeoTiffSample::U16 => buf.put_u16_le(val as u16),
            GeoTiffSample::I16 => buf.put_i16_le(val as i16),
            GeoTiffSample::U32 => buf.put_u32_le(val as u32),
            GeoTiffSample::I32 => buf.put_i32_le(val as i32),
            GeoTiffSample::U64 => buf.put_u64_le(val as u64),
            GeoTiffSample::I64 => buf.put_i64_le(val as i64),
            GeoTiffSample::F32 => buf.put_f32_le(val as f32),
            GeoTiffSample::F64 => buf.put_f64_le(val),
        }
    }

    #[test]
    fn roundtrip_all_10_dtypes_layouts_compressions_predictors_and_edge_tiles() {
        use GeoTiffSample::*;
        let all_samples = [U8, I8, U16, I16, U32, I32, U64, I64, F32, F64];
        // Non-multiple dimensions exercising right & bottom partial tiles (75x43 with 32x32 tiles)
        let (w, h) = (75u32, 43u32);
        let pixels = (w * h) as usize;
        let epsg_cases: &[([f64; 4], u16)] = &[
            ([8.0, 45.0, 9.0, 46.0], 4326),
            ([-1000.0, 2000.0, 3000.0, 5000.0], 3857),
            ([399960.0, 4890240.0, 509760.0, 5000040.0], 32633),
            ([170.0, -10.0, -170.0, 10.0], 4326),
        ];

        for (s_idx, &sample) in all_samples.iter().enumerate() {
            let pred_choices = if sample.is_float() {
                [Some(Predictor::None), Some(Predictor::FloatingPoint)]
            } else {
                [Some(Predictor::None), Some(Predictor::HorizontalInt)]
            };
            for layout in [GeoTiffLayout::Chunky, GeoTiffLayout::Planar] {
                #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
                let comps: &[Compression] = &[
                    Compression::None,
                    Compression::Deflate,
                    Compression::Zstd,
                ];
                #[cfg(not(all(feature = "c-codecs", not(target_arch = "wasm32"))))]
                let comps: &[Compression] = &[
                    Compression::None,
                    Compression::Deflate,
                ];
                for &comp in comps {
                    for &pred in &pred_choices {
                        if comp == Compression::None && pred != Some(Predictor::None) {
                            continue;
                        }
                        for tile_size in [None, Some(32u32)] {
                            let bands: u16 =
                                if (s_idx + (layout as usize)).is_multiple_of(2) {
                                    3
                                } else {
                                    2
                                };
                            let extra: &[u16] = if bands == 3 { &[0, 0] } else { &[2] };
                            let (bbox, epsg) = epsg_cases[s_idx % epsg_cases.len()];
                            let nodata = if sample.is_float() {
                                Some("nan")
                            } else if s_idx % 2 == 0 {
                                Some("-9999.5")
                            } else {
                                Some("0")
                            };
                            let spec = GeoTiffSpec {
                                width: w,
                                height: h,
                                bands,
                                sample,
                                sample_format_tag: true,
                                layout,
                                photometric: GeoTiffPhotometric::MinIsBlack,
                                extra_samples: extra,
                                nodata,
                                bbox,
                                epsg,
                            };
                            let opts = GeoTiffWriteOptions {
                                compression: comp,
                                predictor: pred,
                                tile_size,
                                overviews: false,
                                zstd_level: 3,
                                bigtiff: BigTiffMode::Auto,
                            };
                            let mut expected_bands = vec![vec![0.0f64; pixels]; usize::from(bands)];
                            for p in 0..pixels {
                                for b in 0..usize::from(bands) {
                                    expected_bands[b][p] = synth_sample_f64(sample, p * 7 + b * 101 + s_idx);
                                }
                            }
                            let file = write_geotiff_with_options(&spec, opts, |buf| {
                                if layout == GeoTiffLayout::Planar {
                                    for b in 0..usize::from(bands) {
                                        for p in 0..pixels {
                                            write_sample_le(buf, sample, expected_bands[b][p]);
                                        }
                                    }
                                } else {
                                    for p in 0..pixels {
                                        for b in 0..usize::from(bands) {
                                            write_sample_le(buf, sample, expected_bands[b][p]);
                                        }
                                    }
                                }
                            });
                            let (is_big, ifds) = walk_ifd_tags_ascending(&file);
                            assert!(!is_big);
                            assert_eq!(ifds.len(), 1);
                            assert_eq!(is_geotiff_compressed(&file), comp != Compression::None);

                            let (ifd, got_bands) = decode_full_res_pixels_f64(&file);
                            assert_eq!(ifd.compression, comp);
                            let exp_pred = match opts.resolved_predictor(sample) {
                                Some(2) => Predictor::HorizontalInt,
                                Some(3) => Predictor::FloatingPoint,
                                _ => Predictor::None,
                            };
                            assert_eq!(ifd.predictor, exp_pred);
                            assert_eq!(ifd.is_stripped, tile_size.is_none());
                            for b in 0..usize::from(bands) {
                                for p in 0..pixels {
                                    let exp = expected_bands[b][p];
                                    let got = got_bands[b][p];
                                    if exp.is_nan() {
                                        assert!(got.is_nan(), "NaN mismatch sample={sample:?}");
                                    } else {
                                        assert_eq!(
                                            got, exp,
                                            "value mismatch sample={sample:?} layout={layout:?} comp={comp:?} pred={pred:?} tile={tile_size:?} b={b} p={p}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn tiled_edge_padded_300x275_with_256_tiles_and_overviews_cog_order() {
        let (w, h) = (300u32, 275u32);
        let pixels = (w * h) as usize;
        let spec = GeoTiffSpec {
            width: w,
            height: h,
            bands: 1,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata: Some("nan"),
            bbox: [0.0, 0.0, 300.0, 275.0],
            epsg: 3857,
        };
        let opts = GeoTiffWriteOptions {
            compression: Compression::Zstd,
            predictor: None,
            tile_size: Some(256),
            overviews: true,
            zstd_level: 3,
            bigtiff: BigTiffMode::Auto,
        };
        let expected: Vec<f32> = (0..pixels).map(|i| (i as f32) * 0.5).collect();
        let file = write_geotiff_with_options(&spec, opts, |buf| {
            for &v in &expected {
                buf.put_f32_le(v);
            }
        });
        let (_is_big, ifds) = walk_ifd_tags_ascending(&file);
        assert_eq!(ifds.len(), 2, "300x275 with 256px tiles should emit 1 overview IFD (150x138)");
        assert!(!ifds[0].1.contains(&254));
        assert_eq!(ifds[1].1[0], 254);

        let index = parse_cog(&file).unwrap();
        assert_eq!(index.ifds.len(), 2);
        assert_eq!((index.ifds[0].width, index.ifds[0].height), (300, 275));
        assert_eq!((index.ifds[1].width, index.ifds[1].height), (150, 138));
        // COG invariant: coarsest overview tiles come before full-res tiles, and all IFDs precede tile data.
        assert!(index.ifds[1].tile_offsets[0] < index.ifds[0].tile_offsets[0]);
        let (_ifd, got) = decode_full_res_pixels_f64(&file);
        for (i, &exp) in expected.iter().enumerate() {
            assert_eq!(got[0][i], f64::from(exp));
        }
    }

    #[test]
    fn bigtiff_auto_upgrades_past_4gib_and_parses_cleanly() {
        // 32768 * 32768 * 4 bytes = 4,294,967,296 bytes (> u32::MAX Classic limit)
        // Streamed via 4096x4096 Zstd tiles (64 tiles) in < 2s even in unoptimized debug builds.
        let (w, h) = (32_768u32, 32_768u32);
        let spec = GeoTiffSpec {
            width: w,
            height: h,
            bands: 1,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata: Some("nan"),
            bbox: [-180.0, -90.0, 180.0, 90.0],
            epsg: 4326,
        };
        let opts = GeoTiffWriteOptions {
            compression: Compression::Zstd,
            predictor: Some(Predictor::None),
            tile_size: Some(4096),
            overviews: false,
            zstd_level: 1,
            bigtiff: BigTiffMode::Auto,
        };
        let file = write_geotiff_tiled_with_options(&spec, opts, |tx, ty, _band, dst| {
            let val = ((tx * 7 + ty * 13) as f32) * 1.25;
            let bytes = val.to_le_bytes();
            dst[..4].copy_from_slice(&bytes);
            let mut filled = 4usize;
            while filled < dst.len() {
                let take = filled.min(dst.len() - filled);
                dst.copy_within(0..take, filled);
                filled += take;
            }
        });
        assert_eq!(&file[..4], b"II+\0", "expected BigTIFF header past 4 GiB");
        let (is_big, ifds) = walk_ifd_tags_ascending(&file);
        assert!(is_big);
        assert_eq!(ifds.len(), 1);
        let index = parse_cog(&file).expect("parse BigTIFF via cogzilla-tiff");
        let ifd = index.full_res();
        assert_eq!((ifd.width, ifd.height), (w, h));
        assert_eq!(ifd.tiles_across, 8);
        assert_eq!(ifd.tiles_down, 8);
        for (tx, ty) in [(0, 0), (4, 5), (7, 7)] {
            let (off, cnt) = ifd.tile_byte_range(tx, ty, 0).unwrap();
            let decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(
                &file[off as usize..off as usize + cnt as usize],
                &ifd.layout,
                None,
                4096,
            )
            .unwrap();
            let expected = ((tx * 7 + ty * 13) as f32) * 1.25;
            assert_eq!(decoded.bands[0].data.get_f32(0), expected);
            assert_eq!(decoded.bands[0].data.get_f32(4096 * 4096 - 1), expected);
        }

        // Also verify BigTiffMode::Force with Predictor 3 and >4 GiB 64-bit backpatch encoding.
        let small = GeoTiffSpec {
            width: 64,
            height: 64,
            bands: 3,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[0, 0],
            nodata: Some("-9999.5"),
            bbox: [0.0, 0.0, 64.0, 64.0],
            epsg: 3857,
        };
        let force_opts = GeoTiffWriteOptions {
            compression: Compression::Deflate,
            predictor: Some(Predictor::FloatingPoint),
            tile_size: Some(32),
            overviews: true,
            zstd_level: 3,
            bigtiff: BigTiffMode::Force,
        };
        let forced = write_geotiff_with_options(&small, force_opts, |buf| {
            for i in 0..64 * 64 * 3 {
                buf.put_f32_le((i as f32) * 0.5);
            }
        });
        assert_eq!(&forced[..4], b"II+\0");
        let (big, ov_ifds) = walk_ifd_tags_ascending(&forced);
        assert!(big);
        assert_eq!(ov_ifds.len(), 2);
        let (_ifd, dec) = decode_full_res_pixels_f64(&forced);
        assert_eq!(dec[0][0], 0.0);
        assert_eq!(dec[2][64 * 64 - 1], ((64 * 64 * 3 - 1) as f64) * 0.5);
    }

    #[test]
    fn smooth_4096_f32_achieves_high_compression_ratio_and_retype_reads_compressed_tiled() {
        // Use 1024x1024 4-band f32 (~16 MiB) smooth terrain ramp for fast unit-test speed
        // while verifying >= 3x reduction under both Deflate+P3 and Zstd+P3.
        let (w, h) = (1024u32, 1024u32);
        let pixels = (w * h) as usize;
        let bands = 4usize;
        let spec = GeoTiffSpec {
            width: w,
            height: h,
            bands: bands as u16,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[0, 0, 2],
            nodata: Some("nan"),
            bbox: [0.0, 0.0, 1024.0, 1024.0],
            epsg: 3857,
        };
        let raw_bytes = pixels * bands * 4;
        for comp in [Compression::Deflate, Compression::Zstd] {
            let opts = GeoTiffWriteOptions {
                compression: comp,
                predictor: Some(Predictor::FloatingPoint),
                tile_size: Some(256),
                overviews: false,
                zstd_level: 3,
                bigtiff: BigTiffMode::Auto,
            };
            let file = write_geotiff_tiled_with_options(&spec, opts, |tx, ty, _band, dst| {
                for ry in 0..256usize {
                    let y = (ty as usize) * 256 + ry;
                    for rx in 0..256usize {
                        let x = (tx as usize) * 256 + rx;
                        let base = (ry * 256 + rx) * 16;
                        let elev = ((x + y) as f32) * 0.25 + 100.0;
                        dst[base..base + 4].copy_from_slice(&elev.to_le_bytes());
                        dst[base + 4..base + 8].copy_from_slice(&(elev * 0.5).to_le_bytes());
                        dst[base + 8..base + 12].copy_from_slice(&(elev * 2.0).to_le_bytes());
                        dst[base + 12..base + 16].copy_from_slice(&255.0f32.to_le_bytes());
                    }
                }
            });
            assert!(
                file.len() * 3 <= raw_bytes,
                "expected >=3x compression for {comp:?}: {} vs {raw_bytes}",
                file.len()
            );
        }

        // Verify retype_f32_geotiff_with_options reads back a compressed tiled Predictor-3 GeoTIFF
        let small_spec = GeoTiffSpec {
            width: 30,
            height: 20,
            bands: 2,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[2],
            nodata: Some("nan"),
            bbox: [0.0, 0.0, 30.0, 20.0],
            epsg: 3857,
        };
        let src_opts = GeoTiffWriteOptions {
            compression: Compression::Zstd,
            predictor: Some(Predictor::FloatingPoint),
            tile_size: Some(16),
            overviews: false,
            zstd_level: 3,
            bigtiff: BigTiffMode::Auto,
        };
        let src_tif = write_geotiff_with_options(&small_spec, src_opts, |buf| {
            for i in 0..600usize {
                buf.put_f32_le((i as f32) + 1.0);
                buf.put_f32_le(255.0);
            }
        });
        let dst_opts = GeoTiffWriteOptions {
            compression: Compression::Deflate,
            predictor: Some(Predictor::HorizontalInt),
            tile_size: Some(16),
            overviews: false,
            zstd_level: 3,
            bigtiff: BigTiffMode::Auto,
        };
        let retyped = retype_f32_geotiff_with_options(
            &src_tif,
            SampleType::Uint16,
            true,
            None,
            |v| v,
            dst_opts,
        )
        .expect("retype compressed tiled f32 -> compressed tiled u16");
        let (ifd, got) = decode_full_res_pixels_f64(&retyped);
        assert_eq!(ifd.sample_type, SampleType::Uint16);
        assert_eq!(ifd.compression, Compression::Deflate);
        assert_eq!(ifd.predictor, Predictor::HorizontalInt);
        assert_eq!(got[0][0], 1.0);
        assert_eq!(got[0][599], 600.0);
        assert_eq!(got[1][0], f64::from(u16::MAX));
    }

    #[test]
    fn encode_geotiff_from_npy_with_nodata_preserves_tag_across_dtypes_and_omits_when_masked() {
        let cases = [
            ("<i2", (-9999i16).to_le_bytes().repeat(4), "-9999", Some(-9999i64), None, Some(-9999.0f64)),
            (
                "<i8",
                9_007_199_254_740_993i64.to_le_bytes().repeat(4),
                "9007199254740993",
                Some(9_007_199_254_740_993),
                Some(9_007_199_254_740_993u64),
                Some(9_007_199_254_740_992.0),
            ),
            (
                "<u8",
                9_007_199_254_740_995u64.to_le_bytes().repeat(4),
                "9007199254740995",
                Some(9_007_199_254_740_995),
                Some(9_007_199_254_740_995),
                Some(9_007_199_254_740_996.0),
            ),
            ("<f8", (-9999.5f64).to_le_bytes().repeat(4), "-9999.5", None, None, Some(-9999.5)),
        ];
        for (descr, payload, nd_str, exp_i64, exp_u64, exp_f64) in cases {
            let mut npy = test_encode_npy_header(descr, &[1, 2, 2]);
            npy.extend_from_slice(&payload);
            let tif = encode_geotiff_from_npy_with_nodata_and_options(
                &npy,
                [8.0, 45.0, 9.0, 46.0],
                4326,
                false,
                Some(nd_str),
                GeoTiffWriteOptions::default(),
            )
            .expect("encode with nodata");
            let idx = crate::parse_cog(&tif).expect("parse encoded geotiff");
            assert_eq!(idx.nodata_i64, exp_i64, "dtype {descr} nodata_i64");
            assert_eq!(idx.nodata_u64, exp_u64, "dtype {descr} nodata_u64");
            assert_eq!(idx.nodata_f64, exp_f64, "dtype {descr} nodata_f64");

            // When return_mask=true (2 planes: data + mask), GDAL_NODATA must be omitted.
            let mut npy_masked = test_encode_npy_header(descr, &[2, 2, 2]);
            npy_masked.extend_from_slice(&payload);
            npy_masked.extend_from_slice(&payload);
            let tif_masked = encode_geotiff_from_npy_with_nodata_and_options(
                &npy_masked,
                [8.0, 45.0, 9.0, 46.0],
                4326,
                true,
                Some(nd_str),
                GeoTiffWriteOptions::default(),
            )
            .expect("encode masked");
            let idx_masked = crate::parse_cog(&tif_masked).expect("parse masked geotiff");
            assert_eq!(idx_masked.nodata_i64, None, "masked {descr} must omit GDAL_NODATA");
            assert_eq!(idx_masked.nodata_u64, None, "masked {descr} must omit GDAL_NODATA");
            assert_eq!(idx_masked.nodata_f64, None, "masked {descr} must omit GDAL_NODATA");
        }
    }

    #[test]
    fn encode_geotiff_from_npy_handles_all_10_dtypes_including_u64_i64() {
        for (descr, sample) in [
            ("|u1", SampleType::Uint8),
            ("|i1", SampleType::Int8),
            ("<u2", SampleType::Uint16),
            ("<i2", SampleType::Int16),
            ("<u4", SampleType::Uint32),
            ("<i4", SampleType::Int32),
            ("|u8", SampleType::Uint64),
            ("<u8", SampleType::Uint64),
            ("<i8", SampleType::Int64),
            ("<f4", SampleType::Float32),
            ("<f8", SampleType::Float64),
        ] {
            let hdr = test_encode_npy_header(descr, &[1, 3, 4]);
            let mut npy = hdr;
            let bw = sample.bytes_per_sample();
            for i in 0..12usize {
                match sample {
                    SampleType::Uint8 => npy.push((i as u8) + 10),
                    SampleType::Int8 => npy.push(((i as i8) - 5) as u8),
                    SampleType::Uint16 => npy.extend_from_slice(&((i as u16) * 100).to_le_bytes()),
                    SampleType::Int16 => npy.extend_from_slice(&(((i as i16) - 5) * 100).to_le_bytes()),
                    SampleType::Uint32 => npy.extend_from_slice(&((i as u32) * 100_000).to_le_bytes()),
                    SampleType::Int32 => npy.extend_from_slice(&(((i as i32) - 5) * 100_000).to_le_bytes()),
                    SampleType::Uint64 => npy.extend_from_slice(&((i as u64) * 1_000_000_000_000).to_le_bytes()),
                    SampleType::Int64 => npy.extend_from_slice(&(((i as i64) - 5) * 1_000_000_000_000).to_le_bytes()),
                    SampleType::Float32 => npy.extend_from_slice(&((i as f32) * 1.5).to_le_bytes()),
                    SampleType::Float64 => npy.extend_from_slice(&((i as f64) * 1.5).to_le_bytes()),
                    _ => unreachable!(),
                }
            }
            let _ = bw;
            let tif = encode_geotiff_from_npy_with_options(
                &npy,
                [8.0, 45.0, 9.0, 46.0],
                4326,
                false,
                GeoTiffWriteOptions {
                    compression: Compression::Zstd,
                    predictor: None,
                    tile_size: Some(16),
                    overviews: false,
                    zstd_level: 3,
                    bigtiff: BigTiffMode::Auto,
                },
            )
            .unwrap_or_else(|| panic!("encode npy descr={descr}"));
            let (ifd, _got) = decode_full_res_pixels_f64(&tif);
            assert_eq!(ifd.sample_type, sample, "descr={descr}");
        }
    }

    #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
    #[test]
    fn try_write_geotiff_with_options_emits_zstd_when_c_codecs_enabled() {
        let spec = GeoTiffSpec {
            width: 32,
            height: 32,
            bands: 1,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata: Some("nan"),
            bbox: [0.0, 0.0, 32.0, 32.0],
            epsg: 3857,
        };
        let opts = GeoTiffWriteOptions {
            compression: Compression::Zstd,
            predictor: Some(Predictor::FloatingPoint),
            tile_size: Some(16),
            overviews: false,
            zstd_level: 3,
            bigtiff: BigTiffMode::Auto,
        };
        let file = try_write_geotiff_with_options(&spec, opts, |buf| {
            for i in 0..(32 * 32) {
                buf.put_f32_le(i as f32);
            }
        })
        .expect("zstd geotiff succeeds with c-codecs");
        let (ifd, got) = decode_full_res_pixels_f64(&file);
        assert_eq!(ifd.compression, Compression::Zstd);
        assert_eq!(got[0][0], 0.0);
        assert_eq!(got[0][32 * 32 - 1], (32 * 32 - 1) as f64);
    }

    #[cfg(not(all(feature = "c-codecs", not(target_arch = "wasm32"))))]
    #[test]
    fn zstd_without_c_codecs_errors_on_try_and_downgrades_on_legacy_wrappers() {
        let spec = GeoTiffSpec {
            width: 32,
            height: 32,
            bands: 1,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata: Some("nan"),
            bbox: [0.0, 0.0, 32.0, 32.0],
            epsg: 3857,
        };
        for tile_size in [None, Some(16)] {
            let opts = GeoTiffWriteOptions {
                compression: Compression::Zstd,
                predictor: Some(Predictor::FloatingPoint),
                tile_size,
                overviews: false,
                zstd_level: 3,
                bigtiff: BigTiffMode::Auto,
            };
            let err = try_write_geotiff_with_options(&spec, opts, |buf| {
                for i in 0..(32 * 32) {
                    buf.put_f32_le(i as f32);
                }
            })
            .expect_err("try_write_geotiff_with_options must reject Zstd without c-codecs");
            assert!(matches!(err, cogzilla_codec::CodecError::Unsupported(_)));

            let file = write_geotiff_with_options(&spec, opts, |buf| {
                for i in 0..(32 * 32) {
                    buf.put_f32_le(i as f32);
                }
            });
            let (ifd, got) = decode_full_res_pixels_f64(&file);
            assert_eq!(ifd.compression, Compression::Deflate);
            assert_eq!(got[0][0], 0.0);
            assert_eq!(got[0][32 * 32 - 1], (32 * 32 - 1) as f64);
        }
    }

    #[test]
    fn try_write_geotiff_tiled_returns_err_on_overflow_and_ok_on_valid() {
        let spec = GeoTiffSpec {
            width: 32,
            height: 32,
            bands: 1,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata: None,
            bbox: [0.0, 0.0, 32.0, 32.0],
            epsg: 3857,
        };
        let ok_opts = GeoTiffWriteOptions {
            compression: Compression::Deflate,
            tile_size: Some(16),
            ..Default::default()
        };
        let bytes = try_write_geotiff_tiled_with_options(&spec, ok_opts, |_tx, _ty, _b, dst| {
            dst.fill(0);
        })
        .expect("valid tiled deflate geotiff");
        assert!(!bytes.is_empty());

        let overflow_opts = GeoTiffWriteOptions {
            compression: Compression::None,
            tile_size: Some(u32::MAX - 15),
            ..Default::default()
        };
        let err = try_write_geotiff_tiled_with_options(
            &GeoTiffSpec {
                bands: u16::MAX,
                sample: GeoTiffSample::F64,
                ..spec
            },
            overflow_opts,
            |_tx, _ty, _b, _dst| {},
        )
        .expect_err("overflowing tile byte size must return Err, not panic");
        assert!(matches!(err, cogzilla_codec::CodecError::Unsupported(_)));
        assert!(err.to_string().contains("overflows usize"));
    }

    #[test]
    fn try_write_geotiff_enforces_tile_size_multiple_of_16_buffered_and_callback() {
        let spec = GeoTiffSpec {
            width: 32,
            height: 32,
            bands: 1,
            sample: GeoTiffSample::U8,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata: None,
            bbox: [0.0, 0.0, 32.0, 32.0],
            epsg: 3857,
        };
        let affine = [1.0, 0.0, 0.0, 0.0, -1.0, 32.0];

        // Reject 0 and non-multiples of 16 across buffered, affine, and callback-based writers.
        for bad_ts in [0u32, 1, 15, 17, 20, 255] {
            let opts = GeoTiffWriteOptions {
                compression: Compression::Deflate,
                tile_size: Some(bad_ts),
                ..Default::default()
            };

            let mut buffered_called = false;
            let err = try_write_geotiff_with_options(&spec, opts, |buf| {
                buffered_called = true;
                buf.put_bytes(0, 32 * 32);
            })
            .expect_err("buffered writer must reject non-multiple-of-16 tile_size");
            assert!(!buffered_called, "buffered callback must not run for invalid tile_size={bad_ts}");
            assert!(matches!(err, cogzilla_codec::CodecError::Unsupported(_)));
            assert!(
                err.to_string().contains("positive multiple of 16"),
                "unexpected error message for tile_size={bad_ts}: {err}"
            );

            let err_affine = try_write_geotiff_affine_with_options(&spec, affine, opts, |buf| {
                buf.put_bytes(0, 32 * 32);
            })
            .expect_err("affine writer must reject non-multiple-of-16 tile_size");
            assert!(matches!(err_affine, cogzilla_codec::CodecError::Unsupported(_)));
            assert!(err_affine.to_string().contains("positive multiple of 16"));

            let mut tile_called = false;
            let err_tiled = try_write_geotiff_tiled_with_options(&spec, opts, |_tx, _ty, _b, _dst| {
                tile_called = true;
            })
            .expect_err("callback tiled writer must reject non-multiple-of-16 tile_size");
            assert!(!tile_called, "tile callback must not run for invalid tile_size={bad_ts}");
            assert!(matches!(err_tiled, cogzilla_codec::CodecError::Unsupported(_)));
            assert!(err_tiled.to_string().contains("positive multiple of 16"));
        }

        // Valid multiples of 16 produce valid tiled GeoTIFFs with matching TileWidth/TileLength.
        for good_ts in [16u32, 32] {
            let opts = GeoTiffWriteOptions {
                compression: Compression::Deflate,
                tile_size: Some(good_ts),
                ..Default::default()
            };

            let file_buf = try_write_geotiff_with_options(&spec, opts, |buf| {
                buf.put_bytes(7, 32 * 32);
            })
            .expect("buffered writer must accept valid multiple-of-16 tile_size");
            let (ifd_buf, _) = decode_full_res_pixels_f64(&file_buf);
            assert!(!ifd_buf.is_stripped);
            assert_eq!(ifd_buf.tile_width, good_ts);
            assert_eq!(ifd_buf.tile_height, good_ts);

            let file_affine = try_write_geotiff_affine_with_options(&spec, affine, opts, |buf| {
                buf.put_bytes(7, 32 * 32);
            })
            .expect("affine writer must accept valid multiple-of-16 tile_size");
            let (ifd_affine, _) = decode_full_res_pixels_f64(&file_affine);
            assert!(!ifd_affine.is_stripped);
            assert_eq!(ifd_affine.tile_width, good_ts);
            assert_eq!(ifd_affine.tile_height, good_ts);

            let file_tiled = try_write_geotiff_tiled_with_options(&spec, opts, |_tx, _ty, _b, dst| {
                dst.fill(7);
            })
            .expect("callback tiled writer must accept valid multiple-of-16 tile_size");
            let (ifd_tiled, _) = decode_full_res_pixels_f64(&file_tiled);
            assert!(!ifd_tiled.is_stripped);
            assert_eq!(ifd_tiled.tile_width, good_ts);
            assert_eq!(ifd_tiled.tile_height, good_ts);
        }

        // None produces a valid stripped GeoTIFF for buffered/affine writers, and default 256-tile COG for tiled writer.
        let strip_opts = GeoTiffWriteOptions {
            compression: Compression::Deflate,
            tile_size: None,
            ..Default::default()
        };
        let file_strip = try_write_geotiff_with_options(&spec, strip_opts, |buf| {
            buf.put_bytes(3, 32 * 32);
        })
        .expect("buffered writer with tile_size=None must emit stripped GeoTIFF");
        let (ifd_strip, _) = decode_full_res_pixels_f64(&file_strip);
        assert!(ifd_strip.is_stripped);

        let file_affine_strip = try_write_geotiff_affine_with_options(&spec, affine, strip_opts, |buf| {
            buf.put_bytes(3, 32 * 32);
        })
        .expect("affine writer with tile_size=None must emit stripped GeoTIFF");
        let (ifd_affine_strip, _) = decode_full_res_pixels_f64(&file_affine_strip);
        assert!(ifd_affine_strip.is_stripped);

        let file_tiled_default = try_write_geotiff_tiled_with_options(&spec, strip_opts, |_tx, _ty, _b, dst| {
            dst.fill(3);
        })
        .expect("callback tiled writer with tile_size=None must default to 256x256 tiles");
        let (ifd_tiled_default, _) = decode_full_res_pixels_f64(&file_tiled_default);
        assert!(!ifd_tiled_default.is_stripped);
        assert_eq!(ifd_tiled_default.tile_width, 256);
        assert_eq!(ifd_tiled_default.tile_height, 256);
    }

    /// Read raw 8-byte little-endian samples from every pixel of an uncompressed tiled IFD.
    fn read_uncompressed_ifd_8byte_pixels(file: &[u8], ifd: &crate::IfdMeta) -> Vec<[u8; 8]> {
        assert!(!ifd.is_stripped);
        assert_eq!(ifd.samples_per_pixel, 1);
        let w = ifd.width as usize;
        let h = ifd.height as usize;
        let tw = ifd.tile_width as usize;
        let th = ifd.tile_height as usize;
        let mut out = vec![[0u8; 8]; w * h];
        for ty in 0..ifd.tiles_down {
            for tx in 0..ifd.tiles_across {
                let (off, cnt) = ifd.tile_byte_range(tx, ty, 0).expect("tile byte range");
                let tile = &file[off as usize..off as usize + cnt as usize];
                let (chunks, rem) = tile.as_chunks::<8>();
                assert!(rem.is_empty());
                assert_eq!(chunks.len(), tw * th);
                let x0 = (tx as usize) * tw;
                let y0 = (ty as usize) * th;
                let vw = w.saturating_sub(x0).min(tw);
                let vh = h.saturating_sub(y0).min(th);
                for ry in 0..vh {
                    for rx in 0..vw {
                        out[(y0 + ry) * w + (x0 + rx)] = chunks[ry * tw + rx];
                    }
                }
            }
        }
        out
    }

    #[test]
    fn overviews_preserve_constant_u64_i64_and_large_f64_across_all_ifds() {
        let affine = [1.0, 0.0, 0.0, 0.0, -1.0, 64.0];
        let opts = GeoTiffWriteOptions {
            compression: Compression::None,
            predictor: None,
            tile_size: Some(16),
            overviews: true,
            zstd_level: 3,
            bigtiff: BigTiffMode::Auto,
        };
        let make_spec = |sample: GeoTiffSample| GeoTiffSpec {
            width: 64,
            height: 64,
            bands: 1,
            sample,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata: None,
            bbox: [0.0, 0.0, 64.0, 64.0],
            epsg: 3857,
        };

        // Constant uint64: 2^53 + 1 and u64::MAX must remain exact in 64x64, 32x32, and 16x16 IFDs.
        for expected in [9_007_199_254_740_993u64, u64::MAX] {
            let file = try_write_geotiff_affine_with_options(
                &make_spec(GeoTiffSample::U64),
                affine,
                opts,
                |buf| {
                    for _ in 0..64 * 64 {
                        buf.put_u64_le(expected);
                    }
                },
            )
            .expect("write constant u64 geotiff with overviews");
            let index = parse_cog(&file).expect("parse u64 geotiff");
            assert_eq!(index.ifds.len(), 3);
            assert_eq!((index.ifds[0].width, index.ifds[0].height), (64, 64));
            assert_eq!((index.ifds[1].width, index.ifds[1].height), (32, 32));
            assert_eq!((index.ifds[2].width, index.ifds[2].height), (16, 16));
            for (level, ifd) in index.ifds.iter().enumerate() {
                let pixels = read_uncompressed_ifd_8byte_pixels(&file, ifd);
                assert!(
                    pixels.iter().all(|&b| u64::from_le_bytes(b) == expected),
                    "u64 constant {expected} drifted in IFD level {level}"
                );
            }
        }

        // Constant int64: -(2^53 + 1) and i64::MIN must remain exact in 64x64, 32x32, and 16x16 IFDs.
        for expected in [-9_007_199_254_740_993i64, i64::MIN] {
            let file = try_write_geotiff_affine_with_options(
                &make_spec(GeoTiffSample::I64),
                affine,
                opts,
                |buf| {
                    for _ in 0..64 * 64 {
                        buf.put_i64_le(expected);
                    }
                },
            )
            .expect("write constant i64 geotiff with overviews");
            let index = parse_cog(&file).expect("parse i64 geotiff");
            assert_eq!(index.ifds.len(), 3);
            assert_eq!((index.ifds[1].width, index.ifds[1].height), (32, 32));
            assert_eq!((index.ifds[2].width, index.ifds[2].height), (16, 16));
            for (level, ifd) in index.ifds.iter().enumerate() {
                let pixels = read_uncompressed_ifd_8byte_pixels(&file, ifd);
                assert!(
                    pixels.iter().all(|&b| i64::from_le_bytes(b) == expected),
                    "i64 constant {expected} drifted in IFD level {level}"
                );
            }
        }

        // Constant float64: 1e308, -1e308, and f64::MAX must remain finite and exact in all IFDs.
        for expected in [1e308_f64, -1e308_f64, f64::MAX] {
            let file = try_write_geotiff_affine_with_options(
                &make_spec(GeoTiffSample::F64),
                affine,
                opts,
                |buf| {
                    for _ in 0..64 * 64 {
                        buf.put_f64_le(expected);
                    }
                },
            )
            .expect("write constant f64 geotiff with overviews");
            let index = parse_cog(&file).expect("parse f64 geotiff");
            assert_eq!(index.ifds.len(), 3);
            assert_eq!((index.ifds[1].width, index.ifds[1].height), (32, 32));
            assert_eq!((index.ifds[2].width, index.ifds[2].height), (16, 16));
            for (level, ifd) in index.ifds.iter().enumerate() {
                let pixels = read_uncompressed_ifd_8byte_pixels(&file, ifd);
                assert!(
                    pixels.iter().all(|&b| {
                        let v = f64::from_le_bytes(b);
                        v.is_finite() && v == expected
                    }),
                    "f64 constant {expected} overflowed or drifted in IFD level {level}"
                );
            }
        }
    }

    #[test]
    fn overviews_mixed_values_u64_i64_and_f64_with_nodata() {
        let affine = [1.0, 0.0, 0.0, 0.0, -1.0, 64.0];
        let opts = GeoTiffWriteOptions {
            compression: Compression::None,
            predictor: None,
            tile_size: Some(16),
            overviews: true,
            zstd_level: 3,
            bigtiff: BigTiffMode::Auto,
        };
        let make_spec = |sample: GeoTiffSample, nodata: Option<&'static str>| GeoTiffSpec {
            width: 64,
            height: 64,
            bands: 1,
            sample,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata,
            bbox: [0.0, 0.0, 64.0, 64.0],
            epsg: 3857,
        };

        // Mixed uint64: 2x2 blocks of [2^53+1, 2^53+1, 2^53+2, 2^53+2] -> exact mean 2^53+1.5 -> rounds half away from zero to 2^53+2.
        let base_u = 9_007_199_254_740_993u64;
        let file_u64 = try_write_geotiff_affine_with_options(
            &make_spec(GeoTiffSample::U64, None),
            affine,
            opts,
            |buf| {
                for y in 0..64 {
                    for _x in 0..64 {
                        let v = if y % 2 == 0 { base_u } else { base_u + 1 };
                        buf.put_u64_le(v);
                    }
                }
            },
        )
        .expect("write mixed u64 geotiff");
        let idx_u64 = parse_cog(&file_u64).expect("parse mixed u64");
        assert_eq!(idx_u64.ifds.len(), 3);
        for level in [1usize, 2] {
            let pixels = read_uncompressed_ifd_8byte_pixels(&file_u64, &idx_u64.ifds[level]);
            assert!(pixels.iter().all(|&b| u64::from_le_bytes(b) == base_u + 1));
        }

        // Mixed int64: 2x2 blocks of [-(2^53+1), -(2^53+1), -(2^53+2), -(2^53+2)] -> -((2^53)+1.5) -> rounds half away from zero to -(2^53+2).
        let base_i = -9_007_199_254_740_993i64;
        let file_i64 = try_write_geotiff_affine_with_options(
            &make_spec(GeoTiffSample::I64, None),
            affine,
            opts,
            |buf| {
                for y in 0..64 {
                    for _x in 0..64 {
                        let v = if y % 2 == 0 { base_i } else { base_i - 1 };
                        buf.put_i64_le(v);
                    }
                }
            },
        )
        .expect("write mixed i64 geotiff");
        let idx_i64 = parse_cog(&file_i64).expect("parse mixed i64");
        assert_eq!(idx_i64.ifds.len(), 3);
        for level in [1usize, 2] {
            let pixels = read_uncompressed_ifd_8byte_pixels(&file_i64, &idx_i64.ifds[level]);
            assert!(pixels.iter().all(|&b| i64::from_le_bytes(b) == base_i - 1));
        }

        // Mixed float64 with count=3 (one NaN nodata per 2x2 block):
        // top-half 2x2 blocks: [1e308, 1e308, 1e308, NaN] -> exact 1e308 in 32x32 and 16x16.
        // bottom-half 2x2 blocks: [1e308, 1e308, 0.0, NaN] -> finite 2/3 * 1e308 in 32x32 and 16x16.
        let file_f64 = try_write_geotiff_affine_with_options(
            &make_spec(GeoTiffSample::F64, Some("nan")),
            affine,
            opts,
            |buf| {
                for y in 0..64 {
                    for x in 0..64 {
                        let v = match (y % 2, x % 2) {
                            (1, 1) => f64::NAN,
                            (1, 0) if y >= 32 => 0.0,
                            _ => 1e308_f64,
                        };
                        buf.put_f64_le(v);
                    }
                }
            },
        )
        .expect("write mixed f64 geotiff with nodata");
        let idx_f64 = parse_cog(&file_f64).expect("parse mixed f64");
        assert_eq!(idx_f64.ifds.len(), 3);
        let expected_two_thirds = (2.0 * (1e308_f64 * 0.25)) / 0.75;
        for level in [1usize, 2] {
            let ifd = &idx_f64.ifds[level];
            let w = ifd.width as usize;
            let h = ifd.height as usize;
            let pixels = read_uncompressed_ifd_8byte_pixels(&file_f64, ifd);
            for y in 0..h {
                for x in 0..w {
                    let got = f64::from_le_bytes(pixels[y * w + x]);
                    assert!(got.is_finite(), "expected finite pixel at level {level} ({x},{y}), got {got}");
                    if y < h / 2 {
                        assert_eq!(got, 1e308_f64);
                    } else {
                        assert_eq!(got, expected_two_thirds);
                    }
                }
            }
        }
    }

    #[test]
    fn mean_helpers_edge_cases() {
        // u64 rounding half away from zero and u64::MAX without overflow
        assert_eq!(mean_u64_4([u64::MAX; 4]), u64::MAX);
        assert_eq!(mean_u64_4([u64::MAX, u64::MAX, u64::MAX - 1, u64::MAX - 1]), u64::MAX);
        assert_eq!(mean_u64_4([u64::MAX, u64::MAX - 1, u64::MAX - 1, u64::MAX - 1]), u64::MAX - 1);

        // i64 rounding half away from zero (positive and negative) and extremes without overflow
        assert_eq!(mean_i64_4([i64::MIN; 4]), i64::MIN);
        assert_eq!(mean_i64_4([i64::MAX; 4]), i64::MAX);
        assert_eq!(mean_i64_4([0, 0, 1, 1]), 1);
        assert_eq!(mean_i64_4([0, 0, -1, -1]), -1);
        assert_eq!(mean_i64_4([0, 0, 0, -1]), 0);
        assert_eq!(mean_i64_4([i64::MIN, i64::MIN, i64::MAX, i64::MAX]), -1);

        // f64 across count 0..=4, extremes, cancellation, and subnormals
        assert!(mean_f64_4([f64::NAN; 4]).is_nan());
        for v in [1e308_f64, -1e308_f64, f64::MAX, -f64::MAX, 1.7e308_f64] {
            assert_eq!(mean_f64_4([v, f64::NAN, f64::NAN, f64::NAN]), v);
            assert_eq!(mean_f64_4([v, v, f64::NAN, f64::NAN]), v);
            assert_eq!(mean_f64_4([v, v, v, f64::NAN]), v);
            assert_eq!(mean_f64_4([v, v, v, v]), v);
        }
        assert_eq!(mean_f64_4([1e308, 1e308, -1e308, -1e308]), 0.0);
        assert_eq!(mean_f64_4([f64::MIN_POSITIVE; 4]), f64::MIN_POSITIVE);
        assert_eq!(mean_f64_4([f64::INFINITY, 1.0, 1.0, 1.0]), f64::INFINITY);
        assert!(mean_f64_4([f64::INFINITY, f64::NEG_INFINITY, 1.0, 1.0]).is_nan());
    }

    fn read_ifd_band_u8(file: &[u8], ifd: &crate::IfdMeta) -> Vec<Vec<u8>> {
        let w = ifd.width as usize;
        let h = ifd.height as usize;
        let bands = ifd.samples_per_pixel as usize;
        let planar = matches!(ifd.planar_config, crate::PlanarConfig::Planar) && bands > 1;
        let planes = if planar { bands } else { 1 };
        let mut out = vec![vec![0u8; w * h]; bands];
        for plane in 0..planes {
            for ty in 0..ifd.tiles_down {
                for tx in 0..ifd.tiles_across {
                    let (off, cnt) = ifd.tile_byte_range(tx, ty, plane as u16).expect("tile range");
                    let slice = &file[off as usize..off as usize + cnt as usize];
                    let tile_idx = ifd.tile_index(tx, ty, plane as u16);
                    let tile_h = ifd.block_height(tile_idx as u32);
                    let decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(
                        slice,
                        &ifd.layout,
                        None,
                        tile_h,
                    )
                    .expect("decode tile");
                    let x0 = (tx as usize) * (ifd.tile_width as usize);
                    let y0 = (ty as usize) * (ifd.tile_height as usize);
                    let vw = w.saturating_sub(x0).min(ifd.tile_width as usize);
                    let vh = h.saturating_sub(y0).min(tile_h as usize);
                    for (b_local, db) in decoded.bands.iter().enumerate() {
                        let b_global = if planar { plane } else { b_local };
                        for ry in 0..vh {
                            for rx in 0..vw {
                                let src_i = ry * (ifd.tile_width as usize) + rx;
                                out[b_global][(y0 + ry) * w + (x0 + rx)] =
                                    db.data.get_f64(src_i).round() as u8;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn overviews_u8_with_alpha_mask_exclude_transparent_pixels_and_keep_binary_mask() {
        let opts = GeoTiffWriteOptions {
            compression: Compression::None,
            predictor: None,
            tile_size: Some(256),
            overviews: true,
            zstd_level: 3,
            bigtiff: BigTiffMode::Auto,
        };
        let valid_cols = 301usize;
        for layout in [GeoTiffLayout::Chunky, GeoTiffLayout::Planar] {
            let spec = GeoTiffSpec {
                width: 1024,
                height: 1024,
                bands: 2,
                sample: GeoTiffSample::U8,
                sample_format_tag: true,
                layout,
                photometric: GeoTiffPhotometric::MinIsBlack,
                extra_samples: &[2],
                nodata: None,
                bbox: [0.0, 0.0, 1024.0, 1024.0],
                epsg: 3857,
            };
            let file = try_write_geotiff_with_options(&spec, opts, |buf| {
                if layout == GeoTiffLayout::Planar {
                    for _y in 0..1024 {
                        for x in 0..1024 {
                            buf.put_u8(if x < valid_cols { 200 } else { 0 });
                        }
                    }
                    for _y in 0..1024 {
                        for x in 0..1024 {
                            buf.put_u8(if x < valid_cols { 255 } else { 0 });
                        }
                    }
                } else {
                    for _y in 0..1024 {
                        for x in 0..1024 {
                            if x < valid_cols {
                                buf.put_u8(200);
                                buf.put_u8(255);
                            } else {
                                buf.put_u8(0);
                                buf.put_u8(0);
                            }
                        }
                    }
                }
            })
            .expect("write u8+alpha geotiff with overviews");

            let idx = parse_cog(&file).expect("parse cog");
            assert_eq!(idx.ifds.len(), 3);
            assert_eq!((idx.ifds[0].width, idx.ifds[0].height), (1024, 1024));
            assert_eq!((idx.ifds[1].width, idx.ifds[1].height), (512, 512));
            assert_eq!((idx.ifds[2].width, idx.ifds[2].height), (256, 256));

            // Overview 1 (512x512): col 150 averages [200, 0, 200, 0] with mask [255, 0, 255, 0]
            // -> must stay (200, 255), not (100, 128).
            let ov1 = read_ifd_band_u8(&file, &idx.ifds[1]);
            assert_eq!((ov1[0][150], ov1[1][150]), (200, 255), "ov1 edge ({layout:?})");
            assert_eq!((ov1[0][151], ov1[1][151]), (0, 0), "ov1 nodata ({layout:?})");

            // Overview 2 (256x256): col 75 averages ov1 [150, 151] -> must stay (200, 255), not (50, 64).
            let ov2 = read_ifd_band_u8(&file, &idx.ifds[2]);
            assert_eq!((ov2[0][75], ov2[1][75]), (200, 255), "ov2 edge ({layout:?})");
            assert_eq!((ov2[0][76], ov2[1][76]), (0, 0), "ov2 nodata ({layout:?})");
        }
    }

    #[test]
    fn overviews_honor_declared_nodata_across_integer_and_wide_dtypes() {
        let affine = [1.0, 0.0, 0.0, 0.0, -1.0, 64.0];
        let opts = GeoTiffWriteOptions {
            compression: Compression::None,
            predictor: None,
            tile_size: Some(16),
            overviews: true,
            zstd_level: 3,
            bigtiff: BigTiffMode::Auto,
        };
        let make_spec = |sample: GeoTiffSample, nodata: Option<&'static str>| GeoTiffSpec {
            width: 64,
            height: 64,
            bands: 1,
            sample,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata,
            bbox: [0.0, 0.0, 64.0, 64.0],
            epsg: 3857,
        };
        let valid_cols = 17usize; // col 16 valid, col 17 nodata -> ov1 col 8 edge, ov2 col 4 edge

        // U8 with nodata=0
        let file_u8 = try_write_geotiff_affine_with_options(
            &make_spec(GeoTiffSample::U8, Some("0")),
            affine,
            opts,
            |buf| {
                for _y in 0..64 {
                    for x in 0..64 {
                        buf.put_u8(if x < valid_cols { 200 } else { 0 });
                    }
                }
            },
        )
        .expect("write u8 with nodata=0");
        let idx_u8 = parse_cog(&file_u8).expect("parse u8");
        let ov1_u8 = read_ifd_band_u8(&file_u8, &idx_u8.ifds[1]);
        let ov2_u8 = read_ifd_band_u8(&file_u8, &idx_u8.ifds[2]);
        assert_eq!((ov1_u8[0][8], ov1_u8[0][9]), (200, 0));
        assert_eq!((ov2_u8[0][4], ov2_u8[0][5]), (200, 0));

        // U64 with nodata=0 and exact 2^53+1 valid value
        let exact_u64 = 9_007_199_254_740_993u64;
        let file_u64 = try_write_geotiff_affine_with_options(
            &make_spec(GeoTiffSample::U64, Some("0")),
            affine,
            opts,
            |buf| {
                for _y in 0..64 {
                    for x in 0..64 {
                        buf.put_u64_le(if x < valid_cols { exact_u64 } else { 0 });
                    }
                }
            },
        )
        .expect("write u64 with nodata=0");
        let idx_u64 = parse_cog(&file_u64).expect("parse u64");
        let ov1_u64 = read_uncompressed_ifd_8byte_pixels(&file_u64, &idx_u64.ifds[1]);
        let ov2_u64 = read_uncompressed_ifd_8byte_pixels(&file_u64, &idx_u64.ifds[2]);
        assert_eq!(u64::from_le_bytes(ov1_u64[8]), exact_u64);
        assert_eq!(u64::from_le_bytes(ov1_u64[9]), 0);
        assert_eq!(u64::from_le_bytes(ov2_u64[4]), exact_u64);
        assert_eq!(u64::from_le_bytes(ov2_u64[5]), 0);

        // I64 with nodata=i64::MIN and exact -(2^53+1) valid value
        let exact_i64 = -9_007_199_254_740_993i64;
        let file_i64 = try_write_geotiff_affine_with_options(
            &make_spec(GeoTiffSample::I64, Some("-9223372036854775808")),
            affine,
            opts,
            |buf| {
                for _y in 0..64 {
                    for x in 0..64 {
                        buf.put_i64_le(if x < valid_cols { exact_i64 } else { i64::MIN });
                    }
                }
            },
        )
        .expect("write i64 with nodata=i64::MIN");
        let idx_i64 = parse_cog(&file_i64).expect("parse i64");
        let ov1_i64 = read_uncompressed_ifd_8byte_pixels(&file_i64, &idx_i64.ifds[1]);
        let ov2_i64 = read_uncompressed_ifd_8byte_pixels(&file_i64, &idx_i64.ifds[2]);
        assert_eq!(i64::from_le_bytes(ov1_i64[8]), exact_i64);
        assert_eq!(i64::from_le_bytes(ov1_i64[9]), i64::MIN);
        assert_eq!(i64::from_le_bytes(ov2_i64[4]), exact_i64);
        assert_eq!(i64::from_le_bytes(ov2_i64[5]), i64::MIN);

        // F64 with finite nodata=-9999.5 and large finite value 1e308
        let file_f64 = try_write_geotiff_affine_with_options(
            &make_spec(GeoTiffSample::F64, Some("-9999.5")),
            affine,
            opts,
            |buf| {
                for _y in 0..64 {
                    for x in 0..64 {
                        buf.put_f64_le(if x < valid_cols { 1e308_f64 } else { -9999.5 });
                    }
                }
            },
        )
        .expect("write f64 with finite nodata");
        let idx_f64 = parse_cog(&file_f64).expect("parse f64");
        let ov1_f64 = read_uncompressed_ifd_8byte_pixels(&file_f64, &idx_f64.ifds[1]);
        let ov2_f64 = read_uncompressed_ifd_8byte_pixels(&file_f64, &idx_f64.ifds[2]);
        assert_eq!(f64::from_le_bytes(ov1_f64[8]), 1e308_f64);
        assert_eq!(f64::from_le_bytes(ov1_f64[9]), -9999.5);
        assert_eq!(f64::from_le_bytes(ov2_f64[4]), 1e308_f64);
        assert_eq!(f64::from_le_bytes(ov2_f64[5]), -9999.5);
    }

    #[test]
    fn overviews_retype_f32_without_mask_excludes_nan_fill() {
        let mut raw_f32 = Vec::with_capacity(64 * 64 * 4);
        for _y in 0..64 {
            for x in 0..64 {
                let v = if x < 17 { 200.0f32 } else { f32::NAN };
                raw_f32.extend_from_slice(&v.to_le_bytes());
            }
        }
        let f32_tif = encode_geotiff_f32(64, 64, &raw_f32, [0.0, 0.0, 64.0, 64.0], 3857, false);
        let opts = GeoTiffWriteOptions {
            compression: Compression::None,
            predictor: None,
            tile_size: Some(16),
            overviews: true,
            zstd_level: 3,
            bigtiff: BigTiffMode::Auto,
        };
        let u8_tif = retype_f32_geotiff_with_options(
            &f32_tif,
            cogzilla_raster::SampleType::Uint8,
            false,
            Some(0.0),
            |v| v,
            opts,
        )
        .expect("retype f32 to u8 with overviews");
        let idx = parse_cog(&u8_tif).expect("parse retyped u8");
        assert_eq!(idx.ifds.len(), 3);
        let ov1 = read_ifd_band_u8(&u8_tif, &idx.ifds[1]);
        let ov2 = read_ifd_band_u8(&u8_tif, &idx.ifds[2]);
        assert_eq!((ov1[0][8], ov1[0][9]), (200, 0));
        assert_eq!((ov2[0][4], ov2[0][5]), (200, 0));
    }

    #[test]
    fn internal_mask_ifd_for_signed_float_and_wide_uint_1158() {
        use cogzilla_raster::SampleType as T;
        let bbox = [0.0, 0.0, 2.0, 2.0];
        let vals_2x2 = [f64::NAN, 0.0, 25.0, 99.0];

        // 1. All signed, wide unsigned, and float types emit a 1-bit internal transparency mask IFD
        //    (`NewSubfileType = 4`, `Photometric = 4`) instead of an `ExtraSamples` alpha band.
        for kind in [
            T::Int8,
            T::Int16,
            T::Int32,
            T::Int64,
            T::Uint32,
            T::Uint64,
            T::Float32,
            T::Float64,
        ] {
            let tif = write_geotiff_typed_f64(
                &vals_2x2,
                1,
                kind,
                GeoTiffGridSpec::uncompressed(2, 2, bbox, 4326, true),
            );
            let (_, ifd_tags) = walk_ifd_tags_ascending(&tif);
            assert_eq!(ifd_tags.len(), 2, "{kind:?}: expected data IFD + mask IFD");
            let idx = parse_cog(&tif).expect("parse cog");
            let ifd = idx.full_res();
            assert_eq!(ifd.sample_type, kind);
            assert_eq!(ifd.samples_per_pixel, 1, "{kind:?}: no extra alpha band");
            assert!(ifd.extra_samples.is_empty(), "{kind:?}: no ExtraSamples tag");
            let mask_ifd = ifd
                .mask_ifd
                .as_ref()
                .unwrap_or_else(|| panic!("{kind:?}: missing internal mask IFD"));
            assert_eq!(mask_ifd.bits_per_sample, 1);
            assert_eq!((mask_ifd.width, mask_ifd.height), (2, 2));
            let moff = mask_ifd.tile_offsets[0] as usize;
            let mlen = mask_ifd.tile_byte_counts[0] as usize;
            let decoded_mask = cogzilla_codec::decode_mask_tile_rows(
                &tif[moff..moff + mlen],
                &mask_ifd.layout,
                2,
            )
            .expect("decode 1-bit mask");
            assert_eq!(
                decoded_mask,
                vec![0, 255, 255, 255],
                "{kind:?}: invalid pixel adjacent to valid zero"
            );
            // Verify raw data samples preserve valid zero at pixel 1, 25 at pixel 2, 99 at pixel 3.
            let (_, planes) = decode_full_res_pixels_f64(&tif);
            assert_eq!(planes.len(), 1);
            assert_eq!(planes[0][1], 0.0, "{kind:?}: valid zero preserved");
            assert_eq!(planes[0][2], 25.0, "{kind:?}: pixel 2");
            assert_eq!(planes[0][3], 99.0, "{kind:?}: pixel 3");
        }

        // 2. Positive controls: Uint8 and Uint16 keep ExtraSamples = 2 alpha band, no mask IFD.
        for kind in [T::Uint8, T::Uint16] {
            let tif = write_geotiff_typed_f64(
                &vals_2x2,
                1,
                kind,
                GeoTiffGridSpec::uncompressed(2, 2, bbox, 4326, true),
            );
            let idx = parse_cog(&tif).expect("parse u8/u16 cog");
            let ifd = idx.full_res();
            assert_eq!(ifd.samples_per_pixel, 2, "{kind:?}: data + alpha");
            assert_eq!(ifd.extra_samples, vec![2], "{kind:?}: ExtraSamples = 2");
            assert!(ifd.mask_ifd.is_none(), "{kind:?}: no internal mask IFD");
        }

        // 3. Tiled + DEFLATE + overviews=true on 32x32 Int16 with valid cols 0..17 and invalid 17..32:
        //    emits full-res mask (NewSubfileType=4) AND overview mask (NewSubfileType=5),
        //    and overview data excludes masked pixels from the 2x2 average.
        let mut raw_f32 = Vec::with_capacity(32 * 32 * 4);
        for _y in 0..32 {
            for x in 0..32 {
                let v = if x < 17 { 200.0f32 } else { f32::NAN };
                raw_f32.extend_from_slice(&v.to_le_bytes());
            }
        }
        let opts = GeoTiffWriteOptions {
            compression: Compression::Deflate,
            predictor: None,
            tile_size: Some(16),
            overviews: true,
            zstd_level: 3,
            bigtiff: BigTiffMode::Auto,
        };
        let cog_i16 = write_geotiff_typed_f32_chw_with_options(
            &raw_f32,
            T::Int16,
            None,
            None,
            |v| v,
            GeoTiffGridSpec {
                width: 32,
                height: 32,
                bbox: [0.0, 0.0, 32.0, 32.0],
                epsg: 3857,
                return_mask: true,
                options: opts,
            },
        );
        let (_, ifd_tags) = walk_ifd_tags_ascending(&cog_i16);
        assert_eq!(ifd_tags.len(), 4, "expected 2 data IFDs + 2 mask IFDs");
        let idx = parse_cog(&cog_i16).expect("parse tiled i16 with overviews and masks");
        assert_eq!(idx.ifds.len(), 2, "full-res 32x32 + overview 16x16");
        for (level, expected_dim) in [(0usize, 32u32), (1, 16)] {
            let ifd = &idx.ifds[level];
            assert_eq!((ifd.width, ifd.height), (expected_dim, expected_dim));
            assert_eq!(ifd.samples_per_pixel, 1);
            assert!(ifd.extra_samples.is_empty());
            let mask_ifd = ifd.mask_ifd.as_ref().expect("level mask IFD");
            assert_eq!((mask_ifd.width, mask_ifd.height), (expected_dim, expected_dim));
            assert_eq!(mask_ifd.bits_per_sample, 1);
        }
        // Check overview (16x16, 1 tile): col 8 straddles valid col 16 and masked col 17 -> data=200, mask=255;
        // col 9 straddles masked cols 18..19 -> mask=0.
        let ov_ifd = &idx.ifds[1];
        let (off, cnt) = ov_ifd.tile_byte_range(0, 0, 0).unwrap();
        let ov_decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(
            &cog_i16[off as usize..off as usize + cnt as usize],
            &ov_ifd.layout,
            None,
            16,
        )
        .unwrap();
        assert_eq!(ov_decoded.bands[0].data.get_f64(8), 200.0);
        let ov_mask_ifd = ov_ifd.mask_ifd.as_ref().unwrap();
        let moff = ov_mask_ifd.tile_offsets[0] as usize;
        let mcnt = ov_mask_ifd.tile_byte_counts[0] as usize;
        let ov_mask = cogzilla_codec::decode_mask_tile_rows(
            &cog_i16[moff..moff + mcnt],
            &ov_mask_ifd.layout,
            16,
        )
        .unwrap();
        assert_eq!(ov_mask[8], 255, "straddling overview pixel must be valid");
        assert_eq!(ov_mask[9], 0, "fully masked overview pixel must be invalid");
    }

    #[test]
    fn try_write_geotiff_validates_payload_size_and_rejects_size_mismatch() {
        let spec = GeoTiffSpec {
            width: 4,
            height: 3,
            bands: 2,
            sample: GeoTiffSample::U16,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[0],
            bbox: [0.0, 0.0, 4.0, 3.0],
            epsg: 4326,
            nodata: None,
        };
        let expected = spec.pixel_bytes(); // 4 * 3 * 2 * 2 = 48
        assert_eq!(expected, 48);

        // Short, empty, and oversized writes all return CodecError::SizeMismatch.
        for bad_len in [0usize, expected - 1, expected + 4] {
            let err1 = try_write_geotiff(&spec, |buf| {
                buf.put_slice(&vec![0u8; bad_len]);
            })
            .unwrap_err();
            assert!(
                matches!(
                    err1,
                    cogzilla_codec::CodecError::SizeMismatch {
                        expected: e,
                        got: g
                    } if e == expected && g == bad_len
                ),
                "try_write_geotiff bad_len={bad_len}: got {err1:?}"
            );

            let err2 = try_write_geotiff_with_options(
                &spec,
                GeoTiffWriteOptions {
                    compression: Compression::Deflate,
                    tile_size: Some(16),
                    ..Default::default()
                },
                |buf| buf.put_slice(&vec![0u8; bad_len]),
            )
            .unwrap_err();
            assert!(
                matches!(
                    err2,
                    cogzilla_codec::CodecError::SizeMismatch {
                        expected: e,
                        got: g
                    } if e == expected && g == bad_len
                ),
                "try_write_geotiff_with_options bad_len={bad_len}: got {err2:?}"
            );

            let err3 = try_write_geotiff_affine_with_options(
                &spec,
                [1.0, 0.0, 0.0, 0.0, -1.0, 3.0],
                GeoTiffWriteOptions::default(),
                |buf| buf.put_slice(&vec![0u8; bad_len]),
            )
            .unwrap_err();
            assert!(
                matches!(
                    err3,
                    cogzilla_codec::CodecError::SizeMismatch {
                        expected: e,
                        got: g
                    } if e == expected && g == bad_len
                ),
                "try_write_geotiff_affine_with_options bad_len={bad_len}: got {err3:?}"
            );
        }

        // Exact length succeeds and parses cleanly.
        let ok = try_write_geotiff(&spec, |buf| buf.put_slice(&vec![0u8; expected])).unwrap();
        let idx = parse_cog(&ok).unwrap();
        assert_eq!((idx.full_res().width, idx.full_res().height), (4, 3));
    }

    #[test]
    fn try_write_geotiff_multiband_tiled_roundtrip_across_dtypes_with_nodata_and_affine() {
        use cogzilla_raster::{BandIndex, SampleValue};

        // 20x18 3-band tiled GeoTIFF (tile_size=16 -> 2x2 tiles with edge padding)
        // across Uint8, Int16, Uint16, Float32, Float64 with nodata and rotated affine.
        let width = 20u32;
        let height = 18u32;
        let bands = 3u16;
        let rotated_affine = [0.5_f64, 0.125, 100.0, 0.25, -0.5, 200.0];
        let north_up_affine = [2.0_f64, 0.0, -120.0, 0.0, -2.0, 45.0];

        let cases: &[(GeoTiffSample, SampleType, &str, [f64; 6], SampleValue)] = &[
            (GeoTiffSample::U8, SampleType::Uint8, "255", north_up_affine, SampleValue::U8(255)),
            (GeoTiffSample::I16, SampleType::Int16, "-9999", rotated_affine, SampleValue::I16(-9999)),
            (GeoTiffSample::U16, SampleType::Uint16, "65535", north_up_affine, SampleValue::U16(65535)),
            (GeoTiffSample::F32, SampleType::Float32, "-9999.5", rotated_affine, SampleValue::F32(-9999.5)),
            (GeoTiffSample::F64, SampleType::Float64, "-12345.25", rotated_affine, SampleValue::F64(-12345.25)),
        ];

        for &(gt_sample, dtype, nodata_str, affine, expected_nodata) in cases {
            let spec = GeoTiffSpec {
                width,
                height,
                bands,
                sample: gt_sample,
                sample_format_tag: true,
                layout: GeoTiffLayout::Chunky,
                photometric: if gt_sample == GeoTiffSample::U8 {
                    GeoTiffPhotometric::Rgb
                } else {
                    GeoTiffPhotometric::MinIsBlack
                },
                extra_samples: if gt_sample == GeoTiffSample::U8 {
                    &[]
                } else {
                    &[0, 0]
                },
                bbox: [0.0, 0.0, 1.0, 1.0], // ignored by try_write_geotiff_affine_with_options
                epsg: 32610,
                nodata: Some(nodata_str),
            };
            let opts = GeoTiffWriteOptions {
                compression: Compression::Deflate,
                tile_size: Some(16),
                ..Default::default()
            };

            let tiff = try_write_geotiff_affine_with_options(&spec, affine, opts, |buf| {
                for y in 0..height {
                    for x in 0..width {
                        let is_nd = (x + y) % 11 == 0;
                        for b in 0..bands {
                            let idx = (y * width + x) as i32 + i32::from(b) * 10;
                            match dtype {
                                SampleType::Uint8 => {
                                    buf.put_u8(if is_nd { 255 } else { (idx % 250) as u8 });
                                }
                                SampleType::Int16 => {
                                    buf.put_i16_le(if is_nd { -9999 } else { (idx as i16) - 500 });
                                }
                                SampleType::Uint16 => {
                                    buf.put_u16_le(if is_nd { 65535 } else { (idx as u16) * 7 });
                                }
                                SampleType::Float32 => {
                                    buf.put_f32_le(if is_nd {
                                        -9999.5
                                    } else {
                                        (idx as f32) * 0.25
                                    });
                                }
                                SampleType::Float64 => {
                                    buf.put_f64_le(if is_nd {
                                        -12345.25
                                    } else {
                                        (idx as f64) * 0.125
                                    });
                                }
                                _ => unreachable!(),
                            }
                        }
                    }
                }
            })
            .unwrap();

            let cog = parse_cog(&tiff).unwrap();
            assert_eq!(cog.epsg(), Some(32610), "dtype={dtype:?}");
            assert_eq!(cog.typed_nodata(dtype), Some(expected_nodata), "dtype={dtype:?}");
            let ifd = cog.full_res();
            assert_eq!((ifd.width, ifd.height, ifd.samples_per_pixel), (width, height, bands));
            assert_eq!((ifd.tiles_across, ifd.tiles_down), (2, 2));
            let aff = ifd.pixel_to_crs;
            assert!((aff.a - affine[0]).abs() < 1e-12, "a mismatch for {dtype:?}");
            assert!((aff.b - affine[1]).abs() < 1e-12, "b mismatch for {dtype:?}");
            assert!((aff.c - affine[2]).abs() < 1e-12, "c mismatch for {dtype:?}");
            assert!((aff.d - affine[3]).abs() < 1e-12, "d mismatch for {dtype:?}");
            assert!((aff.e - affine[4]).abs() < 1e-12, "e mismatch for {dtype:?}");
            assert!((aff.f - affine[5]).abs() < 1e-12, "f mismatch for {dtype:?}");

            // Verify tile (0, 0) and edge tile (1, 1) across all 3 bands via CogIndex::block.
            for (tx, ty) in [(0u32, 0u32), (1, 1)] {
                let valid_w = (width - tx * 16).min(16);
                let valid_h = (height - ty * 16).min(16);
                for b in 0..bands {
                    let blk = cog
                        .block(0, (tx, ty), BandIndex::new(b + 1).unwrap())
                        .unwrap()
                        .expect("tile");
                    let dec = blk.decode_from_slice(&tiff).unwrap();
                    for ly in 0..valid_h {
                        for lx in 0..valid_w {
                            let gx = tx * 16 + lx;
                            let gy = ty * 16 + ly;
                            let is_nd = (gx + gy) % 11 == 0;
                            let idx = (gy * width + gx) as i32 + i32::from(b) * 10;
                            let s = dec.sample((ly * 16 + lx) as usize).unwrap();
                            assert_eq!(s.valid, !is_nd, "dtype={dtype:?} b={b} ({gx},{gy})");
                            let want = if is_nd {
                                expected_nodata
                            } else {
                                match dtype {
                                    SampleType::Uint8 => SampleValue::U8((idx % 250) as u8),
                                    SampleType::Int16 => SampleValue::I16((idx as i16) - 500),
                                    SampleType::Uint16 => SampleValue::U16((idx as u16) * 7),
                                    SampleType::Float32 => SampleValue::F32((idx as f32) * 0.25),
                                    SampleType::Float64 => SampleValue::F64((idx as f64) * 0.125),
                                    _ => unreachable!(),
                                }
                            };
                            assert_eq!(s.value, want, "dtype={dtype:?} b={b} ({gx},{gy})");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn write_geotiff_typed_f64_with_nodata_preserves_int32_nodata_fill() {
        use cogzilla_raster::{BandIndex, SampleValue};
        let vals = [123_456_789.0_f64, f64::NAN, -42.0, f64::NAN];
        let tiff = write_geotiff_typed_f64_with_nodata_and_options(
            &vals,
            1,
            SampleType::Int32,
            Some(-9999.0),
            GeoTiffGridSpec::uncompressed(2, 2, [0.0, 0.0, 2.0, 2.0], 4326, false),
        );
        let cog = parse_cog(&tiff).unwrap();
        assert_eq!(cog.nodata_f64, Some(-9999.0));
        let blk = cog.block(0, (0, 0), BandIndex::new(1).unwrap()).unwrap().unwrap();
        let dec = blk.decode_from_slice(&tiff).unwrap();
        assert_eq!(dec.sample(0).unwrap().value, SampleValue::I32(123_456_789));
        assert_eq!(dec.sample(1).unwrap().value, SampleValue::I32(-9999));
        assert_eq!(dec.sample(2).unwrap().value, SampleValue::I32(-42));
        assert_eq!(dec.sample(3).unwrap().value, SampleValue::I32(-9999));
    }

    #[test]
    fn write_geotiff_typed_f64_preserves_float64_nan_1670() {
        use cogzilla_raster::{BandIndex, SampleValue};
        let vals = [1.5_f64, f64::NAN, -3.25, f64::NAN];
        let tiff = write_geotiff_typed_f64_with_options(
            &vals,
            1,
            SampleType::Float64,
            GeoTiffGridSpec::uncompressed(2, 2, [0.0, 0.0, 2.0, 2.0], 4326, false),
        );
        let cog = parse_cog(&tiff).unwrap();
        let blk = cog.block(0, (0, 0), BandIndex::new(1).unwrap()).unwrap().unwrap();
        let dec = blk.decode_from_slice(&tiff).unwrap();
        assert_eq!(dec.sample(0).unwrap().value, SampleValue::F64(1.5));
        assert!(matches!(dec.sample(1).unwrap().value, SampleValue::F64(v) if v.is_nan()));
        assert_eq!(dec.sample(2).unwrap().value, SampleValue::F64(-3.25));
        assert!(matches!(dec.sample(3).unwrap().value, SampleValue::F64(v) if v.is_nan()));
    }

    #[test]
    fn retype_and_chw_geotiff_return_mask_false_preserves_nodata_and_tag_1670() {
        use cogzilla_raster::{BandIndex, SampleValue};
        let raw_f32: Vec<u8> = [0.0f32, f32::NAN, 7.0f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let grid = GeoTiffGridSpec::uncompressed(3, 1, [0.0, 0.0, 3.0, 1.0], 4326, false);
        let chw_tif = write_geotiff_typed_f32_chw_with_options(
            &raw_f32,
            SampleType::Int16,
            None,
            Some(-9999.0),
            |v| v,
            grid,
        );
        let cog = parse_cog(&chw_tif).unwrap();
        assert_eq!(cog.nodata_f64, Some(-9999.0));
        let blk = cog.block(0, (0, 0), BandIndex::new(1).unwrap()).unwrap().unwrap();
        let dec = blk.decode_from_slice(&chw_tif).unwrap();
        assert_eq!(dec.sample(0).unwrap().value, SampleValue::I16(0));
        assert_eq!(dec.sample(1).unwrap().value, SampleValue::I16(-9999));
        assert_eq!(dec.sample(2).unwrap().value, SampleValue::I16(7));

        let f32_tif = encode_geotiff_f32_with_options(
            3,
            1,
            &raw_f32,
            [0.0, 0.0, 3.0, 1.0],
            4326,
            false,
            GeoTiffWriteOptions::default(),
        );
        let retyped = retype_f32_geotiff_with_options(
            &f32_tif,
            SampleType::Int16,
            false,
            Some(-9999.0),
            |v| v,
            GeoTiffWriteOptions::default(),
        )
        .unwrap();
        let cog2 = parse_cog(&retyped).unwrap();
        assert_eq!(cog2.nodata_f64, Some(-9999.0));
        let blk2 = cog2.block(0, (0, 0), BandIndex::new(1).unwrap()).unwrap().unwrap();
        let dec2 = blk2.decode_from_slice(&retyped).unwrap();
        assert_eq!(dec2.sample(0).unwrap().value, SampleValue::I16(0));
        assert_eq!(dec2.sample(1).unwrap().value, SampleValue::I16(-9999));
        assert_eq!(dec2.sample(2).unwrap().value, SampleValue::I16(7));

        // Retyping a rotated/south-up affine GeoTIFF preserves all 6 affine terms.
        let rot = [2.0, 0.5, 100.0, -0.25, 3.0, 200.0];
        let rot_src = try_write_geotiff_typed_f32_chw_affine_with_options(
            &raw_f32,
            SampleType::Float32,
            None,
            None,
            |v| v,
            grid,
            rot,
        )
        .unwrap();
        let rot_out = retype_f32_geotiff_with_options(
            &rot_src,
            SampleType::Int16,
            false,
            Some(-9999.0),
            |v| v,
            GeoTiffWriteOptions::default(),
        )
        .unwrap();
        let aff = parse_cog(&rot_out).unwrap().full_res().pixel_to_crs;
        assert_eq!([aff.a, aff.b, aff.c, aff.d, aff.e, aff.f], rot);
    }
}
