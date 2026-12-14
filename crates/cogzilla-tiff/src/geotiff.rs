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
    TAG_PLANAR_CONFIG, TAG_PREDICTOR, TAG_ROWS_PER_STRIP, TAG_SAMPLE_FORMAT, TAG_SAMPLES_PER_PIXEL,
    TAG_STRIP_BYTE_COUNTS, TAG_STRIP_OFFSETS, TAG_TILE_BYTE_COUNTS, TAG_TILE_LENGTH,
    TAG_TILE_OFFSETS, TAG_TILE_WIDTH, TYPE_ASCII, TYPE_DOUBLE, TYPE_LONG, TYPE_LONG8, TYPE_SHORT,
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
        let is_geographic = cogzilla_raster::is_geographic_epsg(u32::from(self.epsg));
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

    fn table_bytes(&self) -> usize {
        if self.is_bigtiff {
            8 + 20 * self.entries.len() + 8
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
    /// values, padded so the following section starts on an even word boundary).
    fn serialized_bytes(&self) -> usize {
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
        self.table_bytes() + ool
    }

    /// Write this IFD and its out-of-line payload starting at `buf.len()`, returning patch
    /// coordinates for offsets, byte counts, and `next_ifd`.
    fn write_into(&self, buf: &mut BytesMut, next_ifd: u64) -> WrittenIfdPatches {
        let ifd_start = buf.len() as u64;
        let inline_limit = self.inline_limit();
        let mut ool_cursor = ifd_start + self.table_bytes() as u64;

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
                        buf.put_slice(&[0u8; 8][..inline_limit]);
                        val_field_at
                    } else {
                        let at = ool_cursor;
                        self.put_word(buf, at);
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

        self.put_word(buf, next_ifd);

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
fn push_geokey_directory(b: &mut IfdBuilder, epsg: u16) {
    if epsg == 4979 {
        b.push_shorts(
            TAG_GEO_KEY_DIRECTORY,
            &[
                1, 1, 1, 4, // GeoTIFF 1.1
                1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326, // horizontal WGS 84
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
            1, 1, 0, 3, 1024, 0, 1, model, 1025, 0, 1, 1, key, 0, 1, epsg,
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
        push_geokey_directory(&mut b, spec.epsg);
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

/// Visit each overview pixel and its source pixels with integer overlap areas.
fn overview_footprints(w: usize, h: usize, mut visit: impl FnMut(usize, &[(usize, u64)])) {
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
        let left = i as u64 * src as u64;
        let right = left + src as u64;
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
fn downsample_2x_mask(src: &[u8], src_w: usize, src_h: usize) -> Vec<u8> {
    let mut dst = vec![0; src_w.div_ceil(2) * src_h.div_ceil(2)];
    overview_footprints(src_w, src_h, |i, taps| {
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
    macro_rules! parse_le {
        ($ty:ty) => {
            if let Ok(v) = trimmed.parse::<$ty>() {
                let b = v.to_le_bytes();
                out[..b.len()].copy_from_slice(&b);
            }
        };
    }
    match spec.sample {
        GeoTiffSample::U8 => parse_le!(u8),
        GeoTiffSample::I8 => parse_le!(i8),
        GeoTiffSample::U16 => parse_le!(u16),
        GeoTiffSample::I16 => parse_le!(i16),
        GeoTiffSample::U32 => parse_le!(u32),
        GeoTiffSample::I32 => parse_le!(i32),
        GeoTiffSample::U64 => parse_le!(u64),
        GeoTiffSample::I64 => parse_le!(i64),
        GeoTiffSample::F32 => parse_le!(f32),
        GeoTiffSample::F64 => parse_le!(f64),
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
/// On builds that cannot encode Zstd (`zstd` + `c-codecs`, not `wasm32`), `Compression::Zstd`
/// safely downgrades to `Compression::Deflate`, and without the `deflate` feature both
/// downgrade to `Compression::None`. Use [`try_write_geotiff_with_options`] to receive an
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
    spec: &GeoTiffSpec<'_>,
    options: GeoTiffWriteOptions,
    has_mask: bool,
) -> bool {
    bigtiff_for_size(
        options.bigtiff,
        planned_classic_bytes(spec, options, has_mask),
    )
}

/// Write a GeoTIFF using explicit [`GeoTiffPlacement`] georeferencing and [`GeoTiffWriteOptions`],
/// downgrading codecs this build cannot encode (see [`downgrade_unsupported_compression`]).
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
    #[allow(clippy::expect_used)]
    // documented panicking convenience wrapper; see try_write_geotiff_with_options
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
    try_write_geotiff_placed_with_options_and_mask(
        spec,
        placement,
        options,
        None,
        None,
        write_pixels,
    )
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
    let internal_mask = internal_mask.filter(|m| m.len() == pixels);
    let fast_uncompressed_strip = options.is_uncompressed_strip()
        && internal_mask.is_none()
        && !should_use_bigtiff(spec, options, false);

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
        let mut levels = vec![PyramidLevel {
            width: spec.width,
            height: spec.height,
            mask: internal_mask,
        }];
        let mut pixels = vec![raw_pixels.freeze()];
        let overview_dims = pyramid_dims(spec.width, spec.height, ts, options.overviews);
        if overview_dims.len() > 1 {
            let alpha_band = alpha_band_index(spec);
            let nodata = parse_overview_nodata(spec.sample, spec.nodata);
            let mut prev_valid = overview_validity
                .filter(|v| v.len() == w * h * bands)
                .or_else(|| {
                    levels[0]
                        .mask
                        .as_deref()
                        .map(|m| expand_pixel_mask_to_samples(m, bands, planar))
                });
            for (i, &(next_w, next_h)) in overview_dims[1..].iter().enumerate() {
                let PyramidLevel {
                    width,
                    height,
                    mask,
                } = &levels[i];
                let (next_buf, next_valid) = downsample_2x_raw(
                    &pixels[i],
                    prev_valid.as_deref(),
                    Downsample2xParams {
                        src_w: *width as usize,
                        src_h: *height as usize,
                        bands,
                        sample: spec.sample,
                        planar,
                        alpha_band,
                        nodata,
                    },
                );
                levels.push(PyramidLevel {
                    width: next_w,
                    height: next_h,
                    mask: mask
                        .as_deref()
                        .map(|m| downsample_2x_mask(m, *width as usize, *height as usize)),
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
            spec,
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
    let is_bigtiff = should_use_bigtiff(spec, options, internal_mask.is_some());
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

/// Fallible tiled COG writer where `fill_tile(tx, ty, band, tile_buf)` populates the valid
/// pixels of each tile directly into the reusable `tile_buf` (pre-padded with nodata/zero).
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
    let (pixel_size, corner) = spec.pixel_size_and_corner();
    let ts = validate_tile_size(options.tile_size.unwrap_or(256))?;
    let mut fill = fill_tile;
    try_write_geotiff_tiled_levels(
        spec,
        GeoTiffPlacement::ScaleTiepoint { pixel_size, corner },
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
    spec: &GeoTiffSpec<'_>,
    placement: GeoTiffPlacement,
    options: GeoTiffWriteOptions,
    levels: &[PyramidLevel],
    tile_size: u32,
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
        ),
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

    let pad_sample = nodata_pad_sample(spec);
    let ts_us = tile_size as usize;

    with_tile_scratch(
        |tile_buf, comp_buf| -> Result<(), cogzilla_codec::CodecError> {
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

    let u_cap = match sample {
        GeoTiffSample::U8 => Some(u64::from(u8::MAX)),
        GeoTiffSample::U16 => Some(u64::from(u16::MAX)),
        GeoTiffSample::U32 => Some(u64::from(u32::MAX)),
        GeoTiffSample::U64 => Some(u64::MAX),
        _ => None,
    };
    if let Some(max) = u_cap {
        return parse_u64_exact()
            .filter(|&v| v <= max)
            .map_or(OverviewNodata::None, OverviewNodata::U64);
    }
    let i_range = match sample {
        GeoTiffSample::I8 => Some(i64::from(i8::MIN)..=i64::from(i8::MAX)),
        GeoTiffSample::I16 => Some(i64::from(i16::MIN)..=i64::from(i16::MAX)),
        GeoTiffSample::I32 => Some(i64::from(i32::MIN)..=i64::from(i32::MAX)),
        GeoTiffSample::I64 => Some(i64::MIN..=i64::MAX),
        _ => None,
    };
    if let Some(range) = i_range {
        return parse_i64_exact()
            .filter(|v| range.contains(v))
            .map_or(OverviewNodata::None, OverviewNodata::I64);
    }
    match sample {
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
        _ => unreachable!(),
    }
}

#[derive(Debug, Clone, Copy)]
struct Downsample2xParams {
    src_w: usize,
    src_h: usize,
    bands: usize,
    sample: GeoTiffSample,
    planar: bool,
    alpha_band: Option<usize>,
    nodata: OverviewNodata,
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
    src_valid: Option<&[u8]>,
    p: Downsample2xParams,
) -> (Vec<u8>, Option<Vec<u8>>) {
    let Downsample2xParams {
        src_w,
        src_h,
        bands,
        sample,
        planar,
        alpha_band,
        nodata,
    } = p;
    let bw = sample.byte_width();
    let dst_plane_px = src_w.div_ceil(2) * src_h.div_ceil(2);
    let dst_samples = dst_plane_px * bands;
    let mut dst = vec![0u8; dst_samples * bw];
    let mut dst_valid = src_valid.map(|_| vec![0u8; dst_samples]);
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
    let int_nodata = match nodata {
        OverviewNodata::U64(v) => Some(i128::from(v)),
        OverviewNodata::I64(v) => Some(i128::from(v)),
        _ => None,
    };
    let float_nodata = match nodata {
        OverviewNodata::F64(v) => Some(v),
        OverviewNodata::F32(v) => Some(f64::from(v)),
        OverviewNodata::Nan => Some(f64::NAN),
        _ => None,
    };
    let idx_of = |pixel, band, plane| {
        if planar {
            band * plane + pixel
        } else {
            pixel * bands + band
        }
    };

    overview_footprints(src_w, src_h, |pixel, taps| {
        let mut alpha_valid = [true; 9];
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
        }
        for b in 0..bands {
            let dst_idx = idx_of(pixel, b, dst_plane_px);
            let mut indices = taps.iter().map(|&(i, w)| (idx_of(i, b, src_plane_px), w));
            let valid = indices.clone().enumerate().filter_map(|(k, (i, w))| {
                (alpha_valid[k] && src_valid.is_none_or(|m| m[i] != 0)).then_some((i, w))
            });
            let is_alpha = alpha_band == Some(b);
            let any_valid;
            let out = &mut dst[dst_idx * bw..][..bw];
            if sample.is_float() {
                let value = if is_alpha {
                    let max = indices
                        .map(|(i, _)| read_float(i))
                        .filter(|v| v.is_finite())
                        .fold(0.0, f64::max);
                    any_valid = max > 0.0;
                    max
                } else {
                    let mut values = [(0.0, 0); 9];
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
                        let mean = float_mean(&values[..count]);
                        // Float32 averages use a positive-zero accumulator.
                        if sample == GeoTiffSample::F32 {
                            mean + 0.0
                        } else {
                            mean
                        }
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
                    if any_valid { max } else { min }
                } else {
                    let values = valid.map(|(i, w)| (read_int(i), w));
                    let mean = integer_mean(values.filter(|&(v, _)| Some(v) != int_nodata));
                    any_valid = mean.is_some();
                    mean.or(int_nodata).unwrap_or(0)
                };
                out.copy_from_slice(&value.to_le_bytes()[..bw]);
            }
            if let Some(dv) = &mut dst_valid {
                dv[dst_idx] = u8::from(any_valid);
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

/// Where a `return_mask=true` validity mask is stored: nowhere, a 1-bit internal mask IFD
/// (see [`uses_internal_mask_ifd`]), or a trailing `ExtraSamples = 2` alpha band.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskPlacement {
    NoMask,
    InternalIfd,
    AlphaBand,
}

impl MaskPlacement {
    fn new(mask: bool, sample: GeoTiffSample) -> Self {
        match (mask, uses_internal_mask_ifd(sample)) {
            (false, _) => Self::NoMask,
            (true, true) => Self::InternalIfd,
            (true, false) => Self::AlphaBand,
        }
    }

    fn out_bands(self, data_bands: usize) -> usize {
        data_bands + usize::from(self == Self::AlphaBand)
    }

    fn is_alpha_sample(self, band: usize, out_bands: usize) -> bool {
        self == Self::AlphaBand && band + 1 == out_bands
    }
}

/// Derive GDAL-matching photometric interpretation and `ExtraSamples` for
/// `(data_bands, is_u8, placement)`.
fn derive_photometric_and_extra(
    data_bands: u16,
    is_u8: bool,
    placement: MaskPlacement,
) -> (GeoTiffPhotometric, Vec<u16>) {
    let total_bands = placement.out_bands(usize::from(data_bands)) as u16;
    let is_rgb = data_bands == 3 && is_u8;
    let photometric = if is_rgb {
        GeoTiffPhotometric::Rgb
    } else {
        GeoTiffPhotometric::MinIsBlack
    };
    let photo_bands = if is_rgb { 3u16 } else { 1u16 };
    let extra = (photo_bands..total_bands)
        .map(|b| {
            if placement.is_alpha_sample(usize::from(b), usize::from(total_bands)) {
                2
            } else {
                0
            }
        })
        .collect();
    (photometric, extra)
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
struct TypedSampleStreamConfig {
    total_samples: usize,
    kind: cogzilla_raster::SampleType,
    mask: bool,
    nodata_fill: Option<f64>,
    source: SampleSource,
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
                    let val = if !mask && v.is_nan() {
                        nodata_fill.unwrap_or(v)
                    } else {
                        let mask_sample = (mask && v.is_nan()).then(|| read_mask_for(i));
                        cogzilla_raster::retype_value_with_mask(v, mask_sample, nodata_fill)
                    };
                    let val = if nan_to_zero_for_int && !is_float && val.is_nan() { 0.0 } else { val };
                    cast(prepare(val))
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

struct TypedGeoTiffSpecParts {
    sample: GeoTiffSample,
    placement: MaskPlacement,
    out_bands: u16,
    photometric: GeoTiffPhotometric,
    extra: Vec<u16>,
}

fn typed_geotiff_spec_parts(
    data_bands: u16,
    kind: cogzilla_raster::SampleType,
    mask: bool,
) -> TypedGeoTiffSpecParts {
    let sample = geotiff_sample(kind);
    let placement = MaskPlacement::new(mask, sample);
    let out_bands = placement.out_bands(usize::from(data_bands)) as u16;
    let is_u8 = matches!(kind, cogzilla_raster::SampleType::Uint8);
    let (photometric, extra) = derive_photometric_and_extra(data_bands, is_u8, placement);
    TypedGeoTiffSpecParts {
        sample,
        placement,
        out_bands,
        photometric,
        extra,
    }
}

fn filter_storable_nodata(kind: cogzilla_raster::SampleType, nodata: Option<f64>) -> Option<f64> {
    nodata.filter(|&v| {
        kind.storable_range()
            .is_none_or(|(lo, hi)| v.is_finite() && v >= lo && v <= hi)
    })
}

fn format_nodata_tag(mask: bool, nodata: Option<f64>) -> Option<String> {
    (!mask).then_some(nodata).flatten().map(|v| format!("{v}"))
}

/// A float32 GeoTIFF that [`write_geotiff`] made, rewritten in the sample type of `kind`, or
/// `None` when `tif` is not such a file.
pub fn retype_f32_geotiff(
    tif: &[u8],
    kind: cogzilla_raster::SampleType,
    mask: bool,
) -> Option<Bytes> {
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

/// Apply the final encoding to a staging TIFF without converting its samples.
pub fn reencode_staged_geotiff_if_needed(data: Bytes, options: GeoTiffWriteOptions) -> Bytes {
    if (options.is_uncompressed_strip() && (!options.overviews || options.tile_size.is_none()))
        || !(data.starts_with(b"II*\0") || data.starts_with(b"II+\0"))
    {
        return data;
    }
    encode_staged_strips(&data, options).unwrap_or(data)
}

fn encode_staged_strips(tif: &[u8], options: GeoTiffWriteOptions) -> Option<Bytes> {
    let index = crate::parse_cog(tif).ok()?;
    let ifd = index.full_res();
    if !ifd.is_stripped || ifd.compression != Compression::None {
        return None;
    }
    let sample = geotiff_sample(ifd.sample_type);
    let planar = ifd.planar_config == crate::PlanarConfig::Planar;
    let planes = if planar {
        usize::from(ifd.samples_per_pixel)
    } else {
        1
    };
    if ifd.tile_offsets.len() != planes || ifd.tile_byte_counts.len() != planes {
        return None;
    }
    let strip_len = (ifd.width as usize)
        .checked_mul(ifd.height as usize)?
        .checked_mul(usize::from(ifd.samples_per_pixel) / planes)?
        .checked_mul(sample.byte_width())?;
    let mut strips = Vec::with_capacity(planes);
    for (&offset, &count) in ifd.tile_offsets.iter().zip(&ifd.tile_byte_counts) {
        let start = usize::try_from(offset).ok()?;
        if usize::try_from(count).ok()? != strip_len {
            return None;
        }
        strips.push(tif.get(start..start.checked_add(strip_len)?)?);
    }
    let nodata = crate::parser::read_nodata_tag(tif).ok()?;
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
            1 => GeoTiffPhotometric::MinIsBlack,
            2 => GeoTiffPhotometric::Rgb,
            _ => return None,
        },
        extra_samples: &ifd.extra_samples,
        nodata: nodata.as_deref(),
        bbox: [0.0; 4],
        epsg: index
            .epsg()
            .or(index.geo_keys.projected_cs_type)
            .or(index.geo_keys.geographic_type)
            .unwrap_or(4326),
    };
    let t = ifd.pixel_to_crs;
    let mask = match ifd.mask_ifd.as_deref() {
        Some(m) => Some(decode_mask_ifd_pixels(tif, m)?),
        None => None,
    };
    let overview_validity = (options.overviews && options.tile_size.is_some() && mask.is_none())
        .then(|| match sample {
            GeoTiffSample::F32 => Some(
                strips
                    .iter()
                    .flat_map(|s| s.as_chunks::<4>().0)
                    .map(|&b| u8::from(!f32::from_le_bytes(b).is_nan()))
                    .collect(),
            ),
            GeoTiffSample::F64 => Some(
                strips
                    .iter()
                    .flat_map(|s| s.as_chunks::<8>().0)
                    .map(|&b| u8::from(!f64::from_le_bytes(b).is_nan()))
                    .collect(),
            ),
            _ => None,
        })
        .flatten();
    try_write_geotiff_placed_with_options_and_mask(
        &spec,
        GeoTiffPlacement::from_affine([t.a, t.b, t.c, t.d, t.e, t.f]),
        downgrade_unsupported_compression(options),
        overview_validity,
        mask,
        |out| {
            for strip in strips {
                out.extend_from_slice(strip);
            }
        },
    )
    .ok()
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
    let src_mask_ifd = if mask { ifd.mask_ifd.as_deref() } else { None };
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
    let data_bands = if mask && !input_has_mask_ifd {
        bands - 1
    } else {
        bands
    };
    let TypedGeoTiffSpecParts {
        sample,
        placement: mask_placement,
        out_bands,
        photometric,
        extra,
    } = typed_geotiff_spec_parts(data_bands, kind, mask);
    let out_bands_us = usize::from(out_bands);
    let planar = matches!(ifd.planar_config, crate::PlanarConfig::Planar);
    let layout = if planar {
        GeoTiffLayout::Planar
    } else {
        GeoTiffLayout::Chunky
    };
    // Preserve user-defined codes as well when retyping an existing TIFF.
    let epsg = index
        .epsg()
        .or(index.geo_keys.projected_cs_type)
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
        && mask_placement != MaskPlacement::InternalIfd
        && out_bytes > (u32::MAX as usize) - 4096
    {
        return None;
    }

    let decoded_src_mask_ifd: Option<Vec<u8>> = match src_mask_ifd {
        Some(m) => Some(decode_mask_ifd_pixels(tif, m)?),
        None => None,
    };

    let nodata_fill = filter_storable_nodata(kind, nodata_fill);
    let nodata_str = format_nodata_tag(mask, nodata_fill);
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
    let is_mask = |i: usize| mask_placement.is_alpha_sample(band_of_out(i), out_bands_us);
    let total_out_samples = out_bands_us * pixels;
    // A macro rather than a `&dyn Fn` closure so each source path keeps its sample readers
    // monomorphized and inlined into the per-sample loop.
    macro_rules! emit_retype {
        ($read_out_data:expr, $read_mask_px:expr) => {{
            let read_out_data = $read_out_data;
            let read_mask_px = $read_mask_px;
            let internal_mask = (mask_placement == MaskPlacement::InternalIfd).then(|| {
                if let Some(ref m) = decoded_src_mask_ifd {
                    m.clone()
                } else {
                    (0..pixels)
                        .map(|px| u8::from(cogzilla_raster::is_valid_mask_sample(read_mask_px(px))))
                        .collect::<Vec<u8>>()
                }
            });
            let overview_validity = (options.overviews && options.tile_size.is_some() && !mask)
                .then(|| {
                    (0..total_out_samples)
                        .map(|i| u8::from(!read_out_data(i).is_nan()))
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
                            source: SampleSource::Retyped,
                        },
                        is_mask,
                        |i| read_mask_px(px_of_out(i)),
                        |i| {
                            if is_mask(i) && input_has_mask_ifd {
                                read_mask_px(px_of_out(i))
                            } else {
                                read_out_data(i)
                            }
                        },
                        &prepare,
                    );
                },
            )
            .ok()
        }};
    }

    // Fast path for uncompressed single-strip Classic/BigTIFF source: zero intermediate decode.
    if ifd.compression == Compression::None && ifd.is_stripped && ifd.tile_offsets.len() == 1 {
        let src_bytes_per_sample = if is_f64 { 8usize } else { 4usize };
        let in_bytes = bands_us
            .checked_mul(pixels)?
            .checked_mul(src_bytes_per_sample)?;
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
        let read_out_data = |i: usize| {
            let src_idx = if out_bands_us == bands_us || planar {
                i
            } else {
                (i / out_bands_us) * bands_us + (i % out_bands_us)
            };
            read_src(src_idx)
        };
        let read_mask_px = |px: usize| -> f64 {
            if let Some(ref m) = decoded_src_mask_ifd {
                f64::from(m[px])
            } else {
                let idx = if planar {
                    (bands_us - 1) * pixels + px
                } else {
                    px * bands_us + (bands_us - 1)
                };
                read_src(idx)
            }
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
    let read_mask_px = |px: usize| -> f64 {
        if let Some(ref m) = decoded_src_mask_ifd {
            f64::from(m[px])
        } else {
            decoded_planes[bands_us - 1][px]
        }
    };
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
    write_geotiff_typed_f64_affine_with_options(values, bands, kind, nodata, grid, None)
}

/// Like [`write_geotiff_typed_f64_with_nodata_and_options`] with an optional pixel-to-CRS
/// affine `[a, b, c, d, e, f]`. When supplied, the affine takes precedence over `grid.bbox`.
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
    let TypedGeoTiffSpecParts {
        sample,
        placement: mask_placement,
        out_bands: total_bands,
        photometric,
        extra,
    } = typed_geotiff_spec_parts(bands as u16, kind, return_mask);
    let nodata_str = format_nodata_tag(return_mask, nodata);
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
    let internal_mask = (mask_placement == MaskPlacement::InternalIfd).then(|| {
        (0..pixels)
            .map(|px| u8::from(px_valid(px)))
            .collect::<Vec<u8>>()
    });
    let overview_validity = (options.overviews && options.tile_size.is_some() && !return_mask)
        .then(|| {
            (0..total_samples)
                .map(|i| u8::from(data.get(i).is_some_and(|v| !v.is_nan())))
                .collect::<Vec<u8>>()
        });
    let placement = affine
        .map(GeoTiffPlacement::from_affine)
        .unwrap_or_else(|| {
            let (pixel_size, corner) = spec.pixel_size_and_corner();
            GeoTiffPlacement::ScaleTiepoint { pixel_size, corner }
        });
    let is_mask = |i: usize| mask_placement == MaskPlacement::AlphaBand && i >= bands * pixels;
    write_geotiff_placed_with_options_and_mask(
        &spec,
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
                    nodata_fill: nodata,
                    source: SampleSource::Gridded,
                },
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
    mut grid: GeoTiffGridSpec,
    placement_override: Option<GeoTiffPlacement>,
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
    let max_data_bands =
        if MaskPlacement::new(return_mask, geotiff_sample(kind)) == MaskPlacement::AlphaBand {
            usize::from(u16::MAX - 1)
        } else {
            usize::from(u16::MAX)
        };
    if raw_bands > max_data_bands {
        return Err(cogzilla_codec::CodecError::Unsupported(format!(
            "geotiff band count ({raw_bands}, return_mask={return_mask}) exceeds TIFF u16 SamplesPerPixel limit"
        )));
    }
    let data_spp = raw_bands as u16;
    let TypedGeoTiffSpecParts {
        sample,
        placement: mask_placement,
        out_bands: spp,
        photometric,
        extra,
    } = typed_geotiff_spec_parts(data_spp, kind, return_mask);
    let data_spp_us = data_spp as usize;
    let spp_us = spp as usize;
    let nodata_fill = filter_storable_nodata(kind, nodata_fill);
    let nodata_str = format_nodata_tag(return_mask, nodata_fill);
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
    let internal_mask = (mask_placement == MaskPlacement::InternalIfd).then(|| {
        (0..pixels)
            .map(|px| u8::from(cogzilla_raster::is_valid_mask_sample(read_px_mask(px))))
            .collect::<Vec<u8>>()
    });
    let overview_validity = (options.overviews && options.tile_size.is_some() && !return_mask)
        .then(|| {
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
    let is_mask = |i: usize| mask_placement.is_alpha_sample(i % spp_us, spp_us);
    try_write_geotiff_placed_with_options_and_mask_inner(
        &spec,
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
                    nodata_fill,
                    source: if alpha_plane.is_some() {
                        SampleSource::ChwAlphaMask
                    } else {
                        SampleSource::ChwBinaryMask
                    },
                },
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
    let spp_us = spp as usize;
    let overview_validity = (options.overviews && options.tile_size.is_some() && !return_mask)
        .then(|| {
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
        },
    )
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
            width,
            height,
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
    let max_data_bands = if return_mask {
        usize::from(u16::MAX - 1)
    } else {
        usize::from(u16::MAX)
    };
    assert!(
        raw_bands <= max_data_bands,
        "geotiff f32 band count ({raw_bands}, return_mask={return_mask}) exceeds TIFF u16 SamplesPerPixel limit"
    );
    let data_spp = raw_bands as u16;
    let spp: u16 = if return_mask { data_spp + 1 } else { data_spp };
    let Some(pixel_bytes) = n_px
        .checked_mul(usize::from(spp))
        .and_then(|n| n.checked_mul(4))
    else {
        panic!(
            "geotiff f32 byte count overflows usize (width={width}, height={height}, bands={spp})"
        );
    };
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
    let &[bands, height, width, ..] = hdr.shape.as_slice() else {
        return None;
    };
    let strip = width
        .checked_mul(height)?
        .checked_mul(sample.byte_width())?;
    if bands == 0 || strip == 0 || data.len() != strip.checked_mul(bands)? {
        return None;
    }
    let has_mask_plane = mask && bands > 1;
    let mask_placement = MaskPlacement::new(has_mask_plane, sample);
    let data_bands = bands - usize::from(has_mask_plane);
    let out_bands = mask_placement.out_bands(data_bands);
    let out_bands_u16 = u16::try_from(out_bands).ok()?;
    let is_u8 = matches!(sample, GeoTiffSample::U8);
    let (photometric, extra) =
        derive_photometric_and_extra(u16::try_from(data_bands).ok()?, is_u8, mask_placement);
    let spec = GeoTiffSpec {
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        bands: out_bands_u16,
        sample,
        sample_format_tag: true,
        layout: GeoTiffLayout::Planar,
        photometric,
        extra_samples: &extra,
        nodata: (!mask).then_some(nodata).flatten(),
        bbox: bounds,
        epsg,
    };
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
    if planes == 0 || n_px == 0 || body.len() != planes.checked_mul(n_px)?.checked_mul(4)? {
        return None;
    }
    let w = u32::try_from(width).ok()?;
    let h = u32::try_from(height).ok()?;
    let out_bands = if return_mask && planes == 1 {
        2
    } else {
        planes
    };
    u16::try_from(out_bands).ok()?;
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
            body,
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
