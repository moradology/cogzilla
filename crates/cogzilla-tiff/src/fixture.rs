//! Fluent test-fixture GeoTIFF/COG builder gated behind `#[cfg(any(test, feature = "test-util"))]`.

use bytes::BytesMut;
use cogzilla_raster::SampleType;

use crate::geotiff::{
    GeoTiffGridSpec, GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec,
    GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
    write_geotiff_typed_f64_with_nodata_and_options, write_geotiff_with_options,
};
use crate::types::{
    Affine2D, BlockLayout, ByteOrder, CogIndex, Compression, GeoKeys, Georef, IfdMeta,
    PlanarConfig, Predictor,
};

/// Fluent builder for synthetic GeoTIFF/COG byte buffers in unit and integration tests.
#[derive(Debug, Clone)]
pub struct GeoTiffBuilder {
    width: u32,
    height: u32,
    bbox: [f64; 4],
    epsg: u16,
    nodata: Option<f64>,
    nodata_str: Option<String>,
    photometric: Option<GeoTiffPhotometric>,
    raw_photometric: Option<u16>,
    extra_samples: Vec<u16>,
    gdal_metadata: Option<String>,
    options: GeoTiffWriteOptions,
}

impl GeoTiffBuilder {
    /// Create a builder for a `width x height` EPSG:4326 GeoTIFF covering `[0, 0, width, height]`.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            bbox: [0.0, 0.0, f64::from(width), f64::from(height)],
            epsg: 4326,
            nodata: None,
            nodata_str: None,
            photometric: None,
            raw_photometric: None,
            extra_samples: Vec::new(),
            gdal_metadata: None,
            options: GeoTiffWriteOptions::default(),
        }
    }

    /// Set the spatial extent `[xmin, ymin, xmax, ymax]` in the target CRS.
    #[must_use]
    pub fn bounds(mut self, bbox: [f64; 4]) -> Self {
        self.bbox = bbox;
        self
    }

    /// Set the EPSG code (defaults to `4326`).
    #[must_use]
    pub fn epsg(mut self, epsg: u16) -> Self {
        self.epsg = epsg;
        self
    }

    /// Set the optional `GDAL_NODATA` value.
    #[must_use]
    pub fn nodata(mut self, nodata: Option<f64>) -> Self {
        self.nodata = nodata;
        self
    }

    /// Set an exact `GDAL_NODATA` string (for exact `i64`/`u64` values beyond `2^53`).
    #[must_use]
    pub fn nodata_str(mut self, nodata: impl Into<String>) -> Self {
        self.nodata_str = Some(nodata.into());
        self
    }

    /// Override `PhotometricInterpretation` (defaults to `Rgb` for `>= 3` bands else `MinIsBlack`).
    #[must_use]
    pub fn photometric(mut self, photometric: GeoTiffPhotometric) -> Self {
        self.photometric = Some(photometric);
        self
    }

    /// Override raw `PhotometricInterpretation` tag code (used by [`Self::build_raw_ifd`]).
    #[must_use]
    pub fn raw_photometric(mut self, photometric: u16) -> Self {
        self.raw_photometric = Some(photometric);
        self
    }

    /// Set TIFF `ExtraSamples` tag values (e.g. `&[2]` for unassociated alpha).
    #[must_use]
    pub fn extra_samples(mut self, extra_samples: &[u16]) -> Self {
        self.extra_samples = extra_samples.to_vec();
        self
    }

    /// Set optional `GDAL_METADATA` (tag 42112) XML payload (used by [`Self::build_raw_ifd`]).
    #[must_use]
    pub fn gdal_metadata(mut self, xml: impl Into<String>) -> Self {
        self.gdal_metadata = Some(xml.into());
        self
    }

    /// Override [`GeoTiffWriteOptions`] (compression, tiling, overviews, predictor).
    #[must_use]
    pub fn options(mut self, options: GeoTiffWriteOptions) -> Self {
        self.options = options;
        self
    }

    fn grid_spec(&self) -> GeoTiffGridSpec {
        GeoTiffGridSpec {
            width: self.width,
            height: self.height,
            bbox: self.bbox,
            epsg: self.epsg,
            return_mask: false,
            options: self.options,
        }
    }

    /// Build a `Float32` GeoTIFF from a `(band, x, y) -> f32` pixel generator.
    #[must_use]
    pub fn build_f32_fn(self, bands: usize, pixel_fn: impl Fn(usize, u32, u32) -> f32) -> Vec<u8> {
        let mut raw = Vec::with_capacity(bands * (self.width * self.height) as usize * 4);
        for b in 0..bands {
            for y in 0..self.height {
                for x in 0..self.width {
                    raw.extend_from_slice(&pixel_fn(b, x, y).to_le_bytes());
                }
            }
        }
        write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            self.nodata,
            |v| v,
            self.grid_spec(),
        )
        .to_vec()
    }

    /// Build a `Float32` GeoTIFF where each band has a constant value from `band_vals`.
    #[must_use]
    pub fn build_f32_const(self, band_vals: &[f32]) -> Vec<u8> {
        self.build_f32_fn(band_vals.len(), |b, _, _| band_vals[b])
    }

    /// Build a `Float32` GeoTIFF from per-band CHW `f32` planes.
    #[must_use]
    pub fn build_f32_planes(self, planes: &[Vec<f32>]) -> Vec<u8> {
        let n_px = (self.width * self.height) as usize;
        let mut values = Vec::with_capacity(planes.len() * n_px);
        for plane in planes {
            assert_eq!(plane.len(), n_px);
            values.extend(plane.iter().map(|&v| f64::from(v)));
        }
        self.build_typed_f64(SampleType::Float32, planes.len(), &values)
    }

    /// Build a `Float64` GeoTIFF where each band has a constant value from `band_vals`.
    #[must_use]
    pub fn build_f64_const(self, band_vals: &[f64]) -> Vec<u8> {
        let n_px = (self.width * self.height) as usize;
        let mut values = Vec::with_capacity(band_vals.len() * n_px);
        for &v in band_vals {
            values.resize(values.len() + n_px, v);
        }
        self.build_typed_f64(SampleType::Float64, band_vals.len(), &values)
    }

    /// Build a `Float64` GeoTIFF from per-band CHW `f64` planes.
    #[must_use]
    pub fn build_f64_planes(self, planes: &[Vec<f64>]) -> Vec<u8> {
        let n_px = (self.width * self.height) as usize;
        let mut values = Vec::with_capacity(planes.len() * n_px);
        for plane in planes {
            assert_eq!(plane.len(), n_px);
            values.extend_from_slice(plane);
        }
        self.build_typed_f64(SampleType::Float64, planes.len(), &values)
    }

    /// Build a `Uint8` GeoTIFF from per-band CHW `u8` planes (mapping exact `nodata` bytes to `NaN`).
    #[must_use]
    pub fn build_u8_planes(self, planes: &[Vec<u8>]) -> Vec<u8> {
        let n_px = (self.width * self.height) as usize;
        let nd = self.nodata.map(|v| v as u8);
        let mut values = Vec::with_capacity(planes.len() * n_px);
        for plane in planes {
            assert_eq!(plane.len(), n_px);
            for &v in plane {
                values.push(if nd == Some(v) {
                    f64::NAN
                } else {
                    f64::from(v)
                });
            }
        }
        self.build_typed_f64(SampleType::Uint8, planes.len(), &values)
    }

    /// Build a typed GeoTIFF from flat band-sequential (CHW) `f64` values.
    #[must_use]
    pub fn build_typed_f64(self, sample_type: SampleType, bands: usize, values: &[f64]) -> Vec<u8> {
        write_geotiff_typed_f64_with_nodata_and_options(
            values,
            bands,
            sample_type,
            self.nodata,
            self.grid_spec(),
        )
        .to_vec()
    }

    /// Build a typed GeoTIFF from a `(band, x, y) -> f64` pixel generator.
    #[must_use]
    pub fn build_typed_f64_fn(
        self,
        sample_type: SampleType,
        bands: usize,
        pixel_fn: impl Fn(usize, u32, u32) -> f64,
    ) -> Vec<u8> {
        let mut values = Vec::with_capacity(bands * (self.width * self.height) as usize);
        for b in 0..bands {
            for y in 0..self.height {
                for x in 0..self.width {
                    values.push(pixel_fn(b, x, y));
                }
            }
        }
        self.build_typed_f64(sample_type, bands, &values)
    }

    /// Build a GeoTIFF via [`write_geotiff_with_options`] with explicit band count, sample format, layout, and pixel writer.
    #[must_use]
    pub fn build_raw(
        self,
        bands: u16,
        sample: GeoTiffSample,
        layout: GeoTiffLayout,
        write_pixels: impl FnOnce(&mut BytesMut),
    ) -> Vec<u8> {
        let nodata_str = self
            .nodata_str
            .or_else(|| self.nodata.map(|v| v.to_string()));
        let photometric = self.photometric.unwrap_or(if bands >= 3 {
            GeoTiffPhotometric::Rgb
        } else {
            GeoTiffPhotometric::MinIsBlack
        });
        let spec = GeoTiffSpec {
            width: self.width,
            height: self.height,
            bands,
            sample,
            sample_format_tag: !matches!(sample, GeoTiffSample::U8),
            layout,
            photometric,
            extra_samples: &self.extra_samples,
            nodata: nodata_str.as_deref(),
            bbox: self.bbox,
            epsg: self.epsg,
        };
        write_geotiff_with_options(&spec, self.options, write_pixels).to_vec()
    }

    /// Build a minimal uncompressed single-strip chunky GeoTIFF with arbitrary
    /// `bps`, `sample_format`, `extra_samples`, `gdal_metadata` (tag 42112), and `nodata`.
    #[must_use]
    pub fn build_raw_ifd(
        self,
        bands: u16,
        bps: u16,
        sample_format: u16,
        pixel_bytes: &[u8],
    ) -> Vec<u8> {
        use crate::tags::*;

        let nodata_str = self
            .nodata_str
            .or_else(|| self.nodata.map(|v| v.to_string()));
        let n_entries: u16 = 14
            + u16::from(self.gdal_metadata.is_some())
            + u16::from(nodata_str.is_some())
            + u16::from(!self.extra_samples.is_empty());
        let ifd_end = 8 + 2 + (n_entries as usize) * 12 + 4;
        let mut extra = Vec::new();

        let pack_shorts = |vals: &[u16], extra: &mut Vec<u8>| -> u32 {
            match vals {
                [a] => u32::from(*a),
                [a, b] => u32::from(*a) | (u32::from(*b) << 16),
                _ => {
                    let off = (ifd_end + extra.len()) as u32;
                    for &v in vals {
                        extra.extend_from_slice(&v.to_le_bytes());
                    }
                    off
                }
            }
        };
        let pack_ascii = |s: &str, extra: &mut Vec<u8>| -> (u32, u32) {
            let mut bytes = s.as_bytes().to_vec();
            if !bytes.ends_with(&[0]) {
                bytes.push(0);
            }
            let val = if bytes.len() <= 4 {
                let mut buf = [0u8; 4];
                buf[..bytes.len()].copy_from_slice(&bytes);
                u32::from_le_bytes(buf)
            } else {
                let off = (ifd_end + extra.len()) as u32;
                extra.extend_from_slice(&bytes);
                off
            };
            (bytes.len() as u32, val)
        };

        let data_off = (ifd_end + extra.len()) as u32;
        extra.extend_from_slice(pixel_bytes);
        let bps_val = pack_shorts(&vec![bps; usize::from(bands)], &mut extra);
        let sf_val = pack_shorts(&vec![sample_format; usize::from(bands)], &mut extra);
        let dx = (self.bbox[2] - self.bbox[0]) / f64::from(self.width);
        let dy = (self.bbox[3] - self.bbox[1]) / f64::from(self.height);
        let scale_off = (ifd_end + extra.len()) as u32;
        for v in [dx, dy, 0.0f64] {
            extra.extend_from_slice(&v.to_le_bytes());
        }
        let tie_off = (ifd_end + extra.len()) as u32;
        for v in [0.0f64, 0.0, 0.0, self.bbox[0], self.bbox[3], 0.0] {
            extra.extend_from_slice(&v.to_le_bytes());
        }
        let gkd_off = (ifd_end + extra.len()) as u32;
        let gkd: [u16; 12] = if self.epsg == 4326 {
            [1, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4326]
        } else {
            [1, 1, 0, 2, 1024, 0, 1, 1, 3072, 0, 1, self.epsg]
        };
        for v in gkd {
            extra.extend_from_slice(&v.to_le_bytes());
        }

        let photometric: u32 = self.raw_photometric.map(u32::from).unwrap_or_else(|| {
            match self.photometric.unwrap_or(GeoTiffPhotometric::MinIsBlack) {
                GeoTiffPhotometric::MinIsBlack => 1,
                GeoTiffPhotometric::Rgb => 2,
            }
        });
        let mut entries: Vec<(u16, u16, u32, u32)> = vec![
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, self.width),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, self.height),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, u32::from(bands), bps_val),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, photometric),
            (TAG_STRIP_OFFSETS, TYPE_LONG, 1, data_off),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, u32::from(bands)),
            (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, self.height),
            (
                TAG_STRIP_BYTE_COUNTS,
                TYPE_LONG,
                1,
                pixel_bytes.len() as u32,
            ),
            (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
            (TAG_SAMPLE_FORMAT, TYPE_SHORT, u32::from(bands), sf_val),
            (TAG_MODEL_PIXEL_SCALE, TYPE_DOUBLE, 3, scale_off),
            (TAG_MODEL_TIEPOINT, TYPE_DOUBLE, 6, tie_off),
            (TAG_GEO_KEY_DIRECTORY, TYPE_SHORT, 12, gkd_off),
        ];
        if !self.extra_samples.is_empty() {
            let es_val = pack_shorts(&self.extra_samples, &mut extra);
            entries.push((
                TAG_EXTRA_SAMPLES,
                TYPE_SHORT,
                self.extra_samples.len() as u32,
                es_val,
            ));
        }
        if let Some(xml) = &self.gdal_metadata {
            let (cnt, val) = pack_ascii(xml, &mut extra);
            entries.push((TAG_GDAL_METADATA, TYPE_ASCII, cnt, val));
        }
        if let Some(nd) = &nodata_str {
            let (cnt, val) = pack_ascii(nd, &mut extra);
            entries.push((TAG_GDAL_NODATA, TYPE_ASCII, cnt, val));
        }
        entries.sort_by_key(|e| e.0);

        let mut tiff = Vec::with_capacity(ifd_end + extra.len());
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes());
        tiff.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, typ, cnt, val) in entries {
            tiff.extend_from_slice(&tag.to_le_bytes());
            tiff.extend_from_slice(&typ.to_le_bytes());
            tiff.extend_from_slice(&cnt.to_le_bytes());
            tiff.extend_from_slice(&val.to_le_bytes());
        }
        tiff.extend_from_slice(&0u32.to_le_bytes());
        tiff.extend_from_slice(&extra);
        tiff
    }
}

/// Fluent builder for synthetic in-memory [`IfdMeta`] test stubs with an automatically
/// synchronized [`BlockLayout`] and inverted `crs_to_pixel` transform.
#[derive(Debug, Clone)]
pub struct IfdMetaBuilder {
    width: u32,
    height: u32,
    tile_width: u32,
    tile_height: u32,
    sample_type: SampleType,
    samples_per_pixel: u16,
    planar_config: PlanarConfig,
    compression: Compression,
    predictor: Predictor,
    photometric: Option<u16>,
    extra_samples: Vec<u16>,
    is_stripped: bool,
    pixel_to_crs: Affine2D,
    tile_offsets: Option<Vec<u64>>,
    tile_byte_counts: Option<Vec<u32>>,
    default_tile_byte_count: u32,
}

impl IfdMetaBuilder {
    /// Start a single-tile `Uint8` Chunky uncompressed IFD stub with identity transform.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            tile_width: width,
            tile_height: height,
            sample_type: SampleType::Uint8,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            photometric: None,
            extra_samples: Vec::new(),
            is_stripped: false,
            pixel_to_crs: Affine2D {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 0.0,
                e: 1.0,
                f: 0.0,
            },
            tile_offsets: None,
            tile_byte_counts: None,
            default_tile_byte_count: 128,
        }
    }

    #[must_use]
    pub fn tile_size(mut self, tw: u32, th: u32) -> Self {
        self.tile_width = tw;
        self.tile_height = th;
        self
    }
    #[must_use]
    pub fn sample_type(mut self, st: SampleType) -> Self {
        self.sample_type = st;
        self
    }
    #[must_use]
    pub fn bands(mut self, spp: u16) -> Self {
        self.samples_per_pixel = spp;
        self
    }
    #[must_use]
    pub fn planar(mut self, pc: PlanarConfig) -> Self {
        self.planar_config = pc;
        self
    }
    #[must_use]
    pub fn compression(mut self, c: Compression) -> Self {
        self.compression = c;
        self
    }
    #[must_use]
    pub fn predictor(mut self, p: Predictor) -> Self {
        self.predictor = p;
        self
    }
    #[must_use]
    pub fn photometric(mut self, p: u16) -> Self {
        self.photometric = Some(p);
        self
    }
    #[must_use]
    pub fn extra_samples(mut self, es: Vec<u16>) -> Self {
        self.extra_samples = es;
        self
    }
    #[must_use]
    pub fn stripped(mut self, is_stripped: bool) -> Self {
        self.is_stripped = is_stripped;
        self
    }
    #[must_use]
    pub fn pixel_to_crs(mut self, affine: Affine2D) -> Self {
        self.pixel_to_crs = affine;
        self
    }
    #[must_use]
    pub fn offsets_and_counts(mut self, offsets: Vec<u64>, counts: Vec<u32>) -> Self {
        self.tile_offsets = Some(offsets);
        self.tile_byte_counts = Some(counts);
        self
    }
    #[must_use]
    pub fn default_tile_byte_count(mut self, len: u32) -> Self {
        self.default_tile_byte_count = len;
        self
    }

    /// Set `pixel_to_crs` from `[min_x, min_y, max_x, max_y]` (north-up, `e < 0`).
    #[must_use]
    pub fn bbox(mut self, bbox: [f64; 4]) -> Self {
        let rx = (bbox[2] - bbox[0]) / f64::from(self.width.max(1));
        let ry = (bbox[3] - bbox[1]) / f64::from(self.height.max(1));
        self.pixel_to_crs = Affine2D {
            a: rx,
            b: 0.0,
            c: bbox[0],
            d: 0.0,
            e: -ry,
            f: bbox[3],
        };
        self
    }

    #[must_use]
    pub fn build(self) -> IfdMeta {
        let tw = self.tile_width.max(1);
        let th = self.tile_height.max(1);
        let tiles_across = self.width.div_ceil(tw);
        let tiles_down = self.height.div_ceil(th);
        let n_planes = match self.planar_config {
            PlanarConfig::Chunky => 1usize,
            PlanarConfig::Planar => usize::from(self.samples_per_pixel.max(1)),
        };
        let n_tiles = (tiles_across as usize) * (tiles_down as usize) * n_planes;
        let photometric =
            self.photometric
                .unwrap_or(if self.samples_per_pixel >= 3 { 2 } else { 1 });
        let crs_to_pixel = self.pixel_to_crs.invert().unwrap_or(self.pixel_to_crs);
        let tile_offsets = self
            .tile_offsets
            .unwrap_or_else(|| vec![0u64; n_tiles])
            .into_boxed_slice();
        let tile_byte_counts = self
            .tile_byte_counts
            .unwrap_or_else(|| vec![self.default_tile_byte_count; n_tiles])
            .into_boxed_slice();
        let layout = BlockLayout {
            tile_width: self.tile_width,
            tile_height: self.tile_height,
            sample_type: self.sample_type,
            samples_per_pixel: self.samples_per_pixel,
            planar_config: self.planar_config,
            compression: self.compression,
            predictor: self.predictor,
            byte_order: ByteOrder::Little,
            photometric,
            extra_samples: self.extra_samples.clone(),
            jpeg_tables: None,
            is_stripped: self.is_stripped,
            ycbcr: None,
        };
        IfdMeta {
            width: self.width,
            height: self.height,
            tile_width: self.tile_width,
            tile_height: self.tile_height,
            tiles_across,
            tiles_down,
            sample_type: self.sample_type,
            samples_per_pixel: self.samples_per_pixel,
            planar_config: self.planar_config,
            compression: self.compression,
            predictor: self.predictor,
            photometric,
            extra_samples: self.extra_samples,
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: self.is_stripped,
            layout,
            pixel_to_crs: self.pixel_to_crs,
            crs_to_pixel,
            gcp_poly: None,
            tile_offsets,
            tile_byte_counts,
        }
    }
}

/// Fluent builder for synthetic in-memory [`CogIndex`] test stubs.
#[derive(Debug, Clone)]
pub struct CogIndexBuilder {
    ifds: Vec<IfdMeta>,
    geo_keys: GeoKeys,
    georef: Georef,
    nodata: Option<f64>,
    scales: Option<Vec<f32>>,
    offsets: Option<Vec<f32>>,
}

impl CogIndexBuilder {
    /// Start a [`CogIndex`] stub containing a single IFD (defaulting to EPSG:3857).
    #[must_use]
    pub fn from_ifd(ifd: IfdMeta) -> Self {
        Self::from_ifds(vec![ifd])
    }

    /// Start a [`CogIndex`] stub from a list of IFDs (may be empty for GeoKeys-only tests).
    #[must_use]
    pub fn from_ifds(ifds: Vec<IfdMeta>) -> Self {
        Self {
            ifds,
            geo_keys: projected_geo_keys(3857),
            georef: Georef::Affine,
            nodata: None,
            scales: None,
            offsets: None,
        }
    }

    /// Populate `geo_keys` for either geographic (`4326`) or projected EPSG codes.
    #[must_use]
    pub fn epsg(mut self, epsg: u16) -> Self {
        self.geo_keys = if epsg == 4326 {
            let mut keys = GeoKeys::default();
            keys.model_type = Some(2);
            keys.geographic_type = Some(4326);
            keys
        } else {
            projected_geo_keys(epsg)
        };
        self
    }

    #[must_use]
    pub fn geo_keys(mut self, geo_keys: GeoKeys) -> Self {
        self.geo_keys = geo_keys;
        self
    }
    #[must_use]
    pub fn nodata(mut self, nodata: f64) -> Self {
        self.nodata = Some(nodata);
        self
    }
    #[must_use]
    pub fn scales_offsets(mut self, scales: Vec<f32>, offsets: Vec<f32>) -> Self {
        self.scales = Some(scales);
        self.offsets = Some(offsets);
        self
    }
    #[must_use]
    pub fn georeferenced(mut self, is_georeferenced: bool) -> Self {
        self.georef = if is_georeferenced {
            Georef::Affine
        } else {
            Georef::None {
                rpc_unusable: false,
            }
        };
        self
    }

    #[must_use]
    pub fn build(self) -> CogIndex {
        let n_bands = self
            .ifds
            .first()
            .map_or(1, |i| usize::from(i.samples_per_pixel.max(1)));
        let scales = self.scales.unwrap_or_else(|| vec![1.0; n_bands]);
        let offsets = self.offsets.unwrap_or_else(|| vec![0.0; n_bands]);
        let scales_f64 = scales.iter().map(|&v| f64::from(v)).collect();
        let offsets_f64 = offsets.iter().map(|&v| f64::from(v)).collect();
        let ifd_offsets = if self.ifds.is_empty() {
            vec![8]
        } else {
            (0..self.ifds.len()).map(|i| 8 + (i as u64) * 256).collect()
        };
        CogIndex {
            byte_order: ByteOrder::Little,
            is_bigtiff: false,
            georef: self.georef,
            rpc: None,
            main_ifd_offset: 8,
            known_incompatible_edition: false,
            ifd_offsets,
            nodata: self.nodata.map(|v| v as f32),
            nodata_f64: self.nodata,
            nodata_i64: None,
            nodata_u64: None,
            nodata_raw: None,
            scales,
            offsets,
            scales_f64,
            offsets_f64,
            band_metadata: vec![Vec::new(); n_bands],
            band_color_interp: vec![None; n_bands],
            band_descriptions: vec![String::new(); n_bands],
            color_map: None,
            geo_keys: self.geo_keys,
            ifds: self.ifds.into(),
        }
    }
}

#[derive(Debug, Clone)]
enum TilePayloads {
    Explicit(Vec<Vec<u8>>),
    Repeated(Vec<u8>, usize),
}

/// Declarative classic little-endian raw-IFD TIFF / GeoTIFF builder for synthetic test fixtures
/// (multi-IFD overviews/masks, sparse tiles, trailing IFDs, RPCs, GCPs, colormaps, planar layouts).
#[derive(Debug, Clone)]
pub struct RawTiffBuilder {
    width: u32,
    height: u32,
    bands: u16,
    bps: u16,
    sample_format: Option<u16>,
    photometric: u16,
    compression: u16,
    predictor: Option<u16>,
    planar: u16,
    extra_samples: Option<u16>,
    nodata: Option<String>,
    gdal_metadata: Option<String>,
    colormap: Option<Vec<u16>>,
    tiled: Option<(u32, u32)>,
    rows_per_strip: Option<u32>,
    scale: Option<[f64; 3]>,
    tiepoints: Vec<f64>,
    geokeys: Vec<u16>,
    rpc: Option<Vec<f64>>,
    new_subfile_type: Option<u32>,
    overviews: Vec<Self>,
    ifd_at_tail: Option<usize>,
    blocks: TilePayloads,
    extra_tags: Vec<(u16, u16, u32, Vec<u8>)>,
}

impl RawTiffBuilder {
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            bands: 1,
            bps: 8,
            sample_format: None,
            photometric: 1,
            compression: 1,
            predictor: None,
            planar: 1,
            extra_samples: None,
            nodata: None,
            gdal_metadata: None,
            colormap: None,
            tiled: None,
            rows_per_strip: None,
            scale: None,
            tiepoints: Vec::new(),
            geokeys: Vec::new(),
            rpc: None,
            new_subfile_type: None,
            overviews: Vec::new(),
            ifd_at_tail: None,
            blocks: TilePayloads::Explicit(Vec::new()),
            extra_tags: Vec::new(),
        }
    }

    #[must_use]
    pub fn bands(mut self, n: u16) -> Self {
        self.bands = n;
        self
    }
    #[must_use]
    pub fn bps(mut self, b: u16) -> Self {
        self.bps = b;
        self
    }
    #[must_use]
    pub fn sample_format(mut self, sf: u16) -> Self {
        self.sample_format = Some(sf);
        self
    }
    #[must_use]
    pub fn photometric(mut self, p: u16) -> Self {
        self.photometric = p;
        self
    }
    #[must_use]
    pub fn compression(mut self, c: u16) -> Self {
        self.compression = c;
        self
    }
    #[must_use]
    pub fn predictor(mut self, p: u16) -> Self {
        self.predictor = Some(p);
        self
    }
    #[must_use]
    pub fn planar(mut self, p: u16) -> Self {
        self.planar = p;
        self
    }
    #[must_use]
    pub fn extra_samples(mut self, e: u16) -> Self {
        self.extra_samples = Some(e);
        self
    }
    #[must_use]
    pub fn nodata(mut self, s: impl Into<String>) -> Self {
        self.nodata = Some(s.into());
        self
    }
    #[must_use]
    pub fn gdal_metadata(mut self, s: impl Into<String>) -> Self {
        self.gdal_metadata = Some(s.into());
        self
    }
    #[must_use]
    pub fn colormap(mut self, cm: Vec<u16>) -> Self {
        self.photometric = 3;
        self.colormap = Some(cm);
        self
    }
    #[must_use]
    pub fn tiled(mut self, tw: u32, th: u32) -> Self {
        self.tiled = Some((tw, th));
        self
    }
    #[must_use]
    pub fn rows_per_strip(mut self, rps: u32) -> Self {
        self.rows_per_strip = Some(rps);
        self
    }
    #[must_use]
    pub fn new_subfile_type(mut self, ty: u32) -> Self {
        self.new_subfile_type = Some(ty);
        self
    }
    /// Append a chained IFD page without altering its `NewSubfileType` tag.
    #[must_use]
    pub fn page(mut self, page: Self) -> Self {
        self.overviews.push(page);
        self
    }
    /// Append an overview IFD (defaults `NewSubfileType = 1` when unset).
    #[must_use]
    pub fn overview(self, mut ovr: Self) -> Self {
        if ovr.new_subfile_type.is_none() {
            ovr.new_subfile_type = Some(1);
        }
        self.page(ovr)
    }
    #[must_use]
    pub fn ifd_at_tail(mut self, min_pad: usize) -> Self {
        self.ifd_at_tail = Some(min_pad);
        self
    }
    #[must_use]
    pub fn rpc(mut self, coeffs: Vec<f64>) -> Self {
        self.rpc = Some(coeffs);
        self
    }
    /// Append an arbitrary raw TIFF tag `(tag_id, tiff_type, count, raw_le_bytes)`.
    #[must_use]
    pub fn extra_tag(mut self, tag: u16, ty: u16, count: u32, raw: Vec<u8>) -> Self {
        self.extra_tags.push((tag, ty, count, raw));
        self
    }
    /// Set `ModelPixelScale` and `ModelTiepoint` directly without emitting `GeoKeyDirectory`.
    #[must_use]
    pub fn scale_tiepoint(mut self, scale: [f64; 3], tiepoints: Vec<f64>) -> Self {
        self.scale = Some(scale);
        self.tiepoints = tiepoints;
        self
    }

    #[must_use]
    pub fn geo_4326(self, origin_lon: f64, origin_lat: f64, pixel_deg: f64) -> Self {
        self.geo_4326_xy(origin_lon, origin_lat, pixel_deg, pixel_deg)
    }

    #[must_use]
    pub fn geo_4326_xy(mut self, origin_lon: f64, origin_lat: f64, sx: f64, sy: f64) -> Self {
        self.scale = Some([sx, sy, 0.0]);
        self.tiepoints = vec![0.0, 0.0, 0.0, origin_lon, origin_lat, 0.0];
        self.geokeys = raw_epsg_geokeys(4326).to_vec();
        self
    }

    #[must_use]
    pub fn geo_bbox(mut self, epsg: u16, bbox: [f64; 4]) -> Self {
        let sx = (bbox[2] - bbox[0]) / f64::from(self.width);
        let sy = (bbox[3] - bbox[1]) / f64::from(self.height);
        self.scale = Some([sx, sy, 0.0]);
        self.tiepoints = vec![0.0, 0.0, 0.0, bbox[0], bbox[3], 0.0];
        self.geokeys = raw_epsg_geokeys(epsg).to_vec();
        self
    }

    #[must_use]
    pub fn geo_4326_bbox(self, bbox: [f64; 4]) -> Self {
        self.geo_bbox(4326, bbox)
    }

    #[must_use]
    pub fn geo_projected(
        mut self,
        epsg: u16,
        origin_x: f64,
        origin_y: f64,
        pixel_size: f64,
    ) -> Self {
        self.scale = Some([pixel_size, pixel_size, 0.0]);
        self.tiepoints = vec![0.0, 0.0, 0.0, origin_x, origin_y, 0.0];
        self.geokeys = vec![1, 1, 0, 2, 1024, 0, 1, 1, 3072, 0, 1, epsg];
        self
    }

    #[must_use]
    pub fn gcps_4326(mut self, gcps: &[[f64; 6]]) -> Self {
        self.scale = None;
        self.tiepoints = gcps.iter().flat_map(|g| g.iter().copied()).collect();
        self.geokeys = vec![1, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4326];
        self
    }

    #[must_use]
    pub fn pixels_bytes(self, bytes: Vec<u8>) -> Self {
        self.tiles_bytes(vec![bytes])
    }
    #[must_use]
    pub fn pixels_u8(self, px: &[u8]) -> Self {
        self.pixels_bytes(px.to_vec())
    }
    #[must_use]
    pub fn pixels_u16(self, px: &[u16]) -> Self {
        self.bps(16)
            .pixels_bytes(px.iter().flat_map(|v| v.to_le_bytes()).collect())
    }
    #[must_use]
    pub fn pixels_i32(self, px: &[i32]) -> Self {
        self.bps(32)
            .sample_format(2)
            .pixels_bytes(px.iter().flat_map(|v| v.to_le_bytes()).collect())
    }
    #[must_use]
    pub fn pixels_f32(self, px: &[f32]) -> Self {
        self.bps(32)
            .sample_format(3)
            .pixels_bytes(px.iter().flat_map(|v| v.to_le_bytes()).collect())
    }
    #[must_use]
    pub fn pixels_f64(self, px: &[f64]) -> Self {
        self.bps(64)
            .sample_format(3)
            .pixels_bytes(px.iter().flat_map(|v| v.to_le_bytes()).collect())
    }
    #[must_use]
    pub fn tiles_bytes(mut self, tiles: Vec<Vec<u8>>) -> Self {
        self.blocks = TilePayloads::Explicit(tiles);
        self
    }
    #[must_use]
    pub fn repeated_tile(mut self, tile: Vec<u8>, count: usize) -> Self {
        self.blocks = TilePayloads::Repeated(tile, count);
        self
    }

    #[must_use]
    pub fn build(mut self) -> Vec<u8> {
        let overviews = std::mem::take(&mut self.overviews);
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        let mut next_ptr = self.write_ifd(&mut buf, 4);
        for ovr in overviews {
            next_ptr = ovr.write_ifd(&mut buf, next_ptr);
        }
        buf
    }

    fn write_ifd(self, buf: &mut Vec<u8>, prev_ifd_ptr_pos: usize) -> usize {
        if !buf.len().is_multiple_of(2) {
            buf.push(0);
        }
        let mut tags: Vec<(u16, u16, u32, Vec<u8>)> = Vec::new();
        let u32_tag = |v: u32| v.to_le_bytes().to_vec();
        let u16_tag = |v: u16| v.to_le_bytes().to_vec();
        let u16_rep = |v: u16, n: u16| (0..n).flat_map(|_| v.to_le_bytes()).collect::<Vec<_>>();
        let f64_vec = |vs: &[f64]| vs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let u16_vec = |vs: &[u16]| vs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();

        if let Some(nst) = self.new_subfile_type {
            tags.push((254, 4, 1, u32_tag(nst)));
        }
        tags.push((256, 4, 1, u32_tag(self.width)));
        tags.push((257, 4, 1, u32_tag(self.height)));
        tags.push((258, 3, u32::from(self.bands), u16_rep(self.bps, self.bands)));
        tags.push((259, 3, 1, u16_tag(self.compression)));
        tags.push((262, 3, 1, u16_tag(self.photometric)));
        tags.push((277, 3, 1, u16_tag(self.bands)));
        tags.push((284, 3, 1, u16_tag(self.planar)));
        if let Some(es) = self.extra_samples {
            tags.push((338, 3, 1, u16_tag(es)));
        }
        if let Some(sf) = self.sample_format {
            tags.push((339, 3, u32::from(self.bands), u16_rep(sf, self.bands)));
        }
        if let Some(sc) = self.scale {
            tags.push((33550, 12, 3, f64_vec(&sc)));
        }
        if !self.tiepoints.is_empty() {
            tags.push((
                33922,
                12,
                self.tiepoints.len() as u32,
                f64_vec(&self.tiepoints),
            ));
        }
        if !self.geokeys.is_empty() {
            tags.push((34735, 3, self.geokeys.len() as u32, u16_vec(&self.geokeys)));
        }
        if let Some(p) = self.predictor {
            tags.push((317, 3, 1, u16_tag(p)));
        }
        if let Some(cm) = self.colormap {
            tags.push((320, 3, cm.len() as u32, u16_vec(&cm)));
        }
        if let Some(gm) = self.gdal_metadata {
            let mut b = gm.into_bytes();
            b.push(0);
            tags.push((42112, 2, b.len() as u32, b));
        }
        if let Some(nd) = self.nodata {
            let mut b = nd.into_bytes();
            b.push(0);
            tags.push((42113, 2, b.len() as u32, b));
        }
        if let Some(rpc) = self.rpc {
            tags.push((50844, 12, rpc.len() as u32, f64_vec(&rpc)));
        }
        tags.extend(self.extra_tags);

        let (blocks, repeats) = match &self.blocks {
            TilePayloads::Explicit(tiles) => (tiles.as_slice(), 1),
            TilePayloads::Repeated(tile, count) => (std::slice::from_ref(tile), *count),
        };
        let nblocks = (blocks.len() * repeats) as u32;
        assert!(
            nblocks >= 1,
            "RawTiffBuilder requires at least one pixel block"
        );
        let (off_tag, cnt_tag) = if let Some((tw, th)) = self.tiled {
            tags.push((322, 4, 1, u32_tag(tw)));
            tags.push((323, 4, 1, u32_tag(th)));
            (324u16, 325u16)
        } else {
            tags.push((
                278,
                4,
                1,
                u32_tag(self.rows_per_strip.unwrap_or(self.height)),
            ));
            (273u16, 279u16)
        };
        let table_size = nblocks as usize * 4;
        // Each LONG table occupies an out-of-line field when it has multiple entries.
        let ifd_size = 2 + (tags.len() + 2) * 12 + 4;
        let metadata_end = buf.len()
            + ifd_size
            + tags
                .iter()
                .map(|t| t.3.len())
                .filter(|&n| n > 4)
                .sum::<usize>()
            + if nblocks > 1 { 2 * table_size } else { 0 };
        let mut offset = if self.ifd_at_tail.is_some() {
            buf.len()
        } else {
            metadata_end
        };
        let mut offsets = Vec::with_capacity(table_size);
        let mut counts = Vec::with_capacity(table_size);
        for block in blocks {
            let start = if block.is_empty() { 0 } else { offset as u32 };
            for _ in 0..repeats {
                offsets.extend_from_slice(&start.to_le_bytes());
                counts.extend_from_slice(&(block.len() as u32).to_le_bytes());
            }
            offset += block.len();
        }
        tags.push((off_tag, 4, nblocks, offsets));
        tags.push((cnt_tag, 4, nblocks, counts));
        tags.sort_by_key(|t| t.0);

        let write_blocks = |buf: &mut Vec<u8>| {
            for block in blocks {
                buf.extend_from_slice(block);
            }
        };
        if let Some(min_pad) = self.ifd_at_tail {
            write_blocks(buf);
            buf.resize(buf.len().max(min_pad), 0);
        }
        let ifd_pos = buf.len();
        buf[prev_ifd_ptr_pos..prev_ifd_ptr_pos + 4]
            .copy_from_slice(&(ifd_pos as u32).to_le_bytes());
        buf.resize(ifd_pos + ifd_size, 0);
        let mut ifd = Vec::with_capacity(ifd_size);
        ifd.extend_from_slice(&(tags.len() as u16).to_le_bytes());
        for (tag, ty, count, raw) in &tags {
            ifd.extend_from_slice(&tag.to_le_bytes());
            ifd.extend_from_slice(&ty.to_le_bytes());
            ifd.extend_from_slice(&count.to_le_bytes());
            if raw.len() <= 4 {
                let mut val = [0u8; 4];
                val[..raw.len()].copy_from_slice(raw);
                ifd.extend_from_slice(&val);
            } else {
                let off = buf.len() as u32;
                buf.extend_from_slice(raw);
                ifd.extend_from_slice(&off.to_le_bytes());
            }
        }
        ifd.extend_from_slice(&0u32.to_le_bytes());
        buf[ifd_pos..ifd_pos + ifd_size].copy_from_slice(&ifd);
        if self.ifd_at_tail.is_none() {
            write_blocks(buf);
        }
        ifd_pos + ifd_size - 4
    }

    #[allow(clippy::unwrap_used)]
    pub fn write(self, path: &std::path::Path) {
        std::fs::write(path, self.build()).unwrap();
    }
}

fn raw_epsg_geokeys(epsg: u16) -> [u16; 16] {
    if epsg == 4326 {
        [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326]
    } else {
        [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg]
    }
}

/// GeoKeys for a projected CRS with EPSG code `epsg` (`GeoKeys` is `#[non_exhaustive]`).
fn projected_geo_keys(epsg: u16) -> GeoKeys {
    let mut keys = GeoKeys::default();
    keys.model_type = Some(1);
    keys.projected_cs_type = Some(epsg);
    keys
}
