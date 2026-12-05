//! Fluent test-fixture GeoTIFF/COG builder gated behind `#[cfg(any(test, feature = "test-util"))]`.

use bytes::BytesMut;
use cogzilla_raster::SampleType;

use crate::geotiff::{
    GeoTiffGridSpec, GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec,
    GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
    write_geotiff_typed_f64_with_nodata_and_options, write_geotiff_with_options,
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
                values.push(if nd == Some(v) { f64::NAN } else { f64::from(v) });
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
        let nodata_str = self.nodata_str.or_else(|| self.nodata.map(|v| v.to_string()));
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

        let nodata_str = self.nodata_str.or_else(|| self.nodata.map(|v| v.to_string()));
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

        let photometric: u32 = match self.photometric.unwrap_or(GeoTiffPhotometric::MinIsBlack) {
            GeoTiffPhotometric::MinIsBlack => 1,
            GeoTiffPhotometric::Rgb => 2,
        };
        let mut entries: Vec<(u16, u16, u32, u32)> = vec![
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, self.width),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, self.height),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, u32::from(bands), bps_val),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, photometric),
            (TAG_STRIP_OFFSETS, TYPE_LONG, 1, data_off),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, u32::from(bands)),
            (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, self.height),
            (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, pixel_bytes.len() as u32),
            (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
            (TAG_SAMPLE_FORMAT, TYPE_SHORT, u32::from(bands), sf_val),
            (TAG_MODEL_PIXEL_SCALE, TYPE_DOUBLE, 3, scale_off),
            (TAG_MODEL_TIEPOINT, TYPE_DOUBLE, 6, tie_off),
            (TAG_GEO_KEY_DIRECTORY, TYPE_SHORT, 12, gkd_off),
        ];
        if !self.extra_samples.is_empty() {
            let es_val = pack_shorts(&self.extra_samples, &mut extra);
            entries.push((TAG_EXTRA_SAMPLES, TYPE_SHORT, self.extra_samples.len() as u32, es_val));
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
