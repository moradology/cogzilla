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
        let photometric = if bands >= 3 {
            GeoTiffPhotometric::Rgb
        } else {
            GeoTiffPhotometric::MinIsBlack
        };
        let spec = GeoTiffSpec {
            width: self.width,
            height: self.height,
            bands,
            sample,
            sample_format_tag: !matches!(sample, GeoTiffSample::U8),
            layout,
            photometric,
            extra_samples: &[],
            nodata: nodata_str.as_deref(),
            bbox: self.bbox,
            epsg: self.epsg,
        };
        write_geotiff_with_options(&spec, self.options, write_pixels).to_vec()
    }
}
