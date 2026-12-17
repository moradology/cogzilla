//! Observer-centred geodesic viewshed over a DEM COG (#793).
//!
//! The DEM is resampled onto a Lambert Azimuthal Equal-Area grid centred on the observer, so
//! every pixel step is a true ground distance, and handed to the R2 kernel
//! [`cogzilla_kernel::render::compute_viewshed`].
//!
//! LAEA keeps directions from the centre exact but not radial distance: its radius is
//! `2 R sin(s / 2R)` for a ground distance `s`, about `s^3 / (24 R^2)` short. That is ~8 m at the
//! 200 km maximum radius (under one cell at every accepted size), so cells are treated as true
//! ground distances.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_kernel::render::{
    VIEWSHED_NODATA, VIEWSHED_VISIBLE, ViewshedParams, compute_viewshed, encode_npy_header,
};
use cogzilla_proj::{CrsModel, Ellipsoid, LambertAzimuthalEqualArea};

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::ortho::OrthoOptions;
use crate::plan::RenderStyle;
use crate::vector::{CogScalarGridRequest, sample_cog_scalar_grid_with_ortho};

/// Largest accepted viewshed radius in metres.
pub const MAX_VIEWSHED_RADIUS_M: f64 = 200_000.0;
/// Largest accepted output width or height.
pub const MAX_VIEWSHED_SIZE: u32 = 1024;

/// Output encodings of `/cog/viewshed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewshedFormat {
    /// Indexed PNG: visible cells translucent green, everything else transparent.
    Png,
    /// `uint8` NumPy array of the kernel output (`0` occluded, `1` visible, `255` nodata).
    Npy,
    /// `uint8` EPSG:4326 GeoTIFF of the kernel output (nodata `255`).
    Tif,
}

impl ViewshedFormat {
    pub fn from_ext(ext: &str) -> Result<Self, TilerError> {
        match ext.to_ascii_lowercase().as_str() {
            "png" => Ok(Self::Png),
            "npy" => Ok(Self::Npy),
            "tif" | "tiff" | "geotiff" => Ok(Self::Tif),
            other => Err(TilerError::BadRequest(format!(
                "unsupported viewshed format {other:?} (png, npy, tif)"
            ))),
        }
    }
}

/// A validated viewshed request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewshedRequest {
    pub lon: f64,
    pub lat: f64,
    pub radius_m: f64,
    pub width: u32,
    pub height: u32,
    pub observer_height_m: f64,
    pub target_height_m: f64,
    pub refraction_k: f64,
    pub format: ViewshedFormat,
}

impl ViewshedRequest {
    /// Checks every value before any I/O so bad input is a 400.
    pub fn validate(&self) -> Result<(), TilerError> {
        let bad = |m: &str| Err(TilerError::BadRequest(m.into()));
        if !(self.lon.is_finite() && (-180.0..=180.0).contains(&self.lon)) {
            return bad("lon must be within [-180, 180]");
        }
        if !(self.lat.is_finite() && (-90.0..=90.0).contains(&self.lat)) {
            return bad("lat must be within [-90, 90]");
        }
        if !(self.radius_m > 0.0 && self.radius_m <= MAX_VIEWSHED_RADIUS_M) {
            return bad("radius must be > 0 and <= 200000 metres");
        }
        if !(2..=MAX_VIEWSHED_SIZE).contains(&self.width)
            || !(2..=MAX_VIEWSHED_SIZE).contains(&self.height)
        {
            return bad("width and height must be within [2, 1024]");
        }
        if !(self.observer_height_m.is_finite() && self.target_height_m.is_finite()) {
            return bad("observer_height and target_height must be finite");
        }
        if !(-1.0..=1.0).contains(&self.refraction_k) {
            return bad("refraction must be within [-1, 1]");
        }
        Ok(())
    }
}

/// Compute and encode the viewshed of `req` over the single-band DEM `cogs`.
#[allow(clippy::too_many_arguments)]
pub async fn compute_cog_viewshed<S: CogBlockStore>(
    tiler: &Arc<TilerContext<S>>,
    cogs: &[Arc<OpenedCog>],
    bands: &RenderStyle,
    nodata: Option<f64>,
    unscale: bool,
    ortho: &OrthoOptions,
    dataset_wgs84: [f64; 4],
    req: &ViewshedRequest,
) -> Result<(Bytes, &'static str), TilerError> {
    req.validate()?;
    let [minx, miny, maxx, maxy] = dataset_wgs84;
    if !lon_in_bounds(req.lon, minx, maxx) || !(miny..=maxy).contains(&req.lat) {
        return Err(TilerError::OutOfBounds(format!(
            "observer ({}, {}) lies outside the dataset bounds",
            req.lon, req.lat
        )));
    }
    let (w, h) = (req.width as usize, req.height as usize);
    let cell = viewshed_cell_size(req.radius_m, req.width, req.height);
    let (ex, ey) = (cell * w as f64 / 2.0, cell * h as f64 / 2.0);
    let laea = LambertAzimuthalEqualArea::new(Ellipsoid::WGS84, req.lat, req.lon, 0.0, 0.0);
    let crs = cogzilla_proj::CrsModel::new(cogzilla_proj::Projection::Laea(laea));
    let dem = sample_cog_scalar_grid_with_ortho(
        tiler,
        cogs,
        &CogScalarGridRequest {
            render_bbox: [-ex, -ey, ex, ey],
            grid_crs: &crs,
            width: req.width,
            height: req.height,
            bands,
            resample: ResampleMode::Bilinear,
            nodata_override: nodata,
            unscale,
            ortho,
        },
    )
    .await?;
    let dem: Vec<f32> = dem.iter().map(|&v| v as f32).collect();
    let params = ViewshedParams {
        observer_col: (w as f32 - 1.0) / 2.0,
        observer_row: (h as f32 - 1.0) / 2.0,
        observer_height_m: req.observer_height_m as f32,
        target_height_m: req.target_height_m as f32,
        max_distance_m: req.radius_m,
        cell_size_m: cell,
        earth_radius_m: Ellipsoid::WGS84.gaussian_radius(req.lat.to_radians()),
        refraction_k: req.refraction_k,
        observer_elevation_override: None,
    };
    let mask =
        compute_viewshed(&dem, w, h, &params).map_err(|e| TilerError::BadRequest(e.to_string()))?;
    match req.format {
        ViewshedFormat::Png => Ok((encode_png(&mask, req.width, req.height), "image/png")),
        ViewshedFormat::Npy => {
            let mut out = encode_npy_header("|u1", &[h, w]);
            out.extend_from_slice(&mask);
            Ok((Bytes::from(out), "application/x-binary"))
        }
        ViewshedFormat::Tif => encode_wgs84_tif(&mask, req, &crs, cell, [ex, ey]),
    }
}

/// Whether `lon` lies in `[west, east]`, allowing bounds written past ±180 (e.g. `[170, 190]`)
/// and antimeridian-crossing bounds with `west > east`.
fn lon_in_bounds(lon: f64, west: f64, east: f64) -> bool {
    if west > east {
        return lon >= west || lon <= east;
    }
    [lon, lon + 360.0, lon - 360.0]
        .iter()
        .any(|l| (west..=east).contains(l))
}

/// Ground size of one output cell: the shorter side spans the full diameter, so the whole
/// `radius_m` circle fits inside a rectangular output.
fn viewshed_cell_size(radius_m: f64, width: u32, height: u32) -> f64 {
    2.0 * radius_m / f64::from(width.min(height))
}

fn encode_png(mask: &[u8], width: u32, height: u32) -> Bytes {
    // Palette: 0 occluded (transparent), 1 visible (translucent green), 2 nodata (transparent).
    let plte = [0, 0, 0, 0, 200, 60, 0, 0, 0];
    let trns = [0, 160, 0];
    let mut filtered = Vec::with_capacity(mask.len() + height as usize);
    for row in mask.chunks_exact(width as usize) {
        filtered.push(0);
        filtered.extend(row.iter().map(|&v| match v {
            VIEWSHED_VISIBLE => 1,
            VIEWSHED_NODATA => 2,
            _ => 0,
        }));
    }
    cogzilla_kernel::png_fast::encode_indexed_png(width, height, &plte, Some(&trns), &filtered)
}

/// Resample the observer-centred LAEA mask (nearest neighbour) onto an EPSG:4326 grid of the same
/// size covering its bounds, since GeoTIFF GeoKeys here carry only an EPSG code.
#[cfg(feature = "writer")]
fn encode_wgs84_tif(
    mask: &[u8],
    req: &ViewshedRequest,
    crs: &CrsModel,
    cell: f64,
    [ex, ey]: [f64; 2],
) -> Result<(Bytes, &'static str), TilerError> {
    use cogzilla_tiff::geotiff::{
        GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, try_write_geotiff,
    };
    let (w, h) = (req.width as usize, req.height as usize);
    let bbox = crs
        .transformer_to(&cogzilla_proj::CrsModel::WGS84)
        .bounds(cogzilla_proj::Bounds::from_array([-ex, -ey, ex, ey]))
        .ok()
        .map(cogzilla_proj::Bounds::to_array)
        .ok_or_else(|| TilerError::BadRequest("viewshed extent has no WGS84 bounds".into()))?;
    let (dlon, dlat) = (
        (bbox[2] - bbox[0]) / w as f64,
        (bbox[3] - bbox[1]) / h as f64,
    );
    let mut out = Vec::with_capacity(w * h);
    for r in 0..h {
        for c in 0..w {
            let (x, y) = crs.from_lonlat_deg_raw(
                bbox[0] + (c as f64 + 0.5) * dlon,
                bbox[3] - (r as f64 + 0.5) * dlat,
            );
            let (col, row) = (
                ((x + ex) / cell - 0.5).round(),
                ((ey - y) / cell - 0.5).round(),
            );
            let inside = col >= 0.0 && row >= 0.0 && (col as usize) < w && (row as usize) < h;
            out.push(if inside {
                mask[row as usize * w + col as usize]
            } else {
                VIEWSHED_NODATA
            });
        }
    }
    let spec = GeoTiffSpec {
        width: req.width,
        height: req.height,
        bands: 1,
        sample: GeoTiffSample::U8,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: Some("255"),
        bbox,
        epsg: 4326,
    };
    let bytes = try_write_geotiff(&spec, |b| b.extend_from_slice(&out))
        .map_err(|e| TilerError::BadRequest(e.to_string()))?;
    Ok((bytes, "image/tiff; application=geotiff"))
}

#[cfg(not(feature = "writer"))]
fn encode_wgs84_tif(
    _: &[u8],
    _: &ViewshedRequest,
    _: &CrsModel,
    _: f64,
    _: [f64; 2],
) -> Result<(Bytes, &'static str), TilerError> {
    Err(TilerError::BadRequest(
        "GeoTIFF encoding requires the `writer` feature".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req() -> ViewshedRequest {
        ViewshedRequest {
            lon: 10.0,
            lat: 45.0,
            radius_m: 5_000.0,
            width: 256,
            height: 256,
            observer_height_m: 1.7,
            target_height_m: 0.0,
            refraction_k: 0.13,
            format: ViewshedFormat::Png,
        }
    }

    #[test]
    fn viewshed_request_validation() {
        assert!(req().validate().is_ok());
        for bad in [
            ViewshedRequest {
                radius_m: 250_000.0,
                ..req()
            },
            ViewshedRequest {
                radius_m: 0.0,
                ..req()
            },
            ViewshedRequest {
                width: 2048,
                ..req()
            },
            ViewshedRequest { lat: 91.0, ..req() },
            ViewshedRequest {
                refraction_k: f64::NAN,
                ..req()
            },
        ] {
            assert!(
                matches!(bad.validate(), Err(TilerError::BadRequest(_))),
                "{bad:?}"
            );
        }
        assert_eq!(
            ViewshedFormat::from_ext("TIF").unwrap(),
            ViewshedFormat::Tif
        );
        assert!(ViewshedFormat::from_ext("jpg").is_err());
    }

    #[test]
    fn observer_bounds_handle_antimeridian() {
        assert!(lon_in_bounds(-175.0, 170.0, 190.0));
        assert!(lon_in_bounds(175.0, 170.0, 190.0));
        assert!(!lon_in_bounds(-165.0, 170.0, 190.0));
        assert!(lon_in_bounds(175.0, -190.0, -170.0));
        assert!(lon_in_bounds(-175.0, 170.0, -170.0));
        assert!(!lon_in_bounds(0.0, 170.0, -170.0));
        assert!(lon_in_bounds(10.0, 0.0, 20.0) && !lon_in_bounds(30.0, 0.0, 20.0));
    }

    #[test]
    fn rectangular_output_fits_the_radius() {
        // 512x256 over a 5 km radius: the 256-px side spans the 10 km diameter.
        assert_eq!(viewshed_cell_size(5_000.0, 512, 256), 10_000.0 / 256.0);
        assert_eq!(viewshed_cell_size(5_000.0, 256, 512), 10_000.0 / 256.0);
    }

    #[test]
    fn viewshed_boundary_survives_cell_size_rounding() {
        let params = ViewshedParams {
            observer_col: 7.0,
            observer_row: 7.5,
            observer_height_m: 1.7,
            target_height_m: 0.0,
            max_distance_m: 1000.0,
            cell_size_m: viewshed_cell_size(1000.0, 15, 16),
            earth_radius_m: 6_371_000.0,
            refraction_k: 1.0,
            observer_elevation_override: None,
        };
        let mask = compute_viewshed(&[100.0; 15 * 16], 15, 16, &params).unwrap();
        assert_eq!(&mask[6..9], &[255, 1, 255]);
        assert_eq!(&mask[231..234], &[255, 1, 255]);
    }

    #[test]
    fn viewshed_png_is_indexed_png() {
        let png = encode_png(&[0, 1, 255, 1], 2, 2);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }
}
