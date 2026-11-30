//! High-level Zarr request orchestration helpers shared by HTTP adapters and library callers:
//! render-spec validation, CRS/bbox resolution, tile/contours/point/profile orchestration,
//! and telemetry formatting.

use std::fmt::Write as _;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::{ColorFormula, CustomColormap, OutputFormat};
use cogzilla_proj::{CrsModel, TileCoord};
use cogzilla_raster::ComplexMode;
use cogzilla_zarr::{
    ArrangedDims, ArrayMeta, SelectedVariable, ZarrError, ZarrGeo, ZarrHierarchy, ZarrStore,
    select_variable,
};
use cogzilla_zonal::PolygonMask;
use serde_json::{Value, json};

use crate::algorithms::DemParams;
use crate::cog::EngineStats;
use crate::gpu::GpuBackend;
use crate::zarr::cache::{ZarrCacheStats, ZarrCaches};
use crate::zarr::render::{
    ZarrAlg, ZarrBandSelection, ZarrRenderOpts, ZarrRenderSpec, render_zarr_coords_to_bytes,
    resolve_zarr_selection, zarr_wide_f64_dtype,
};
use crate::zarr::tile::render_zarr_tile_fast_256;

/// Owned counterpart to [`SelectedVariable`] for moving across `'static` async closures
/// (e.g., concurrent FeatureCollection / zones statistics tasks).
#[derive(Clone)]
pub struct OwnedSelectedVariable {
    pub name: String,
    pub store_prefix: String,
    pub meta: ArrayMeta,
    pub dims: ArrangedDims,
    pub valid_min: Option<f64>,
    pub valid_max: Option<f64>,
}

impl OwnedSelectedVariable {
    pub fn from_selected(v: &SelectedVariable<'_>) -> Self {
        Self {
            name: v.name.clone(),
            store_prefix: v.store_prefix.clone(),
            meta: v.meta.clone(),
            dims: v.dims.clone(),
            valid_min: v.valid_min,
            valid_max: v.valid_max,
        }
    }

    pub fn as_selected(&self) -> SelectedVariable<'_> {
        SelectedVariable {
            name: self.name.clone(),
            store_prefix: self.store_prefix.clone(),
            meta: &self.meta,
            dims: self.dims.clone(),
            valid_min: self.valid_min,
            valid_max: self.valid_max,
        }
    }
}

/// Parameters required to validate and compile a [`ZarrRenderSpec`].
pub struct ZarrRenderSpecParams<'a> {
    pub buffer: f32,
    pub algorithm: Option<&'a str>,
    pub algorithm_error: Option<&'a str>,
    pub algorithm_params_unread: Option<&'a str>,
    pub complex_mode: Option<ComplexMode>,
    pub complex_mode_error: Option<&'a str>,
    pub tiff_error: Option<&'a str>,
    pub expression: Option<&'a str>,
    pub custom_colormap_json: Option<&'a str>,
    pub color_formula: Option<&'a str>,
    pub has_rescale: bool,
    pub is_percentile_rescale: bool,
    pub colormap_type_linear: bool,
    pub dem: DemParams,
    pub threshold: f32,
    pub speckle_window: u8,
    pub speckle_looks: f32,
    pub speckle_to_db: bool,
}

/// Validate query render parameters and compile a [`ZarrRenderSpec`].
pub fn build_zarr_render_spec(p: ZarrRenderSpecParams<'_>) -> Result<ZarrRenderSpec, ZarrError> {
    if !p.buffer.is_finite() || p.buffer < 0.0 || p.buffer > 256.0 {
        return Err(ZarrError::InvalidSelection {
            detail: format!("buffer {} out of range [0, 256]", p.buffer),
        });
    }
    if let Some(bad) = p.algorithm_params_unread {
        return Err(ZarrError::InvalidSelection {
            detail: format!("algorithm_params is not valid JSON: {bad}"),
        });
    }
    if let Some(msg) = p.algorithm_error {
        return Err(ZarrError::InvalidSelection {
            detail: msg.to_string(),
        });
    }
    if let Some(msg) = p.complex_mode_error {
        return Err(ZarrError::InvalidSelection {
            detail: msg.to_string(),
        });
    }
    if p.complex_mode == Some(ComplexMode::Coherence) {
        return Err(ZarrError::InvalidSelection {
            detail:
                "complex_mode=coherence requires 2 bands (use a 2-band complex COG with ?bidx=1,2)"
                    .into(),
        });
    }
    if let Some(msg) = p.tiff_error {
        return Err(ZarrError::InvalidSelection {
            detail: msg.to_string(),
        });
    }
    let expr = match p.expression {
        Some(s) => Some(ZarrRenderSpec::compile_single_band_expr(s)?),
        None => None,
    };
    let alg = match p.algorithm {
        Some(name) => {
            let parsed = ZarrAlg::from_name(
                name,
                &p.dem,
                p.threshold,
                p.speckle_window,
                p.speckle_looks,
                p.speckle_to_db,
            )?;
            if matches!(parsed, ZarrAlg::DemStencil { .. } | ZarrAlg::TerrainRgb(_))
                && p.is_percentile_rescale
            {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "rescale=auto / percentile rescale is not supported with DEM algorithm '{name}'"
                    ),
                });
            }
            Some(parsed)
        }
        None => None,
    };
    if let Some(ref prog) = expr
        && prog.halo_pixels() > 0
        && matches!(alg, Some(ZarrAlg::Speckle(_)))
    {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "spatial operator '{}' cannot be combined with speckle filtering on Zarr",
                prog.first_spatial_op_name().unwrap_or("focal")
            ),
        });
    }
    let custom_cmap = match p.custom_colormap_json {
        Some(j) => Some(
            CustomColormap::from_json_str_with_type(j, p.has_rescale, p.colormap_type_linear)
                .map_err(|e| ZarrError::InvalidSelection {
                    detail: format!("invalid colormap JSON: {e}"),
                })?,
        ),
        None => None,
    };
    let color_formula = match p.color_formula {
        Some(s) => Some(
            ColorFormula::parse(s).map_err(|e| ZarrError::InvalidSelection {
                detail: format!("invalid color_formula '{s}': {e}"),
            })?,
        ),
        None => None,
    };
    Ok(ZarrRenderSpec {
        expr,
        alg,
        custom_cmap,
        color_formula,
    })
}

/// Validate that a compiled [`ZarrRenderSpec`] is legal for single-point queries.
pub fn validate_point_query_spec(spec: &ZarrRenderSpec) -> Result<(), ZarrError> {
    if let Some(ZarrAlg::Vector(name)) = spec.alg {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "algorithm '{name}' is only supported on vector outputs (.mvt, .pbf, .geojson, or /contours)"
            ),
        });
    }
    if let Some(ref prog) = spec.expr
        && prog.halo_pixels() > 0
    {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "spatial operator '{}' requires a 2D neighborhood and cannot be evaluated on point queries",
                prog.first_spatial_op_name().unwrap_or("focal")
            ),
        });
    }
    Ok(())
}

/// Parse a `"{lon},{lat}"` path segment into finite `(x, y)` coordinates.
pub fn parse_lon_lat_pair(coords: &str, route_hint: &str) -> Result<(f64, f64), ZarrError> {
    let Some((xs, ys)) = coords.split_once(',') else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("expected {route_hint}, got {coords:?}"),
        });
    };
    let (Ok(px), Ok(py)) = (xs.trim().parse::<f64>(), ys.trim().parse::<f64>()) else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid coordinates {coords:?}"),
        });
    };
    if !px.is_finite() || !py.is_finite() {
        return Err(ZarrError::InvalidSelection {
            detail: format!("coordinates must be finite, got {coords:?}"),
        });
    }
    Ok((px, py))
}

/// Reproject a bounding box from `src_crs` to WGS84 `[min_lon, min_lat, max_lon, max_lat]`.
pub fn zarr_bbox_to_wgs84(bbox: [f64; 4], crs: &CrsModel) -> Result<[f64; 4], ZarrError> {
    if crs.is_wgs84_degrees() {
        return Ok(bbox);
    }
    let [x0, y0, x1, y1] = bbox;
    let (mx, my) = (0.5 * (x0 + x1), 0.5 * (y0 + y1));
    let pts = [
        (x0, y0),
        (x1, y0),
        (x0, y1),
        (x1, y1),
        (mx, y0),
        (mx, y1),
        (x0, my),
        (x1, my),
    ];
    let (center_lon, center_lat) = crs.to_lonlat_deg(mx, my);
    let mut ref_lon = (center_lon.is_finite() && center_lat.is_finite()).then_some(center_lon);
    let (mut min_lon, mut min_lat) = (f64::INFINITY, f64::INFINITY);
    let (mut max_lon, mut max_lat) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (x, y) in pts {
        let (lo, la) = crs.to_lonlat_deg(x, y);
        if lo.is_finite() && la.is_finite() {
            let r = *ref_lon.get_or_insert(lo);
            let mut delta = lo - r;
            if delta > 180.0 {
                delta -= 360.0;
            } else if delta < -180.0 {
                delta += 360.0;
            }
            let unwrapped = r + delta;
            min_lon = min_lon.min(unwrapped);
            max_lon = max_lon.max(unwrapped);
            min_lat = min_lat.min(la);
            max_lat = max_lat.max(la);
        }
    }
    if min_lon < -180.0 {
        min_lon += 360.0;
        max_lon += 360.0;
    }
    let is_line_pole = crs.is_geographic()
        || crs.is_web_mercator()
        || matches!(
            crs,
            CrsModel::WorldMercator
                | CrsModel::CylindricalEqualArea(_)
                | CrsModel::EqualEarth(_)
        );
    if !is_line_pole {
        let (bx0, bx1) = (x0.min(x1), x0.max(x1));
        let (by0, by1) = (y0.min(y1), y0.max(y1));
        for pole_lat in [90.0_f64, -90.0_f64] {
            let (px, py) = crs.from_lonlat_deg(0.0, pole_lat);
            if px.is_finite()
                && py.is_finite()
                && px >= bx0
                && px <= bx1
                && py >= by0
                && py <= by1
            {
                min_lon = -180.0;
                max_lon = 180.0;
                if pole_lat > 0.0 {
                    max_lat = 90.0;
                } else {
                    min_lat = -90.0;
                }
            }
        }
    }
    if !min_lon.is_finite() || min_lon >= max_lon || min_lat >= max_lat {
        return Err(ZarrError::InvalidSelection {
            detail: "bbox coordinates could not be transformed to WGS84".into(),
        });
    }
    Ok([min_lon, min_lat, max_lon, max_lat])
}

/// Reproject a WGS84 bounding box into `dst`.
pub fn reproject_zarr_wgs84_bounds(wgs84: [f64; 4], dst: &CrsModel) -> Result<[f64; 4], ZarrError> {
    if dst.is_wgs84_degrees() {
        return Ok(wgs84);
    }
    let [w, mut s, e, mut n] = wgs84;
    if matches!(dst, CrsModel::TransverseMercator(_)) {
        const MAX_TM_LAT: f64 = 89.35;
        s = s.clamp(-MAX_TM_LAT, MAX_TM_LAT);
        n = n.clamp(-MAX_TM_LAT, MAX_TM_LAT);
        if s >= n {
            return Err(ZarrError::InvalidSelection {
                detail: "bounds could not be projected to target CRS".into(),
            });
        }
    }
    let antimeridian = e < w;
    let crosses_180 = antimeridian || e > 180.0;
    let lon_span = if antimeridian { (e + 360.0) - w } else { e - w };
    let wrap_lon = |lo: f64| if lo > 180.0 { lo - 360.0 } else { lo };
    let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
    let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut accum = |lo: f64, la: f64| {
        let (x, y) = dst.from_lonlat_deg(lo, la);
        if x.is_finite() && y.is_finite() {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    };
    const SAMPLES: usize = 16;
    for i in 0..=SAMPLES {
        let t = i as f64 / SAMPLES as f64;
        let lon = wrap_lon(w + lon_span * t);
        let lat = s + (n - s) * t;
        accum(lon, s);
        accum(lon, n);
        accum(wrap_lon(w), lat);
        accum(wrap_lon(e), lat);
        if crosses_180 {
            accum(180.0, lat);
            accum(-180.0, lat);
        }
    }
    const INTERIOR: usize = 8;
    for iy in 1..INTERIOR {
        let lat = s + (n - s) * (iy as f64 / INTERIOR as f64);
        for ix in 1..INTERIOR {
            let lon = wrap_lon(w + lon_span * (ix as f64 / INTERIOR as f64));
            accum(lon, lat);
        }
    }
    if !min_x.is_finite() || min_x >= max_x || min_y >= max_y {
        return Err(ZarrError::InvalidSelection {
            detail: "bounds could not be projected to target CRS".into(),
        });
    }
    Ok([min_x, min_y, max_x, max_y])
}

/// Reproject a bounding box from `src_crs` to `dst_crs` via WGS84.
pub fn reproject_bbox_between_crs(
    bbox: [f64; 4],
    src_crs: &CrsModel,
    dst_crs: &CrsModel,
) -> Result<[f64; 4], ZarrError> {
    let wgs_bbox = zarr_bbox_to_wgs84(bbox, src_crs)?;
    reproject_zarr_wgs84_bounds(wgs_bbox, dst_crs)
}

/// Parse `/zarr/bbox/{minx,miny,maxx,maxy}` and resolve `(dst_crs, dst_epsg, dst_bounds)`.
pub fn resolve_zarr_bbox_request(
    bbox_str: &str,
    coord_crs_epsg: Option<u16>,
    dst_crs_epsg: Option<u16>,
) -> Result<(CrsModel, u16, [f64; 4]), ZarrError> {
    let parts: Vec<f64> = bbox_str
        .split(',')
        .filter_map(|s| s.trim().parse::<f64>().ok())
        .collect();
    if parts.len() != 4 || parts.iter().any(|v| !v.is_finite()) {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid bbox {bbox_str:?} (expected minx,miny,maxx,maxy)"),
        });
    }
    let (minx, miny, mut maxx, maxy) = (parts[0], parts[1], parts[2], parts[3]);
    let coord_epsg = coord_crs_epsg.unwrap_or(4326);
    let coord_crs = CrsModel::from_epsg(coord_epsg).map_err(|e| ZarrError::UnsupportedCrs {
        crs: format!("EPSG:{coord_epsg}"),
        detail: e.to_string(),
    })?;
    if coord_crs.is_geographic() && minx > maxx {
        maxx += 360.0;
    }
    if minx >= maxx || miny >= maxy {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid bbox ordering ({minx},{miny},{maxx},{maxy})"),
        });
    }
    let dst_epsg = dst_crs_epsg.unwrap_or(coord_epsg);
    let dst_crs = if dst_epsg == coord_epsg {
        coord_crs.clone()
    } else {
        CrsModel::from_epsg(dst_epsg).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{dst_epsg}"),
            detail: e.to_string(),
        })?
    };
    let dst_bounds = if dst_epsg == coord_epsg {
        [minx, miny, maxx, maxy]
    } else {
        reproject_bbox_between_crs([minx, miny, maxx, maxy], &coord_crs, &dst_crs)?
    };
    Ok((dst_crs, dst_epsg, dst_bounds))
}

/// Resolve `(dst_crs, dst_epsg, dst_bounds)` for `/zarr/contours`.
pub fn resolve_zarr_contours_bounds(
    geo: &ZarrGeo,
    bbox_param: Option<[f64; 4]>,
    bbox_crs: Option<&(CrsModel, u16)>,
    coord_crs_epsg: Option<u16>,
    dst_crs_epsg: Option<u16>,
) -> Result<(CrsModel, u16, [f64; 4]), ZarrError> {
    let dst_epsg = dst_crs_epsg.unwrap_or(4326);
    let dst_crs = CrsModel::from_epsg(dst_epsg).map_err(|e| ZarrError::UnsupportedCrs {
        crs: format!("EPSG:{dst_epsg}"),
        detail: e.to_string(),
    })?;
    let dst_bounds = if let Some(mut raw_bbox) = bbox_param {
        let (in_crs, in_epsg) = match bbox_crs {
            Some((c, e)) => (c.clone(), *e),
            None => match coord_crs_epsg {
                Some(code) => (
                    CrsModel::from_epsg(code).map_err(|e| ZarrError::UnsupportedCrs {
                        crs: format!("EPSG:{code}"),
                        detail: e.to_string(),
                    })?,
                    code,
                ),
                None => (CrsModel::Geographic, 4326),
            },
        };
        if !raw_bbox.iter().all(|v| v.is_finite()) || raw_bbox[1] >= raw_bbox[3] {
            return Err(ZarrError::InvalidSelection {
                detail: "invalid bbox".into(),
            });
        }
        if in_crs.is_geographic() && raw_bbox[0] > raw_bbox[2] {
            raw_bbox[2] += 360.0;
        }
        if raw_bbox[0] >= raw_bbox[2] {
            return Err(ZarrError::InvalidSelection {
                detail: "invalid bbox".into(),
            });
        }
        if in_epsg == dst_epsg {
            raw_bbox
        } else {
            reproject_bbox_between_crs(raw_bbox, &in_crs, &dst_crs)?
        }
    } else if dst_epsg == geo.crs.epsg.unwrap_or(4326)
        && ((dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees())
            || (dst_crs.is_web_mercator() && geo.crs.model.is_web_mercator()))
    {
        geo.bounds
    } else {
        reproject_bbox_between_crs(geo.bounds, &geo.crs.model, &dst_crs)?
    };
    Ok((dst_crs, dst_epsg, dst_bounds))
}

/// Resolve `(dst_crs, dst_epsg, dst_bounds)` for `POST /zarr/feature`.
pub fn resolve_zarr_feature_bounds(
    mask: &PolygonMask,
    wgs_bbox: [f64; 4],
    coord_crs_epsg: Option<u16>,
    dst_crs_epsg: Option<u16>,
) -> Result<(CrsModel, u16, [f64; 4]), ZarrError> {
    let dst_epsg = dst_crs_epsg.or(coord_crs_epsg).unwrap_or(4326);
    let dst_crs = CrsModel::from_epsg(dst_epsg).map_err(|e| ZarrError::UnsupportedCrs {
        crs: format!("EPSG:{dst_epsg}"),
        detail: e.to_string(),
    })?;
    let dst_bounds = if coord_crs_epsg == Some(dst_epsg) {
        mask.raw_bbox
    } else if dst_crs.is_wgs84_degrees() {
        wgs_bbox
    } else if let Some(b) = mask.bbox_in_crs(&dst_crs) {
        b
    } else {
        reproject_zarr_wgs84_bounds(wgs_bbox, &dst_crs)?
    };
    Ok((dst_crs, dst_epsg, dst_bounds))
}

/// Evaluate an optional single-band expression on a scalar `f32` plane, returning `Vec<f64>`.
pub fn eval_scalar_plane_expr_f64(plane: Vec<f32>, spec: &ZarrRenderSpec) -> Vec<f64> {
    if let Some(prog) = spec.expr.as_ref() {
        plane
            .into_iter()
            .map(|v| {
                if v.is_finite() {
                    prog.eval(&[v]) as f64
                } else {
                    f64::NAN
                }
            })
            .collect()
    } else {
        plane.into_iter().map(f64::from).collect()
    }
}

/// Render a Zarr raster tile, automatically choosing the fast 256×256 path when applicable
/// and falling back to general rendering otherwise.
#[allow(clippy::too_many_arguments)]
pub async fn render_zarr_tile_raster_bytes<Z: ZarrStore>(
    gpu: Option<&GpuBackend>,
    stats: Option<&EngineStats>,
    caches: &ZarrCaches,
    store_url: &str,
    validator: &str,
    store: &Z,
    sel_var: &SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    tms_id: &str,
    tms_epsg: u16,
    coord: TileCoord,
    dst_crs: &CrsModel,
    tile_bounds: [f64; 4],
    tile_size: u32,
    out_dim: u32,
    buffer: f32,
    opts: &ZarrRenderOpts,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
) -> Result<Bytes, ZarrError> {
    let use_wide_f64 = zarr_wide_f64_dtype(sel_var.meta, opts, selection).is_some()
        && matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32);
    let styled_tif = fmt == OutputFormat::RawF32
        && (opts.rescale.is_some()
            || opts.colormap_explicit
            || opts.has_colormap_override
            || opts.has_color_formula);
    let needs_general = opts.has_algorithm
        || opts.has_expression
        || opts.has_color_formula
        || opts.has_colormap_override
        || buffer > 0.0
        || !opts.return_mask;

    if !use_wide_f64 && tile_size == 256 && !needs_general && !styled_tif {
        render_zarr_tile_fast_256(
            gpu,
            stats,
            caches,
            store_url,
            validator,
            store,
            sel_var,
            geo,
            selection,
            tms_id,
            tms_epsg,
            coord,
            dst_crs,
            tile_bounds,
            opts,
            fmt,
        )
        .await
    } else {
        render_zarr_coords_to_bytes(
            gpu,
            stats,
            caches,
            store_url,
            validator,
            store,
            sel_var,
            geo,
            selection,
            dst_crs,
            tile_bounds,
            tms_epsg,
            out_dim,
            out_dim,
            None,
            opts,
            spec,
            fmt,
        )
        .await
    }
}

/// Resolved multiscale Zarr variable target for `POST /zarr/profile`.
pub struct ResolvedProfileTarget<'a> {
    pub store_prefix: String,
    pub meta: &'a ArrayMeta,
    pub x_axis: usize,
    pub y_axis: usize,
    pub geo: Arc<ZarrGeo>,
    pub band_idx: Option<u64>,
}

/// Select the coarsest multiscale Zarr pyramid level that still meets `ds_m` spacing, falling
/// back to the base variable if no pyramid or coarser level applies.
#[allow(clippy::too_many_arguments)]
pub async fn resolve_zarr_profile_target<'a, Z: ZarrStore>(
    caches: &ZarrCaches,
    url: Option<&str>,
    validator: &str,
    store: &Z,
    hierarchy: &'a ZarrHierarchy,
    explicit_group: Option<&str>,
    sel_var: &SelectedVariable<'a>,
    base_geo: Arc<ZarrGeo>,
    base_band: Option<u64>,
    sel: &[String],
    bidx: Option<u64>,
    decode_times: bool,
    temporal_op: Option<&str>,
    trend_unit: Option<&str>,
    threshold_explicit: Option<f64>,
    ds_m: Option<f64>,
) -> ResolvedProfileTarget<'a> {
    let base_w = sel_var.meta.shape[sel_var.dims.x_axis].min(u32::MAX as u64) as u32;
    let base_h = sel_var.meta.shape[sel_var.dims.y_axis].min(u32::MAX as u64) as u32;
    let mut out = ResolvedProfileTarget {
        store_prefix: sel_var.store_prefix.clone(),
        meta: sel_var.meta,
        x_axis: sel_var.dims.x_axis,
        y_axis: sel_var.dims.y_axis,
        geo: base_geo,
        band_idx: base_band,
    };

    if let Some(d) = ds_m
        && d > 0.0
        && let Some(lvl) = crate::profile::select_zarr_profile_level(
            hierarchy,
            explicit_group,
            Some(&sel_var.name),
            &sel_var.store_prefix,
            &out.geo,
            base_w,
            base_h,
            d,
        )
        && let Ok(lvl_var) =
            select_variable(hierarchy, Some(&lvl.group_path), Some(&lvl.variable))
        && let Ok(lvl_group) = hierarchy.group(Some(&lvl.group_path))
        && let Ok(lvl_geo) = caches
            .resolve_geo_cached(
                url,
                validator,
                store,
                &lvl_group,
                Some(&lvl.group_path),
                &lvl_var.name,
                lvl_var.meta,
            )
            .await
    {
        out.store_prefix = lvl_var.store_prefix.clone();
        out.meta = lvl_var.meta;
        out.x_axis = lvl_var.dims.x_axis;
        out.y_axis = lvl_var.dims.y_axis;
        out.geo = lvl_geo;
        if let Ok(sel_res @ ZarrBandSelection::Single(_)) = resolve_zarr_selection(
            store,
            hierarchy,
            &lvl_group,
            &lvl_var,
            sel,
            bidx,
            decode_times,
            temporal_op,
            trend_unit,
            threshold_explicit,
        )
        .await
        {
            out.band_idx = sel_res.single_band_idx();
        }
    }
    out
}

/// Attach computed statistics JSON to a single GeoJSON `Feature` or wrap a bare Geometry.
pub fn wrap_feature_statistics(mut geojson: Value, stats: Value) -> Value {
    if geojson.get("type").and_then(Value::as_str) == Some("Feature") {
        if !geojson.get("properties").is_some_and(Value::is_object) {
            geojson["properties"] = json!({});
        }
        geojson["properties"]["statistics"] = stats;
        geojson
    } else {
        json!({
            "type": "Feature",
            "geometry": geojson,
            "properties": { "statistics": stats },
        })
    }
}

/// Format [`ZarrCacheStats`] as Prometheus exposition lines.
pub fn format_zarr_metrics_prometheus(st: &ZarrCacheStats, out: &mut String) {
    let _ = writeln!(out, "# HELP cogzilla_zarr_stores_opened_total Total Zarr hierarchies opened.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_stores_opened_total counter");
    let _ = writeln!(out, "cogzilla_zarr_stores_opened_total {}", st.stores_opened);
    let _ = writeln!(out, "# HELP cogzilla_zarr_chunks_fetched_total Total Zarr chunks decoded.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_chunks_fetched_total counter");
    let _ = writeln!(out, "cogzilla_zarr_chunks_fetched_total {}", st.chunks_fetched);
    let _ = writeln!(out, "# HELP cogzilla_zarr_chunk_holes_total Unwritten Zarr chunk holes short-circuited.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_chunk_holes_total counter");
    let _ = writeln!(out, "cogzilla_zarr_chunk_holes_total {}", st.chunk_holes);
    let _ = writeln!(out, "# HELP cogzilla_zarr_bytes_decoded_total Resident bytes decoded from Zarr chunks.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_bytes_decoded_total counter");
    let _ = writeln!(out, "cogzilla_zarr_bytes_decoded_total {}", st.bytes_decoded);
    let _ = writeln!(out, "# HELP cogzilla_zarr_cap_refusals_total Zarr requests refused by fan-out or decode caps.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_cap_refusals_total counter");
    let _ = writeln!(out, "cogzilla_zarr_cap_refusals_total {}", st.cap_refusals);
    let _ = writeln!(out, "# HELP cogzilla_zarr_hierarchy_cache_entries Cached Zarr store hierarchies.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_hierarchy_cache_entries gauge");
    let _ = writeln!(out, "cogzilla_zarr_hierarchy_cache_entries {}", st.hierarchy_cache_entries);
    let _ = writeln!(out, "# HELP cogzilla_zarr_remote_chunk_cache_bytes Resident bytes in the Zarr remote chunk cache.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_remote_chunk_cache_bytes gauge");
    let _ = writeln!(out, "cogzilla_zarr_remote_chunk_cache_bytes {}", st.remote_chunk_cache_bytes);
}

/// Format [`ZarrCacheStats`] as JSON for `GET /stats`.
pub fn format_zarr_stats_json(st: &ZarrCacheStats) -> Value {
    json!({
        "stores_opened": st.stores_opened,
        "chunks_fetched": st.chunks_fetched,
        "chunk_holes": st.chunk_holes,
        "bytes_decoded": st.bytes_decoded,
        "cap_refusals": st.cap_refusals,
        "hierarchy_cache_entries": st.hierarchy_cache_entries,
        "remote_chunk_cache_bytes": st.remote_chunk_cache_bytes,
    })
}
