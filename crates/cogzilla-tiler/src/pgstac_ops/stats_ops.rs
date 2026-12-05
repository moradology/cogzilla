//! Feature zonal statistics plane assembly and algorithm post-processing for pgSTAC mosaics.

use std::borrow::Cow;

use cogzilla_kernel::pixel_selection::{Fold, Selection};
use cogzilla_kernel::point_expr::{Kind, Program};
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::CrsModel;
use cogzilla_raster::{SampleType, WorkingMemoryLease, WorkingMemorySite, checked_working_bytes};
use cogzilla_zonal::PolygonMask;
use serde_json::{Value, json};

use crate::array_type::DtypeRule;
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::mosaic::fold::{FoldStep, OpenFold, scene_absent_f64};
use crate::work::resize_lease_checked;

use super::algorithms::BandAlgorithm;
use super::warp_io::{
    ResampledPlanesParams, WarpNearestParams, resampled_planes, resampled_planes_f64, warp_nearest,
    warp_nearest_f64,
};
use super::warp_math::{
    AssetSpec, MAX_HELD_BYTES, PartSize, WarpPath, asset_bands, check_working_bytes,
    fold_within_limits, fold_within_limits_with_score_bands, in_raster_type, in_raster_type_f64,
    part_dims, resize_nearest, warped_grid,
};

/// The most pixels one feature's statistics may read.
pub const MAX_STATS_PIXELS: u64 = 8_388_608;
/// The most values, bands times pixels, the statistics of one feature are worked out over.
pub const MAX_STATS_VALUES: u64 = 4 * MAX_STATS_PIXELS;
/// The finest grid the coverage of a feature is worked out on, per side.
pub const MAX_COVER_SIDE: u64 = 65_536;

/// Inputs for assembling mosaic statistics planes over one feature's bounding box.
#[derive(Debug)]
pub struct StatsPlanesParams<'a> {
    pub assets: &'a [AssetSpec],
    pub asset_as_band: bool,
    pub resampling: ResampleMode,
    pub reproject: ResampleMode,
    pub selection: Option<Selection>,
    pub quality_expr: Option<&'a str>,
    pub size: PartSize,
    pub bbox: [f64; 4],
    pub mercator: bool,
    pub expression: Option<&'a str>,
    pub single: bool,
    pub algorithm: Option<&'a BandAlgorithm>,
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub cover_scale: usize,
}

/// Assembled `f64` planes ready for zonal coverage statistics.
#[derive(Debug)]
pub struct StatsPlanes {
    pub canvas: Vec<Vec<f64>>,
    pub descriptions: Vec<String>,
    pub width: usize,
    pub height: usize,
    pub bounds: [f64; 4],
    pub used: Vec<String>,
    _work_lease: WorkingMemoryLease,
}

/// A feature whose geometry is a GeometryCollection of polygons alone, rewritten as one MultiPolygon.
pub fn polygons_of_collection(feature: &Value) -> Cow<'_, Value> {
    fn gather<'a>(geometry: &'a Value, into: &mut Vec<&'a Value>, depth: usize) -> bool {
        match geometry.get("type").and_then(Value::as_str) {
            Some("Polygon") => {
                into.push(&geometry["coordinates"]);
                true
            }
            Some("MultiPolygon") => geometry["coordinates"].as_array().is_some_and(|polygons| {
                into.extend(polygons);
                true
            }),
            Some("GeometryCollection") if depth < 16 => geometry["geometries"]
                .as_array()
                .is_some_and(|members| members.iter().all(|member| gather(member, into, depth + 1))),
            _ => false,
        }
    }
    let geometry = &feature["geometry"];
    let mut polygons = Vec::new();
    if geometry.get("type").and_then(Value::as_str) == Some("GeometryCollection")
        && gather(geometry, &mut polygons, 0)
        && !polygons.is_empty()
    {
        return Cow::Owned(json!({ "type": "MultiPolygon", "coordinates": polygons }));
    }
    Cow::Borrowed(feature)
}

/// Callback that burns a [`PolygonMask`] onto a `(width, height)` grid over `bounds`.
pub type BurnMaskCountsFn = fn(&PolygonMask, [f64; 4], (usize, usize), bool) -> Result<Vec<u32>, TilerError>;

/// Read, warp, composite, and post-process all scenes for a feature statistics query.
pub async fn compute_feature_stats_planes<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    scenes: Vec<(String, Vec<String>)>,
    mask: &PolygonMask,
    params: &StatsPlanesParams<'_>,
    burn_counts: BurnMaskCountsFn,
) -> Result<Option<StatsPlanes>, TilerError> {
    let assets = params.assets;
    let mercator = params.mercator;
    let mut canvas: Vec<Vec<f64>> = Vec::new();
    let mut canvas_bands = 0usize;
    let mut descriptions: Vec<String> = Vec::new();
    let mut program: Option<Program> = None;
    let mut program_bands = 0;
    let mut whole = false;
    let mut used: Vec<String> = Vec::new();
    let (mut width, mut height, mut bounds) = (0usize, 0usize, params.bbox);
    let mut fold: Option<FoldStep<f64>> = None;
    let mut work_lease = WorkingMemoryLease::inert();
    let mut retained_bytes = 0u64;
    let mut taken = 0usize;
    let scene_count = scenes.len();
    let pad = params.algorithm.map_or(0, BandAlgorithm::buffer);
    let site = WorkingMemorySite::StatisticsPolygonPlanes;

    for (name, hrefs) in scenes {
        let mut cogs = Vec::with_capacity(hrefs.len());
        for href in &hrefs {
            cogs.push(tiler.open_cog(href).await.map(|c| tiler.store.with_nodata(&c, params.nodata))?);
        }
        let mut planes: Vec<Vec<f64>> = Vec::new();
        let mut names: Vec<String> = Vec::new();
        let mut missing = false;
        'assets: for (asset, cog) in assets.iter().zip(&cogs) {
            let crs = tiler.get_or_build_crs(cog)?;
            let grid = warped_grid(&crs, cog, mercator).ok_or_else(|| {
                TilerError::BadRequest(format!("cannot place asset '{}' in WGS84", asset.name))
            })?;
            let own_bounds = grid.align(params.bbox);
            let own = PartSize::Query { max_size: None, width: None, height: None };
            let native = part_dims(own, own_bounds, grid.res);
            let (w, h) = part_dims(params.size, own_bounds, grid.res);
            let (own_bounds, native, w, h) = if pad > 0 {
                let (span_x, span_y) = (own_bounds[2] - own_bounds[0], own_bounds[3] - own_bounds[1]);
                let (grow_x, grow_y) = (pad as f64 * span_x / w as f64, pad as f64 * span_y / h as f64);
                let grown = [own_bounds[0] - grow_x, own_bounds[1] - grow_y, own_bounds[2] + grow_x, own_bounds[3] + grow_y];
                let more = |n: u64, grow: f64, span: f64| n + 2 * (grow / (span / n as f64)).round() as u64;
                (grown, (more(native.0, grow_x, span_x), more(native.1, grow_y, span_y)), w + 2 * pad as u64, h + 2 * pad as u64)
            } else {
                (own_bounds, native, w, h)
            };
            if w * h > MAX_STATS_PIXELS || w.max(h) * params.cover_scale as u64 > MAX_COVER_SIDE {
                return Err(TilerError::BadRequest(format!(
                    "the feature would be read at {w}x{h} pixels with cover_scale {}; pass max_size, or width and height",
                    params.cover_scale
                )));
            }
            let size = (w as usize, h as usize);
            if width == 0 {
                (width, height, bounds) = (size.0, size.1, own_bounds);
            }
            let resample = match crs {
                CrsModel::Geographic if !mercator => params.resampling,
                CrsModel::Epsg3857 if mercator => params.resampling,
                _ => params.reproject,
            };
            let all = usize::from(cog.index.full_res().samples_per_pixel);
            let read_elem = if cog.index.full_res().sample_type.needs_f64() && !params.unscale { 8 } else { 4 };
            let pre_est = checked_working_bytes(&[all, size.0, size.1, read_elem])
                .and_then(|r| r.checked_add(checked_working_bytes(&[planes.len().saturating_add(all), width, height, 8])?))
                .and_then(|s| s.checked_add(retained_bytes));
            resize_lease_checked(&tiler.working_mem, &mut work_lease, site, pre_est)?;
            let path = match &asset.indexes {
                Some(indexes) if asset.expression.is_none() && indexes.len() != all => WarpPath::Blocks,
                _ => WarpPath::Direct,
            };
            let sample_type = cog.index.full_res().sample_type;
            if sample_type.needs_f64() && !params.unscale {
                let read = if resample == ResampleMode::Nearest {
                    warp_nearest_f64(
                        tiler,
                        &WarpNearestParams {
                            cog,
                            crs: &crs,
                            bounds: own_bounds,
                            mercator,
                            size,
                            native,
                            path,
                            unscale: params.unscale,
                            pool: true,
                            only: &[],
                            every_pixel: false,
                            nodata: params.nodata,
                        },
                    )
                    .await
                } else {
                    let every: Vec<u16> = (1..=cog.index.full_res().samples_per_pixel).collect();
                    resampled_planes_f64(
                        tiler,
                        &ResampledPlanesParams {
                            cog,
                            bounds: own_bounds,
                            mercator,
                            size,
                            bands: &every,
                            shape: None,
                            resample,
                            unscale: params.unscale,
                            nodata: params.nodata,
                        },
                    )
                    .await
                    .map(|planes| in_raster_type_f64(planes, sample_type, params.unscale))
                };
                match read {
                    Ok(read) => {
                        let (plan, described) = asset_bands(asset, read.len(), params.asset_as_band)?;
                        let read: Vec<Vec<f64>> =
                            read.into_iter().map(|p| resize_nearest(p, size, (width, height))).collect();
                        planes.extend(plan.planes_f64(&read));
                        names.extend(described);
                    }
                    Err(TilerError::NotFound(_)) => {
                        missing = true;
                        break 'assets;
                    }
                    Err(e) => return Err(e),
                }
                continue;
            }
            let read = if resample == ResampleMode::Nearest {
                warp_nearest(
                    tiler,
                    &WarpNearestParams {
                        cog,
                        crs: &crs,
                        bounds: own_bounds,
                        mercator,
                        size,
                        native,
                        path,
                        unscale: params.unscale,
                        pool: true,
                        only: &[],
                        every_pixel: false,
                        nodata: params.nodata,
                    },
                )
                .await
            } else {
                let every: Vec<u16> = (1..=cog.index.full_res().samples_per_pixel).collect();
                resampled_planes(
                    tiler,
                    &ResampledPlanesParams {
                        cog,
                        bounds: own_bounds,
                        mercator,
                        size,
                        bands: &every,
                        shape: None,
                        resample,
                        unscale: params.unscale,
                        nodata: params.nodata,
                    },
                )
                .await
                .map(|planes| in_raster_type(planes, cog.index.full_res().sample_type, params.unscale))
            };
            match read {
                Ok(read) => {
                    let (plan, described) = asset_bands(asset, read.len(), params.asset_as_band)?;
                    let read: Vec<Vec<f32>> =
                        read.into_iter().map(|p| resize_nearest(p, size, (width, height))).collect();
                    planes.extend(plan.planes(&read));
                    names.extend(described);
                }
                Err(TilerError::NotFound(_)) => {
                    missing = true;
                    break 'assets;
                }
                Err(e) => return Err(e),
            }
        }
        if missing {
            continue;
        }
        let scene_dtype_rule: DtypeRule = cogs
            .iter()
            .map(|c| c.index.full_res().sample_type)
            .collect();
        let scene_whole = !params.unscale
            && assets.iter().all(|a| a.expression.is_none())
            && scene_dtype_rule.is_all_integer();
        let scene_peak = |scenes_taken: usize, n_planes: usize, n_canvas: usize, has_prog: bool| -> Option<u64> {
            let n_px = width.checked_mul(height)?;
            let mut total = checked_working_bytes(&[n_planes, n_px, 8])?;
            if let Some(method) = params.selection {
                total = total
                    .checked_add(Fold::<f64>::working_bytes(method, n_canvas, n_px) as u64)?
                    .checked_add(Fold::<f64>::held_bytes(method, scenes_taken.max(1), n_canvas, n_px) as u64)?;
            } else {
                total = total.checked_add(checked_working_bytes(&[n_canvas, n_px, 8])?)?;
            }
            if has_prog {
                let score_n = usize::from(params.selection.is_some_and(Selection::accepts_quality_expr)) * n_planes;
                total = total.checked_add(checked_working_bytes(&[n_canvas.checked_add(score_n)?, n_px, 8])?)?;
            }
            Some(total)
        };
        if canvas_bands == 0 {
            if let Some(expression) = params.expression {
                let parsed = Program::parse(expression, planes.len()).map_err(TilerError::BadRequest)?;
                program_bands = planes.len();
                descriptions = parsed.describe(&names);
                program = Some(parsed);
            } else {
                descriptions = names;
            }
            let bands = planes.len().max(descriptions.len()) as u64;
            if bands * (width * height) as u64 > MAX_STATS_VALUES {
                return Err(TilerError::BadRequest(format!(
                    "{bands} bands at {width}x{height} pixels are too many to hold; pass max_size, or width and height"
                )));
            }
            canvas_bands = descriptions.len();
            whole = scene_whole;
            if let Some(method) = params.selection {
                if method.by_last_band() && canvas_bands < 2 {
                    return Err(TilerError::BadRequest(
                        "pixel_selection by the last band needs at least two bands".into(),
                    ));
                }
                if Fold::<f64>::held_bytes(method, scene_count, canvas_bands, width * height) > MAX_HELD_BYTES {
                    return Err(TilerError::BadRequest(format!(
                        "{scene_count} items are too many for pixel_selection={} at this size; narrow the search, lower items_limit or pass max_size",
                        method.name()
                    )));
                }
                check_working_bytes(Fold::<f64>::working_bytes(method, canvas_bands, width * height))?;
            }
            resize_lease_checked(
                &tiler.working_mem,
                &mut work_lease,
                site,
                scene_peak(1, planes.len(), canvas_bands, program.is_some()),
            )?;
            if let Some(method) = params.selection {
                let new = if program.is_some() && method.accepts_quality_expr() {
                    fold_within_limits_with_score_bands::<f64>(
                        method,
                        params.quality_expr,
                        scene_count,
                        canvas_bands,
                        program_bands,
                        width * height,
                        false,
                    )?
                } else {
                    fold_within_limits::<f64>(
                        method,
                        params.quality_expr,
                        scene_count,
                        canvas_bands,
                        width * height,
                        false,
                    )?
                };
                let absent = cogs.last().map_or_else(
                    || params.nodata.unwrap_or(0.0),
                    |c| scene_absent_f64(params.nodata, c),
                );
                let first_st = scene_dtype_rule.resolve().unwrap_or(SampleType::Float64);
                fold = Some(FoldStep::Continue(OpenFold::new(
                    new.absent_as(absent),
                    first_st,
                    scene_dtype_rule,
                )));
            } else {
                canvas = vec![vec![f64::NAN; width * height]; canvas_bands];
            }
        } else {
            whole &= scene_whole;
        }
        if program.is_some() && planes.len() != program_bands {
            return Err(TilerError::BadRequest(
                "the items under the feature do not have the same number of bands".into(),
            ));
        }
        if program.is_none() && planes.len() != canvas_bands {
            return Err(TilerError::BadRequest(
                "the items under the feature do not have the same number of bands".into(),
            ));
        }
        taken += 1;
        if taken > 1 && params.selection.is_some() {
            resize_lease_checked(
                &tiler.working_mem,
                &mut work_lease,
                site,
                scene_peak(taken, planes.len(), canvas_bands, program.is_some()),
            )?;
        }
        retained_bytes = if let Some(method) = params.selection {
            (Fold::<f64>::working_bytes(method, canvas_bands, width * height) as u64)
                .saturating_add(Fold::<f64>::held_bytes(method, taken, canvas_bands, width * height) as u64)
        } else {
            checked_working_bytes(&[canvas_bands, width, height, 8]).unwrap_or(u64::MAX)
        };
        let scene_integer = program.as_ref().is_none_or(|p| p.kind() == Kind::Whole) && scene_whole;
        let score_planes_opt: Option<Vec<f64>> =
            if program.is_some() && params.selection.is_some_and(Selection::accepts_quality_expr) {
                Some(
                    planes
                        .iter()
                        .flatten()
                        .map(|v| if v.is_finite() { *v } else { f64::NAN })
                        .collect(),
                )
            } else {
                None
            };
        let bands: Vec<Vec<f64>> = match &program {
            Some(program) => {
                let mut bands = if fold.is_some() {
                    vec![vec![f64::NAN; width * height]; canvas_bands]
                } else {
                    canvas.clone()
                };
                let mut pixel = vec![0f64; planes.len()];
                for i in 0..width * height {
                    if bands.iter().all(|band| !band[i].is_nan()) {
                        continue;
                    }
                    for (value, plane) in pixel.iter_mut().zip(&planes) {
                        *value = plane[i];
                    }
                    for (part, band) in bands.iter_mut().enumerate() {
                        if band[i].is_nan() {
                            let v = program.eval(part, &pixel);
                            if v.is_finite() {
                                band[i] = if params.single {
                                    f64::from(cogzilla_kernel::band_math_nan_to_num(v as f32))
                                } else {
                                    v
                                };
                            }
                        }
                    }
                }
                bands
            }
            None => planes,
        };
        if let Some(FoldStep::Continue(open)) = fold.take() {
            let values = bands
                .iter()
                .flatten()
                .map(|v| if v.is_finite() { *v } else { f64::NAN });
            let step = if let Some(ref score_flat) = score_planes_opt {
                open.push_scene_with_score_planes(values, score_flat, scene_dtype_rule, scene_integer)
            } else {
                open.push_scene(values, scene_dtype_rule, scene_integer)
            };
            let done = step.is_done();
            fold = Some(step);
            used.push(name);
            if done {
                break;
            }
            continue;
        }
        for (band, plane) in canvas.iter_mut().zip(&bands) {
            for (dst, src) in band.iter_mut().zip(plane) {
                if dst.is_nan() && src.is_finite() {
                    *dst = *src;
                }
            }
        }
        used.push(name);
        if canvas.iter().all(|band| band.iter().all(|v| !v.is_nan())) {
            break;
        }
    }
    if canvas_bands == 0 {
        return Ok(None);
    }
    if let Some(selected) = fold.and_then(|s| s.into_closed().into_parts().0.finish()) {
        let bools = program.as_ref().is_some_and(|p| p.kind() == Kind::Bool);
        let cast = |v: f64| if bools && v.is_finite() { f64::from(u8::from(v != 0.0)) } else { v + 0.0 };
        canvas = selected.values.chunks(width * height).map(|band| band.iter().map(|&v| cast(v)).collect()).collect();
        descriptions.truncate(selected.bands);
    } else if canvas.is_empty() {
        canvas = vec![vec![f64::NAN; width * height]; canvas_bands];
    }
    if let Some(algorithm) = params.algorithm {
        let alg_est = checked_working_bytes(&[canvas.len().saturating_add(4), width, height, 8])
            .and_then(|b| {
                let mask_b = if algorithm.looks_around() && pad == 0 {
                    checked_working_bytes(&[width, height, 4])?
                } else {
                    0
                };
                b.checked_add(mask_b)
            });
        resize_lease_checked(&tiler.working_mem, &mut work_lease, site, alg_est)?;
        let whole = whole && (program.is_none() || canvas.iter().flatten().all(|v| v.is_nan() || v.fract() == 0.0));
        let raw_pixel = ((bounds[2] - bounds[0]) / width as f64, (bounds[3] - bounds[1]) / height as f64);
        let alg_pixel = if !mercator {
            let (mx, my) = cogzilla_proj::Ellipsoid::WGS84.meters_per_degree(0.5 * (bounds[1] + bounds[3]));
            (raw_pixel.0 * mx, raw_pixel.1 * my)
        } else if algorithm.uses_ground_meters() {
            let c = cogzilla_proj::mercator_cos_lat(0.5 * (bounds[1] + bounds[3]));
            (raw_pixel.0 * c, raw_pixel.1 * c)
        } else {
            raw_pixel
        };
        if algorithm.looks_around() && pad == 0 {
            let inside = burn_counts(mask, bounds, (width, height), mercator)?;
            for band in &mut canvas {
                for (v, hit) in band.iter_mut().zip(&inside) {
                    if *hit == 0 {
                        *v = f64::NAN;
                    }
                }
            }
        }
        let (bands, described) = algorithm.apply(canvas, whole, width, alg_pixel)?;
        canvas = bands;
        if pad > 0 {
            (width, height) = (width - 2 * pad, height - 2 * pad);
            bounds = [
                bounds[0] + pad as f64 * raw_pixel.0,
                bounds[1] + pad as f64 * raw_pixel.1,
                bounds[2] - pad as f64 * raw_pixel.0,
                bounds[3] - pad as f64 * raw_pixel.1,
            ];
        }
        if !described.is_empty() {
            descriptions = described;
        }
    }

    let reduce_est = checked_working_bytes(&[canvas.len(), width, height, 8])
        .and_then(|c| c.checked_add(checked_working_bytes(&[width, height, 40])?));
    resize_lease_checked(&tiler.working_mem, &mut work_lease, site, reduce_est)?;

    Ok(Some(StatsPlanes {
        canvas,
        descriptions,
        width,
        height,
        bounds,
        used,
        _work_lease: work_lease,
    }))
}

/// Derive `(band_key, description)` pairs for an empty/out-of-bounds pgSTAC feature statistics
/// response, probing a representative scene when one is available so band count, descriptions,
/// and `bidx`/`expression` validation match an intersecting feature on the same collection/search.
pub async fn resolve_empty_stats_descriptions<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    probe_scenes: &[(String, Vec<String>)],
    assets: &[AssetSpec],
    asset_as_band: bool,
    expression: Option<&str>,
    selection: Option<Selection>,
    nodata: Option<f64>,
) -> Result<Vec<(String, String)>, TilerError> {
    let mut descriptions: Option<Vec<String>> = None;
    for (_, hrefs) in probe_scenes {
        let mut names: Vec<String> = Vec::new();
        let mut opened_all = true;
        for (asset, href) in assets.iter().zip(hrefs) {
            let Ok(cog) = tiler
                .open_cog(href)
                .await
                .map(|c| tiler.store.with_nodata(&c, nodata))
            else {
                opened_all = false;
                break;
            };
            let bands = usize::from(cog.index.full_res().samples_per_pixel);
            let (_, described) = asset_bands(asset, bands, asset_as_band)?;
            names.extend(described);
        }
        if !opened_all {
            continue;
        }
        let mut descs = if let Some(expr) = expression {
            let parsed = Program::parse(expr, names.len()).map_err(TilerError::BadRequest)?;
            parsed.describe(&names)
        } else {
            names
        };
        if let Some(method) = selection {
            if method.by_last_band() {
                if descs.len() < 2 {
                    return Err(TilerError::BadRequest(
                        "pixel_selection by the last band needs at least two bands".into(),
                    ));
                }
                descs.truncate(descs.len() - 1);
            } else if method == Selection::Count {
                descs = vec!["count".to_string()];
            }
        }
        descriptions = Some(descs);
        break;
    }

    let descs = descriptions.unwrap_or_else(|| {
        if selection == Some(Selection::Count) {
            return vec!["count".to_string()];
        }
        if let Some(expr) = expression {
            let parts: Vec<String> = expr
                .split(';')
                .map(str::trim)
                .filter(|p| !p.is_empty())
                .map(str::to_string)
                .collect();
            return if parts.is_empty() {
                vec!["b1".to_string()]
            } else {
                parts
            };
        }
        let mut names = Vec::new();
        for asset in assets {
            if let Some(expr) = &asset.expression {
                let parts: Vec<String> = expr
                    .split(';')
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                    .map(|p| format!("{}_{p}", asset.name))
                    .collect();
                if parts.is_empty() {
                    names.push(asset.name.clone());
                } else {
                    names.extend(parts);
                }
            } else if let Some(idxs) = &asset.indexes {
                for &i in idxs {
                    if asset_as_band && idxs.len() == 1 {
                        names.push(asset.name.clone());
                    } else {
                        names.push(format!("{}_b{i}", asset.name));
                    }
                }
            } else if asset_as_band {
                names.push(asset.name.clone());
            } else {
                names.push(format!("{}_b1", asset.name));
            }
        }
        if names.is_empty() {
            names.push("b1".to_string());
        }
        names
    });

    Ok(descs
        .into_iter()
        .enumerate()
        .map(|(i, desc)| (format!("b{}", i + 1), desc))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::fixture::GeoTiffBuilder;

    #[tokio::test]
    async fn resolve_empty_stats_descriptions_probes_bands_and_falls_back() {
        let dir = std::env::temp_dir().join(format!(
            "cogzilla_pgstac_empty_stats_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cog_path = dir.join("rgb.tif");
        let bytes = GeoTiffBuilder::new(16, 16)
            .bounds([0.0, 0.0, 1.0, 1.0])
            .build_typed_f64_fn(SampleType::Uint8, 3, |_, _, _| 10.0);
        std::fs::write(&cog_path, bytes).unwrap();

        let store = cogzilla_io::CogStore::new(1024 * 1024);
        let tiler = TilerContext::new(store, 1024 * 1024);
        let asset = AssetSpec {
            name: "visual".into(),
            indexes: None,
            expression: None,
        };
        let probe = vec![("item-1".into(), vec![cog_path.to_string_lossy().into_owned()])];

        // Probing a 3-band COG yields all 3 bands matching an intersecting feature.
        let probed = resolve_empty_stats_descriptions(
            &tiler,
            &probe,
            std::slice::from_ref(&asset),
            false,
            None,
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            probed,
            vec![
                ("b1".into(), "visual_b1".into()),
                ("b2".into(), "visual_b2".into()),
                ("b3".into(), "visual_b3".into()),
            ]
        );

        // Bad bidx against a probed COG is rejected with BadRequest.
        let bad_asset = AssetSpec {
            name: "visual".into(),
            indexes: Some(vec![99]),
            expression: None,
        };
        let err = resolve_empty_stats_descriptions(
            &tiler,
            &probe,
            &[bad_asset],
            false,
            None,
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "expected BadRequest, got {err:?}");

        // Empty search (no probe scenes) falls back cleanly to 1 band per requested asset.
        let fallback = resolve_empty_stats_descriptions(
            &tiler,
            &[],
            &[asset],
            false,
            None,
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(fallback, vec![("b1".into(), "visual_b1".into())]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn stats_planes_quality_expr_raw_bands_and_mixed_dtype_mean() {
        use cogzilla_io::MemoryByteStore;

        let make_cog = |bands: usize, kind: SampleType, vals: &[f64]| -> Vec<u8> {
            GeoTiffBuilder::new(4, 4)
                .bounds([0.0, 0.0, 1.0, 1.0])
                .build_typed_f64_fn(kind, bands, |b, _, _| vals[b])
        };

        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        store.insert("mem://stats_qe_a.tif", make_cog(2, SampleType::Float32, &[20.0, 90.0]));
        store.insert("mem://stats_qe_b.tif", make_cog(2, SampleType::Float32, &[80.0, 10.0]));
        store.insert("mem://stats_u16.tif", make_cog(1, SampleType::Uint16, &[2.0]));
        store.insert("mem://stats_f32.tif", make_cog(1, SampleType::Float32, &[1.5]));
        store.insert("mem://stats_f16.tif", make_cog(1, SampleType::Float16, &[1.5]));
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);

        let (poly, _) = PolygonMask::from_geojson(&json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
        }))
        .unwrap();
        let asset = AssetSpec { name: "data".into(), indexes: None, expression: None };
        let dummy_burn: BurnMaskCountsFn = |_, _, (w, h), _| Ok(vec![1u32; w * h]);

        // 1. quality_expr scores raw pre-expression bands (20/80 parity).
        let qe_scenes = vec![
            ("a".into(), vec!["mem://stats_qe_a.tif".into()]),
            ("b".into(), vec!["mem://stats_qe_b.tif".into()]),
        ];
        for (sel, expected) in [
            (Selection::QualityHigh, 20.0f64),
            (Selection::QualityLow, 80.0f64),
        ] {
            let params = StatsPlanesParams {
                assets: std::slice::from_ref(&asset),
                asset_as_band: false,
                resampling: ResampleMode::Nearest,
                reproject: ResampleMode::Nearest,
                selection: Some(sel),
                quality_expr: Some("b2"),
                size: PartSize::Query { max_size: None, width: Some(4), height: Some(4) },
                bbox,
                mercator: false,
                expression: Some("b1"),
                single: false,
                algorithm: None,
                unscale: false,
                nodata: None,
                cover_scale: 1,
            };
            let res = compute_feature_stats_planes(&tiler, qe_scenes.clone(), &poly, &params, dummy_burn)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(res.canvas.len(), 1);
            assert!(
                res.canvas[0].iter().all(|&v| (v - expected).abs() < 1e-4),
                "selection={sel:?}: expected {expected}, got {:?}",
                &res.canvas[0][..4]
            );
        }

        // 2. Order-independent mixed-type Mean ([Uint16, Float32], [Float32, Uint16], and [Uint16, Float16]) -> 1.75.
        for scenes in [
            vec![
                ("u16".into(), vec!["mem://stats_u16.tif".into()]),
                ("f32".into(), vec!["mem://stats_f32.tif".into()]),
            ],
            vec![
                ("f32".into(), vec!["mem://stats_f32.tif".into()]),
                ("u16".into(), vec!["mem://stats_u16.tif".into()]),
            ],
            vec![
                ("u16".into(), vec!["mem://stats_u16.tif".into()]),
                ("f16".into(), vec!["mem://stats_f16.tif".into()]),
            ],
        ] {
            let params = StatsPlanesParams {
                assets: std::slice::from_ref(&asset),
                asset_as_band: false,
                resampling: ResampleMode::Nearest,
                reproject: ResampleMode::Nearest,
                selection: Some(Selection::Mean),
                quality_expr: None,
                size: PartSize::Query { max_size: None, width: Some(4), height: Some(4) },
                bbox,
                mercator: false,
                expression: None,
                single: false,
                algorithm: None,
                unscale: false,
                nodata: None,
                cover_scale: 1,
            };
            let res = compute_feature_stats_planes(&tiler, scenes.clone(), &poly, &params, dummy_burn)
                .await
                .unwrap()
                .unwrap();
            assert!(
                res.canvas[0].iter().all(|&v| (v - 1.75).abs() < 1e-4),
                "scenes={scenes:?}: expected 1.75, got {:?}",
                &res.canvas[0][..4]
            );
        }
    }

    #[tokio::test]
    async fn stats_planes_enforces_working_mem_too_large_busy_and_median_growth_1904() {
        use std::sync::Arc;
        use cogzilla_io::MemoryByteStore;
        use cogzilla_raster::{WorkError, WorkingMemoryBudget};

        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        let mut scenes = Vec::new();
        for i in 0..8usize {
            let url = format!("mem://pg_wm_{i}.tif");
            store.insert(
                url.clone(),
                GeoTiffBuilder::new(8, 8)
                    .bounds(bbox)
                    .build_typed_f64_fn(SampleType::Float32, 1, |_, _, _| (i + 1) as f64),
            );
            scenes.push((format!("s{i}"), vec![url]));
        }
        let (poly, _) = PolygonMask::from_geojson(&json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
        }))
        .unwrap();
        let asset = AssetSpec { name: "data".into(), indexes: None, expression: None };
        let dummy_burn: BurnMaskCountsFn = |_, _, (w, h), _| Ok(vec![1u32; w * h]);
        let make_params = |selection| StatsPlanesParams {
            assets: std::slice::from_ref(&asset),
            asset_as_band: false,
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            selection,
            quality_expr: None,
            // 512x512 f64 plane = 2 MiB; final reduce_est = 2 + 10 = 12 MiB.
            size: PartSize::Query { max_size: None, width: Some(512), height: Some(512) },
            bbox,
            mercator: false,
            expression: None,
            single: false,
            algorithm: None,
            unscale: false,
            nodata: None,
            cover_scale: 1,
        };

        // 1. Oversized (10 MiB budget < 12 MiB final reduce_est) -> WorkError::TooLarge, lease released.
        let tight = Arc::new(WorkingMemoryBudget::new(10 * 1024 * 1024));
        let t1 = TilerContext::new(store.clone(), 4 * 1024 * 1024).with_working_mem(Arc::clone(&tight));
        let err = compute_feature_stats_planes(&t1, scenes[..1].to_vec(), &poly, &make_params(None), dummy_burn)
            .await
            .unwrap_err();
        assert!(matches!(err, TilerError::Work(WorkError::TooLarge { .. })), "got {err:?}");
        assert_eq!(tight.snapshot().live_bytes, 0);

        // 2. Contended (20 MiB budget with 10 MiB held -> 10 MiB free < 12 MiB) -> WorkError::Busy.
        let shared = Arc::new(WorkingMemoryBudget::new(20 * 1024 * 1024));
        let t2 = TilerContext::new(store.clone(), 4 * 1024 * 1024).with_working_mem(Arc::clone(&shared));
        let held = shared.try_acquire(10 * 1024 * 1024).unwrap();
        let err_busy = compute_feature_stats_planes(&t2, scenes[..1].to_vec(), &poly, &make_params(None), dummy_burn)
            .await
            .unwrap_err();
        assert!(matches!(err_busy, TilerError::Work(WorkError::Busy { .. })), "got {err_busy:?}");
        drop(held);
        assert_eq!(shared.snapshot().live_bytes, 0);

        // 3. Median growth across 8 scenes (scene 2 + held 16 = 18 MiB) exceeds 14 MiB
        //    budget that fits 1 scene (12 MiB), while 24 MiB budget succeeds and holds lease until drop.
        let mid = Arc::new(WorkingMemoryBudget::new(14 * 1024 * 1024));
        let t_mid = TilerContext::new(store.clone(), 4 * 1024 * 1024).with_working_mem(Arc::clone(&mid));
        let one = compute_feature_stats_planes(&t_mid, scenes[..1].to_vec(), &poly, &make_params(Some(Selection::Median)), dummy_burn)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(mid.snapshot().live_bytes, 12 * 1024 * 1024);
        drop(one);
        assert_eq!(mid.snapshot().live_bytes, 0);

        let err_grow = compute_feature_stats_planes(&t_mid, scenes.clone(), &poly, &make_params(Some(Selection::Median)), dummy_burn)
            .await
            .unwrap_err();
        assert!(matches!(err_grow, TilerError::Work(WorkError::TooLarge { .. })), "got {err_grow:?}");
        assert_eq!(mid.snapshot().live_bytes, 0);

        let big = Arc::new(WorkingMemoryBudget::new(24 * 1024 * 1024));
        let t_big = TilerContext::new(store, 4 * 1024 * 1024).with_working_mem(Arc::clone(&big));
        let all = compute_feature_stats_planes(&t_big, scenes, &poly, &make_params(Some(Selection::Median)), dummy_burn)
            .await
            .unwrap()
            .unwrap();
        assert!((all.canvas[0][0] - 4.5).abs() < 1e-6);
        assert_eq!(big.snapshot().live_bytes, 12 * 1024 * 1024);
        drop(all);
        assert_eq!(big.snapshot().live_bytes, 0);
    }

    #[tokio::test]
    async fn stats_planes_first_early_exit_and_last_asset_absent_as_1902() {
        use cogzilla_io::MemoryByteStore;

        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        store.insert(
            "mem://s_front.tif".to_string(),
            GeoTiffBuilder::new(4, 4)
                .bounds(bbox)
                .build_typed_f64_fn(SampleType::Float32, 1, |_, _, _| 11.0),
        );
        store.insert(
            "mem://sa_data.tif".to_string(),
            GeoTiffBuilder::new(4, 4)
                .bounds(bbox)
                .nodata(Some(0.0))
                .build_typed_f64_fn(SampleType::Float32, 1, |_, _, _| 100.0),
        );
        store.insert(
            "mem://sa_qual.tif".to_string(),
            GeoTiffBuilder::new(4, 4)
                .bounds(bbox)
                .nodata(Some(-9999.0))
                .build_typed_f64_fn(SampleType::Float32, 1, |_, _, _| -9999.0),
        );
        store.insert(
            "mem://sb_data.tif".to_string(),
            GeoTiffBuilder::new(4, 4)
                .bounds(bbox)
                .nodata(Some(0.0))
                .build_typed_f64_fn(SampleType::Float32, 1, |_, _, _| 42.0),
        );
        store.insert(
            "mem://sb_qual.tif".to_string(),
            GeoTiffBuilder::new(4, 4)
                .bounds(bbox)
                .nodata(Some(-9999.0))
                .build_typed_f64_fn(SampleType::Float32, 1, |_, _, _| -5.0),
        );
        let tiler = TilerContext::new(store, 0);
        let (poly, _) = PolygonMask::from_geojson(&json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
        }))
        .unwrap();
        let dummy_burn: BurnMaskCountsFn = |_, _, (w, h), _| Ok(vec![1u32; w * h]);

        // 1. Explicit Selection::First breaks before opening missing rear scene.
        let one_asset = [AssetSpec { name: "data".into(), indexes: None, expression: None }];
        let res = compute_feature_stats_planes(
            &tiler,
            vec![
                ("s0".into(), vec!["mem://s_front.tif".into()]),
                ("s1".into(), vec!["mem://never_opened_rear.tif".into()]),
            ],
            &poly,
            &StatsPlanesParams {
                assets: &one_asset,
                asset_as_band: false,
                resampling: ResampleMode::Nearest,
                reproject: ResampleMode::Nearest,
                selection: Some(Selection::First),
                quality_expr: None,
                size: PartSize::Query { max_size: None, width: Some(4), height: Some(4) },
                bbox,
                mercator: false,
                expression: None,
                single: false,
                algorithm: None,
                unscale: false,
                nodata: None,
                cover_scale: 1,
            },
            dummy_burn,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(res.used, vec!["s0"]);
        assert!(res.canvas[0].iter().all(|&v| (v - 11.0).abs() < 1e-4));

        // 2. LastBandHigh seeds absent_as from trailing quality asset nodata (-9999 < -5 -> 42.0 wins).
        let two_assets = [
            AssetSpec { name: "data".into(), indexes: None, expression: None },
            AssetSpec { name: "qual".into(), indexes: None, expression: None },
        ];
        let res_abs = compute_feature_stats_planes(
            &tiler,
            vec![
                ("a".into(), vec!["mem://sa_data.tif".into(), "mem://sa_qual.tif".into()]),
                ("b".into(), vec!["mem://sb_data.tif".into(), "mem://sb_qual.tif".into()]),
            ],
            &poly,
            &StatsPlanesParams {
                assets: &two_assets,
                asset_as_band: false,
                resampling: ResampleMode::Nearest,
                reproject: ResampleMode::Nearest,
                selection: Some(Selection::LastBandHigh),
                quality_expr: None,
                size: PartSize::Query { max_size: None, width: Some(4), height: Some(4) },
                bbox,
                mercator: false,
                expression: None,
                single: false,
                algorithm: None,
                unscale: false,
                nodata: None,
                cover_scale: 1,
            },
            dummy_burn,
        )
        .await
        .unwrap()
        .unwrap();
        assert!(res_abs.canvas[0].iter().all(|&v| (v - 42.0).abs() < 1e-4), "got {:?}", &res_abs.canvas[0][..4]);
    }
}
