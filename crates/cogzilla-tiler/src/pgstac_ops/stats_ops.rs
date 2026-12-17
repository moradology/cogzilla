//! Feature zonal statistics plane assembly and algorithm post-processing for pgSTAC mosaics.
//!
//! Polygon statistics select binary or sub-cell coverage via [`crate::CoverageModel::for_pgstac`].

use std::borrow::Cow;
use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_kernel::pixel_selection::{Fold, Selection};
use cogzilla_kernel::point_expr::{Kind, NumexprProgram as Program};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_rt::{WorkingMemoryLease, WorkingMemorySite, checked_working_bytes};
use cogzilla_zonal::PolygonMask;
use serde_json::{Value, json};

use crate::array_type::DtypeRule;
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::mosaic::fold::{FoldStep, OpenFold, scene_absent_f64};
use crate::work::{CANCEL_BLOCK_PIXELS, resize_lease_checked};

use super::algorithms::BandAlgorithm;
use super::warp_io::{
    PlaneFloat, ResampledPlanesParams, WarpNearestParams, resampled_planes_typed,
    warp_nearest_typed,
};
use super::warp_math::{
    AssetSpec, FoldMemory, MAX_HELD_BYTES, PartSize, WarpPath, asset_bands, check_working_bytes,
    create_fold, part_dims, resize_nearest, warped_grid,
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
            Some("GeometryCollection") if depth < 16 => {
                geometry["geometries"].as_array().is_some_and(|members| {
                    members.iter().all(|member| gather(member, into, depth + 1))
                })
            }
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
pub type BurnMaskCountsFn =
    fn(&PolygonMask, [f64; 4], (usize, usize), bool) -> Result<Vec<u32>, TilerError>;

struct StatsMeta {
    input_bands: usize,
    descriptions: Vec<String>,
    program: Option<Program>,
    whole: bool,
}

enum StatsAccum {
    AwaitingCompleteScene,
    FillingCanvas {
        meta: StatsMeta,
        canvas: Vec<Vec<f64>>,
    },
    Folding {
        meta: StatsMeta,
        method: Selection,
        step: FoldStep<f64>,
        taken: usize,
    },
}

fn eval_program_into(
    program: &Program,
    planes: &[Vec<f64>],
    dst: &mut [Vec<f64>],
    single: bool,
    probe: &cogzilla_rt::work::CancelProbe,
) -> Result<(), TilerError> {
    let inputs = crate::shims::shared_point_inputs(program);
    let mut pixel = vec![0f64; planes.len()];
    let n_px = dst.first().map_or(0, Vec::len);
    for start in (0..n_px).step_by(CANCEL_BLOCK_PIXELS) {
        probe.check()?;
        for i in start..(start + CANCEL_BLOCK_PIXELS).min(n_px) {
            if dst.iter().all(|band| !band[i].is_nan()) {
                continue;
            }
            for (value, plane) in pixel.iter_mut().zip(planes) {
                *value = plane[i];
            }
            if inputs.iter().any(|&i| !pixel[i].is_finite()) {
                continue;
            }
            for (part, band) in dst.iter_mut().enumerate() {
                if band[i].is_nan() {
                    let v = crate::shims::point_eval(program, part, &pixel);
                    if v.is_finite() {
                        band[i] = if single {
                            f64::from(cogzilla_kernel::band_math_nan_to_num(v as f32))
                        } else {
                            v
                        };
                    }
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn read_stats_asset_planes<T: PlaneFloat, S: CogBlockStore>(
    tiler: &TilerContext<S>,
    work_lease_bytes: u64,
    cog: &Arc<OpenedCog>,
    crs: &CrsModel,
    own_bounds: [f64; 4],
    mercator: bool,
    size: (usize, usize),
    dst_size: (usize, usize),
    native: (u64, u64),
    path: WarpPath,
    resample: ResampleMode,
    asset: &AssetSpec,
    params: &StatsPlanesParams<'_>,
) -> Result<Option<(Vec<Vec<f64>>, Vec<String>)>, TilerError> {
    let sample_type = cog.index.full_res().sample_type;
    let read = if resample == ResampleMode::Nearest {
        warp_nearest_typed::<T, S>(
            tiler,
            work_lease_bytes,
            &WarpNearestParams {
                cog,
                crs,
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
        resampled_planes_typed::<T, S>(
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
        .map(|planes| T::in_raster_type(planes, sample_type, params.unscale))
    };
    match read {
        Ok(read) => {
            let (plan, described) = asset_bands(asset, read.len(), params.asset_as_band)?;
            let read: Vec<Vec<T>> = read
                .into_iter()
                .map(|p| resize_nearest(p, size, dst_size))
                .collect();
            Ok(Some((plan.planes_typed(&read), described)))
        }
        Err(TilerError::NotFound(_) | TilerError::OutOfBounds(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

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
    let mut accum = StatsAccum::AwaitingCompleteScene;
    let mut used: Vec<String> = Vec::new();
    let (mut width, mut height, mut bounds) = (0usize, 0usize, params.bbox);
    let mut work_lease = WorkingMemoryLease::inert();
    let mut retained_bytes = 0u64;
    let scene_count = scenes.len();
    let pad = params.algorithm.map_or(0, BandAlgorithm::buffer);
    let site = WorkingMemorySite::StatisticsPolygonPlanes;

    let probe = crate::work::current_cancel_probe();
    for (name, hrefs) in scenes {
        probe.check()?;
        let mut cogs = Vec::with_capacity(hrefs.len());
        for href in &hrefs {
            cogs.push(
                tiler
                    .open_cog(href)
                    .await
                    .map(|c| tiler.with_nodata(&c, params.nodata))?,
            );
        }
        let mut planes: Vec<Vec<f64>> = Vec::new();
        let mut names: Vec<String> = Vec::new();
        let mut missing = false;
        'assets: for (asset, cog) in assets.iter().zip(&cogs) {
            probe.check()?;
            let crs = tiler.get_or_build_crs(cog)?;
            let grid = warped_grid(&crs, cog, mercator).ok_or_else(|| {
                TilerError::BadRequest(format!("cannot place asset '{}' in WGS84", asset.name))
            })?;
            let own_bounds = grid.align(params.bbox);
            let own = PartSize::Query {
                max_size: None,
                width: None,
                height: None,
            };
            let native = part_dims(own, own_bounds, grid.res);
            let (w, h) = part_dims(params.size, own_bounds, grid.res);
            let (own_bounds, native, w, h) = if pad > 0 {
                let (span_x, span_y) =
                    (own_bounds[2] - own_bounds[0], own_bounds[3] - own_bounds[1]);
                let (grow_x, grow_y) = (
                    pad as f64 * span_x / w as f64,
                    pad as f64 * span_y / h as f64,
                );
                let grown = [
                    own_bounds[0] - grow_x,
                    own_bounds[1] - grow_y,
                    own_bounds[2] + grow_x,
                    own_bounds[3] + grow_y,
                ];
                let more = |n: u64, grow: f64, span: f64| {
                    n + 2 * (grow / (span / n as f64)).round() as u64
                };
                (
                    grown,
                    (
                        more(native.0, grow_x, span_x),
                        more(native.1, grow_y, span_y),
                    ),
                    w + 2 * pad as u64,
                    h + 2 * pad as u64,
                )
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
                CrsModel::WGS84 if !mercator => params.resampling,
                CrsModel::WEB_MERCATOR if mercator => params.resampling,
                _ => params.reproject,
            };
            let all = usize::from(cog.index.full_res().samples_per_pixel);
            let read_elem = if cog.index.full_res().sample_type.needs_f64() && !params.unscale {
                8
            } else {
                4
            };
            let pre_est = checked_working_bytes(&[all, size.0, size.1, read_elem])
                .and_then(|r| {
                    r.checked_add(checked_working_bytes(&[
                        planes.len().saturating_add(all),
                        width,
                        height,
                        8,
                    ])?)
                })
                .and_then(|s| s.checked_add(retained_bytes));
            resize_lease_checked(&tiler.working_mem, &mut work_lease, site, pre_est)?;
            let path = match &asset.indexes {
                Some(indexes) if asset.expression.is_none() && indexes.len() != all => {
                    WarpPath::Blocks
                }
                _ => WarpPath::Direct,
            };
            let loaded = if cog.index.full_res().sample_type.needs_f64() && !params.unscale {
                read_stats_asset_planes::<f64, S>(
                    tiler,
                    work_lease.bytes(),
                    cog,
                    &crs,
                    own_bounds,
                    mercator,
                    size,
                    (width, height),
                    native,
                    path,
                    resample,
                    asset,
                    params,
                )
                .await?
            } else {
                read_stats_asset_planes::<f32, S>(
                    tiler,
                    work_lease.bytes(),
                    cog,
                    &crs,
                    own_bounds,
                    mercator,
                    size,
                    (width, height),
                    native,
                    path,
                    resample,
                    asset,
                    params,
                )
                .await?
            };
            match loaded {
                Some((asset_planes, described)) => {
                    planes.extend(asset_planes);
                    names.extend(described);
                }
                None => {
                    missing = true;
                    break 'assets;
                }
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
        let scene_peak = |scenes_taken: usize,
                          n_planes: usize,
                          n_canvas: usize,
                          has_prog: bool|
         -> Option<u64> {
            let n_px = width.checked_mul(height)?;
            let mut total = checked_working_bytes(&[n_planes, n_px, 8])?;
            if let Some(method) = params.selection {
                total = total
                    .checked_add(Fold::<f64>::working_bytes(method, n_canvas, n_px) as u64)?
                    .checked_add(Fold::<f64>::held_bytes(
                        method,
                        scenes_taken.max(1),
                        n_canvas,
                        n_px,
                    ) as u64)?;
            } else {
                total = total.checked_add(checked_working_bytes(&[n_canvas, n_px, 8])?)?;
            }
            if has_prog && let Some(method) = params.selection {
                let score_n = usize::from(method.accepts_quality_expr()) * n_planes;
                total = total.checked_add(checked_working_bytes(&[
                    n_canvas.checked_add(score_n)?,
                    n_px,
                    8,
                ])?)?;
            }
            Some(total)
        };
        if planes.is_empty() {
            continue;
        }
        if matches!(accum, StatsAccum::AwaitingCompleteScene) {
            let input_bands = planes.len();
            let (program, descriptions) = match params.expression {
                Some(expression) => {
                    let parsed = Program::compile(expression, input_bands)
                        .map_err(|e| TilerError::BadRequest(e.to_string()))?;
                    let described = cogzilla_kernel::point_expr::describe(&parsed, &names);
                    (Some(parsed), described)
                }
                None => (None, names),
            };
            let canvas_bands = descriptions.len();
            let bands = input_bands.max(canvas_bands) as u64;
            if bands * (width * height) as u64 > MAX_STATS_VALUES {
                return Err(TilerError::BadRequest(format!(
                    "{bands} bands at {width}x{height} pixels are too many to hold; pass max_size, or width and height"
                )));
            }
            if let Some(method) = params.selection {
                if method.by_last_band() && canvas_bands < 2 {
                    return Err(TilerError::BadRequest(
                        "pixel_selection by the last band needs at least two bands".into(),
                    ));
                }
                if Fold::<f64>::held_bytes(method, scene_count, canvas_bands, width * height)
                    > MAX_HELD_BYTES
                {
                    return Err(TilerError::BadRequest(format!(
                        "{scene_count} items are too many for pixel_selection={} at this size; narrow the search, lower items_limit or pass max_size",
                        method.name()
                    )));
                }
                if !tiler.working_mem_configured {
                    check_working_bytes(Fold::<f64>::working_bytes(
                        method,
                        canvas_bands,
                        width * height,
                    ))?;
                }
            }
            resize_lease_checked(
                &tiler.working_mem,
                &mut work_lease,
                site,
                scene_peak(1, input_bands, canvas_bands, program.is_some()),
            )?;
            let meta = StatsMeta {
                input_bands,
                descriptions,
                program,
                whole: scene_whole,
            };
            accum = if let Some(method) = params.selection {
                let score_bands = if meta.program.is_some() && method.accepts_quality_expr() {
                    input_bands
                } else {
                    canvas_bands
                };
                let new = create_fold::<f64>(
                    method,
                    params.quality_expr,
                    scene_count,
                    canvas_bands,
                    score_bands,
                    width * height,
                    false,
                    &mut FoldMemory::Prepaid,
                )?;
                let absent = cogs.last().map_or_else(
                    || params.nodata.unwrap_or(0.0),
                    |c| scene_absent_f64(params.nodata, c),
                );
                let first_st = scene_dtype_rule.resolve().unwrap_or(SampleType::Float64);
                StatsAccum::Folding {
                    meta,
                    method,
                    step: FoldStep::Continue(OpenFold::new(
                        new.absent_as(absent),
                        first_st,
                        scene_dtype_rule,
                    )),
                    taken: 0,
                }
            } else {
                StatsAccum::FillingCanvas {
                    meta,
                    canvas: vec![vec![f64::NAN; width * height]; canvas_bands],
                }
            };
        } else {
            let (StatsAccum::FillingCanvas { meta, .. } | StatsAccum::Folding { meta, .. }) =
                &mut accum
            else {
                unreachable!();
            };
            if planes.len() != meta.input_bands {
                return Err(TilerError::BadRequest(
                    "the items under the feature do not have the same number of bands".into(),
                ));
            }
            meta.whole &= scene_whole;
        }
        let done;
        probe.check()?;
        accum = match accum {
            StatsAccum::AwaitingCompleteScene => unreachable!(),
            StatsAccum::FillingCanvas { meta, mut canvas } => {
                retained_bytes =
                    checked_working_bytes(&[canvas.len(), width, height, 8]).unwrap_or(u64::MAX);
                if let Some(ref program) = meta.program {
                    eval_program_into(program, &planes, &mut canvas, params.single, &probe)?;
                } else {
                    for (band, plane) in canvas.iter_mut().zip(&planes) {
                        for (dst, src) in band.iter_mut().zip(plane) {
                            if dst.is_nan() && src.is_finite() {
                                *dst = *src;
                            }
                        }
                    }
                }
                done = canvas.iter().all(|band| band.iter().all(|v| !v.is_nan()));
                StatsAccum::FillingCanvas { meta, canvas }
            }
            StatsAccum::Folding {
                meta,
                method,
                step,
                mut taken,
            } => {
                let canvas_bands = meta.descriptions.len();
                taken += 1;
                if taken > 1 {
                    resize_lease_checked(
                        &tiler.working_mem,
                        &mut work_lease,
                        site,
                        scene_peak(taken, planes.len(), canvas_bands, meta.program.is_some()),
                    )?;
                }
                retained_bytes = (Fold::<f64>::working_bytes(method, canvas_bands, width * height)
                    as u64)
                    .saturating_add(Fold::<f64>::held_bytes(
                        method,
                        taken,
                        canvas_bands,
                        width * height,
                    ) as u64);
                let scene_integer = meta
                    .program
                    .as_ref()
                    .is_none_or(|p| p.kind() == Kind::Whole)
                    && scene_whole;
                let score_planes_opt = (meta.program.is_some() && method.accepts_quality_expr())
                    .then(|| {
                        planes
                            .iter()
                            .flatten()
                            .map(|v| if v.is_finite() { *v } else { f64::NAN })
                            .collect::<Vec<f64>>()
                    });
                let bands = match &meta.program {
                    Some(program) => {
                        let mut bands = vec![vec![f64::NAN; width * height]; canvas_bands];
                        eval_program_into(program, &planes, &mut bands, params.single, &probe)?;
                        bands
                    }
                    None => planes,
                };
                let step = match step {
                    FoldStep::Continue(open) => {
                        let values = bands
                            .iter()
                            .flatten()
                            .map(|v| if v.is_finite() { *v } else { f64::NAN });
                        if let Some(ref score_flat) = score_planes_opt {
                            open.push_scene_with_score_planes(
                                values,
                                score_flat,
                                scene_dtype_rule,
                                scene_integer,
                            )
                        } else {
                            open.push_scene(values, scene_dtype_rule, scene_integer)
                        }
                    }
                    done_step @ FoldStep::Done(_) => done_step,
                };
                done = step.is_done();
                StatsAccum::Folding {
                    meta,
                    method,
                    step,
                    taken,
                }
            }
        };
        used.push(name);
        if done {
            break;
        }
    }
    let (mut canvas, mut descriptions, program, whole) = match accum {
        StatsAccum::AwaitingCompleteScene => return Ok(None),
        StatsAccum::FillingCanvas { meta, canvas } => {
            (canvas, meta.descriptions, meta.program, meta.whole)
        }
        StatsAccum::Folding { mut meta, step, .. } => {
            let canvas = if let Some((selected, _, _)) = step.into_closed().finish_cpu() {
                let bools = meta
                    .program
                    .as_ref()
                    .is_some_and(|p| p.kind() == Kind::Bool);
                let cast = |v: f64| {
                    if bools && v.is_finite() {
                        f64::from(u8::from(v != 0.0))
                    } else {
                        v + 0.0
                    }
                };
                meta.descriptions.truncate(selected.bands);
                selected
                    .values
                    .chunks(width * height)
                    .map(|band| band.iter().map(|&v| cast(v)).collect())
                    .collect()
            } else {
                vec![vec![f64::NAN; width * height]; meta.descriptions.len()]
            };
            (canvas, meta.descriptions, meta.program, meta.whole)
        }
    };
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
        let whole = whole
            && (program.is_none()
                || canvas
                    .iter()
                    .flatten()
                    .all(|v| v.is_nan() || v.fract() == 0.0));
        let raw_pixel = (
            (bounds[2] - bounds[0]) / width as f64,
            (bounds[3] - bounds[1]) / height as f64,
        );
        let alg_pixel = if !mercator {
            let (mx, my) =
                cogzilla_proj::Ellipsoid::WGS84.meters_per_degree(0.5 * (bounds[1] + bounds[3]));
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
    let probe = crate::work::current_cancel_probe();
    for (_, hrefs) in probe_scenes {
        probe.check()?;
        let mut names: Vec<String> = Vec::new();
        let mut opened_all = true;
        for (asset, href) in assets.iter().zip(hrefs) {
            let cog = match tiler
                .open_cog(href)
                .await
                .map(|c| tiler.with_nodata(&c, nodata))
            {
                Ok(cog) => cog,
                Err(err) if err.is_fatal() => return Err(err),
                Err(_) => {
                    opened_all = false;
                    break;
                }
            };
            let bands = usize::from(cog.index.full_res().samples_per_pixel);
            let (_, described) = asset_bands(asset, bands, asset_as_band)?;
            names.extend(described);
        }
        if !opened_all {
            continue;
        }
        let mut descs = if let Some(expr) = expression {
            let parsed = Program::compile(expr, names.len())
                .map_err(|e| TilerError::BadRequest(e.to_string()))?;
            cogzilla_kernel::point_expr::describe(&parsed, &names)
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
mod tests;
