//! [`StacReader<S>`] and [`StacMultiEpochReader<S>`] implementing [`DatasetReader`].

use std::sync::Arc;

use crate::ExprProgram;
use crate::bbox::mixed_grid::join_asset_samples;
#[cfg(any(test, feature = "zonal"))]
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tms::GeoBox;
use cogzilla_tms::geobox::DEFAULT_MAX_GEOBOX_DIM;

use crate::block_store::CogBlockStore;
use crate::buffer::RasterBuffer;
use crate::cog::TilerContext;
use crate::cog_reader::CogReader;
#[cfg(feature = "zonal")]
use crate::cog_reader::raster_buffer_to_statistics;
use crate::error::TilerError;
use crate::multi_cog::MultiCogReader;
use crate::plan::dims::{ceil_snapped, fit_long_side};
use crate::plan::{
    BandSelection, DatasetInfo, EncodedOutput, PointOpts, PointResult, ReadOpts, RenderPath,
    RenderPlan, RenderStyle,
};
#[cfg(feature = "zonal")]
use crate::plan::{DatasetStatistics, DatasetStatsOpts};
use crate::point_batch::PointBands;
use crate::reader::{DatasetReader, render_via_read};
use crate::stac::assets::{
    ResolvedAssets, StacRasterAsset, finalize_multi_epoch_expr, multi_epoch_slot_epochs,
    open_multi_epoch_assets, open_stac_assets,
};
use crate::stac::item::{
    AssetSpec, EpochFootprintMode, MultiEpochPlan, StacItem, load_stac_epochs, load_stac_item,
    plan_multi_epoch_stac,
};
use crate::stac::multi_asset::read_mixed_raster_geobox;
use crate::stac::server_helpers::expression_parts;
#[cfg(all(feature = "zarr", feature = "zonal"))]
use crate::zarr::compute_zarr_asset_stats_typed;
#[cfg(feature = "zarr")]
use crate::zarr::query_zarr_point_value;
use cogzilla_io::ByteStore;

fn asset_dataset_info<S: CogBlockStore, Z: cogzilla_io::ByteStore>(
    ctx: &Arc<TilerContext<S>>,
    asset: &StacRasterAsset<Z>,
) -> DatasetInfo {
    match asset {
        StacRasterAsset::Cog(cog) => {
            CogReader::from_opened(Arc::clone(ctx), Arc::clone(cog)).info()
        }
        #[cfg(feature = "zarr")]
        StacRasterAsset::Zarr(z) => z.dataset_info(),
        #[cfg(not(feature = "zarr"))]
        StacRasterAsset::_Phantom(_, never) => match *never {},
    }
}

fn asset_dataset_info_with_ortho<S: CogBlockStore, Z: cogzilla_io::ByteStore>(
    ctx: &Arc<TilerContext<S>>,
    asset: &StacRasterAsset<Z>,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<DatasetInfo, TilerError> {
    match asset {
        StacRasterAsset::Cog(cog) => {
            CogReader::from_opened(Arc::clone(ctx), Arc::clone(cog)).info_with_ortho(ortho)
        }
        #[cfg(feature = "zarr")]
        StacRasterAsset::Zarr(z) => Ok(z.dataset_info()),
        #[cfg(not(feature = "zarr"))]
        StacRasterAsset::_Phantom(_, never) => match *never {},
    }
}

fn compute_assets_info<S: CogBlockStore, Z: cogzilla_io::ByteStore>(
    ctx: &Arc<TilerContext<S>>,
    assets: &[StacRasterAsset<Z>],
    names: &[String],
    fallback_bbox: Option<[f64; 4]>,
    mode: EpochFootprintMode,
) -> DatasetInfo {
    let infos: Vec<DatasetInfo> = assets.iter().map(|a| asset_dataset_info(ctx, a)).collect();
    combine_asset_infos(infos, names, fallback_bbox, mode)
}

fn compute_assets_info_with_ortho<S: CogBlockStore, Z: cogzilla_io::ByteStore>(
    ctx: &Arc<TilerContext<S>>,
    assets: &[StacRasterAsset<Z>],
    names: &[String],
    fallback_bbox: Option<[f64; 4]>,
    mode: EpochFootprintMode,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<DatasetInfo, TilerError> {
    let infos: Vec<DatasetInfo> = assets
        .iter()
        .map(|a| asset_dataset_info_with_ortho(ctx, a, ortho))
        .collect::<Result<_, _>>()?;
    if infos.is_empty() && fallback_bbox.is_none() {
        return Err(TilerError::BadRequest(
            "STAC item has no georeferenced assets or bbox; bounds are unavailable".into(),
        ));
    }
    let combined = combine_asset_infos(infos, names, fallback_bbox, mode);
    if mode == EpochFootprintMode::Intersection && combined.bounds_wgs84 == [0.0; 4] {
        return Err(TilerError::BadRequest(
            "STAC intersection is empty: the assets have no spatial overlap".into(),
        ));
    }
    if !combined.bounds_wgs84.iter().all(|v| v.is_finite())
        || combined.bounds_wgs84[1] >= combined.bounds_wgs84[3]
    {
        return Err(TilerError::BadRequest(
            "STAC item has non-finite or empty WGS84 bounds".into(),
        ));
    }
    Ok(combined)
}

fn combine_bounds(mode: EpochFootprintMode, cur: [f64; 4], ab: [f64; 4]) -> [f64; 4] {
    match mode {
        EpochFootprintMode::Union => [
            cur[0].min(ab[0]),
            cur[1].min(ab[1]),
            cur[2].max(ab[2]),
            cur[3].max(ab[3]),
        ],
        EpochFootprintMode::Intersection => [
            cur[0].max(ab[0]),
            cur[1].max(ab[1]),
            cur[2].min(ab[2]),
            cur[3].min(ab[3]),
        ],
    }
}

/// Longitude arc `(west, east)` with `east >= west`, unwrapping `west > east` boxes.
fn lon_arc(b: [f64; 4]) -> (f64, f64) {
    if b[2] < b[0] {
        (b[0], b[2] + 360.0)
    } else {
        (b[0], b[2])
    }
}

/// Degrees below which longitude differences are rounding noise.
const LON_EPS: f64 = 1e-9;

/// Append the one or two `[-180, 180]` intervals covered by a box.
fn push_lon_intervals(b: [f64; 4], out: &mut Vec<(f64, f64)>) {
    let (west, east) = lon_arc(b);
    if east - west >= 360.0 - LON_EPS {
        out.push((-180.0, 180.0));
        return;
    }
    let turn = ((west + 180.0) / 360.0).floor() * 360.0;
    let (west, east) = (west - turn, east - turn);
    if east > 180.0 {
        out.push((west, 180.0));
        out.push((-180.0, east - 360.0));
    } else {
        out.push((west, east));
    }
}

/// Smallest arc `(west, east)` holding every arc: the circle minus its widest uncovered gap.
/// `west` is in `[-180, 180)`; equal gaps go to the smaller `west`, whatever the input order.
fn covering_arc(arcs: &[(f64, f64)]) -> (f64, f64) {
    if arcs.iter().any(|a| a.1 - a.0 >= 360.0 - LON_EPS) {
        return (-180.0, 180.0);
    }
    // Two-pass selection: find the maximum uncovered gap first, then pick the smallest
    // normalized western edge within `LON_EPS` of that maximum so near-ties are transitive
    // and completely independent of input order.
    let mut max_gap = 0.0_f64;
    let mut candidates: Vec<(f64, f64, f64)> = Vec::with_capacity(arcs.len());
    for &(start, _) in arcs {
        let mut before = 360.0_f64;
        let mut end = start;
        let mut covered = false;
        for &(w, e) in arcs {
            let offset = (start - w).rem_euclid(360.0);
            covered |= offset > 0.0 && offset <= e - w;
            // A point arc at `start` does not bound the gap before it.
            if e <= w && offset == 0.0 {
                continue;
            }
            let distance = (start - e).rem_euclid(360.0);
            if distance < before {
                (before, end) = (distance, e);
            }
        }
        if !covered && before > LON_EPS {
            let norm_start = start - ((start + 180.0) / 360.0).floor() * 360.0;
            let norm_end = end - ((end - norm_start) / 360.0).floor() * 360.0;
            max_gap = max_gap.max(before);
            candidates.push((before, norm_start, norm_end));
        }
    }
    if max_gap <= LON_EPS {
        return (-180.0, 180.0);
    }
    let mut best: Option<(f64, f64)> = None;
    for (before, west, east) in candidates {
        if before >= max_gap - LON_EPS && best.is_none_or(|(bw, _)| west < bw) {
            best = Some((west, east));
        }
    }
    best.unwrap_or((-180.0, 180.0))
}

/// Combine geographic `[west, south, east, north]` boxes, treating longitude as a circle.
/// A box crosses the antimeridian when `west > east` or it extends past +/-180. A crossing
/// result has `west > east`, unless an input extended past 180.
///
/// Returns `None` for an empty list or an empty intersection. An intersection made of separate
/// longitude pieces is covered by the smallest arc holding all of them.
pub(super) fn combine_wgs84_bounds(all: &[[f64; 4]], mode: EpochFootprintMode) -> Option<[f64; 4]> {
    let (&first, rest) = all.split_first()?;
    if rest.is_empty() {
        return Some(first);
    }
    let mut out = first;
    for &b in rest {
        out = combine_bounds(mode, out, b);
    }
    let mut arcs = Vec::new();
    match mode {
        EpochFootprintMode::Union => {
            for &b in all {
                arcs.push(lon_arc(b));
            }
        }
        EpochFootprintMode::Intersection => {
            if out[1] >= out[3] {
                return None;
            }
            // Keep every surviving piece: dropping one early could invent or lose overlap.
            push_lon_intervals(first, &mut arcs);
            let mut other = Vec::new();
            for &b in rest {
                other.clear();
                push_lon_intervals(b, &mut other);
                let mut next = Vec::new();
                for &(a0, a1) in &arcs {
                    for &(b0, b1) in &other {
                        let (start, end) = (a0.max(b0), a1.min(b1));
                        if end - start > LON_EPS {
                            next.push((start, end));
                        }
                    }
                }
                arcs = next;
            }
            if arcs.is_empty() {
                return None;
            }
        }
    }
    let (west, mut east) = covering_arc(&arcs);
    let width = east - west;
    // Keep the inputs' own numbers when plain min/max already names the same arc.
    if !all.iter().any(|b| b[2] < b[0])
        && (out[2] - out[0] - width).abs() <= LON_EPS
        && (width >= 360.0 - LON_EPS
            || ((out[0] - west + 180.0).rem_euclid(360.0) - 180.0).abs() <= LON_EPS)
    {
        return Some(out);
    }
    if east > 180.0 + LON_EPS && !all.iter().any(|b| b[2] > 180.0 + LON_EPS) {
        east -= 360.0;
    }
    Some([west, out[1], east, out[3]])
}

/// Default pixel size of a footprint with no common native grid: the finest degrees per
/// pixel of any asset on each axis, limited to twice the longest asset side.
fn footprint_dims(infos: &[DatasetInfo], bounds: [f64; 4]) -> (u32, u32) {
    let (mut dx, mut dy, mut long) = (f64::INFINITY, f64::INFINITY, 0);
    for info in infos.iter().filter(|i| i.width > 0 && i.height > 0) {
        let b = info.bounds_wgs84;
        let (w, e) = lon_arc(b);
        let x = (e - w) / f64::from(info.width);
        let y = (b[3] - b[1]) / f64::from(info.height);
        if x.is_finite() && x > 0.0 && y.is_finite() && y > 0.0 {
            (dx, dy) = (dx.min(x), dy.min(y));
            long = long.max(info.width).max(info.height);
        }
    }
    let limit = long.saturating_mul(2).min(DEFAULT_MAX_GEOBOX_DIM);
    let (w, e) = lon_arc(bounds);
    let (span_x, span_y) = (e - w, bounds[3] - bounds[1]);
    if limit == 0 || !(span_x > 0.0 && span_y > 0.0) {
        return (0, 0);
    }
    let (width, height) = (span_x / dx, span_y / dy);
    if !(width.is_finite() && height.is_finite()) {
        return fit_long_side((span_y / span_x) * (dx / dy), limit);
    }
    let shrink = (width.max(height) / f64::from(limit)).max(1.0);
    (
        ceil_snapped(width / shrink, limit),
        ceil_snapped(height / shrink, limit),
    )
}

// Keep the exact footprint and use the finest source spacing on each axis.
// Identical grids bypass this step to preserve rotation and axis orientation.
pub(super) fn combined_grid(
    grids: impl IntoIterator<Item = Option<GeoBox>>,
    mode: EpochFootprintMode,
) -> Option<GeoBox> {
    let mut grids = grids.into_iter();
    let first = grids.next()??;
    let spacing = |grid: &GeoBox| {
        let a = grid.affine;
        (a.a.hypot(a.d), a.b.hypot(a.e))
    };
    let mut boxes = vec![first.bounds()];
    let (mut dx, mut dy) = spacing(&first);
    let crs = first.crs;
    for grid in grids {
        let grid = grid?;
        if grid.crs != crs {
            return None;
        }
        boxes.push(grid.bounds());
        let (x, y) = spacing(&grid);
        dx = dx.min(x);
        dy = dy.min(y);
    }
    let b = if crs.is_geographic() {
        let mut b = combine_wgs84_bounds(&boxes, mode)?;
        if b[2] < b[0] {
            b[2] += 360.0;
        }
        b
    } else {
        boxes
            .into_iter()
            .reduce(|a, b| combine_bounds(mode, a, b))?
    };
    if b[0] >= b[2] || b[1] >= b[3] {
        return None;
    }
    let size = GeoBox::from_bbox_resolution_capped(b, crs.clone(), dx, dy, false, u32::MAX).ok()?;
    GeoBox::from_bbox(b, crs, size.width, size.height).ok()
}

fn info_grid(info: &DatasetInfo) -> Option<GeoBox> {
    GeoBox::new(
        info.crs.clone()?,
        info.native_affine?,
        info.width,
        info.height,
    )
    .ok()
}

/// Whether projected assets sharing a CRS are disjoint there. Their WGS84 envelopes can still
/// overlap, so those alone do not prove an intersection.
fn projected_grids_disjoint(infos: &[DatasetInfo]) -> bool {
    let mut common: Option<(GeoBox, [f64; 4])> = None;
    for info in infos {
        let Some(grid) = info_grid(info) else {
            return false;
        };
        common = Some(match common {
            None if grid.crs.is_geographic() => return false,
            None => {
                let b = grid.bounds();
                (grid, b)
            }
            Some((first, b)) => {
                let b = combine_bounds(EpochFootprintMode::Intersection, b, grid.bounds());
                (first, b)
            }
        });
    }
    common.is_some_and(|(_, b)| b[0] >= b[2] || b[1] >= b[3])
}

pub(crate) fn combine_asset_infos(
    infos: Vec<DatasetInfo>,
    names: &[String],
    fallback_bbox: Option<[f64; 4]>,
    mode: EpochFootprintMode,
) -> DatasetInfo {
    let boxes: Vec<[f64; 4]> = infos.iter().map(|i| i.bounds_wgs84).collect();
    let bounds = combine_wgs84_bounds(&boxes, mode);
    let mut empty = bounds.is_none() && !boxes.is_empty();
    let mut bounds_wgs84 = bounds
        .or(fallback_bbox)
        .unwrap_or([-180.0, -90.0, 180.0, 90.0]);
    let mut first_info = infos.first().cloned();
    if let Some(base) = &mut first_info {
        let others = &infos[1..];
        let mut common_grid = true;
        if others.iter().any(|i| i.crs != base.crs) {
            // The planner uses the combined WGS84 footprint without a common grid.
            base.crs = None;
            base.native_affine = None;
            common_grid = false;
        } else if others.iter().any(|i| {
            (i.native_affine, i.width, i.height) != (base.native_affine, base.width, base.height)
                || (i.native_affine.is_none() && i.bounds_wgs84 != base.bounds_wgs84)
        }) {
            if let Some(grid) = combined_grid(infos.iter().map(info_grid), mode) {
                base.width = grid.width;
                base.height = grid.height;
                base.native_affine = Some(grid.affine);
            } else {
                base.native_affine = None;
                common_grid = false;
                empty |=
                    mode == EpochFootprintMode::Intersection && projected_grids_disjoint(&infos);
            }
        }
        if empty {
            // A zero-area footprint with no pixels: previews and `try_info` reject it.
            bounds_wgs84 = [0.0; 4];
            (base.width, base.height) = (0, 0);
            base.crs = None;
            base.native_affine = None;
        } else if !common_grid {
            (base.width, base.height) = footprint_dims(&infos, bounds_wgs84);
            for info in others {
                base.minzoom = base.minzoom.min(info.minzoom);
                base.maxzoom = base.maxzoom.max(info.maxzoom);
            }
        }
    }
    match first_info {
        Some(base) => DatasetInfo {
            bounds_wgs84,
            band_count: u16::try_from(names.len()).unwrap_or(u16::MAX),
            band_descriptions: names.to_vec(),
            ..base
        },
        None => DatasetInfo {
            bounds_wgs84,
            minzoom: 0,
            maxzoom: 24,
            width: 0,
            height: 0,
            band_count: 0,
            sample_type: SampleType::Float32,
            nodata: None,
            band_descriptions: names.to_vec(),
            crs: None,
            native_affine: None,
        },
    }
}

fn apply_rewritten_expr_selection(
    rewritten_expr: Option<&str>,
    bands: &mut BandSelection,
) -> Result<(), TilerError> {
    if matches!(bands, BandSelection::All)
        && let Some(expr_str) = rewritten_expr
    {
        let mut parts: Vec<ExprProgram> = expression_parts(expr_str)
            .map(|p| ExprProgram::compile(p).map_err(TilerError::BadRequest))
            .collect::<Result<Vec<_>, _>>()?;
        if parts.len() == 1
            && let Some(only) = parts.pop()
        {
            *bands = BandSelection::Expr(only);
        } else if !parts.is_empty() {
            *bands = BandSelection::ExprMulti(parts);
        }
    }
    Ok(())
}

async fn sample_assets_point_values<S: CogBlockStore, Z: ByteStore>(
    ctx: &Arc<TilerContext<S>>,
    assets: &[StacRasterAsset<Z>],
    slot_bands: Option<&[u16]>,
    lon: f64,
    lat: f64,
    opts: &PointOpts,
    mode: EpochFootprintMode,
) -> Result<Vec<(Option<f64>, Option<serde_json::Number>)>, TilerError> {
    let futs = assets.iter().enumerate().map(|(idx, asset)| {
        let ctx = Arc::clone(ctx);
        let opts = opts.clone();
        let band_1based = slot_bands.and_then(|sb| sb.get(idx).copied()).unwrap_or(1);
        async move {
            match asset {
                StacRasterAsset::Cog(cog) => {
                    let pr = CogReader::from_opened(ctx, Arc::clone(cog))
                        .point_bands(lon, lat, PointBands::Source, &opts)
                        .await?;
                    Ok::<_, TilerError>(pr.sample_at(usize::from(band_1based - 1)))
                }
                #[cfg(feature = "zarr")]
                StacRasterAsset::Zarr(z) => {
                    let pr = query_zarr_point_value(
                        z,
                        lon,
                        lat,
                        lon,
                        lat,
                        opts.unscale,
                        opts.nodata_override,
                    )
                    .await?;
                    Ok::<_, TilerError>(pr.sample_at(0))
                }
                #[cfg(not(feature = "zarr"))]
                StacRasterAsset::_Phantom(_, never) => match *never {},
            }
        }
    });
    match mode {
        EpochFootprintMode::Union => join_asset_samples(futs, |_| (None, None)).await,
        EpochFootprintMode::Intersection => futures_util::future::try_join_all(futs).await,
    }
}

/// Evaluate a rewritten (slot-indexed) expression over per-slot point samples.
///
/// A slot that is missing or non-finite yields `None` unless the expression observes
/// NaN, in which case it is treated as NaN, matching the raster `read` path.
fn eval_point_expression(
    expr_str: &str,
    slot_vals: &[Option<f64>],
) -> Result<(Vec<Option<f64>>, Vec<String>), TilerError> {
    let mut inputs_valid = true;
    let mut expr_vals = Vec::new();
    let mut expr_names = Vec::new();
    for (ei, part) in expression_parts(expr_str).enumerate() {
        let prog = ExprProgram::compile(part).map_err(TilerError::BadRequest)?;
        let allow_nan = prog.observes_nan();
        let mut b_vals = Vec::with_capacity(prog.used_bands.len());
        let mut all_valid = true;
        for &b1 in &prog.used_bands {
            match slot_vals.get((b1 - 1) as usize).copied().flatten() {
                Some(v) if v.is_finite() => b_vals.push(v),
                _ if allow_nan => {
                    inputs_valid = false;
                    b_vals.push(f64::NAN);
                }
                _ => {
                    all_valid = false;
                    break;
                }
            }
        }
        inputs_valid &= all_valid;
        let out_v = all_valid
            .then(|| prog.eval_f64(&b_vals))
            .filter(|r| r.is_finite());
        expr_vals.push(out_v);
        expr_names.push(format!("b{}", ei + 1));
    }
    if expr_vals.len() > 1 && !inputs_valid {
        expr_vals.fill(None);
    }
    Ok((expr_vals, expr_names))
}

/// Single-item STAC dataset reader supporting homogeneous COG, mixed-resolution COG+COG,
/// and mixed COG+Zarr assets.
pub struct StacReader<S: CogBlockStore, Z: ByteStore = S> {
    pub ctx: Arc<TilerContext<S>>,
    pub item: Arc<StacItem>,
    pub asset_names: Vec<String>,
    pub assets: ResolvedAssets<Z>,
    pub slot_bands: Option<Vec<u16>>,
    pub rewritten_expr: Option<String>,
    default_nodata: Option<f64>,
}

impl<S: CogBlockStore, Z: ByteStore> std::fmt::Debug for StacReader<S, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StacReader")
            .field("item_id", &self.item.id)
            .field("asset_names", &self.asset_names)
            .field("slot_bands", &self.slot_bands)
            .field("rewritten_expr", &self.rewritten_expr)
            .field("default_nodata", &self.default_nodata)
            .finish_non_exhaustive()
    }
}

impl<S: CogBlockStore, Z: ByteStore> StacReader<S, Z> {
    /// Construct a [`StacReader`] from already-opened raster assets (preserving caches,
    /// Zarr selection options, and expanded per-slot band indices).
    pub fn from_opened(
        ctx: Arc<TilerContext<S>>,
        item: Arc<StacItem>,
        asset_names: Vec<String>,
        assets: ResolvedAssets<Z>,
        slot_bands: Option<Vec<u16>>,
        rewritten_expr: Option<String>,
    ) -> Self {
        Self {
            ctx,
            item,
            asset_names,
            assets,
            slot_bands,
            rewritten_expr,
            default_nodata: None,
        }
    }

    /// Nodata applied to `read`/`render`/`point`/`statistics` calls whose options leave
    /// `nodata_override` unset.
    #[must_use]
    pub fn with_default_nodata(mut self, default_nodata: Option<f64>) -> Self {
        self.default_nodata = default_nodata;
        self
    }

    /// Return the rewritten `b1..bN` expression, if an asset-named expression was supplied.
    pub fn rewritten_expr(&self) -> Option<&str> {
        self.rewritten_expr.as_deref()
    }

    /// The bands a render or read selects when none are named: skips a single-COG asset's alpha
    /// band (matching the direct `CogReader` delegation in `read` and `render`) and otherwise
    /// returns the contiguous logical slots after multi-asset slot expansion.
    pub fn default_bands(&self) -> crate::output::DefaultBands {
        if self.slot_bands.is_none()
            && let ResolvedAssets::AllCog(ref cogs) = self.assets
            && let [cog] = cogs.as_slice()
        {
            return crate::output::DefaultBands::of(cog.index.full_res());
        }
        self.info().band_count.into()
    }

    // Explicit slots are already expanded. Otherwise stack data bands in asset order,
    // matching the asset_bN keys used by statistics().
    fn band_slots(
        &self,
        assets: &[StacRasterAsset<Z>],
    ) -> impl Iterator<Item = (usize, u16, String)> {
        assets.iter().enumerate().flat_map(move |(i, asset)| {
            let selected = self
                .slot_bands
                .as_ref()
                .map(|bands| bands.get(i).copied().unwrap_or(1));
            let default = asset.default_bands();
            let count = default.count();
            let bands: Vec<u16> = selected.map_or_else(|| default.iter().collect(), |b| vec![b]);
            bands.into_iter().map(move |b| {
                let name = self
                    .asset_names
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| format!("b{}", i + 1));
                let label = if selected.is_none() && count > 1 {
                    format!("{name}_b{b}")
                } else {
                    name
                };
                (i, b, label)
            })
        })
    }

    fn expanded_slots(
        &self,
        assets: &[StacRasterAsset<Z>],
    ) -> (Vec<StacRasterAsset<Z>>, Vec<u16>, Vec<String>) {
        self.band_slots(assets)
            .map(|(i, b, name)| (assets[i].clone(), b, name))
            .collect()
    }

    fn band_names(&self, assets: &[StacRasterAsset<Z>]) -> Vec<String> {
        self.band_slots(assets).map(|(_, _, name)| name).collect()
    }

    /// Compute dataset metadata applying explicit RPC00B orthorectification options to COG assets.
    pub fn info_with_ortho(
        &self,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<DatasetInfo, TilerError> {
        let poly = self.assets.as_polymorphic();
        compute_assets_info_with_ortho(
            &self.ctx,
            &poly,
            &self.band_names(&poly),
            self.item.bbox,
            EpochFootprintMode::Union,
            ortho,
        )
    }

    /// Sample every asset concurrently at `(lon, lat)`, preserving all data bands of each asset
    /// (useful when assets are multi-band COGs).
    pub async fn point_per_asset(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> Result<Vec<PointResult>, TilerError> {
        self.point_per_asset_bands(lon, lat, |_| PointBands::Data, opts)
            .await
    }

    /// [`Self::point_per_asset`], reading `bands(i)` of the asset at position `i`.
    pub async fn point_per_asset_bands(
        &self,
        lon: f64,
        lat: f64,
        bands: impl Fn(usize) -> PointBands,
        opts: &PointOpts,
    ) -> Result<Vec<PointResult>, TilerError> {
        let poly = self.assets.as_polymorphic();
        let default_nodata = self.default_nodata;
        let futs = poly.iter().cloned().enumerate().map(|(i, asset)| {
            let asset_bands = bands(i);
            let ctx = Arc::clone(&self.ctx);
            let mut opts = opts.clone();
            if opts.nodata_override.is_none() {
                opts.nodata_override = default_nodata;
            }
            async move {
                match asset {
                    StacRasterAsset::Cog(cog) => {
                        CogReader::from_opened(ctx, cog)
                            .point_bands(lon, lat, asset_bands, &opts)
                            .await
                    }
                    #[cfg(feature = "zarr")]
                    StacRasterAsset::Zarr(z) => {
                        query_zarr_point_value(
                            &z,
                            lon,
                            lat,
                            lon,
                            lat,
                            opts.unscale,
                            opts.nodata_override,
                        )
                        .await
                    }
                    #[cfg(not(feature = "zarr"))]
                    StacRasterAsset::_Phantom(_, never) => match never {},
                }
            }
        });
        join_asset_samples(futs, |i| {
            let default = poly[i].default_bands();
            let read: Vec<u16> = match bands(i) {
                PointBands::Data => default.iter().collect(),
                PointBands::Source => (1..=default.source_count()).collect(),
            };
            PointResult {
                exact_values: vec![],
                coordinates: [lon, lat],
                values: vec![None; read.len()],
                band_names: read.iter().map(|b| format!("b{b}")).collect(),
            }
        })
        .await
    }
}

impl<S: CogBlockStore> StacReader<S, S> {
    /// Load a STAC Item from `item_uri` and open its requested raster assets.
    pub async fn open(
        ctx: Arc<TilerContext<S>>,
        item_uri: &str,
        requested_assets: &[String],
        expr_raw: Option<&str>,
        nodata: Option<f64>,
    ) -> Result<Self, TilerError> {
        let item = load_stac_item(&ctx, item_uri).await?;
        Self::from_item(ctx, item, requested_assets, expr_raw, nodata).await
    }

    /// Open requested raster assets from an already-parsed [`StacItem`].
    pub async fn from_item(
        ctx: Arc<TilerContext<S>>,
        item: Arc<StacItem>,
        requested_assets: &[String],
        expr_raw: Option<&str>,
        nodata: Option<f64>,
    ) -> Result<Self, TilerError> {
        Self::from_item_with_opts(
            ctx,
            item,
            requested_assets,
            None,
            &crate::stac::assets::OpenStacAssetsOpts {
                expr_raw,
                nodata,
                ..Default::default()
            },
        )
        .await
    }

    /// Open requested raster assets with per-slot Zarr options and optional per-slot band indices.
    pub async fn from_item_with_opts(
        ctx: Arc<TilerContext<S>>,
        item: Arc<StacItem>,
        requested_assets: &[String],
        slot_bands: Option<Vec<u16>>,
        opts: &crate::stac::assets::OpenStacAssetsOpts<'_>,
    ) -> Result<Self, TilerError> {
        // Bind names after opening so each preceding multiband asset contributes
        // its full width to the expression's one-based band offsets.
        let names = super::item::select_stac_asset_names(&item, requested_assets, opts.expr_raw)?;
        let (asset_names, assets, _) = open_stac_assets(
            &ctx,
            &item,
            &names,
            &super::assets::OpenStacAssetsOpts {
                expr_raw: None,
                ..*opts
            },
        )
        .await?;
        let rewritten_expr = opts
            .expr_raw
            .map(|expr| {
                if slot_bands.is_some() || assets.len() == 1 {
                    return super::item::rewrite_stac_expr(expr, &asset_names);
                }
                let poly = assets.as_polymorphic();
                super::item::rewrite_stac_expr_to(expr, &asset_names, |asset, name, band| {
                    let i = asset - 1;
                    let band = band.unwrap_or(1);
                    let place = poly[i]
                        .default_bands()
                        .iter()
                        .position(|b| usize::from(b) == band)
                        .ok_or_else(|| {
                            TilerError::BadRequest(format!(
                                "band {band} out of range for asset '{name}'"
                            ))
                        })?;
                    Ok(poly[..i]
                        .iter()
                        .map(|a| usize::from(a.band_count()))
                        .sum::<usize>()
                        + place
                        + 1)
                })
            })
            .transpose()?;
        Ok(Self::from_opened(
            ctx,
            item,
            asset_names,
            assets,
            slot_bands,
            rewritten_expr,
        ))
    }
}

impl<S: CogBlockStore, Z: ByteStore> DatasetReader for StacReader<S, Z> {
    fn working_mem(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        Some(&self.ctx.working_mem)
    }

    fn info(&self) -> DatasetInfo {
        let poly = self.assets.as_polymorphic();
        compute_assets_info(
            &self.ctx,
            &poly,
            &self.band_names(&poly),
            self.item.bbox,
            EpochFootprintMode::Union,
        )
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        self.info_with_ortho(&crate::ortho::OrthoOptions::default())
    }

    fn default_bands(&self) -> crate::output::DefaultBands {
        StacReader::default_bands(self)
    }

    #[cfg(feature = "polygon-stats")]
    async fn stats_band_names(
        &self,
        _bounds: [f64; 4],
        opts: &ReadOpts,
    ) -> Result<Vec<String>, TilerError> {
        let mut bands = opts.bands.clone();
        apply_rewritten_expr_selection(self.rewritten_expr(), &mut bands)?;
        crate::polygon_stats::selected_names(&bands, self.info_with_ortho(&opts.ortho)?)
    }

    #[cfg(feature = "polygon-stats")]
    async fn stats_reference_grid(
        &self,
        _bounds: [f64; 4],
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<Option<GeoBox>, TilerError> {
        let combined = self.info_with_ortho(ortho)?;
        if combined.native_affine.is_some() && combined.crs.is_some() {
            return crate::polygon_stats::reference_grid(combined);
        }
        // Without a common grid the union bounds have no corresponding pixel size.
        let assets = self.assets.as_polymorphic();
        let Some(first) = assets.first() else {
            return Ok(None);
        };
        let extend = |grid| {
            if assets.len() == 1 {
                return Ok(grid);
            }
            crate::polygon_stats::union_reference_grid(grid, combined.bounds_wgs84)
        };
        // Irregular Zarr axes still have a sampling envelope in the asset CRS.
        #[cfg(feature = "zarr")]
        if let StacRasterAsset::Zarr(z) = first {
            let geo = &z.geo;
            return extend(Some(GeoBox::from_bbox(
                geo.bounds,
                geo.crs.model.clone(),
                geo.width,
                geo.height,
            )?));
        }
        extend(crate::polygon_stats::reference_grid(
            asset_dataset_info_with_ortho(&self.ctx, first, ortho)?,
        )?)
    }

    async fn read(&self, geobox: &GeoBox, opts: &ReadOpts) -> Result<RasterBuffer, TilerError> {
        let mut opts = opts.clone();
        if opts.nodata_override.is_none() {
            opts.nodata_override = self.default_nodata;
        }
        apply_rewritten_expr_selection(self.rewritten_expr(), &mut opts.bands)?;
        if self.slot_bands.is_none()
            && let ResolvedAssets::AllCog(ref cogs) = self.assets
            && cogs.len() == 1
        {
            return CogReader::from_opened(Arc::clone(&self.ctx), Arc::clone(&cogs[0]))
                .read(geobox, &opts)
                .await;
        }
        let (assets, bands, names) = self.expanded_slots(&self.assets.as_polymorphic());
        read_mixed_raster_geobox(&self.ctx, &assets, Some(&bands), &names, geobox, &opts).await
    }

    async fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<EncodedOutput, TilerError> {
        let mut plan = plan.clone();
        if plan.nodata_override.is_none() {
            plan.nodata_override = self.default_nodata;
        }
        let ctx = &self.ctx;
        if plan.custom_algorithm.is_some() {
            return render_via_read(self, geobox, &plan).await;
        }
        use crate::output::product::ValidatedProduct;

        let product = ValidatedProduct::classify(&plan.style, &plan.format)?;
        let caller_grid = crate::plan::grid::ValidatedGrid::try_new(geobox)?;
        let poly = self.assets.as_polymorphic();
        // MultiCogReader treats each asset as one band. Expand multiband stacks
        // before dispatch so every output and unscale uses the same slots as read().
        let (poly, slot_bands, asset_names) = if self.slot_bands.is_none()
            && poly.len() > 1
            && poly.iter().any(|asset| asset.band_count() > 1)
        {
            let (assets, bands, names) = self.expanded_slots(&poly);
            (assets, Some(bands), names)
        } else {
            (poly, self.slot_bands.clone(), self.asset_names.clone())
        };

        // 1. Direct single-asset or all-COG delegation when no per-slot band remapping is needed:
        // preserves zero-decode JPEG/WebP passthrough, GPU compute, and fused SIMD/CPU paths.
        // Pass the original `geobox` and `plan` so padding happens once inside the delegate.
        if slot_bands.is_none() {
            if let [StacRasterAsset::Cog(cog)] = poly.as_slice() {
                return CogReader::from_opened(Arc::clone(ctx), Arc::clone(cog))
                    .render(geobox, &plan)
                    .await;
            }
            if poly.len() > 1 && poly.iter().all(|a| matches!(a, StacRasterAsset::Cog(_))) {
                let cogs = poly.iter().filter_map(|a| a.as_cog().cloned()).collect();
                return MultiCogReader::new(Arc::clone(ctx), cogs)
                    .render(geobox, &plan)
                    .await;
            }
        }

        let target_geobox = caller_grid.padded_geobox(plan.buffer_px)?;
        let target_grid = crate::plan::grid::ValidatedGrid::try_new(&target_geobox)?;

        if matches!(
            product,
            ValidatedProduct::VectorMvt | ValidatedProduct::VectorGeoJson
        ) {
            let (sample_geobox, read_opts) =
                crate::reader::prepare_vector_read(&target_geobox, &plan)?;
            let buf = read_mixed_raster_geobox(
                ctx,
                &poly,
                slot_bands.as_deref(),
                &asset_names,
                &sample_geobox,
                &read_opts,
            )
            .await?;
            return crate::reader::encode_vector_from_buffer(
                &buf,
                &target_geobox,
                geobox.bounds(),
                &sample_geobox,
                &plan,
            );
        }

        crate::reader::check_geotiff_render_dims(&target_geobox)?;
        let dst_affine = target_grid.general_affine();
        let base_req = crate::bbox::BboxRenderRequest {
            dst_crs: &target_geobox.crs,
            resample: plan.resample,
            nodata_override: plan.nodata_override,
            return_mask: plan.return_mask,
            unscale: plan.unscale,
            ortho: &plan.ortho,
            ..crate::bbox::BboxRenderRequest::new(
                target_grid.envelope(),
                target_geobox.width,
                target_geobox.height,
                &plan.style,
                cogzilla_kernel::OutputFormat::RawF32,
            )
        };
        let out_fmt = match product {
            // 2. GeoTIFF output over mixed COG+Zarr or per-slot band remapping via full renderer.
            ValidatedProduct::GeoTiff(gt_opts) => {
                let epsg = crate::reader::geobox_geotiff_epsg(&target_geobox)?;
                let all_cogs = poly.iter().all(|a| matches!(a, StacRasterAsset::Cog(_)));
                let raw_style = matches!(
                    plan.style,
                    RenderStyle::SingleBand { .. }
                        | RenderStyle::Rgb { .. }
                        | RenderStyle::MultiBand { .. }
                );
                let out_sample_type = if all_cogs && raw_style && !plan.unscale {
                    poly.iter()
                        .filter_map(|a| a.as_cog().map(|c| c.index.full_res().sample_type))
                        .reduce(crate::array_type::wider_type)
                        .unwrap_or(SampleType::Float32)
                } else {
                    SampleType::Float32
                };
                // `out_sample_type` is `Float32` unless every slot is a raw-styled COG.
                let use_wide_f64 = matches!(
                    out_sample_type,
                    SampleType::Uint32
                        | SampleType::Int32
                        | SampleType::Uint64
                        | SampleType::Int64
                        | SampleType::Float64
                );
                let raw = crate::bbox::mixed_grid::render_asset_slots_bbox_with_ortho_and_affine(
                    ctx,
                    &poly,
                    &crate::bbox::BboxRenderRequest {
                        format: if use_wide_f64 {
                            cogzilla_kernel::OutputFormat::RawF64
                        } else {
                            cogzilla_kernel::OutputFormat::RawF32
                        },
                        ..base_req
                    },
                    slot_bands.as_deref(),
                    dst_affine,
                )
                .await?;
                let nodata = if plan.unscale {
                    None
                } else {
                    plan.nodata_override.or_else(|| {
                        poly.first().and_then(|a| match a {
                            StacRasterAsset::Cog(c) => {
                                c.index.nodata_f64.or_else(|| c.index.nodata.map(f64::from))
                            }
                            #[cfg(feature = "zarr")]
                            StacRasterAsset::Zarr(z) => z.meta.effective_nodata(),
                            #[cfg(not(feature = "zarr"))]
                            StacRasterAsset::_Phantom(_, never) => match *never {},
                        })
                    })
                };
                let encode = if use_wide_f64 {
                    crate::reader::encode_geotiff_f64_chw_output
                } else {
                    crate::reader::encode_geotiff_f32_chw_output
                };
                return encode(
                    &target_geobox,
                    target_grid.envelope(),
                    epsg,
                    &raw,
                    out_sample_type,
                    nodata,
                    plan.return_mask,
                    gt_opts,
                    RenderPath::FusedCpu,
                );
            }
            ValidatedProduct::AutoVisual => cogzilla_kernel::OutputFormat::Png,
            ValidatedProduct::Visual(f) | ValidatedProduct::Numeric(f) => f,
            ValidatedProduct::VectorMvt | ValidatedProduct::VectorGeoJson => unreachable!(),
        };
        let folded_style = (plan.unscale
            && !plan.style.needs_source_unscale(out_fmt)
            && !poly.is_empty())
        .then(|| {
            let mut s = Box::new(plan.style.clone());
            let sb = slot_bands.as_deref();
            s.fold_unscale(|b1| {
                let i = b1.saturating_sub(1) as usize;
                let (slot, band) = if let Some(sb) = sb {
                    let slot = i.min(poly.len() - 1);
                    let band = sb.get(slot).map_or(0, |b| usize::from(b.saturating_sub(1)));
                    (slot, band)
                } else if poly.len() > 1 {
                    (i.min(poly.len() - 1), 0)
                } else {
                    (0, i)
                };
                match &poly[slot] {
                    StacRasterAsset::Cog(c) => {
                        (c.index.band_scale_f64(band), c.index.band_offset_f64(band))
                    }
                    #[cfg(feature = "zarr")]
                    StacRasterAsset::Zarr(z) => z.meta.scale_offset_f64().unwrap_or((1.0, 0.0)),
                    #[cfg(not(feature = "zarr"))]
                    StacRasterAsset::_Phantom(_, never) => match *never {},
                }
            });
            s
        });
        let eff_style: &RenderStyle = folded_style.as_deref().unwrap_or(&plan.style);
        let bytes = crate::bbox::mixed_grid::render_asset_slots_bbox_with_ortho_and_affine(
            ctx,
            &poly,
            &crate::bbox::BboxRenderRequest {
                style: eff_style,
                format: out_fmt,
                custom_lut: plan.custom_colormap.as_ref(),
                color_formula: plan.color_formula.as_ref(),
                ..base_req
            },
            slot_bands.as_deref(),
            dst_affine,
        )
        .await?;
        Ok(EncodedOutput {
            bytes,
            content_type: crate::encode::raster_content_type(out_fmt),
            path: RenderPath::FusedCpu,
        })
    }

    async fn point(&self, lon: f64, lat: f64, opts: &PointOpts) -> Result<PointResult, TilerError> {
        let samples = self
            .point_per_asset_bands(lon, lat, |_| PointBands::Source, opts)
            .await?;
        let mut values = Vec::new();
        let mut exact_values = Vec::new();
        let mut band_names = Vec::new();
        for (i, b, name) in self.band_slots(&self.assets.as_polymorphic()) {
            let (value, exact) = b
                .checked_sub(1)
                .map(|idx| samples[i].sample_at(usize::from(idx)))
                .unwrap_or_default();
            values.push(value);
            exact_values.push(exact);
            band_names.push(name);
        }
        if let Some(expr) = self.rewritten_expr() {
            // The bands of a lone asset's expression are the file's, not places among its slots.
            if let ([only], None) = (samples.as_slice(), &self.slot_bands) {
                values.clone_from(&only.values);
            }
            (values, band_names) = eval_point_expression(expr, &values)?;
            exact_values.clear();
        }
        Ok(PointResult {
            exact_values,
            coordinates: [lon, lat],
            values,
            band_names,
        })
    }

    #[cfg(feature = "zonal")]
    async fn statistics(&self, opts: &DatasetStatsOpts) -> Result<DatasetStatistics, TilerError> {
        let mut opts = opts.clone();
        if opts.nodata_override.is_none() {
            opts.nodata_override = self.default_nodata;
        }
        let mut stats = DatasetStatistics::new();
        for (idx, asset) in self.assets.as_polymorphic().iter().enumerate() {
            let name = self
                .asset_names
                .get(idx)
                .cloned()
                .unwrap_or_else(|| format!("b{}", idx + 1));
            let sub = match asset {
                StacRasterAsset::Cog(cog) => {
                    CogReader::from_opened(Arc::clone(&self.ctx), Arc::clone(cog))
                        .statistics(&opts)
                        .await?
                }
                #[cfg(feature = "zarr")]
                StacRasterAsset::Zarr(z) => {
                    compute_zarr_asset_stats_typed(
                        self.ctx.gpu.as_deref(),
                        Some(&self.ctx.stats),
                        z,
                        &opts,
                    )
                    .await?
                }
                #[cfg(not(feature = "zarr"))]
                StacRasterAsset::_Phantom(_, never) => match *never {},
            };
            if let Some(b1) = self.slot_bands.as_ref().and_then(|sb| sb.get(idx).copied()) {
                let key = format!("b{b1}");
                if let Some(band_stat) = sub.bands.get(&key).cloned() {
                    stats.bands.insert(name, band_stat);
                }
            } else if sub.bands.len() == 1 {
                if let Some((_, band_stat)) = sub.bands.into_iter().next() {
                    stats.bands.insert(name, band_stat);
                }
            } else {
                for (band_key, band_stat) in sub.bands {
                    stats.bands.insert(format!("{name}_{band_key}"), band_stat);
                }
            }
        }
        Ok(stats)
    }
}

/// Multi-epoch (`2..=4` STAC items, `t1_`..`t4_` & `t{e}_b{k}`) dataset reader implementing
/// [`DatasetReader`], preserving `EpochFootprintMode::Intersection` vs `Op::Where` `Union` (#833).
pub struct StacMultiEpochReader<S: CogBlockStore> {
    pub ctx: Arc<TilerContext<S>>,
    pub items: Vec<Arc<StacItem>>,
    pub plan: MultiEpochPlan,
    pub assets: Vec<StacRasterAsset<S>>,
    pub slot_bands: Option<Vec<u16>>,
    pub slot_epochs: Vec<usize>,
    pub rewritten_expr: Option<String>,
    pub slot_descriptions: Vec<String>,
}

impl<S: CogBlockStore> std::fmt::Debug for StacMultiEpochReader<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StacMultiEpochReader")
            .field("item_count", &self.items.len())
            .field("plan", &self.plan)
            .field("asset_count", &self.assets.len())
            .field("slot_bands", &self.slot_bands)
            .field("rewritten_expr", &self.rewritten_expr)
            .finish_non_exhaustive()
    }
}

/// Options for opening a [`StacMultiEpochReader`].
#[derive(Debug, Clone, Copy)]
pub struct StacMultiEpochOpenOpts<'a> {
    /// Requested asset specifications.
    pub asset_specs: &'a [AssetSpec],
    /// Optional per-asset 1-based band indices keyed by asset name.
    pub asset_bidx_by_name: &'a [(String, Vec<u16>)],
    /// Optional raw temporal expression (`t1_...`, `t2_...`, etc.).
    pub expr_raw: Option<&'a str>,
    /// Top-level 1-based band index selection.
    pub top_bidx: &'a [u16],
    /// Optional nodata override.
    pub nodata: Option<f64>,
    /// Whether each asset acts as an individual band slot.
    pub asset_as_band: bool,
}

impl<S: CogBlockStore> StacMultiEpochReader<S> {
    /// Load `2..=4` STAC Item URLs, plan asset slots, open all COG/Zarr assets concurrently,
    /// and finalize the rewritten `t1_`..`t4_` expression.
    pub async fn open(
        ctx: Arc<TilerContext<S>>,
        item_uris: &[String],
        opts: &StacMultiEpochOpenOpts<'_>,
    ) -> Result<Self, TilerError> {
        let items = load_stac_epochs(&ctx, item_uris).await?;
        Self::from_items(ctx, items, opts).await
    }

    /// Construct a [`StacMultiEpochReader`] from already-parsed STAC items (`2..=4` epochs).
    pub async fn from_items(
        ctx: Arc<TilerContext<S>>,
        items: Vec<Arc<StacItem>>,
        opts: &StacMultiEpochOpenOpts<'_>,
    ) -> Result<Self, TilerError> {
        let StacMultiEpochOpenOpts {
            asset_specs,
            asset_bidx_by_name,
            expr_raw,
            top_bidx,
            nodata,
            asset_as_band,
        } = *opts;
        let plan =
            plan_multi_epoch_stac(&items, asset_specs, asset_bidx_by_name, expr_raw, top_bidx)?;
        let resolved = open_multi_epoch_assets(&ctx, &items, &plan, None, None, nodata).await?;
        let pre_assets = resolved.into_raster_assets();
        let slot_epochs = multi_epoch_slot_epochs(&plan, &pre_assets, asset_as_band);
        let (assets, slot_bands, rewritten_expr, slot_descriptions) =
            finalize_multi_epoch_expr(&items, &plan, pre_assets, expr_raw, asset_as_band)?;
        Ok(Self {
            ctx,
            items,
            plan,
            assets,
            slot_bands,
            slot_epochs,
            rewritten_expr,
            slot_descriptions,
        })
    }

    pub fn footprint_mode(&self) -> EpochFootprintMode {
        self.plan.footprint_mode
    }

    pub fn rewritten_expr(&self) -> Option<&str> {
        self.rewritten_expr.as_deref()
    }
}

fn apply_multi_epoch_expr_info(mut info: DatasetInfo, rewritten_expr: Option<&str>) -> DatasetInfo {
    if let Some(expr_str) = rewritten_expr {
        let expr_count = expression_parts(expr_str).count();
        if expr_count > 0 {
            info.band_count = expr_count as u16;
            info.sample_type = SampleType::Float32;
            info.band_descriptions = (1..=expr_count).map(|i| format!("b{i}")).collect();
        }
    }
    info
}

impl<S: CogBlockStore> DatasetReader for StacMultiEpochReader<S> {
    fn working_mem(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        Some(&self.ctx.working_mem)
    }

    fn info(&self) -> DatasetInfo {
        let info = compute_assets_info(
            &self.ctx,
            &self.assets,
            &self.slot_descriptions,
            self.items.first().and_then(|i| i.bbox),
            self.plan.footprint_mode,
        );
        apply_multi_epoch_expr_info(info, self.rewritten_expr.as_deref())
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        let info = compute_assets_info_with_ortho(
            &self.ctx,
            &self.assets,
            &self.slot_descriptions,
            self.items.first().and_then(|i| i.bbox),
            self.plan.footprint_mode,
            &crate::ortho::OrthoOptions::default(),
        )?;
        Ok(apply_multi_epoch_expr_info(
            info,
            self.rewritten_expr.as_deref(),
        ))
    }

    async fn read(&self, geobox: &GeoBox, opts: &ReadOpts) -> Result<RasterBuffer, TilerError> {
        let mut opts = opts.clone();
        apply_rewritten_expr_selection(self.rewritten_expr.as_deref(), &mut opts.bands)?;
        read_mixed_raster_geobox(
            &self.ctx,
            &self.assets,
            self.slot_bands.as_deref(),
            &self.slot_descriptions,
            geobox,
            &opts,
        )
        .await
    }

    async fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<EncodedOutput, TilerError> {
        // Multi-epoch (`2..=4` STAC items) change-detection readers rewrite `t1_`..`t4_`
        // expressions across heterogeneous epoch assets with Intersection/Union footprint masking,
        // so rendering delegates through `read` -> `encode_raster_buffer` (`RenderPath::Generic`).
        render_via_read(self, geobox, plan).await
    }

    async fn point(&self, lon: f64, lat: f64, opts: &PointOpts) -> Result<PointResult, TilerError> {
        let (slot_vals, exact_values): (Vec<_>, Vec<_>) = sample_assets_point_values(
            &self.ctx,
            &self.assets,
            self.slot_bands.as_deref(),
            lon,
            lat,
            opts,
            self.footprint_mode(),
        )
        .await?
        .into_iter()
        .unzip();
        if let Some(ref expr_str) = self.rewritten_expr {
            let (values, band_names) = eval_point_expression(expr_str, &slot_vals)?;
            return Ok(PointResult {
                exact_values: vec![],
                coordinates: [lon, lat],
                values,
                band_names,
            });
        }
        Ok(PointResult {
            exact_values,
            coordinates: [lon, lat],
            values: slot_vals,
            band_names: self.slot_descriptions.clone(),
        })
    }

    #[cfg(feature = "zonal")]
    async fn statistics(&self, opts: &DatasetStatsOpts) -> Result<DatasetStatistics, TilerError> {
        let info = compute_assets_info_with_ortho(
            &self.ctx,
            &self.assets,
            &self.slot_descriptions,
            self.items.first().and_then(|i| i.bbox),
            self.plan.footprint_mode,
            &opts.ortho,
        )?;
        let geobox = if let (Some(crs), Some(affine)) = (info.crs, info.native_affine)
            && affine.is_axis_aligned()
            && affine.a > 0.
            && affine.e < 0.
        {
            let native = GeoBox::new(crs, affine, info.width, info.height)?;
            super::server_render::scaled_preview_grid(
                native,
                None,
                opts.max_size,
                opts.stats.width,
                opts.stats.height,
            )?
        } else {
            let (w, h) =
                if opts.size() == crate::MaxSize::Native && info.width > 0 && info.height > 0 {
                    let (w, h) = crate::plan::dims::max_size_dims(info.width, info.height, 4096);
                    crate::plan::dims::resolve_query_dims(w, h, opts.stats.width, opts.stats.height)
                } else {
                    let dim = opts.max_size.clamp(16, 1024);
                    (dim, dim)
                };
            GeoBox::from_bbox(info.bounds_wgs84, CrsModel::WGS84, w, h)?
        };
        let mut read_opts = ReadOpts {
            bands: BandSelection::All,
            unscale: opts.unscale,
            nodata_override: opts.nodata_override,
            ortho: opts.ortho.clone(),
            ..Default::default()
        };
        apply_rewritten_expr_selection(self.rewritten_expr.as_deref(), &mut read_opts.bands)?;
        let buf = read_mixed_raster_geobox(
            &self.ctx,
            &self.assets,
            self.slot_bands.as_deref(),
            &self.slot_descriptions,
            &geobox,
            &read_opts,
        )
        .await?;
        Ok(raster_buffer_to_statistics(&buf, &opts.stats))
    }
}

#[cfg(test)]
mod tests;
