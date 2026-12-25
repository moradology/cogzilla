//! Unscale folding, native-resolution bbox dimension calculation, and CRS-aware resampling resolution.

use cogzilla_kernel::ResampleMode;

use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::geo::native_bbox_dims_in_crs_f64;
use crate::ortho::OrthoOptions;
use crate::output::select::StacAssetLike;
use crate::plan::RenderStyle;

/// Compute aspect-preserving `(width, height)` pixel dimensions for `bbox`, with the longest
/// side capped at 4096. Without a reference grid, native uses that output ceiling.
/// Use [`max_size_dims`] when the native dimensions are known.
pub fn aspect_preserving_dims(bbox: [f64; 4], max_size: u32) -> (u32, u32) {
    bbox_aspect_dims(bbox, max_size, None, None)
}

/// East-west extent of a box. `west > east` within +/-180, with latitude in order, is an
/// antimeridian crossing.
fn x_span(b: [f64; 4]) -> f64 {
    if b[2] < b[0] && b[1] <= b[3] && b[0].abs() <= 180.0 && b[2].abs() <= 180.0 {
        b[2] + 360.0 - b[0]
    } else {
        (b[2] - b[0]).abs()
    }
}

/// With no reference raster, use the original spans for a requested axis.
/// Rounding a max-size grid first can collapse a narrow window to one pixel.
pub fn bbox_aspect_dims(
    bbox: [f64; 4],
    max_size: u32,
    width: Option<u32>,
    height: Option<u32>,
) -> (u32, u32) {
    let dx = x_span(bbox);
    let dy = (bbox[3] - bbox[1]).abs();
    let cap = crate::MaxSize::from_raw(max_size).capped(4096);
    if !dx.is_finite() || !dy.is_finite() || dx <= 0.0 || dy <= 0.0 {
        return resolve_query_dims(cap, cap, width, height);
    }
    if width.is_some() || height.is_some() {
        return resolve_query_dims_f64(dx, dy, width, height);
    }
    fit_long_side(dy / dx, cap)
}

/// Ignore reprojection noise just above an integer pixel count. Bound the
/// tolerance at the render limit so it stays subpixel even for large rasters.
pub(crate) fn ceil_snapped(side: f64, limit: u32) -> u32 {
    let tolerance = 1e-9 * side.clamp(1.0, 4096.0);
    ((side - tolerance).ceil() as u32).clamp(1, limit)
}

pub(crate) fn fit_long_side(ratio: f64, max_size: u32) -> (u32, u32) {
    let max_size = max_size.max(1);
    let max_s = f64::from(max_size);
    if ratio > 1.0 {
        (ceil_snapped(max_s / ratio, max_size), max_size)
    } else {
        (max_size, ceil_snapped(max_s * ratio, max_size))
    }
}

/// Output `(width, height)` of a `width × height` raster read under `max_size`, as rio-tiler's
/// `_get_width_height` has it: the long side becomes `max_size` and the short side is
/// `ceil`ed from the `height / width` ratio. A raster already within `max_size` keeps its size.
/// Zero leaves the native dimensions unchanged.
pub fn max_size_dims(width: u32, height: u32, max_size: u32) -> (u32, u32) {
    let (width, height) = (width.max(1), height.max(1));
    let Some(limit) = crate::MaxSize::from_raw(max_size).as_limit() else {
        return (width, height);
    };
    let max_size = limit.get();
    if width.max(height) <= max_size {
        return (width, height);
    }
    fit_long_side(f64::from(height) / f64::from(width), max_size)
}

/// A requested axis overrides max_size and uses the full raster aspect ratio.
pub fn preview_dims(
    width: u32,
    height: u32,
    max_size: u32,
    q_w: Option<u32>,
    q_h: Option<u32>,
) -> (u32, u32) {
    if q_w.is_some() || q_h.is_some() {
        resolve_query_dims(width, height, q_w, q_h)
    } else {
        max_size_dims(
            width,
            height,
            crate::MaxSize::from_raw(max_size).capped(4096),
        )
    }
}

/// Size a WGS84 window at the reference raster's resolution, with no output limit.
/// The float casts saturate, so a huge window stops at `u32::MAX`.
#[cfg(feature = "polygon-stats")]
pub(crate) fn native_window_size(
    bounds: [f64; 4],
    source: [f64; 4],
    width: u32,
    height: u32,
) -> (u32, u32) {
    let side = |span: f64, source_span: f64, pixels: u32| {
        (span / source_span.max(f64::EPSILON) * f64::from(pixels))
            .round()
            .max(1.) as u32
    };
    (
        side(x_span(bounds), x_span(source), width),
        side(
            (bounds[3] - bounds[1]).abs(),
            (source[3] - source[1]).abs(),
            height,
        ),
    )
}

/// [`native_window_size`] under the 4096 render limit. Composite grids
/// use the first source as their reference. A caller with its own `max_size`
/// must apply it to the uncapped size, so the short side is rounded only once.
#[cfg(feature = "polygon-stats")]
pub(crate) fn native_window_dims(
    bounds: [f64; 4],
    source: [f64; 4],
    width: u32,
    height: u32,
) -> (u32, u32) {
    let (w, h) = native_window_size(bounds, source, width, height);
    max_size_dims(w, h, 4096)
}

fn cog_band_scale_offset<A: StacAssetLike>(
    cogs: &[A],
    slot_bands: Option<&[u16]>,
    b1: u16,
) -> (f64, f64) {
    let i = b1.saturating_sub(1) as usize;
    if let Some(sb) = slot_bands {
        let slot = i.min(cogs.len() - 1);
        let band = sb.get(slot).map_or(0, |b| usize::from(b.saturating_sub(1)));
        cogs[slot].asset_scale_offset_f64(band)
    } else if cogs.len() > 1 {
        cogs[i.min(cogs.len() - 1)].asset_scale_offset_f64(0)
    } else {
        cogs[0].asset_scale_offset_f64(i)
    }
}

/// Returns `true` when `unscale` must be applied per-sample in `BandSource` for `cogs`
/// (either because `bands.needs_source_unscale(format)` is true, or because a referenced band
/// cannot be algebraically folded into rescale bounds, e.g. `scale == 0.0`, #3109).
pub(crate) fn needs_source_unscale_cogs<A: StacAssetLike>(
    bands: &RenderStyle,
    format: cogzilla_kernel::OutputFormat,
    cogs: &[A],
    slot_bands: Option<&[u16]>,
) -> bool {
    if cogs.is_empty() {
        return bands.needs_source_unscale(format);
    }
    !bands.can_fold_unscale(format, |b1| cog_band_scale_offset(cogs, slot_bands, b1))
}

/// Fold GDAL `scale`/`offset` into rescale bounds when unscaling is enabled (zero per-pixel cost!).
#[doc(hidden)]
pub fn apply_unscale_cogs<A: StacAssetLike>(
    bands: &mut RenderStyle,
    cogs: &[A],
    slot_bands: Option<&[u16]>,
) {
    if cogs.is_empty() {
        return;
    }
    bands.fold_unscale(|b1| cog_band_scale_offset(cogs, slot_bands, b1));
}

/// Compute native-resolution `(width, height)` for `dst_bbox` capped at `max_dim`,
/// matching TiTiler / GDAL `WarpedVRT` without upsampling past native pixel resolution.
fn capped_native_bbox_dims<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cog: &cogzilla_io::OpenedCog,
    dst_crs: &cogzilla_proj::CrsModel,
    wgs_bbox: [f64; 4],
    dst_bbox: [f64; 4],
    cap: u32,
) -> (u32, u32) {
    let Ok(crs) = tiler.get_or_build_crs(cog) else {
        return aspect_preserving_dims(dst_bbox, cap);
    };
    let (nat_w, nat_h) =
        native_bbox_dims_in_crs_f64(cog.index.full_res(), &crs, dst_crs, wgs_bbox, dst_bbox);
    // rio-tiler rounds the native window before applying max_size. An intermediate
    // 4096-pixel grid would round the short side twice.
    max_size_dims(
        nat_w.round_ties_even() as u32,
        nat_h.round_ties_even() as u32,
        cap,
    )
}

/// Resolve output `(width, height)` for a target `dst_bbox` in `dst_crs` capped at `max_dim`,
/// applying optional `q_w` / `q_h` overrides and RPC orthorectification options (`ortho`).
#[allow(clippy::too_many_arguments)]
pub fn resolve_bbox_query_dims_with_ortho<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cog: &cogzilla_io::OpenedCog,
    dst_crs: &cogzilla_proj::CrsModel,
    wgs_bbox: [f64; 4],
    dst_bbox: [f64; 4],
    max_dim: u32,
    q_w: Option<u32>,
    q_h: Option<u32>,
    ortho: &OrthoOptions,
) -> (u32, u32) {
    let cap = crate::MaxSize::from_raw(max_dim).capped(4096);
    if let Ok(Some(resolved)) = crate::ortho::resolve_cog_rpc(cog, ortho) {
        let (rx0, ry0) = resolved.model.nominal_deg_per_px();
        let [w, s, mut e, n] = wgs_bbox;
        if e < w {
            e += 360.0;
        }
        let nat_w_f = ((e - w).abs() / rx0.max(1e-12)).max(1.0);
        let nat_h_f = ((n - s).abs() / ry0.max(1e-12)).max(1.0);
        return match (q_w, q_h) {
            (Some(w), Some(h)) => (w.clamp(1, 4096), h.clamp(1, 4096)),
            (None, None) => {
                let max_d = nat_w_f.max(nat_h_f);
                if max_d <= cap as f64 {
                    (
                        nat_w_f.round().clamp(1.0, cap as f64) as u32,
                        nat_h_f.round().clamp(1.0, cap as f64) as u32,
                    )
                } else {
                    fit_long_side(nat_h_f / nat_w_f, cap)
                }
            }
            _ => resolve_query_dims_f64(nat_w_f, nat_h_f, q_w, q_h),
        };
    }
    match (q_w, q_h) {
        (Some(w), Some(h)) => (w.clamp(1, 4096), h.clamp(1, 4096)),
        (None, None) => capped_native_bbox_dims(tiler, cog, dst_crs, wgs_bbox, dst_bbox, cap),
        (q_w, q_h) => {
            if let Ok(crs) = tiler.get_or_build_crs(cog) {
                let (nat_w, nat_h) = native_bbox_dims_in_crs_f64(
                    cog.index.full_res(),
                    &crs,
                    dst_crs,
                    wgs_bbox,
                    dst_bbox,
                );
                if nat_w.is_finite() && nat_h.is_finite() && nat_w > 0.0 && nat_h > 0.0 {
                    return resolve_query_dims_f64(nat_w, nat_h, q_w, q_h);
                }
            }
            bbox_aspect_dims(dst_bbox, cap, q_w, q_h)
        }
    }
}

/// Match TiTiler / rio-tiler resampling semantics: when the source CRS matches the target CRS,
/// `resampling` applies; when reprojecting across CRSes, `reproject` applies.
pub fn resolve_resample<S: CogBlockStore>(
    tiler: Option<&TilerContext<S>>,
    resample: ResampleMode,
    reproject: ResampleMode,
    source_cog: Option<&cogzilla_io::OpenedCog>,
    target_epsg: u16,
) -> ResampleMode {
    resolve_resample_for_crs(tiler, resample, reproject, source_cog, None, target_epsg)
}

/// [`resolve_resample`] for a caller holding the target CRS model, which a user-defined CRS needs:
/// it has no EPSG code to name it by. Without a model, `target_epsg` defines the target.
pub fn resolve_resample_for_crs<S: CogBlockStore>(
    tiler: Option<&TilerContext<S>>,
    resample: ResampleMode,
    reproject: ResampleMode,
    source_cog: Option<&cogzilla_io::OpenedCog>,
    target_crs: Option<&cogzilla_proj::CrsModel>,
    target_epsg: u16,
) -> ResampleMode {
    let Some(cog) = source_cog else {
        return resample;
    };
    let gk = &cog.index.geo_keys;
    let is_projected =
        gk.model_type == Some(1) || gk.projected_cs_type.is_some() || gk.proj_coord_trans.is_some();
    if target_epsg > 0
        && target_epsg != 32767
        && (gk.projected_cs_type == Some(target_epsg)
            || (!is_projected && gk.geographic_type == Some(target_epsg)))
    {
        return resample;
    }
    let crs_res = if let Some(t) = tiler {
        t.get_or_build_crs(cog).ok()
    } else {
        cogzilla_proj::CrsModel::from_geokeys(gk).ok()
    };
    let declared_code = if is_projected {
        gk.projected_cs_type
    } else {
        gk.geographic_type
    };
    // A source with its own code is matched by code; only a user-defined one by its model.
    if matches!(declared_code, None | Some(0 | 32767))
        && let Some(source) = crs_res.as_ref()
        && match target_crs {
            Some(target) => source == target,
            None => cogzilla_proj::CrsModel::from_epsg(u32::from(target_epsg))
                .is_ok_and(|target| *source == target),
        }
    {
        return resample;
    }
    let same_crs = match crs_res {
        Some(cogzilla_proj::CrsModel::WEB_MERCATOR) => target_epsg == 3857,
        Some(ref c) if c.is_wgs84_degrees() => {
            cogzilla_proj::CrsModel::from_epsg(u32::from(target_epsg))
                .is_ok_and(|t| t.is_wgs84_degrees())
        }
        _ => false,
    };
    if same_crs { resample } else { reproject }
}

/// Whether `tms_id` is gridded in `OGC:CRS84`. rio-tiler holds that apart from `EPSG:4326`, so a
/// tile on such a set is a warp of an `EPSG:4326` source even though both are WGS84 degrees.
pub fn tms_is_crs84(tms_id: &str) -> bool {
    cogzilla_tms::lookup_tms(tms_id).is_some_and(|tms| tms.crs_uri.ends_with("/CRS84"))
}

/// [`resolve_resample`] for a tile of `tms_id`. An unregistered id is gridded as Web Mercator.
pub fn resolve_resample_for_tms<S: CogBlockStore>(
    tiler: Option<&TilerContext<S>>,
    resample: ResampleMode,
    reproject: ResampleMode,
    source_cog: Option<&cogzilla_io::OpenedCog>,
    tms_id: &str,
) -> ResampleMode {
    // No GeoTIFF source is in CRS84: GeoKeys can only name EPSG:4326.
    if source_cog.is_some() && tms_is_crs84(tms_id) {
        return reproject;
    }
    let target_epsg =
        cogzilla_tms::lookup_tms(tms_id).map_or(3857, |tms| u16::try_from(tms.epsg).unwrap_or(0));
    resolve_resample(tiler, resample, reproject, source_cog, target_epsg)
}

/// Whether a source in `source` is read without warping onto a `target` grid, `target_is_crs84`
/// saying that grid is `OGC:CRS84`.
pub fn is_same_resample_crs(
    source: &cogzilla_proj::CrsModel,
    target: &cogzilla_proj::CrsModel,
    target_is_crs84: bool,
) -> bool {
    !target_is_crs84
        && (source == target || (source.is_wgs84_degrees() && target.is_wgs84_degrees()))
}

/// Choose `resample` or `reproject` for a source in `source_crs` targeting `tms_id`.
pub fn resolve_resample_for_crs_and_tms(
    resample: ResampleMode,
    reproject: ResampleMode,
    source_crs: &cogzilla_proj::CrsModel,
    tms_id: &str,
) -> ResampleMode {
    let target_crs = cogzilla_tms::lookup_tms(tms_id)
        .and_then(|tms| tms.crs_model().ok())
        .unwrap_or(cogzilla_proj::CrsModel::WEB_MERCATOR);
    if is_same_resample_crs(source_crs, &target_crs, tms_is_crs84(tms_id)) {
        resample
    } else {
        reproject
    }
}

/// Validate and normalize a parsed bbox `[minx, miny, maxx, maxy]` against its coordinate CRS.
pub fn resolve_input_bbox(
    mut bbox: [f64; 4],
    coord_crs: Option<&cogzilla_proj::CrsModel>,
) -> Result<[f64; 4], TilerError> {
    if !bbox.iter().all(|v| v.is_finite()) {
        return Err(TilerError::invalid_bbox("coordinates must be finite"));
    }
    if bbox[1] >= bbox[3] {
        return Err(TilerError::invalid_bbox(format!(
            "miny ({}) must be less than maxy ({})",
            bbox[1], bbox[3]
        )));
    }
    let is_geo = coord_crs.is_none_or(cogzilla_proj::CrsModel::is_geographic);
    if is_geo
        && (bbox[0] < -180.0 || bbox[0] > 180.0)
        && (bbox[2] < -180.0 || bbox[2] > 180.0)
        && let (Some(n0), Some(n2)) = (
            cogzilla_proj::normalize_geographic_lon(bbox[0]),
            cogzilla_proj::normalize_geographic_lon(bbox[2]),
        )
    {
        let shift = n0 - bbox[0];
        if (bbox[2] + shift - n2).abs() < 1e-9 || (bbox[2] - bbox[0]) <= 360.0 {
            bbox[0] += shift;
            bbox[2] += shift;
        }
    }
    if bbox[0] > bbox[2] {
        if is_geo && bbox[0] >= -180.0 && bbox[0] <= 180.0 && bbox[2] >= -180.0 && bbox[2] <= 180.0
        {
            bbox[2] += 360.0;
        } else {
            return Err(TilerError::invalid_bbox(format!(
                "minx ({}) must be less than maxx ({})",
                bbox[0], bbox[2]
            )));
        }
    } else if bbox[0] == bbox[2] {
        return Err(TilerError::invalid_bbox(format!(
            "minx ({}) must be less than maxx ({})",
            bbox[0], bbox[2]
        )));
    }
    Ok(bbox)
}

/// Whether a request's values are the raster's own whole numbers, which `mean` and `median`
/// are cast back to; only then does the cast lose anything.
pub fn reads_whole_numbers(
    unscale: bool,
    bands: &RenderStyle,
    sample_type: cogzilla_raster::SampleType,
) -> bool {
    !unscale
        && matches!(
            bands,
            RenderStyle::SingleBand { .. }
                | RenderStyle::Rgb { .. }
                | RenderStyle::MultiBand { .. }
        )
        && sample_type.storable_range().is_some()
}

/// Whether a single-band raster's own palette colours the picture: nothing else asked for colour.
pub fn has_embedded_palette(
    custom_colormap: bool,
    colormap_explicit: bool,
    has_rescale: bool,
    cog: &cogzilla_io::OpenedCog,
    bands: &RenderStyle,
) -> bool {
    !custom_colormap
        && !colormap_explicit
        && !has_rescale
        && matches!(bands, RenderStyle::SingleBand { .. })
        && cog.index.color_map.is_some()
}

/// How a request's custom colormap JSON is read: `colormap_type=linear` makes an object a
/// linear ramp blended in `space` (`colormap_space=`); otherwise it is a discrete class map.
pub fn colormap_json_kind(
    linear: bool,
    space: cogzilla_kernel::ColormapSpace,
) -> cogzilla_kernel::colormap::JsonKind {
    if linear {
        cogzilla_kernel::colormap::JsonKind::Linear(space)
    } else {
        cogzilla_kernel::colormap::JsonKind::Discrete
    }
}

/// Parse a request's custom colormap JSON. An explicit `rescale` keys the map by rescaled
/// bytes instead of raw pixel values; empty `{}` / `[]` means no colormap (`Ok(None)`).
pub fn parse_custom_colormap(
    json: &str,
    rescale_explicit: bool,
    kind: cogzilla_kernel::colormap::JsonKind,
) -> Result<Option<cogzilla_kernel::CustomColormapLookup>, cogzilla_kernel::colormap::ColormapError>
{
    cogzilla_kernel::CustomColormapLookup::from_json(
        json,
        kind,
        cogzilla_kernel::ColormapKeys::from_rescale_explicit(rescale_explicit),
    )
}

/// The colour map a request asks for: its custom JSON map, else the raster's own palette.
pub fn resolve_custom_lut(
    custom_colormap_json: Option<&str>,
    has_rescale: bool,
    json_kind: cogzilla_kernel::colormap::JsonKind,
    colormap_explicit: bool,
    cog: Option<&cogzilla_io::OpenedCog>,
    bands: &RenderStyle,
) -> Result<Option<cogzilla_kernel::CustomColormapLookup>, TilerError> {
    if let Some(json) = custom_colormap_json {
        return parse_custom_colormap(json, has_rescale, json_kind)
            .map_err(|e| TilerError::BadRequest(e.to_string()));
    }
    if let Some(cog) = cog
        && has_embedded_palette(false, colormap_explicit, has_rescale, cog, bands)
        && let Some(pal) = &cog.index.color_map
    {
        return Ok(Some(
            cogzilla_kernel::CustomColormapLookup::from_rgba_palette(pal),
        ));
    }
    Ok(None)
}

/// Apply optional `q_w` / `q_h` dimension overrides onto aspect-preserving float dimensions,
/// preserving exact unrounded aspect ratio when only one axis is specified (matching `rio-tiler`).
pub fn resolve_query_dims_f64(
    default_w: f64,
    default_h: f64,
    q_w: Option<u32>,
    q_h: Option<u32>,
) -> (u32, u32) {
    // Match rio-tiler output_size, including the division order before ceil.
    let ratio = default_h / default_w;
    match (q_w, q_h) {
        (Some(w), Some(h)) => (w.clamp(1, 4096), h.clamp(1, 4096)),
        (Some(w), None) => {
            let w = w.clamp(1, 4096);
            let h = ceil_snapped(f64::from(w) * ratio, 4096);
            (w, h)
        }
        (None, Some(h)) => {
            let h = h.clamp(1, 4096);
            let w = ceil_snapped(f64::from(h) / ratio, 4096);
            (w, h)
        }
        (None, None) => (
            default_w.round().clamp(1.0, 4096.0) as u32,
            default_h.round().clamp(1.0, 4096.0) as u32,
        ),
    }
}

/// Apply optional `q_w` / `q_h` dimension overrides onto aspect-preserving default dimensions.
pub fn resolve_query_dims(
    default_w: u32,
    default_h: u32,
    q_w: Option<u32>,
    q_h: Option<u32>,
) -> (u32, u32) {
    resolve_query_dims_f64(default_w as f64, default_h as f64, q_w, q_h)
}

/// Resolve an inclusive `(min_zoom, max_zoom)` range from defaults and optional overrides.
///
/// Reversed bounds are clamped so `max_zoom >= min_zoom`: when `req_min` exceeds the upper bound,
/// `max_zoom` is raised to `req_min`; when only `req_max` is below `def_min`, `min_zoom` is
/// lowered to `req_max`.
pub fn resolve_zoom_range(
    def_min: u8,
    def_max: u8,
    req_min: Option<u8>,
    req_max: Option<u8>,
) -> (u8, u8) {
    match (req_min, req_max) {
        (Some(mn), Some(mx)) => (mn, mx.max(mn)),
        (Some(mn), None) => (mn, def_max.max(mn)),
        (None, Some(mx)) => (def_min.min(mx), mx),
        (None, None) => (def_min, def_max),
    }
}

#[cfg(test)]
mod tests;
