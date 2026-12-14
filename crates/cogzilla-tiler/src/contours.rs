//! Vector contour, isoband, and polygonize planning and extraction helpers.

use std::sync::Arc;

use crate::vector_grid::{ContourGrid, ScalarGridValues};
use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_kernel::vector::mvt::DEFAULT_EXTENT as DEFAULT_MVT_EXTENT;
use cogzilla_proj::{CrsModel, TileCoord};

/// Default MVT clip buffer, in tile extent units (the `isoline` layer default).
const DEFAULT_MVT_BUFFER: i32 = cogzilla_kernel::vector::mvt::DEFAULT_BUFFER as i32;
use cogzilla_tms::TmsDef;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::geo::{
    bbox_to_wgs84, normalize_render_bbox, reproject_wgs84_bounds, tile_intersects_cog_with_ortho,
};
use crate::ortho::OrthoOptions;
use crate::plan::RenderStyle;
pub use crate::vector::VectorTileFormat;
use crate::vector::{
    ContourExtractSpec, VectorExtractMode, expanded_corner_bbox,
    sample_cog_scalar_values_with_ortho,
};

/// Parse an optional vector contour output format parameter (`geojson`, `mvt`, or `pbf`),
/// defaulting to [`VectorTileFormat::GeoJson`] when omitted or empty.
pub fn resolve_contours_route_format(
    format_param: Option<&str>,
) -> Result<VectorTileFormat, TilerError> {
    match format_param.map(str::trim) {
        None | Some("") => Ok(VectorTileFormat::GeoJson),
        Some(ext) => VectorTileFormat::from_ext(ext).ok_or_else(|| {
            TilerError::BadRequest(format!(
                "unsupported /contours format '{ext}' (use geojson, mvt, or pbf)"
            ))
        }),
    }
}

/// Shared tile-sampling geometry plan for `.mvt`, `.pbf`, and `.geojson` vector tiles.
///
/// For `.mvt`/`.pbf`, `unbuffered_tb` maps strictly to `[0, 4096] × [0, 4096]` while `sampled_tb`
/// expands symmetrically by integer grid cells covering the requested clip buffer (`DEFAULT_MVT_BUFFER = 64`
/// extent units when `?buffer=` is omitted) so adjacent tiles share identical boundary crossings.
#[derive(Debug)]
pub struct VectorTilePlan {
    pub mode: VectorExtractMode,
    pub spec: ContourExtractSpec,
    pub resample: ResampleMode,
    pub base_ts: u32,
    pub intersection_buffer: f32,
    pub unbuffered_tb: [f64; 4],
    pub sampled_tb: [f64; 4],
    pub render_bbox: [f64; 4],
    pub sample_w: u32,
    pub sample_h: u32,
    pub mvt_buffer: i32,
}

/// Hard cap on total padded sample cells (`sample_w * sample_h`) allocated for a single
/// vector tile (`.mvt`, `.pbf`, `.geojson`). With `n_cells <= 256` and `buffer <= tile_size`,
/// normal padded grids are at most `769 * 769 = 591,361` cells.
pub const MAX_VECTOR_TILE_SAMPLE_CELLS: u64 = 1024 * 1024;

/// Build a validated [`VectorTilePlan`] for a single TMS tile coordinate and vector format.
#[allow(clippy::too_many_arguments)]
pub fn build_vector_tile_plan(
    tms_def: &TmsDef,
    tms_name: &str,
    coord: TileCoord,
    base_ts: u32,
    algorithm: Option<&str>,
    spec: ContourExtractSpec,
    resample: ResampleMode,
    has_explicit_buffer: bool,
    raw_buffer: f32,
    fmt: VectorTileFormat,
) -> Result<VectorTilePlan, TilerError> {
    if base_ts == 0 {
        return Err(TilerError::BadRequest("tile_size must be >= 1".into()));
    }
    if !raw_buffer.is_finite() || raw_buffer < 0.0 {
        return Err(TilerError::BadRequest(format!(
            "invalid vector tile buffer {raw_buffer}: must be finite and >= 0"
        )));
    }
    if f64::from(raw_buffer) > f64::from(base_ts) {
        return Err(TilerError::BadRequest(format!(
            "vector tile buffer ({raw_buffer}) cannot exceed tile_size ({base_ts})"
        )));
    }
    let mode = VectorExtractMode::from_tile_algorithm(algorithm)?;
    let n_cells = base_ts.clamp(16, 256);
    let Some(unbuffered_tb) = tms_def.tile_bounds(coord.z, coord.x, coord.y, 0.0, base_ts) else {
        return Err(TilerError::NotFound(format!(
            "tile {}/{}/{} out of range for {tms_name}",
            coord.z, coord.x, coord.y
        )));
    };

    let (sampled_tb, mvt_buffer, total_cells, intersection_buffer) = match fmt {
        VectorTileFormat::Mvt => {
            let mvt_buf = if has_explicit_buffer {
                ((f64::from(raw_buffer)) * (f64::from(DEFAULT_MVT_EXTENT) / f64::from(base_ts)))
                    .round() as i32
            } else {
                DEFAULT_MVT_BUFFER
            }
            .max(0);
            let cell_mvt = f64::from(DEFAULT_MVT_EXTENT) / f64::from(n_cells);
            let pad_cells = if mvt_buf > 0 {
                (f64::from(mvt_buf) / cell_mvt).ceil() as u32
            } else {
                0
            };
            let actual_px_buf =
                (f64::from(pad_cells) * f64::from(base_ts) / f64::from(n_cells)) as f32;
            let stb = tms_def
                .tile_bounds(coord.z, coord.x, coord.y, actual_px_buf, base_ts)
                .unwrap_or(unbuffered_tb);
            (
                stb,
                mvt_buf,
                n_cells.saturating_add(2 * pad_cells),
                actual_px_buf,
            )
        }
        VectorTileFormat::GeoJson => {
            let stb = tms_def
                .tile_bounds(coord.z, coord.x, coord.y, raw_buffer, base_ts)
                .unwrap_or(unbuffered_tb);
            (stb, 0, n_cells, raw_buffer)
        }
    };

    let (render_bbox, sample_w, sample_h) = match mode {
        VectorExtractMode::Contours | VectorExtractMode::Isobands => {
            let (expanded, n_plus_1) = expanded_corner_bbox(sampled_tb, total_cells);
            (expanded, n_plus_1, n_plus_1)
        }
        VectorExtractMode::Polygonize => (sampled_tb, total_cells, total_cells),
    };

    let sample_cells = u64::from(sample_w).saturating_mul(u64::from(sample_h));
    if sample_cells > MAX_VECTOR_TILE_SAMPLE_CELLS {
        return Err(TilerError::BadRequest(format!(
            "vector tile sample grid {sample_w}x{sample_h} ({sample_cells} cells) exceeds maximum ({MAX_VECTOR_TILE_SAMPLE_CELLS})"
        )));
    }

    Ok(VectorTilePlan {
        mode,
        spec,
        resample,
        base_ts,
        intersection_buffer,
        unbuffered_tb,
        sampled_tb,
        render_bbox,
        sample_w,
        sample_h,
        mvt_buffer,
    })
}

/// Extract and encode vector features (GeoJSON or MVT) from sampled scalar values for a [`VectorTilePlan`].
pub fn encode_vector_tile_bytes(
    plan: &VectorTilePlan,
    values: impl Into<ScalarGridValues>,
    grid_crs: &CrsModel,
    dst_crs: &CrsModel,
    fmt: VectorTileFormat,
) -> Result<(Bytes, &'static str), TilerError> {
    let grid = match plan.mode {
        VectorExtractMode::Contours | VectorExtractMode::Isobands => {
            ContourGrid::from_vertex_corners_values(
                plan.sampled_tb,
                plan.sample_w as usize,
                plan.sample_h as usize,
                values,
            )
        }
        VectorExtractMode::Polygonize => ContourGrid::from_pixel_centers_values(
            plan.sampled_tb,
            plan.sample_w as usize,
            plan.sample_h as usize,
            values,
        ),
    }
    .map_err(TilerError::BadRequest)?;

    let bytes = crate::vector::encode_vector_grid_bytes(
        &grid,
        plan.unbuffered_tb,
        grid_crs,
        dst_crs,
        plan.mode,
        &plan.spec,
        plan.mvt_buffer,
        fmt,
    )?;
    Ok((Bytes::from(bytes), fmt.content_type()))
}

/// Inputs for [`encode_pixel_center_contours`].
#[derive(Debug)]
pub struct PixelCenterContourRequest<'a> {
    /// Destination bounding box in `dst_crs` coordinates (`[minx, miny, maxx, maxy]`).
    pub dst_bbox: [f64; 4],
    /// Destination CRS for the pixel-center scalar grid.
    pub dst_crs: &'a CrsModel,
    /// Grid width in pixels.
    pub out_w: u32,
    /// Grid height in pixels.
    pub out_h: u32,
    /// Row-major scalar grid values (`out_w * out_h`).
    pub values: Vec<f64>,
    /// Extraction mode (contours, isobands, or polygonize).
    pub mode: VectorExtractMode,
    /// Extraction level, smoothing, and simplification specification.
    pub spec: &'a ContourExtractSpec,
    /// Output vector format (GeoJSON or MVT).
    pub fmt: VectorTileFormat,
}

/// Extract and encode contours, isobands, or polygonized features from a pixel-center scalar grid.
pub fn encode_pixel_center_contours(
    req: PixelCenterContourRequest<'_>,
) -> Result<(Bytes, &'static str), TilerError> {
    encode_pixel_center_values(
        req.dst_bbox,
        req.dst_crs,
        req.out_w,
        req.out_h,
        req.values.into(),
        req.mode,
        req.spec,
        req.fmt,
    )
}

/// Like [`encode_pixel_center_contours`], accepting either `Vec<f32>` or `Vec<f64>` samples.
#[allow(clippy::too_many_arguments)]
pub fn encode_pixel_center_contours_values(
    dst_bbox: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
    values: impl Into<ScalarGridValues>,
    mode: VectorExtractMode,
    spec: &ContourExtractSpec,
    fmt: VectorTileFormat,
) -> Result<(Bytes, &'static str), TilerError> {
    encode_pixel_center_values(
        dst_bbox,
        dst_crs,
        out_w,
        out_h,
        values.into(),
        mode,
        spec,
        fmt,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_pixel_center_values(
    dst_bbox: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
    values: ScalarGridValues,
    mode: VectorExtractMode,
    spec: &ContourExtractSpec,
    fmt: VectorTileFormat,
) -> Result<(Bytes, &'static str), TilerError> {
    let grid =
        ContourGrid::from_pixel_centers_values(dst_bbox, out_w as usize, out_h as usize, values)
            .map_err(TilerError::BadRequest)?;
    let bytes = crate::vector::encode_vector_grid_bytes(
        &grid, dst_bbox, dst_crs, dst_crs, mode, spec, 0, fmt,
    )?;
    Ok((Bytes::from(bytes), fmt.content_type()))
}

/// Decode tightly packed little-endian `f32` raster bytes into an `f32` scalar grid.
pub fn decode_scalar_f32_vec(
    raw: &[u8],
    out_w: u32,
    out_h: u32,
    label: &str,
) -> Result<Vec<f32>, TilerError> {
    let expected = (out_w as usize) * (out_h as usize);
    if raw.len() != expected * 4 {
        return Err(TilerError::BadRequest(format!(
            "unexpected {label} byte length {}",
            raw.len()
        )));
    }
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

/// Decode tightly packed little-endian `f32` raster bytes into an `f64` scalar grid.
pub fn decode_scalar_f32_bytes(
    raw: &[u8],
    out_w: u32,
    out_h: u32,
    label: &str,
) -> Result<Vec<f64>, TilerError> {
    decode_scalar_f32_vec(raw, out_w, out_h, label).map(|v| v.into_iter().map(f64::from).collect())
}

/// Resolve both WGS84 and destination-CRS bounding boxes for a contour extraction request.
pub fn resolve_contour_wgs_and_dst_bbox(
    ds_wgs: [f64; 4],
    raw_bbox: Option<[f64; 4]>,
    in_crs_pair: Option<(&CrsModel, u16)>,
    dst_crs: &CrsModel,
    dst_epsg: u16,
) -> Result<([f64; 4], [f64; 4]), TilerError> {
    if let Some(raw_bbox) = raw_bbox {
        let wgs84 = CrsModel::WGS84;
        let (in_crs, in_epsg) = match in_crs_pair {
            Some((c, e)) => (c, e),
            None => (&wgs84, 4326),
        };
        let wgs = if in_epsg == 4326 {
            raw_bbox
        } else {
            bbox_to_wgs84(raw_bbox, Some(in_crs))?
        };
        let dst_b = if in_epsg == dst_epsg {
            normalize_render_bbox(raw_bbox, dst_crs)?
        } else if in_epsg == 4326 {
            reproject_wgs84_bounds(wgs, dst_crs)?
        } else {
            in_crs
                .transformer_to(dst_crs)
                .bounds(cogzilla_proj::Bounds::from_array(raw_bbox))
                .ok()
                .map(cogzilla_proj::Bounds::to_array)
                .ok_or_else(|| {
                    TilerError::BadRequest("bounds could not be projected to target CRS".into())
                })?
        };
        Ok((wgs, dst_b))
    } else {
        let dst_b = if dst_epsg == 4326 {
            normalize_render_bbox(ds_wgs, dst_crs)?
        } else {
            reproject_wgs84_bounds(ds_wgs, dst_crs)?
        };
        Ok((ds_wgs, dst_b))
    }
}

/// Sample one or more COGs over `dst_bbox` and encode contours, isobands, or polygonized features.
#[allow(clippy::too_many_arguments)]
pub async fn extract_cog_contours<S: CogBlockStore>(
    tiler: &Arc<TilerContext<S>>,
    cogs: &[Arc<OpenedCog>],
    dst_bbox: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
    bands: &RenderStyle,
    resample: ResampleMode,
    nodata: Option<f64>,
    unscale: bool,
    ortho: &OrthoOptions,
    mode: VectorExtractMode,
    spec: &ContourExtractSpec,
    fmt: VectorTileFormat,
) -> Result<(Bytes, &'static str), TilerError> {
    let values = sample_cog_scalar_values_with_ortho(
        tiler,
        cogs,
        &crate::vector::CogScalarGridRequest {
            render_bbox: dst_bbox,
            grid_crs: dst_crs,
            width: out_w,
            height: out_h,
            bands,
            resample,
            nodata_override: nodata,
            unscale,
            ortho,
        },
    )
    .await?;
    encode_pixel_center_values(dst_bbox, dst_crs, out_w, out_h, values, mode, spec, fmt)
}

/// Sample one or more COGs for a TMS tile and encode vector features according to `plan`.
#[allow(clippy::too_many_arguments)]
pub async fn extract_cog_vector_tile<S: CogBlockStore>(
    tiler: &Arc<TilerContext<S>>,
    cogs: &[Arc<OpenedCog>],
    tms: &str,
    coord: TileCoord,
    plan: &VectorTilePlan,
    tms_crs: &CrsModel,
    dst_crs: &CrsModel,
    bands: &RenderStyle,
    nodata: Option<f64>,
    unscale: bool,
    ortho: &OrthoOptions,
    fmt: VectorTileFormat,
) -> Result<(Bytes, &'static str), TilerError> {
    let mut any_intersects = false;
    for c in cogs {
        if tile_intersects_cog_with_ortho(
            tiler,
            c,
            tms,
            coord,
            plan.intersection_buffer,
            plan.base_ts,
            ortho,
        )? {
            any_intersects = true;
            break;
        }
    }
    if !any_intersects {
        return Err(TilerError::NotFound("tile is outside COG bounds".into()));
    }
    let values = sample_cog_scalar_values_with_ortho(
        tiler,
        cogs,
        &crate::vector::CogScalarGridRequest {
            render_bbox: plan.render_bbox,
            grid_crs: tms_crs,
            width: plan.sample_w,
            height: plan.sample_h,
            bands,
            resample: plan.resample,
            nodata_override: nodata,
            unscale,
            ortho,
        },
    )
    .await?;
    encode_vector_tile_bytes(plan, values, tms_crs, dst_crs, fmt)
}

#[cfg(test)]
mod tests;
