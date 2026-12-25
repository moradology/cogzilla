//! Vector-field algorithms on two `(U, V)` planes, shared by `/cog`, `/stac`, and `/zarr` tiles
//! (and `/zarr/bbox`): kinematics (`divergence`, `vorticity`, `shear_strain`), `wind_png`, and
//! the glyph overlays `wind_barbs` and `quiver`. Each route reads `(U, V)` on a padded grid,
//! then [`finish_vector_field`] rotates them to earth, derives, and paints the product.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::style::paint::masked_npy_planes;
use cogzilla_tiler::vector_field::VectorFieldOpts;
use cogzilla_tiler::{
    CrsModel, GeoBox, OutputFormat, RenderPlan, TilerError, TilerOutputFormat, VectorAlgorithm,
};

use crate::engine::TileEngine;
use crate::http::algorithm_params as alg_params;
use crate::http::format::GEOTIFF_CONTENT_TYPE;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{TileGridPlan, build_tile_geobox_with_margin};

pub(in crate::http) fn vector_options(
    alg: VectorAlgorithm,
    pq: &ParsedQuery,
) -> Result<VectorFieldOpts, TilerError> {
    let empty = serde_json::Map::new();
    let params = pq.algorithm_params.as_ref().unwrap_or(&empty);
    let frame = alg_params::string(params, "uv_frame")
        .map(str::parse)
        .transpose()
        .map_err(TilerError::BadRequest)?
        .unwrap_or(pq.uv_frame);
    let units = alg_params::string(params, "units")
        .map(str::parse)
        .transpose()
        .map_err(TilerError::BadRequest)?;
    Ok(VectorFieldOpts::new(
        alg,
        frame,
        units,
        alg_params::number(params, "spacing").map(|v| v as u32),
        alg_params::number(params, "line_width").map(|v| v as f32),
        alg_params::number(params, "scale").map(|v| v as f32),
    ))
}

/// Whether `fmt` / `ct` is an output a vector-field algorithm can produce.
pub(in crate::http) fn check_output(
    alg: VectorAlgorithm,
    fmt: OutputFormat,
    ct: &str,
) -> Result<(), TilerError> {
    // GeoTIFF shares the raw-RGBA/NPY formats internally; reject it before they would match.
    let ok = ct != GEOTIFF_CONTENT_TYPE
        && match fmt {
            OutputFormat::Png | OutputFormat::RawRgba => true,
            OutputFormat::Npy => alg.glyph().is_none(),
            OutputFormat::Webp { .. } | OutputFormat::Avif { .. } | OutputFormat::Jxl { .. } => {
                alg != VectorAlgorithm::WindPng
            }
            OutputFormat::Jpeg { .. } => alg.is_kinematic(),
            _ => false,
        };
    if ok {
        Ok(())
    } else if alg == VectorAlgorithm::WindPng {
        Err(TilerError::BadRequest(
            "algorithm 'wind_png' requires .png or .npy output".into(),
        ))
    } else if alg.glyph().is_some() {
        Err(TilerError::BadRequest(format!(
            "algorithm '{alg}' draws transparent RGBA: request .png or .webp"
        )))
    } else {
        Err(TilerError::BadRequest(format!(
            "algorithm '{alg}' requires .png, .webp, .jpg, or .npy output"
        )))
    }
}

/// Render one vector-field tile from COGs (`/cog` and `/stac` tiles): the tile grid is padded by
/// `buffer` plus the algorithm's halo, `read` renders `plan` (the two `(U, V)` bands, through the
/// route's own band mapping) over it, and the halo is cropped away. `cogs` are the sources the
/// components come from, whose frames must agree when `uv_frame` rotates them.
#[allow(clippy::too_many_arguments)]
pub(in crate::http) async fn render_cog_vector_tile<F, Fut>(
    engine: &TileEngine,
    cogs: &[Arc<cogzilla_tiler::OpenedCog>],
    tms_def: &'static cogzilla_tiler::TmsDef,
    tile: (&str, u8, u32, u32, u32),
    buffer: f32,
    mut plan: RenderPlan,
    pq: &ParsedQuery,
    alg: VectorAlgorithm,
    fmt: OutputFormat,
    read: F,
) -> Result<(Bytes, &'static str), TilerError>
where
    F: FnOnce(GeoBox, RenderPlan) -> Fut,
    Fut: std::future::Future<Output = Result<Bytes, TilerError>>,
{
    let (tms, z, x, y, tile_size) = tile;
    let opts = vector_options(alg, pq)?;
    let halo = opts.halo();
    let halo_px = u16::try_from(halo).map_err(|_| {
        TilerError::BadRequest("buffer overflow after adding algorithm halo".into())
    })?;
    let margin = cogzilla_tiler::HalfPixels::from_f64(buffer.into())
        .and_then(|m| m.checked_add_pixels(halo_px))
        .map_err(|msg| TilerError::BadRequest(msg.into()))?;
    let TileGridPlan {
        geobox, buffer_px, ..
    } = build_tile_geobox_with_margin(tms_def, tms, z, x, y, tile_size, margin)?;
    let grid = if buffer_px > 0 {
        geobox.pad_pixels(buffer_px)?
    } else {
        geobox.clone()
    };
    plan.buffer_px = buffer_px;
    plan.format = TilerOutputFormat::Raster(OutputFormat::Npy);
    plan.return_mask = true;
    plan.custom_colormap = None;
    let (w, h) = (grid.width as usize, grid.height as usize);
    let mut sources = Vec::with_capacity(cogs.len());
    for cog in cogs {
        // Only the CRS matters here, so never sample a DEM for it.
        sources.push(
            match cogzilla_tiler::ortho::resolve_cog_rpc(cog, &plan.ortho)? {
                Some(_) => cogzilla_tiler::CrsModel::WGS84,
                None => engine.tiler.get_or_build_crs(cog)?,
            },
        );
    }
    let source = sources[0].clone();
    // Each component is rotated by one frame: grid-relative components from differently
    // projected sources have no common basis.
    if opts.frame.rotates(source.is_geographic()) && sources.iter().any(|s| *s != source) {
        return Err(TilerError::BadRequest(format!(
            "uv_frame={} rotates grid-relative (U, V) by their source grid's convergence, but the components come from sources in different CRSes; pass uv_frame=earth if they are earth-relative",
            opts.frame
        )));
    }
    let npy = read(geobox, plan).await?;
    let mut uv = masked_npy_planes(&npy, w * h)?;
    let (u, v) = uv.split_at_mut(w * h);
    finish_vector_field(u, v, &grid, halo, &source, pq, &opts, fmt)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::http) fn finish_vector_field(
    u: &mut [f32],
    v: &mut [f32],
    grid: &GeoBox,
    halo: usize,
    source: &CrsModel,
    pq: &ParsedQuery,
    opts: &VectorFieldOpts,
    fmt: OutputFormat,
) -> Result<(Bytes, &'static str), TilerError> {
    let rescale = if opts.alg.glyph().is_some() {
        Vec::new()
    } else {
        cogzilla_tiler::style::resolve::numeric_rescales(&pq.rescale)?
    };
    // The HTTP raw raster path uses a PNG intermediate for vector products.
    let fmt = if fmt == OutputFormat::RawRgba {
        OutputFormat::Png
    } else {
        fmt
    };
    cogzilla_tiler::vector_field::finish_vector_field(
        u,
        v,
        grid,
        halo,
        source,
        &rescale,
        pq.colormap,
        pq.return_mask,
        opts,
        fmt,
    )
}
