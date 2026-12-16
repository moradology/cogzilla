//! `cogzilla-server bake`: render a COG's WebMercatorQuad pyramid into a `.pmtiles` archive,
//! resolving render options from the same query string the `/cog/tiles` route accepts.

use std::path::PathBuf;
use std::sync::Arc;

use cogzilla_tiler::pmtiles::bake::{BakeOptions, BakeSummary, bake_pmtiles};
use cogzilla_tiler::{OutputFormat, RenderPlan, TileCoord, TilerError, TilerOutputFormat};
use serde_json::json;

use super::{cog_bounds, effective_nodata_override, render_cogs_with_plan};
use crate::engine::TileEngine;
use crate::http::format::{data_band_count, widest_sample_type};
use crate::http::geo::tile_intersects_cog_with_ortho;
use crate::http::ogc::{TileRequestParams, build_resolved_tile_request_for_tms};
use crate::http::parsing::parse_pq_ext_format;
use crate::http::query::{ParsedQuery, parse_query};
use crate::http::request_helpers::{
    TileGridPlan, build_tile_geobox, open_query_urls_exact, resolve_custom_lut,
};

const TMS: &str = "WebMercatorQuad";

/// Inputs for [`bake_cog_pmtiles`].
#[derive(Debug, Clone)]
pub struct BakeRequest {
    /// COG path or URL.
    pub input: String,
    /// Destination `.pmtiles` path (written atomically).
    pub output: PathBuf,
    pub min_zoom: u8,
    pub max_zoom: u8,
    /// `png`, `webp`, or `jpeg`.
    pub format: String,
    /// Tiles rendered concurrently.
    pub concurrency: usize,
    /// Extra `/cog/tiles` query string (`bidx=1&rescale=0,1000&colormap_name=viridis`, ...).
    pub query: Option<String>,
}

fn percent_encode(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' | b':' => {
                (b as char).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// Reject query errors and options a PMTiles bake cannot honour.
fn check_bake_query(pq: &ParsedQuery) -> Result<(), TilerError> {
    if let Some(e) = pq.errors.first() {
        return Err(TilerError::BadRequest(e.message.clone()));
    }
    if let Some(msg) = pq.algorithm_error.as_deref() {
        return Err(TilerError::BadRequest(msg.to_string()));
    }
    if pq.buffer != 0.0 {
        // `/cog/tiles` grows a buffered tile past `tile_size`; PMTiles tiles must stay square.
        return Err(TilerError::BadRequest(
            "buffer is not supported when baking PMTiles".into(),
        ));
    }
    Ok(())
}

/// Archive display name: the input's last path segment, without query, fragment, or userinfo
/// (signed URL credentials must never reach archive metadata); `"cog"` when nothing remains.
fn archive_name(input: &str) -> String {
    let path = input.split(['?', '#']).next().unwrap_or_default();
    let path = path.split_once("://").map_or(path, |(_, rest)| {
        rest.split_once('/').map_or("", |(_, p)| p)
    });
    path.rsplit(['/', '\\'])
        .find(|seg| !seg.is_empty())
        .unwrap_or("cog")
        .to_string()
}

/// Bake `req.input` into a PMTiles v3 archive at `req.output`.
pub async fn bake_cog_pmtiles(
    engine: &Arc<TileEngine>,
    req: &BakeRequest,
) -> Result<BakeSummary, TilerError> {
    let mut query = format!("url={}", percent_encode(&req.input));
    if let Some(extra) = req
        .query
        .as_deref()
        .map(|q| q.trim_start_matches('?'))
        .filter(|q| !q.is_empty())
    {
        query.push('&');
        query.push_str(extra);
    }
    let pq = parse_query(Some(&query));
    check_bake_query(&pq)?;
    let (format, _) = parse_pq_ext_format(&req.format, &pq)?;
    let ortho = pq.ortho_options();
    let cogs =
        open_query_urls_exact(engine, &pq.urls, pq.nodata, pq.nodata_i64, pq.nodata_u64).await?;
    let bounds = cog_bounds(engine, &cogs[0], &ortho)?;
    let mut metadata = json!({ "name": archive_name(&req.input), "type": "baselayer" });
    match pq.algorithm.as_deref() {
        Some("terrarium") => metadata["encoding"] = json!("terrarium"),
        Some("terrainrgb") => metadata["encoding"] = json!("mapbox"),
        _ => {}
    }
    let opts = BakeOptions {
        bounds,
        min_zoom: req.min_zoom,
        max_zoom: req.max_zoom,
        format,
        return_mask: pq.return_mask,
        force_colour: pq.colormap_2d.is_some(),
        concurrency: req.concurrency,
        metadata,
    };
    let (pq, cogs) = (&pq, &cogs);
    bake_pmtiles(&req.output, &opts, |tile| {
        render_rgba_tile(engine, pq.clone(), cogs, tile, &req.format)
    })
    .await
}

/// Render one tile as raw RGBA through the `/cog/tiles` request resolver; `None` outside the COG.
async fn render_rgba_tile(
    engine: &TileEngine,
    mut pq: ParsedQuery,
    cogs: &[Arc<cogzilla_tiler::OpenedCog>],
    tile: TileCoord,
    ext: &str,
) -> Result<Option<Vec<u8>>, TilerError> {
    let db = if cogs.len() > 1 {
        cogs.len() as u16
    } else {
        data_band_count(cogs[0].index.full_res())
    };
    let params = TileRequestParams {
        tile,
        scale_opt: None,
        ext_opt: Some(ext),
        default_bands: db,
        sample_type: widest_sample_type(cogs),
    };
    let (treq, _, _) =
        build_resolved_tile_request_for_tms(engine, &mut pq, cogs, None, &params, TMS, false)
            .await?;
    let ortho = pq.ortho_options();
    let mut any = false;
    for c in cogs {
        any |= tile_intersects_cog_with_ortho(
            engine,
            c,
            TMS,
            tile,
            pq.buffer,
            treq.tile_size,
            &ortho,
        )?;
    }
    if !any {
        return Ok(None);
    }
    let tms_def = cogzilla_tiler::lookup_tms(TMS)
        .ok_or_else(|| TilerError::BadRequest("missing WebMercatorQuad".into()))?;
    let TileGridPlan { geobox, .. } =
        build_tile_geobox(tms_def, TMS, tile.z, tile.x, tile.y, treq.tile_size, 0.0)?;
    let plan = RenderPlan {
        style: treq.style.clone(),
        format: TilerOutputFormat::Raster(OutputFormat::RawRgba),
        resample: treq.resample,
        unscale: pq.unscale,
        nodata_override: effective_nodata_override(cogs, pq.nodata),
        return_mask: pq.return_mask,
        buffer_px: 0,
        custom_colormap: resolve_custom_lut(&pq, &cogs[0], &treq.style)?,
        custom_algorithm: pq.custom_algorithm_invocation(),
        color_formula: pq.parse_color_formula()?,
        ortho,
    };
    if let Some(colormap) = pq.colormap_2d {
        let side = treq.tile_size as usize;
        return super::render_bivariate_rgba(
            engine,
            cogs,
            &geobox,
            side * side,
            plan,
            &pq,
            colormap,
        )
        .await
        .map(Some);
    }
    Ok(Some(
        render_cogs_with_plan(engine, cogs, &geobox, &plan)
            .await?
            .to_vec(),
    ))
}

#[cfg(test)]
mod tests {
    use super::{TilerError, archive_name, check_bake_query, parse_query};

    #[test]
    fn bake_rejects_nonzero_buffer() {
        assert!(check_bake_query(&parse_query(Some("url=a.tif"))).is_ok());
        let err = check_bake_query(&parse_query(Some("url=a.tif&buffer=8"))).unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(m) if m.contains("buffer")));
    }

    #[test]
    fn archive_name_strips_credentials_query_and_fragment() {
        assert_eq!(
            archive_name("https://user:pass@example.com/path/dem.tif?X-Amz-Signature=secret"),
            "dem.tif"
        );
        assert_eq!(archive_name("s3://bucket/a/b.tif#frag"), "b.tif");
        assert_eq!(archive_name("/data/local.tif"), "local.tif");
        assert_eq!(archive_name("https://user:pass@example.com?sig=x"), "cog");
    }
}
