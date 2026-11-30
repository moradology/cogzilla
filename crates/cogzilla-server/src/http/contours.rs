//! Thin HTTP vector handlers across `/cog`, `/stac`, and `/zarr` (#734, #788),
//! delegating planning and extraction to [`cogzilla_tiler::contours`].

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord};
use cogzilla_tiler::contours::{
    decode_scalar_f32_bytes, encode_pixel_center_contours, extract_cog_contours,
    extract_cog_vector_tile, resolve_contour_wgs_and_dst_bbox, resolve_contours_route_format,
};
use cogzilla_tiler::vector::{
    ContourExtractSpec, DEFAULT_CONTOUR_MAX_SIZE, VectorExtractMode, VectorTileFormat,
};

use crate::engine::{BandRequest, EngineError, TileEngine};

use crate::http::band_request::{apply_unscale_cogs, build_band_request_from_style, resolve_bbox_query_dims_with_ortho};
use crate::http::format::{data_band_count, widest_sample_type};
use crate::http::geo::tile_intersects_cog_with_ortho;
use crate::http::ogc::build_style_for_output;
use crate::http::parsing::resolve_input_bbox;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::open_query_urls;
use crate::http::stac_helpers::{expand_stac_asset_bidx, render_stac_bbox_opt_with_ortho};

pub(super) use cogzilla_tiler::contours::{
    VectorTilePlan, build_vector_tile_plan, encode_vector_tile_bytes,
};

fn contour_spec_from_query(pq: &ParsedQuery) -> Result<ContourExtractSpec, EngineError> {
    if let Some(msg) = pq.algorithm_error.as_deref() {
        return Err(EngineError::BadRequest(msg.to_string()));
    }
    ContourExtractSpec::from_opts(pq.contour_increment_f64, pq.contour_minz_f64, pq.contour_maxz_f64)
}

fn vector_resample(pq: &ParsedQuery, mode: VectorExtractMode) -> ResampleMode {
    if pq.keys.iter().any(|k| matches!(k.as_str(), "resample" | "resampling")) {
        pq.resample
    } else if mode == VectorExtractMode::Polygonize {
        ResampleMode::Nearest
    } else {
        ResampleMode::Bilinear
    }
}

fn parse_contours_request(
    pq: &ParsedQuery,
) -> Result<(VectorExtractMode, VectorTileFormat, ContourExtractSpec), EngineError> {
    Ok((
        VectorExtractMode::from_contours_route_algorithm(pq.algorithm.as_deref())?,
        resolve_contours_route_format(pq.format_param.as_deref())?,
        contour_spec_from_query(pq)?,
    ))
}

fn resolve_contour_bbox_dims(
    engine: &TileEngine,
    primary_cog: &OpenedCog,
    pq: &ParsedQuery,
) -> Result<([f64; 4], CrsModel, u32, u32), EngineError> {
    let ortho = pq.ortho_options();
    let ds_wgs = cogzilla_tiler::ortho::cog_wgs84_bounds_with_ortho(&engine.tiler, primary_cog, &ortho)?;
    let (dst_crs, dst_epsg) = pq.dst_crs.clone().or_else(|| pq.bounds_crs.clone()).unwrap_or((CrsModel::Geographic, 4326));
    let max_dim = if pq.max_size_zero {
        4096
    } else if pq.keys.iter().any(|k| k == "max_size") {
        pq.max_size.clamp(2, 4096)
    } else {
        DEFAULT_CONTOUR_MAX_SIZE
    };
    let in_crs_pair = pq.bbox_crs.as_ref().map(|(c, e)| (c, *e)).or_else(|| pq.coord_crs.as_ref().zip(pq.coord_crs_epsg));
    let resolved_raw = pq.bbox_param.map(|raw| resolve_input_bbox(raw, in_crs_pair.map(|(c, _)| c))).transpose()?;
    let (wgs_bbox, dst_bbox) = resolve_contour_wgs_and_dst_bbox(ds_wgs, resolved_raw, in_crs_pair, &dst_crs, dst_epsg)?;
    let (raw_w, raw_h) = resolve_bbox_query_dims_with_ortho(engine, primary_cog, &dst_crs, wgs_bbox, dst_bbox, max_dim, pq.width, pq.height, &ortho);
    if pq.width.is_some_and(|x| x < 2) || pq.height.is_some_and(|y| y < 2) {
        return Err(EngineError::BadRequest("contour grid width and height must be >= 2".into()));
    }
    Ok((dst_bbox, dst_crs, raw_w.clamp(2, 4096), raw_h.clamp(2, 4096)))
}

fn scalar_band_request_for_contours(
    pq: &ParsedQuery,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
) -> Result<BandRequest, EngineError> {
    let db = if cogs.len() > 1 { cogs.len() as u16 } else { data_band_count(cogs[0].index.full_res()) };
    let mut pq_scalar = pq.clone();
    pq_scalar.algorithm = None;
    let mut style = build_style_for_output(&pq_scalar, db, widest_sample_type(cogs), OutputFormat::RawF32, "application/octet-stream")?;
    if pq.unscale {
        apply_unscale_cogs(&mut style, cogs, slot_bands);
    }
    let bands = build_band_request_from_style(&style)?;
    match &bands {
        BandRequest::Single { .. }
        | BandRequest::Complex { .. }
        | BandRequest::ComplexCoherence { .. }
        | BandRequest::Spectral { .. }
        | BandRequest::CustomExpr { .. } => Ok(bands),
        other => Err(EngineError::BadRequest(format!(
            "vector extraction requires a single elevation/class band or scalar expression (got {other:?}; pass ?bidx=1 or ?expression=)"
        ))),
    }
}

fn resolve_vector_tile_size(
    pq: &ParsedQuery,
    tms: &str,
    tms_def: &cogzilla_tms::TmsDef,
    z: u8,
    scale_opt: Option<u32>,
) -> Result<u32, EngineError> {
    let base_tile_size = if tms == "WebMercatorQuad" {
        256
    } else {
        tms_def
            .matrix(z)
            .map(|m| m.tile_width.clamp(64, 4096))
            .unwrap_or(256)
    };
    match scale_opt {
        Some(sc) if (1..=4).contains(&sc) => {
            let sz = sc.saturating_mul(base_tile_size);
            if sz > 4096 {
                return Err(EngineError::BadRequest(format!(
                    "scaled tile size {sz} exceeds maximum (4096) for {tms}"
                )));
            }
            Ok(sz)
        }
        Some(other) => Err(EngineError::BadRequest(format!(
            "invalid tile scale @{other}x (expected 1..=4)"
        ))),
        None => Ok(if pq.has_explicit_tile_size() {
            pq.tile_size
        } else {
            base_tile_size
        }),
    }
}

fn plan_vector_tile_from_query(
    pq: &ParsedQuery,
    tms: &str,
    coord: TileCoord,
    scale_opt: Option<u32>,
    fmt: VectorTileFormat,
) -> Result<(VectorTilePlan, CrsModel, CrsModel), EngineError> {
    let mode = VectorExtractMode::from_tile_algorithm(pq.algorithm.as_deref())?;
    let spec = contour_spec_from_query(pq)?;
    let tms_def = cogzilla_tms::lookup_tms(tms)
        .ok_or_else(|| EngineError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
    let base_ts = resolve_vector_tile_size(pq, tms, tms_def, coord.z, scale_opt)?;
    let plan = build_vector_tile_plan(
        tms_def, tms, coord, base_ts, pq.algorithm.as_deref(), spec,
        vector_resample(pq, mode), pq.keys.iter().any(|k| k == "buffer"), pq.buffer, fmt,
    )?;
    let tms_crs = tms_def.crs_model()?;
    let dst_crs = pq.dst_crs.as_ref().map(|(c, _)| c.clone()).unwrap_or(CrsModel::Geographic);
    Ok((plan, tms_crs, dst_crs))
}

struct StacContourCogs {
    cogs: Vec<Arc<OpenedCog>>,
    slot_bands: Option<Vec<u16>>,
    pq: ParsedQuery,
    slot_epochs: Vec<usize>,
    referenced_epochs: Vec<usize>,
    footprint_mode: crate::stac::EpochFootprintMode,
}

async fn resolve_stac_contour_cogs(
    engine: &TileEngine,
    stac_source: &crate::stac::StacSource,
    pq: &ParsedQuery,
) -> Result<StacContourCogs, EngineError> {
    let items = stac_source.load_epochs(engine).await?;
    let mut pq_stac = pq.clone();
    if items.len() == 1 {
        let (names, cogs, rw) = crate::stac::resolve_stac_assets(engine, &items[0], &pq.assets, pq.expr_raw.as_deref(), pq.nodata).await?;
        let n = cogs.len();
        let (cogs, slot_bands) = expand_stac_asset_bidx(&mut pq_stac, &names, cogs, rw, true)?;
        return Ok(StacContourCogs {
            cogs, slot_bands, pq: pq_stac, slot_epochs: vec![1; n],
            referenced_epochs: vec![1], footprint_mode: crate::stac::EpochFootprintMode::Union,
        });
    }
    let plan = crate::stac::plan_multi_epoch_stac(&items, &pq.asset_entries, &pq.asset_bidx_by_name, pq.expr_raw.as_deref(), &pq.bidx)?;
    let resolved = crate::stac::open_multi_epoch_assets(
        engine, &items, &plan, pq.zarr_variable.as_deref(), pq.zarr_group.as_deref(),
        &pq.zarr_sel, pq.zarr_decode_times, pq.nodata, true,
    ).await?;
    let pre_assets = resolved.as_polymorphic();
    let slot_epochs = crate::stac::multi_epoch_slot_epochs(&plan, &pre_assets, pq.asset_as_band);
    let (exp_assets, slot_bands, rw, _) = crate::stac::finalize_multi_epoch_expr(&items, &plan, pre_assets, pq.expr_raw.as_deref(), pq.asset_as_band)?;
    let cogs: Vec<_> = exp_assets.into_iter().map(|a| match a {
        crate::stac::StacRasterAsset::Cog(c) => Ok(c),
        crate::stac::StacRasterAsset::Zarr(_) => Err(EngineError::BadRequest("this operation requires COG/GeoTIFF assets; found a Zarr asset".into())),
    }).collect::<Result<_, _>>()?;
    pq_stac.expr_raw = rw;
    pq_stac.asset_exprs.clear();
    pq_stac.asset_bidx.clear();
    pq_stac.bidx.clear();
    Ok(StacContourCogs {
        cogs, slot_bands, pq: pq_stac, slot_epochs,
        referenced_epochs: plan.referenced_epochs, footprint_mode: plan.footprint_mode,
    })
}

async fn render_stac_scalar_f32(
    engine: &TileEngine,
    stac: &StacContourCogs,
    bbox: [f64; 4],
    crs: &CrsModel,
    w: u32,
    h: u32,
    resample: ResampleMode,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
    label: &str,
) -> Result<Vec<f64>, EngineError> {
    let bands = scalar_band_request_for_contours(&stac.pq, &stac.cogs, stac.slot_bands.as_deref())?;
    let raw = render_stac_bbox_opt_with_ortho(
        engine, &stac.cogs, stac.slot_bands.as_deref(), bbox, crs, false, w, h, None,
        &cogzilla_tiler::RenderStyle::from(&bands), resample, OutputFormat::RawF32, stac.pq.nodata.map(|v| v as f32), None, None, true, stac.pq.unscale, ortho,
    ).await?;
    decode_scalar_f32_bytes(&raw, w, h, label)
}

/// `GET /cog/contours`
pub(super) async fn handle_cog_contours(engine: &Arc<TileEngine>, pq: &ParsedQuery) -> Result<(Bytes, &'static str), EngineError> {
    let (mode, fmt, spec) = parse_contours_request(pq)?;
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let (dst_bbox, dst_crs, out_w, out_h) = resolve_contour_bbox_dims(engine, &cogs[0], pq)?;
    let bands = scalar_band_request_for_contours(pq, &cogs, None)?;
    extract_cog_contours(
        &engine.tiler, &cogs, dst_bbox, &dst_crs, out_w, out_h, &bands,
        vector_resample(pq, mode), pq.nodata.map(|v| v as f32), pq.unscale, &pq.ortho_options(), mode, &spec, fmt,
    ).await
}

/// `GET /stac/contours`
pub(super) async fn handle_stac_contours(
    engine: &Arc<TileEngine>,
    stac_source: crate::stac::StacSource,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), EngineError> {
    let (mode, fmt, spec) = parse_contours_request(pq)?;
    let stac = resolve_stac_contour_cogs(engine, &stac_source, pq).await?;
    let (dst_bbox, dst_crs, out_w, out_h) = resolve_contour_bbox_dims(engine, &stac.cogs[0], &stac.pq)?;
    let ortho = stac.pq.ortho_options();
    let values = render_stac_scalar_f32(engine, &stac, dst_bbox, &dst_crs, out_w, out_h, vector_resample(&stac.pq, mode), &ortho, "STAC scalar contour").await?;
    encode_pixel_center_contours(dst_bbox, &dst_crs, out_w, out_h, values, mode, &spec, fmt)
}

/// `GET /cog/tiles/{tms}/{z}/{x}/{y}.{geojson,mvt,pbf}?algorithm=contours|isobands|polygonize`
pub(super) async fn handle_cog_vector_tile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    tms: &str,
    coord: TileCoord,
    scale_opt: Option<u32>,
    fmt: VectorTileFormat,
) -> Result<(Bytes, &'static str), EngineError> {
    let (plan, tms_crs, dst_crs) = plan_vector_tile_from_query(pq, tms, coord, scale_opt, fmt)?;
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let bands = scalar_band_request_for_contours(pq, &cogs, None)?;
    extract_cog_vector_tile(
        &engine.tiler, &cogs, tms, coord, &plan, &tms_crs, &dst_crs, &bands,
        pq.nodata.map(|v| v as f32), pq.unscale, &pq.ortho_options(), fmt,
    ).await
}

/// `GET /stac/tiles/{tms}/{z}/{x}/{y}.{geojson,mvt,pbf}?algorithm=contours|isobands|polygonize`
pub(super) async fn handle_stac_vector_tile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    stac_source: crate::stac::StacSource,
    tms: &str,
    coord: TileCoord,
    scale_opt: Option<u32>,
    fmt: VectorTileFormat,
) -> Result<(Bytes, &'static str), EngineError> {
    let (plan, tms_crs, dst_crs) = plan_vector_tile_from_query(pq, tms, coord, scale_opt, fmt)?;
    let stac = resolve_stac_contour_cogs(engine, &stac_source, pq).await?;
    let ortho = pq.ortho_options();
    let mut epoch_hit = vec![false; stac.referenced_epochs.len()];
    let mut any_intersects = false;
    for (idx, c) in stac.cogs.iter().enumerate() {
        if tile_intersects_cog_with_ortho(engine, c, tms, coord, plan.intersection_buffer, plan.base_ts, &ortho)? {
            any_intersects = true;
            let ep = stac.slot_epochs.get(idx).copied().unwrap_or(1);
            if let Some(pos) = stac.referenced_epochs.iter().position(|&e| e == ep) {
                epoch_hit[pos] = true;
            }
        }
    }
    let passes = match stac.footprint_mode {
        crate::stac::EpochFootprintMode::Intersection => !epoch_hit.is_empty() && epoch_hit.iter().all(|&h| h),
        crate::stac::EpochFootprintMode::Union => any_intersects,
    };
    if !passes {
        return Err(EngineError::NotFound("tile is outside STAC asset bounds".into()));
    }
    let values = render_stac_scalar_f32(engine, &stac, plan.render_bbox, &tms_crs, plan.sample_w, plan.sample_h, plan.resample, &ortho, "STAC scalar vector tile").await?;
    encode_vector_tile_bytes(&plan, values, &tms_crs, &dst_crs, fmt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::query::parse_query;

    #[test]
    fn vector_tile_plan_unifies_tile_size_aliases_with_raster() {
        let coord = TileCoord { z: 8, x: 41, y: 90 };

        // All four tile-size query aliases (`tilesize`, `tile_size`, `size`, `scale`) must be honored.
        for (qs, expected_ts) in [
            ("algorithm=contours", 256),
            ("algorithm=contours&tilesize=128", 128),
            ("algorithm=contours&tile_size=128", 128),
            ("algorithm=contours&size=128", 128),
            ("algorithm=contours&scale=2", 512),
        ] {
            let pq = parse_query(Some(qs));
            let (plan, _, _) = plan_vector_tile_from_query(
                &pq,
                "WebMercatorQuad",
                coord,
                None,
                VectorTileFormat::Mvt,
            )
            .unwrap();
            assert_eq!(plan.base_ts, expected_ts, "query: {qs}");
        }

        // Path scale suffix (`@2x`) takes precedence over default and matches raster tile resolution.
        let pq_default = parse_query(Some("algorithm=contours"));
        let (plan_2x, _, _) = plan_vector_tile_from_query(
            &pq_default,
            "WebMercatorQuad",
            coord,
            Some(2),
            VectorTileFormat::Mvt,
        )
        .unwrap();
        assert_eq!(plan_2x.base_ts, 512);

        // Invalid path scale suffix (`@5x`) returns 400 BadRequest, matching raster tiles.
        let err_scale = plan_vector_tile_from_query(
            &pq_default,
            "WebMercatorQuad",
            coord,
            Some(5),
            VectorTileFormat::Mvt,
        )
        .unwrap_err();
        assert!(matches!(err_scale, EngineError::BadRequest(_)));

        // `size=1&buffer=256` and `tile_size=1&buffer=256` must both be rejected with 400.
        for qs in [
            "algorithm=contours&tile_size=1&buffer=256",
            "algorithm=contours&size=1&buffer=256",
        ] {
            let pq = parse_query(Some(qs));
            let err = plan_vector_tile_from_query(
                &pq,
                "WebMercatorQuad",
                coord,
                None,
                VectorTileFormat::Mvt,
            )
            .unwrap_err();
            assert!(
                matches!(err, EngineError::BadRequest(_)),
                "expected BadRequest for {qs}, got {err:?}"
            );
        }
    }
}
