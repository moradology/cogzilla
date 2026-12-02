//! Thin HTTP vector handlers across `/cog`, `/stac`, and `/zarr` (#734, #788),
//! delegating planning and extraction to [`cogzilla_tiler::contours`].

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::deps::io::OpenedCog;
use cogzilla_tiler::deps::kernel::{OutputFormat, ResampleMode};
use cogzilla_tiler::deps::proj::{CrsModel, TileCoord};
use cogzilla_tiler::contours::{
    PixelCenterContourRequest, decode_scalar_f32_bytes, encode_pixel_center_contours,
    extract_cog_contours, extract_cog_vector_tile, resolve_contour_wgs_and_dst_bbox,
    resolve_contours_route_format,
};
use cogzilla_tiler::vector::{
    ContourExtractSpec, DEFAULT_CONTOUR_MAX_SIZE, VectorExtractMode, VectorTileFormat,
};

use crate::engine::{BandRequest, EngineError, TileEngine};

use crate::http::band_request::{BboxDimsQuery, apply_unscale_cogs, build_band_request_from_style, resolve_bbox_query_dims_with_ortho};
use crate::http::format::{data_band_count, widest_sample_type};
use crate::http::geo::tile_intersects_cog_with_ortho;
use crate::http::ogc::build_style_for_output;
use crate::http::parsing::resolve_input_bbox;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::open_query_urls;
use crate::http::stac_helpers::{StacBboxRenderSpec, expand_stac_asset_bidx, render_stac_bbox_opt_with_ortho};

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
    let (raw_w, raw_h) = resolve_bbox_query_dims_with_ortho(engine, primary_cog, &BboxDimsQuery { dst_crs: &dst_crs, wgs_bbox, dst_bbox, max_dim, q_w: pq.width, q_h: pq.height, ortho: &ortho });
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
    tms_def: &cogzilla_tiler::deps::tms::TmsDef,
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
    let tms_def = cogzilla_tiler::deps::tms::lookup_tms(tms)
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
        engine,
        &items,
        &plan,
        &crate::stac::StacZarrOpenOpts {
            top_variable: pq.zarr_variable.as_deref(),
            top_group: pq.zarr_group.as_deref(),
            top_sel: &pq.zarr_sel,
            decode_times: pq.zarr_decode_times,
            nodata: pq.nodata,
            require_pinned: true,
        },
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

#[derive(Debug, Clone, Copy)]
struct ScalarGridSpec<'a> {
    bbox: [f64; 4],
    crs: &'a CrsModel,
    w: u32,
    h: u32,
    resample: ResampleMode,
    ortho: &'a cogzilla_tiler::ortho::OrthoOptions,
    label: &'a str,
}

async fn render_stac_scalar_grid(
    engine: &TileEngine,
    stac: &StacContourCogs,
    spec: &ScalarGridSpec<'_>,
) -> Result<Vec<f64>, EngineError> {
    let ScalarGridSpec { bbox, crs, w, h, resample, ortho, label } = *spec;
    let bands = scalar_band_request_for_contours(&stac.pq, &stac.cogs, stac.slot_bands.as_deref())?;
    if stac.cogs.len() == 1
        && let BandRequest::Single { band_1based, .. } = &bands
        && stac.cogs[0].index.full_res().sample_type.needs_f64()
    {
        let phys_band = stac
            .slot_bands
            .as_deref()
            .and_then(|sb| sb.get(usize::from(*band_1based).saturating_sub(1)).copied())
            .unwrap_or(*band_1based);
        let raw = cogzilla_tiler::bbox::render_exact_f64_array_with_ortho(
            &engine.tiler,
            &stac.cogs[0],
            &cogzilla_tiler::bbox::ExactF64RenderRequest {
                bbox,
                dst_crs: crs,
                native_preview: false,
                width: w,
                height: h,
                poly_mask: None,
                bands_1based: &[phys_band],
                resample,
                nodata_override: None,
                unscale: stac.pq.unscale,
                out_kind: cogzilla_tiler::deps::raster::SampleType::Float64,
                return_mask: false,
                as_raw_f64: true,
                allow_empty: true,
                ortho,
            },
        )
        .await?;
        let expected_len = (w as usize).saturating_mul(h as usize);
        if raw.len() != expected_len * 8 {
            return Err(EngineError::BadRequest(format!(
                "unexpected {label} f64 byte length {} (expected {})",
                raw.len(),
                expected_len * 8
            )));
        }
        let mut out = Vec::with_capacity(expected_len);
        for &chunk in raw.as_chunks::<8>().0 {
            out.push(f64::from_le_bytes(chunk));
        }
        return Ok(out);
    }
    let style = cogzilla_tiler::RenderStyle::from(&bands);
    let raw = render_stac_bbox_opt_with_ortho(
        engine,
        &stac.cogs,
        &StacBboxRenderSpec {
            slot_bands: stac.slot_bands.as_deref(),
            bbox,
            dst_crs: crs,
            native_preview: false,
            out_w: w,
            out_h: h,
            poly_mask: None,
            bands: &style,
            resample,
            fmt: OutputFormat::RawF32,
            nodata: stac.pq.nodata,
            custom_lut: None,
            cf: None,
            return_mask: true,
            unscale: stac.pq.unscale,
            ortho,
        },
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
        vector_resample(pq, mode), pq.nodata, pq.unscale, &pq.ortho_options(), mode, &spec, fmt,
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
    let values = render_stac_scalar_grid(engine, &stac, &ScalarGridSpec { bbox: dst_bbox, crs: &dst_crs, w: out_w, h: out_h, resample: vector_resample(&stac.pq, mode), ortho: &ortho, label: "STAC scalar contour" }).await?;
    encode_pixel_center_contours(PixelCenterContourRequest {
        dst_bbox,
        dst_crs: &dst_crs,
        out_w,
        out_h,
        values,
        mode,
        spec: &spec,
        fmt,
    })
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
        pq.nodata, pq.unscale, &pq.ortho_options(), fmt,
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
    let values = render_stac_scalar_grid(engine, &stac, &ScalarGridSpec { bbox: plan.render_bbox, crs: &tms_crs, w: plan.sample_w, h: plan.sample_h, resample: plan.resample, ortho: &ortho, label: "STAC scalar vector tile" }).await?;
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

    #[tokio::test]
    async fn stac_contours_preserves_exact_f64_precision_and_rejects_complex() {
        // At 1024.0, f32 ULP is 2^-13 (~1.22e-4), so 1024.0 + {0, 1e-5, 2e-5, 3e-5} all
        // truncate to 1024.0_f32 (producing zero contours at increment=1e-5). Exact f64
        // preserves all distinct elevations and yields contours at 1024.00001 and 1024.00002.
        let base = 1024.0_f64;
        let step = 1e-5_f64;
        let w = 4u32;
        let h = 4u32;
        let mut grid_vals = Vec::with_capacity((w * h) as usize);
        for _y in 0..h {
            for x in 0..w {
                let v = base + f64::from(x) * step;
                assert_eq!(v as f32, base as f32, "test value must collapse under f32");
                grid_vals.push(v);
            }
        }
        let bbox = [0.0, 0.0, 4.0, 4.0];
        let tiff_bytes = cogzilla_tiler::deps::tiff::geotiff::write_geotiff_typed_f64(
            &grid_vals,
            1,
            cogzilla_tiler::deps::raster::SampleType::Float64,
            cogzilla_tiler::deps::tiff::geotiff::GeoTiffGridSpec::uncompressed(
                w, h, bbox, 4326, false,
            ),
        );
        let dir = std::env::temp_dir().join(format!(
            "cogzilla_stac_f64_contours_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cog_path = dir.join("dem_f64.tif");
        std::fs::write(&cog_path, &tiff_bytes).unwrap();

        let engine = Arc::new(TileEngine::new(1024 * 1024));
        let cog = engine
            .store
            .open_uri(&cog_path.to_string_lossy())
            .await
            .unwrap();
        let stac = StacContourCogs {
            cogs: vec![cog],
            slot_bands: None,
            pq: parse_query(Some("increment=0.00001")),
            slot_epochs: vec![1],
            referenced_epochs: vec![1],
            footprint_mode: crate::stac::EpochFootprintMode::Union,
        };
        let values = render_stac_scalar_grid(
            &engine,
            &stac,
            &ScalarGridSpec {
                bbox,
                crs: &CrsModel::Geographic,
                w,
                h,
                resample: ResampleMode::Nearest,
                ortho: &cogzilla_tiler::ortho::OrthoOptions::default(),
                label: "test STAC f64 contour",
            },
        )
        .await
        .unwrap();
        assert_eq!(values, grid_vals);

        let spec = ContourExtractSpec::from_opts(Some(step), None, None).unwrap();
        let (gj_bytes, ct) = encode_pixel_center_contours(PixelCenterContourRequest {
            dst_bbox: bbox,
            dst_crs: &CrsModel::Geographic,
            out_w: w,
            out_h: h,
            values,
            mode: VectorExtractMode::Contours,
            spec: &spec,
            fmt: VectorTileFormat::GeoJson,
        })
        .unwrap();
        assert_eq!(ct, "application/geo+json");
        let fc: serde_json::Value = serde_json::from_slice(&gj_bytes).unwrap();
        let elevs: Vec<f64> = fc["features"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["properties"]["elevation"].as_f64().unwrap())
            .collect();
        assert!(
            elevs.iter().any(|&e| (e - (base + step)).abs() < 1e-12)
                && elevs.iter().any(|&e| (e - (base + 2.0 * step)).abs() < 1e-12),
            "expected f64 contours at 1024.00001 and 1024.00002, got {elevs:?}"
        );

        // Complex sample types must be rejected consistently with vector.rs.
        let mut complex_ifd = stac.cogs[0].index.full_res().clone();
        complex_ifd.sample_type = cogzilla_tiler::deps::raster::SampleType::CFloat32;
        let mut complex_index = (*stac.cogs[0].index).clone();
        complex_index.ifds = vec![complex_ifd].into();
        let complex_cog = Arc::new(OpenedCog::from_index(999, "mem://complex.tif", complex_index));
        let err = scalar_band_request_for_contours(
            &parse_query(Some("complex_mode=magnitude")),
            &[complex_cog],
            None,
        )
        .unwrap_err();
        assert!(
            matches!(err, EngineError::BadRequest(_)),
            "expected BadRequest for complex band in contours, got {err:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
