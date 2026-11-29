//! Shared `POST /*/patches` streaming WebDataset `.tar` handlers across `/cog`, `/stac`,
//! `/mosaicjson`, and `/mosaic` (#802).

use std::pin::Pin;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::OutputFormat;
use cogzilla_proj::CrsModel;
use futures_util::stream::Stream;

use super::*;
use crate::stats::patches::{
    MortonGridHint, PatchBatchSpec, PatchBodyRasterOpts, build_patches_tar_stream,
    parse_patches_request, plan_chips,
};
use crate::stats::profile::estimate_ground_m_per_px;

pub(super) fn tar_stream_response(
    stream: Pin<Box<dyn Stream<Item = Result<Bytes, std::io::Error>> + Send>>,
) -> Resp {
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static("application/x-tar"))
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(RespBody::Stream(StreamBody::new(stream).without_rtt_feedback()))
        .unwrap()
}

fn apply_body_raster_opts(pq: &mut ParsedQuery, opts: &PatchBodyRasterOpts) {
    if let Some(ref b) = opts.bidx {
        pq.bidx = b.clone();
    }
    if let Some(ref a) = opts.assets {
        pq.assets = a.clone();
        pq.forget_asset_entries();
    }
    if let Some(ref ab) = opts.asset_bidx {
        pq.forget_asset_entries();
        for (name, bands) in ab {
            if !pq.assets.iter().any(|a| a == name) {
                pq.assets.push(name.clone());
            }
            if let Some((_, existing)) = pq.asset_bidx.iter_mut().find(|(n, _)| n == name) {
                *existing = bands.clone();
            } else {
                pq.asset_bidx.push((name.clone(), bands.clone()));
            }
        }
    }
    if let Some(u) = opts.unscale {
        pq.unscale = u;
    }
    if let Some(nd) = opts.nodata {
        pq.nodata = nd;
    }
    if let Some(rs) = opts.resample {
        pq.resample = rs;
    }
    if let Some(rm) = opts.return_mask {
        pq.return_mask = rm;
    }
    if let Some(ref expr) = opts.expression {
        pq.expr_raw = Some(expr.clone());
    }
    if let Some(ref var) = opts.variable {
        pq.zarr_variable = Some(var.clone());
    }
    if let Some(ref grp) = opts.group {
        pq.zarr_group = Some(grp.clone());
    }
    if let Some(ref sel) = opts.sel {
        pq.zarr_sel = sel.clone();
    }
}

fn query_coord_crs_pair(pq: &ParsedQuery) -> Option<(CrsModel, u16)> {
    pq.coord_crs
        .clone()
        .map(|c| (c, pq.coord_crs_epsg.unwrap_or(4326)))
}

fn parse_spec_and_merge_pq(
    pq: &ParsedQuery,
    body_bytes: &[u8],
) -> Result<(PatchBatchSpec, ParsedQuery), EngineError> {
    let spec = parse_patches_request(
        body_bytes,
        query_coord_crs_pair(pq),
        pq.dst_crs.clone(),
        pq.dst_crs_auto_utm,
        pq.format_param.as_deref(),
    )?;
    let mut eff_pq = pq.clone();
    apply_body_raster_opts(&mut eff_pq, &spec.raster);
    Ok((spec, eff_pq))
}

fn upgrade_bands_for_patches(bands: BandRequest, db: u16, pq: &ParsedQuery) -> BandRequest {
    if pq.bidx.is_empty() && pq.expr_raw.is_none() && pq.algorithm.is_none() && db > 15 {
        BandRequest::MultiBand {
            bands_1based: (1..=db).collect(),
        }
    } else {
        bands
    }
}

fn validate_band_request_bounds(bands: &BandRequest, available: u16) -> Result<(), EngineError> {
    let check = |b: u16| -> Result<(), EngineError> {
        if b == 0 || b > available {
            Err(EngineError::BadRequest(format!(
                "band {b} out of range (dataset has {available} bands)"
            )))
        } else {
            Ok(())
        }
    };
    match bands {
        BandRequest::Single { band_1based, .. } => check(*band_1based),
        BandRequest::Rgb { bands_1based, .. } => {
            for &b in bands_1based {
                check(b)?;
            }
            Ok(())
        }
        BandRequest::MultiBand { bands_1based } => {
            for &b in bands_1based {
                check(b)?;
            }
            Ok(())
        }
        BandRequest::Spectral { expr, bands_1based, .. } => {
            for &b in &bands_1based[..expr.required_bands().min(bands_1based.len())] {
                check(b)?;
            }
            Ok(())
        }
        BandRequest::CustomExpr { prog, .. } => {
            for &b in &prog.used_bands {
                check(b)?;
            }
            Ok(())
        }
        BandRequest::CustomExprRgb { progs, .. } => {
            for p in progs {
                for &b in &p.used_bands {
                    check(b)?;
                }
            }
            Ok(())
        }
        BandRequest::CustomExprMulti { progs } => {
            for p in progs {
                for &b in &p.used_bands {
                    check(b)?;
                }
            }
            Ok(())
        }
        BandRequest::Dem { band_1based, math, .. } | BandRequest::Terrain { band_1based, math, .. } => {
            if let Some(prog) = math {
                for &b in &prog.used_bands {
                    check(b)?;
                }
                Ok(())
            } else {
                check(*band_1based)
            }
        }
        BandRequest::Pansharpen { bands_1based, band_count, .. } => {
            for &b in &bands_1based[..usize::from(*band_count).min(bands_1based.len())] {
                check(b)?;
            }
            Ok(())
        }
        BandRequest::Speckle { bands_1based, .. } => {
            for &b in bands_1based {
                check(b)?;
            }
            Ok(())
        }
        BandRequest::SarRgb { bands_1based, .. } => {
            for &b in bands_1based {
                check(b)?;
            }
            Ok(())
        }
        BandRequest::LuptonRgb { bands_1based, .. } => {
            for &b in bands_1based {
                check(b)?;
            }
            Ok(())
        }
    }
}

fn band_names_for_request(
    bands: &BandRequest,
    asset_names: Option<&[String]>,
    slot_bands: Option<&[u16]>,
) -> Vec<String> {
    if let Some(names) = asset_names
        && matches!(bands, BandRequest::Single { .. } | BandRequest::Rgb { .. } | BandRequest::MultiBand { .. })
    {
        let indices: Vec<u16> = match bands {
            BandRequest::Single { band_1based, .. } => vec![*band_1based],
            BandRequest::Rgb { bands_1based, .. } => bands_1based.to_vec(),
            BandRequest::MultiBand { bands_1based } => bands_1based.clone(),
            _ => Vec::new(),
        };
        if !indices.is_empty() && indices.iter().all(|&b| (1..=names.len() as u16).contains(&b)) {
            return indices
                .iter()
                .map(|&b| {
                    let slot = (b - 1) as usize;
                    if let Some(sb) = slot_bands.and_then(|s| s.get(slot)) {
                        format!("{}_b{}", names[slot], sb)
                    } else if names.len() == 1 {
                        format!("{}_b{}", names[0], b)
                    } else {
                        names[slot].clone()
                    }
                })
                .collect();
        }
    }
    match bands {
        BandRequest::Single { band_1based, .. } => vec![format!("b{band_1based}")],
        BandRequest::Rgb { bands_1based, .. } => {
            bands_1based.iter().map(|b| format!("b{b}")).collect()
        }
        BandRequest::MultiBand { bands_1based } => {
            bands_1based.iter().map(|b| format!("b{b}")).collect()
        }
        BandRequest::Spectral { expr, .. } => vec![format!("{expr:?}").to_ascii_lowercase()],
        BandRequest::SarRgb { .. } => {
            vec!["vv_db".to_string(), "vh_db".to_string(), "vv_vh_db".to_string()]
        }
        BandRequest::LuptonRgb { bands_1based, .. } => {
            bands_1based.iter().map(|b| format!("b{b}")).collect()
        }
        BandRequest::CustomExpr { .. } => vec!["b1".to_string()],
        BandRequest::CustomExprRgb { .. } => {
            vec!["b1".to_string(), "b2".to_string(), "b3".to_string()]
        }
        BandRequest::CustomExprMulti { progs } => {
            (1..=progs.len()).map(|i| format!("b{i}")).collect()
        }
        BandRequest::Dem { .. } | BandRequest::Terrain { .. } => vec!["b1".to_string()],
        BandRequest::Pansharpen { band_count, .. } => {
            (1..=*band_count).map(|i| format!("b{i}")).collect()
        }
        BandRequest::Speckle { bands_1based, .. } => {
            bands_1based.iter().map(|b| format!("b{b}")).collect()
        }
    }
}

/// `POST /cog/patches`
pub(super) async fn handle_cog_patches(
    engine: &Arc<TileEngine>,
    pq: ParsedQuery,
    body_bytes: &[u8],
) -> Resp {
    let setup = async {
        let (spec, mut eff_pq) = parse_spec_and_merge_pq(&pq, body_bytes)?;
        let cogs = open_query_urls(engine, &eff_pq.urls, eff_pq.nodata).await?;
        let full = cogs[0].index.full_res();
        let db = if cogs.len() > 1 {
            cogs.len() as u16
        } else {
            data_band_count(full)
        };
        let st = cogs
            .iter()
            .map(|c| c.index.full_res().sample_type)
            .fold(full.sample_type, crate::http::array_type::wider_type);

        let mut bands = build_resolved_band_request_for_output(
            engine,
            &mut eff_pq,
            &cogs,
            None,
            db,
            st,
            OutputFormat::RawF32,
            "application/octet-stream",
        )
        .await?;
        bands = upgrade_bands_for_patches(bands, db, &eff_pq);
        validate_band_request_bounds(&bands, db)?;
        if eff_pq.unscale {
            apply_unscale_cogs(&mut bands, &cogs, None);
        }

        let crs0 = engine.get_or_build_crs(&cogs[0])?;
        let inferred_gsd = {
            let g = estimate_ground_m_per_px(&crs0, &full.pixel_to_crs, full.width, full.height);
            (g.is_finite() && g > 0.0).then_some(g)
        };
        let hint = if cogs.len() == 1
            && let Some(inv) = full.pixel_to_crs.invert()
        {
            MortonGridHint::Native {
                crs: Box::new(crs0),
                crs_to_pixel: inv,
                tile_w: f64::from(full.tile_width.max(1)),
                tile_h: f64::from(full.tile_height.max(1)),
            }
        } else {
            MortonGridHint::Geographic
        };

        let planned = plan_chips(&spec, inferred_gsd, &hint)?;
        let band_names = Arc::new(band_names_for_request(&bands, None, None));
        let num_bands = bands.output_bands();
        let bands = Arc::new(bands);
        let cogs = Arc::new(cogs);
        let pq_arc = Arc::new(eff_pq);
        let eng = Arc::clone(engine);

        let stream = build_patches_tar_stream(
            planned,
            spec.format,
            pq_arc.return_mask,
            spec.nodata_max_pct,
            spec.on_error,
            band_names,
            num_bands,
            move |chip| {
                let eng = Arc::clone(&eng);
                let cogs = Arc::clone(&cogs);
                let bands = Arc::clone(&bands);
                let pq = Arc::clone(&pq_arc);
                async move {
                    let resample = resolve_resample(Some(&eng), &pq, Some(&cogs[0]), chip.dst_epsg);
                    crate::stats::render_bbox_impl(
                        &eng,
                        &cogs,
                        chip.bbox,
                        &chip.dst_crs,
                        false,
                        chip.width,
                        chip.height,
                        None,
                        &bands,
                        resample,
                        OutputFormat::RawF32,
                        pq.nodata,
                        None,
                        None,
                        pq.return_mask,
                        pq.unscale,
                    )
                    .await
                }
            },
        );
        Ok::<_, EngineError>(tar_stream_response(stream))
    }
    .await;

    match setup {
        Ok(resp) => resp,
        Err(e) => error_to_http_response(&e),
    }
}

/// `POST /stac/patches`
pub(super) async fn handle_stac_patches(
    engine: &Arc<TileEngine>,
    stac_source: StacSource,
    pq: ParsedQuery,
    body_bytes: &[u8],
) -> Resp {
    let setup = async {
        let (spec, mut eff_pq) = parse_spec_and_merge_pq(&pq, body_bytes)?;
        let item = stac_source.load(engine).await?;
        let (names, resolved, rewritten_expr) = super::stac::resolve_stac_poly(
            engine,
            &item,
            &eff_pq,
            eff_pq.expr_raw.as_deref(),
            eff_pq.nodata,
            true,
        )
        .await?;
        let (assets, slot_bands) = expand_stac_asset_bidx(
            &mut eff_pq,
            &names,
            resolved.as_polymorphic(),
            rewritten_expr,
            true,
        )?;
        let db = if assets.len() > 1 {
            assets.len() as u16
        } else {
            assets[0].band_count()
        };
        let st = widest_sample_type(&assets);
        let mut bands = super::stac::build_resolved_band_request_for_assets(
            engine,
            &mut eff_pq,
            &assets,
            slot_bands.as_deref(),
            db,
            st,
            OutputFormat::RawF32,
            "application/octet-stream",
        )
        .await?;
        bands = upgrade_bands_for_patches(bands, db, &eff_pq);
        validate_band_request_bounds(&bands, db)?;
        if eff_pq.unscale {
            apply_unscale_cogs(&mut bands, &assets, slot_bands.as_deref());
        }

        let inferred_gsd = match &assets[0] {
            crate::stac::StacRasterAsset::Cog(cog) => {
                let crs0 = engine.get_or_build_crs(cog)?;
                let full = cog.index.full_res();
                let g = estimate_ground_m_per_px(&crs0, &full.pixel_to_crs, full.width, full.height);
                (g.is_finite() && g > 0.0).then_some(g)
            }
            crate::stac::StacRasterAsset::Zarr(z) => {
                let w = z.meta.shape[z.dims.x_axis].min(u32::MAX as u64) as u32;
                let h = z.meta.shape[z.dims.y_axis].min(u32::MAX as u64) as u32;
                let g = estimate_ground_m_per_px(&z.geo.crs.model, &z.geo.affine, w, h);
                (g.is_finite() && g > 0.0).then_some(g)
            }
        };

        let planned = plan_chips(&spec, inferred_gsd, &MortonGridHint::Geographic)?;
        let band_names = Arc::new(band_names_for_request(
            &bands,
            Some(&names),
            slot_bands.as_deref(),
        ));
        let num_bands = bands.output_bands();
        let bands = Arc::new(bands);
        let assets = Arc::new(assets);
        let slot_bands = Arc::new(slot_bands);
        let pq_arc = Arc::new(eff_pq);
        let eng = Arc::clone(engine);

        let stream = build_patches_tar_stream(
            planned,
            spec.format,
            pq_arc.return_mask,
            spec.nodata_max_pct,
            spec.on_error,
            band_names,
            num_bands,
            move |chip| {
                let eng = Arc::clone(&eng);
                let assets = Arc::clone(&assets);
                let slot_bands = Arc::clone(&slot_bands);
                let bands = Arc::clone(&bands);
                let pq = Arc::clone(&pq_arc);
                async move {
                    let resample = super::stac::primary_resample(&eng, &pq, &assets[0], chip.dst_epsg);
                    render_stac_raster_bbox_opt(
                        &eng,
                        &assets,
                        slot_bands.as_deref(),
                        chip.bbox,
                        &chip.dst_crs,
                        false,
                        chip.width,
                        chip.height,
                        None,
                        &bands,
                        resample,
                        OutputFormat::RawF32,
                        pq.nodata,
                        None,
                        None,
                        pq.return_mask,
                        pq.unscale,
                    )
                    .await
                }
            },
        );
        Ok::<_, EngineError>(tar_stream_response(stream))
    }
    .await;

    match setup {
        Ok(resp) => resp,
        Err(e) => error_to_http_response(&e),
    }
}

/// `POST /mosaicjson/patches`
pub(super) async fn handle_mosaicjson_patches(
    engine: &Arc<TileEngine>,
    pq: ParsedQuery,
    body_bytes: &[u8],
) -> Resp {
    let setup = async {
        let (spec, eff_pq) = parse_spec_and_merge_pq(&pq, body_bytes)?;
        let u = eff_pq
            .urls
            .first()
            .cloned()
            .ok_or_else(|| EngineError::BadRequest("missing ?url=".into()))?;
        let mj = load_mosaicjson(engine, &u).await?;

        let (inferred_gsd, band_names, num_bands) = if let Some(first_url) = mj.first_asset()
            && let Ok(cog) = engine.store.open_uri(first_url).await
        {
            let full = cog.index.full_res();
            let db = data_band_count(full);
            let mut pq_check = eff_pq.clone();
            let mut bands = build_resolved_band_request_for_output(
                engine,
                &mut pq_check,
                std::slice::from_ref(&cog),
                None,
                db,
                full.sample_type,
                OutputFormat::RawF32,
                "application/octet-stream",
            )
            .await?;
            bands = upgrade_bands_for_patches(bands, db, &pq_check);
            validate_band_request_bounds(&bands, db)?;
            let crs0 = engine.get_or_build_crs(&cog)?;
            let g = estimate_ground_m_per_px(&crs0, &full.pixel_to_crs, full.width, full.height);
            let gsd = (g.is_finite() && g > 0.0).then_some(g);
            let names = band_names_for_request(&bands, None, None);
            let nb = if eff_pq.pixel_selection == Selection::Count {
                1
            } else {
                bands.output_bands()
            };
            (gsd, Arc::new(names), nb)
        } else {
            (None, Arc::new(vec!["b1".to_string()]), 1)
        };

        let planned = plan_chips(&spec, inferred_gsd, &MortonGridHint::Geographic)?;
        let mj = Arc::new(mj);
        let pq_arc = Arc::new(eff_pq);
        let eng = Arc::clone(engine);

        let stream = build_patches_tar_stream(
            planned,
            spec.format,
            pq_arc.return_mask,
            spec.nodata_max_pct,
            spec.on_error,
            band_names,
            num_bands,
            move |chip| {
                let eng = Arc::clone(&eng);
                let mj = Arc::clone(&mj);
                let pq = Arc::clone(&pq_arc);
                async move {
                    let urls = query_mosaicjson_wgs84_bbox(&mj, chip.wgs84_bbox);
                    let (bytes, _) = render_mosaic_bbox_composite(
                        &eng,
                        &urls,
                        chip.bbox,
                        &chip.dst_crs,
                        chip.width,
                        chip.height,
                        None,
                        &pq,
                        OutputFormat::RawF32,
                        "application/octet-stream",
                        chip.dst_epsg,
                    )
                    .await?;
                    Ok(bytes)
                }
            },
        );
        Ok::<_, EngineError>(tar_stream_response(stream))
    }
    .await;

    match setup {
        Ok(resp) => resp,
        Err(e) => error_to_http_response(&e),
    }
}

/// `POST /mosaic/patches` (multi-`?url=` or GeoParquet `?url=`)
pub(super) async fn handle_mosaic_patches(
    engine: &Arc<TileEngine>,
    pq: ParsedQuery,
    raw_query: &str,
    body_bytes: &[u8],
) -> Resp {
    let setup = async {
        let (spec, eff_pq) = parse_spec_and_merge_pq(&pq, body_bytes)?;
        if eff_pq.urls.is_empty() {
            return Err(EngineError::BadRequest(
                "missing required ?url= parameter(s) for /mosaic/patches".into(),
            ));
        }
        if eff_pq.urls.len() == 1
            && crate::geoparquet_catalog::is_geoparquet_path(&eff_pq.urls[0])
        {
            let opts = super::mosaicjson::geoparquet_opts_from_query(raw_query);
            let cat =
                super::mosaicjson::resolve_geoparquet_catalog(engine, &eff_pq.urls[0], opts).await?;
            return stream_scene_catalog_patches(engine, cat as Arc<dyn SceneCatalog>, spec, eff_pq)
                .await;
        }
        if eff_pq.urls.len() > 16 {
            return Err(EngineError::BadRequest(format!(
                "too many ?url= parameters ({}; max 16)",
                eff_pq.urls.len()
            )));
        }
        for u in &eff_pq.urls {
            cogzilla_io::check_uri_allowed(u)?;
        }
        let first_cog = open_first_mosaic_cog(engine, &eff_pq.urls).await?;
        let full = first_cog.index.full_res();
        let db = data_band_count(full);
        let mut pq_check = eff_pq.clone();
        let mut bands = build_resolved_band_request_for_output(
            engine,
            &mut pq_check,
            std::slice::from_ref(&first_cog),
            None,
            db,
            full.sample_type,
            OutputFormat::RawF32,
            "application/octet-stream",
        )
        .await?;
        bands = upgrade_bands_for_patches(bands, db, &pq_check);
        validate_band_request_bounds(&bands, db)?;
        let crs0 = engine.get_or_build_crs(&first_cog)?;
        let g = estimate_ground_m_per_px(&crs0, &full.pixel_to_crs, full.width, full.height);
        let inferred_gsd = (g.is_finite() && g > 0.0).then_some(g);
        let band_names = Arc::new(band_names_for_request(&bands, None, None));
        let num_bands = if eff_pq.pixel_selection == Selection::Count {
            1
        } else {
            bands.output_bands()
        };

        let planned = plan_chips(&spec, inferred_gsd, &MortonGridHint::Geographic)?;
        let pq_arc = Arc::new(eff_pq);
        let eng = Arc::clone(engine);

        let stream = build_patches_tar_stream(
            planned,
            spec.format,
            pq_arc.return_mask,
            spec.nodata_max_pct,
            spec.on_error,
            band_names,
            num_bands,
            move |chip| {
                let eng = Arc::clone(&eng);
                let pq = Arc::clone(&pq_arc);
                async move {
                    let (bytes, _) = render_mosaic_bbox_composite(
                        &eng,
                        &pq.urls,
                        chip.bbox,
                        &chip.dst_crs,
                        chip.width,
                        chip.height,
                        None,
                        &pq,
                        OutputFormat::RawF32,
                        "application/octet-stream",
                        chip.dst_epsg,
                    )
                    .await?;
                    Ok(bytes)
                }
            },
        );
        Ok(tar_stream_response(stream))
    }
    .await;

    match setup {
        Ok(resp) => resp,
        Err(e) => error_to_http_response(&e),
    }
}

/// `POST /mosaic/{name}/patches` (registered `SceneCatalog`)
pub(super) async fn handle_mosaic_catalog_patches(
    engine: &Arc<TileEngine>,
    catalog_name: &str,
    pq: ParsedQuery,
    body_bytes: &[u8],
) -> Resp {
    let setup = async {
        let (spec, eff_pq) = parse_spec_and_merge_pq(&pq, body_bytes)?;
        let catalog = engine
            .get_catalog(catalog_name)
            .ok_or_else(|| EngineError::NotFound(format!("mosaic catalog '{catalog_name}'")))?;
        stream_scene_catalog_patches(engine, catalog, spec, eff_pq).await
    }
    .await;

    match setup {
        Ok(resp) => resp,
        Err(e) => error_to_http_response(&e),
    }
}

async fn stream_scene_catalog_patches(
    engine: &Arc<TileEngine>,
    catalog: Arc<dyn SceneCatalog>,
    spec: PatchBatchSpec,
    eff_pq: ParsedQuery,
) -> Result<Resp, EngineError> {
    // Try to infer native GSD from the first scene intersecting catalog bounds if gsd_m was omitted.
    let mut inferred_gsd = None;
    let mut band_names = Arc::new(vec!["b1".to_string()]);
    let mut num_bands = 1usize;
    if let Some([w, s, e, n]) = catalog.bounds_wgs84() {
        let [mx0, my0, mx1, my1] = crate::catalog::wgs84_bbox_to_3857([w, s, e, n]);
        let grid = cogzilla_raster::coverage::SampleGrid::for_image(spec.patch_w, spec.patch_h, true);
        if let Ok(urls) = catalog.query_bbox_3857_async(mx0, my0, mx1, my1, grid).await
            && let Some(first_url) = urls.first()
            && let Ok(cog) = engine.store.open_uri(first_url).await
        {
            let full = cog.index.full_res();
            let db = data_band_count(full);
            let mut pq_check = eff_pq.clone();
            let mut bands = build_resolved_band_request_for_output(
                engine,
                &mut pq_check,
                std::slice::from_ref(&cog),
                None,
                db,
                full.sample_type,
                OutputFormat::RawF32,
                "application/octet-stream",
            )
            .await?;
            bands = upgrade_bands_for_patches(bands, db, &pq_check);
            validate_band_request_bounds(&bands, db)?;
            let crs0 = engine.get_or_build_crs(&cog)?;
            let g = estimate_ground_m_per_px(&crs0, &full.pixel_to_crs, full.width, full.height);
            inferred_gsd = (g.is_finite() && g > 0.0).then_some(g);
            band_names = Arc::new(band_names_for_request(&bands, None, None));
            num_bands = if eff_pq.pixel_selection == Selection::Count {
                1
            } else {
                bands.output_bands()
            };
        }
    }

    let planned = plan_chips(&spec, inferred_gsd, &MortonGridHint::Geographic)?;
    let pq_arc = Arc::new(eff_pq);
    let eng = Arc::clone(engine);

    let stream = build_patches_tar_stream(
        planned,
        spec.format,
        pq_arc.return_mask,
        spec.nodata_max_pct,
        spec.on_error,
        band_names,
        num_bands,
        move |chip| {
            let eng = Arc::clone(&eng);
            let cat = Arc::clone(&catalog);
            let pq = Arc::clone(&pq_arc);
            async move {
                let [mx0, my0, mx1, my1] = crate::catalog::wgs84_bbox_to_3857(chip.wgs84_bbox);
                let grid = cogzilla_raster::coverage::SampleGrid::for_image(
                    chip.width,
                    chip.height,
                    true,
                );
                let urls = cat.query_bbox_3857_async(mx0, my0, mx1, my1, grid).await?;
                let (bytes, _) = render_mosaic_bbox_composite(
                    &eng,
                    &urls,
                    chip.bbox,
                    &chip.dst_crs,
                    chip.width,
                    chip.height,
                    None,
                    &pq,
                    OutputFormat::RawF32,
                    "application/octet-stream",
                    chip.dst_epsg,
                )
                .await?;
                Ok(bytes)
            }
        },
    );
    Ok(tar_stream_response(stream))
}
