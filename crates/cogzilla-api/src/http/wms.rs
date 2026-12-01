//! OGC WMS 1.1.1 / 1.3.0 (`GET /cog/wms`) `GetCapabilities` and `GetMap` handler.

use bytes::Bytes;

use crate::engine::{EngineError, TileEngine};
use cogzilla_tiler::bbox::render_crs_bbox_style_with_ortho;

use super::{parse_coord_crs_with_epsg, query_key};
use crate::http::array_resolve::{finalize_image_output, geotiff_stage_options};
use crate::http::band_request::{apply_unscale_cogs, resolve_resample};
use crate::http::format::{data_band_count, geotiff_render_format, widest_sample_type};
use crate::http::parsing::{parse_bbox4, percent_decode, resolve_input_bbox};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{open_query_urls, resolve_custom_lut};
use crate::http::query::parse_bool_encoded as parse_bool_param;

pub(super) use crate::api::wms::{build_wms_capabilities, parse_wms_format};

/// Handle OGC WMS 1.1.1 / 1.3.0 (`GET /cog/wms`) `GetCapabilities` and `GetMap` requests.
pub(super) async fn handle_cog_wms(
    engine: &TileEngine,
    host: &str,
    raw_query: &str,
    pq: &ParsedQuery,
    geo_meta: &mut Option<([f64; 4], Option<u16>, bool)>,
) -> Result<(Bytes, &'static str), EngineError> {
    let mut wms_request: Option<String> = None;
    let mut wms_version: Option<String> = None;
    let mut wms_srs: Option<String> = None;
    let mut wms_crs_raw: Option<String> = None;
    let mut wms_bbox_raw: Option<String> = None;
    let mut wms_width_raw: Option<String> = None;
    let mut wms_height_raw: Option<String> = None;
    let mut wms_format_raw: Option<String> = None;
    let mut wms_transparent: Option<bool> = None;
    for pair in raw_query.split('&').filter(|s| !s.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        match query_key(k).to_ascii_lowercase().as_str() {
            "request" => wms_request = Some(percent_decode(v).trim().to_ascii_lowercase()),
            "version" => wms_version = Some(percent_decode(v).trim().to_string()),
            "srs" => wms_srs = Some(percent_decode(v)),
            "crs" => wms_crs_raw = Some(percent_decode(v)),
            "bbox" => wms_bbox_raw = Some(percent_decode(v)),
            "width" => wms_width_raw = Some(percent_decode(v)),
            "height" => wms_height_raw = Some(percent_decode(v)),
            "format" | "f" => wms_format_raw = Some(percent_decode(v)),
            "transparent" => {
                let dec = percent_decode(v);
                match parse_bool_param(dec.trim()) {
                    Some(b) => wms_transparent = Some(b),
                    None => {
                        return Err(EngineError::BadRequest(format!(
                            "invalid WMS TRANSPARENT '{dec}' (expected TRUE or FALSE)"
                        )));
                    }
                }
            }
            _ => {}
        }
    }

    match wms_request.as_deref() {
        Some("getcapabilities") => {
            let cogs = open_query_urls(engine, &pq.urls, None).await?;
            let crs = engine.get_or_build_crs(&cogs[0])?;
            let full = cogs[0].index.full_res();
            let bounds = crs.wgs84_bounds(
                &full.pixel_to_crs,
                full.gcp_poly.as_deref(),
                full.width,
                full.height,
            );
            let native_epsg = cogs[0]
                .index
                .geo_keys
                .projected_cs_type
                .or(cogs[0].index.geo_keys.geographic_type)
                .filter(|&c| c != 32767);
            let xml = build_wms_capabilities(host, raw_query, bounds, native_epsg);
            Ok((Bytes::from(xml), "application/xml"))
        }
        Some("getmap") => {
            let bbox_str = wms_bbox_raw
                .as_deref()
                .ok_or_else(|| EngineError::BadRequest("WMS GetMap requires BBOX=minx,miny,maxx,maxy".into()))?;
            let (mut bbox, None) = parse_bbox4(bbox_str)
                .ok_or_else(|| EngineError::BadRequest(format!("invalid WMS BBOX '{bbox_str}'")))?
            else {
                return Err(EngineError::BadRequest(format!("invalid WMS BBOX '{bbox_str}'")));
            };
            let parse_dim = |raw: Option<&str>, name: &str| -> Result<u32, EngineError> {
                let s = raw.ok_or_else(|| EngineError::BadRequest(format!("WMS GetMap requires {name}")))?;
                let n = s
                    .trim()
                    .parse::<u32>()
                    .map_err(|_| EngineError::BadRequest(format!("invalid WMS {name} '{s}'")))?;
                if !(1..=4096).contains(&n) {
                    return Err(EngineError::BadRequest(format!(
                        "WMS {name} must be between 1 and 4096 (got {n})"
                    )));
                }
                Ok(n)
            };
            let out_w = parse_dim(wms_width_raw.as_deref(), "WIDTH")?;
            let out_h = parse_dim(wms_height_raw.as_deref(), "HEIGHT")?;
            let crs_str = wms_crs_raw
                .as_deref()
                .or(wms_srs.as_deref())
                .unwrap_or("EPSG:3857");
            let (dst_crs, dst_epsg) =
                parse_coord_crs_with_epsg(crs_str).map_err(EngineError::BadRequest)?;
            // Default to WMS 1.3.0 unless VERSION explicitly says 1.1.x or client sent WMS 1.1.1 SRS= without CRS=.
            let is_wms_130 = match wms_version.as_deref() {
                Some(v) => v.starts_with("1.3"),
                None => !(wms_crs_raw.is_none() && wms_srs.is_some()),
            };
            let crs_lower = crs_str.trim().to_ascii_lowercase();
            let is_crs84 = crs_lower == "crs:84"
                || crs_lower == "crs84"
                || crs_lower.ends_with(":crs84")
                || crs_lower.ends_with("/crs84");
            // OGC WMS 1.3.0 specifies (lat, lon) axis order for geographic EPSG CRSes (unlike CRS:84 and WMS 1.1.1).
            if is_wms_130 && dst_crs.is_geographic() && !is_crs84 {
                bbox = [bbox[1], bbox[0], bbox[3], bbox[2]];
            }
            let bbox = resolve_input_bbox(bbox, Some(&dst_crs))?;
            let (fmt, ct) = parse_wms_format(
                wms_format_raw.as_deref(),
                pq.webp_quality,
                pq.jpeg_quality,
            )?;
            // Default transparent nodata mask for COG overlays unless TRANSPARENT=FALSE is passed.
            let return_mask = wms_transparent.unwrap_or(pq.return_mask);
            let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
            let full = cogs[0].index.full_res();
            let db = if cogs.len() > 1 { cogs.len() as u16 } else { data_band_count(full) };
            let st = widest_sample_type(&cogs);
            let mut pq_wms = pq.clone();
            let mut bands = crate::http::ogc::build_resolved_style_for_output(
                engine,
                &mut pq_wms,
                &cogs,
                &crate::http::ogc::OutputStyleSpec { slot_bands: None, default_bands: db, sample_type: st, fmt, ct },
            )
            .await?;
            let pq = &pq_wms;
            let fmt = geotiff_render_format(fmt, ct, pq, Some(&cogs[0]), &bands, st, cogs.len() == 1);
            if pq.unscale {
                apply_unscale_cogs(&mut bands, &cogs, None);
            }
            let custom_lut = resolve_custom_lut(pq, &cogs[0], &bands)?;
            let cf = pq.parse_color_formula()?;
            let resample = resolve_resample(Some(engine), pq, Some(&cogs[0]), dst_epsg);
            let data = render_crs_bbox_style_with_ortho(&engine.tiler,
                &cogs,
                bbox,
                &dst_crs,
                out_w,
                out_h,
                None,
                &bands,
                resample,
                fmt,
                pq.nodata.map(|v| v as f32),
                custom_lut.as_ref(),
                cf.as_ref(),
                return_mask,
                pq.unscale,
                &pq.ortho_options(),
            )
            .await?;
            let (data, ct) = finalize_image_output(
                data,
                ct,
                fmt,
                false,
                out_w,
                out_h,
                bbox,
                dst_epsg,
                pq.jpeg_quality,
                return_mask,
                geotiff_stage_options(pq, fmt, ct, false),
            );
            *geo_meta = Some((bbox, Some(dst_epsg), is_crs84));
            Ok((data, ct))
        }
        Some(other) => Err(EngineError::BadRequest(format!(
            "unsupported WMS REQUEST '{other}' (use GetCapabilities or GetMap)"
        ))),
        None => Err(EngineError::BadRequest(
            "WMS requires REQUEST=GetCapabilities or REQUEST=GetMap".into(),
        )),
    }
}
