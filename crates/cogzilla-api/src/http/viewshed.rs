//! `GET /cog/viewshed[.{png,npy,tif}]`: observer-centred geodesic viewshed (#793), delegating to
//! [`cogzilla_tiler::analytics::viewshed`].

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::analytics::viewshed::{ViewshedFormat, ViewshedRequest, compute_cog_viewshed};

use crate::engine::TileEngine;
use crate::http::contours::scalar_band_request_for_contours;
use crate::http::parsing::{percent_decode, query_key};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::open_query_urls;

/// Parse and validate every viewshed parameter, so bad or missing input is a 400 before any I/O.
fn parse_viewshed_request(
    pq: &ParsedQuery,
    raw_query: &str,
    ext: Option<&str>,
) -> Result<ViewshedRequest, TilerError> {
    let (mut lon, mut lat, mut radius) = (None, None, None);
    let (mut observer, mut target, mut k) = (1.7, 0.0, 0.13);
    for (key, v) in raw_query.split('&').filter_map(|p| p.split_once('=')) {
        let key = query_key(key);
        let slot = match key.as_ref() {
            "lon" => &mut lon,
            "lat" => &mut lat,
            "radius" | "max_distance" => &mut radius,
            "observer_height" | "target_height" | "refraction" => {
                let x = number(&key, v)?;
                *match key.as_ref() {
                    "observer_height" => &mut observer,
                    "target_height" => &mut target,
                    _ => &mut k,
                } = x;
                continue;
            }
            _ => continue,
        };
        *slot = Some(number(&key, v)?);
    }
    if pq.urls.is_empty() {
        return Err(TilerError::BadRequest(
            "missing required parameter: url".into(),
        ));
    }
    let need = |v: Option<f64>, name: &str| {
        v.ok_or_else(|| TilerError::BadRequest(format!("missing required parameter: {name}")))
    };
    let req = ViewshedRequest {
        lon: need(lon, "lon")?,
        lat: need(lat, "lat")?,
        radius_m: need(radius, "radius")?,
        width: pq.width.unwrap_or(256),
        height: pq.height.unwrap_or(256),
        observer_height_m: observer,
        target_height_m: target,
        refraction_k: k,
        format: ViewshedFormat::from_ext(ext.unwrap_or("png"))?,
    };
    req.validate()?;
    Ok(req)
}

fn number(key: &str, v: &str) -> Result<f64, TilerError> {
    percent_decode(v)
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(|| TilerError::BadRequest(format!("invalid {key}: expected a finite number")))
}

pub(super) async fn handle_cog_viewshed(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    raw_query: &str,
    ext: Option<&str>,
) -> Result<(Bytes, &'static str), TilerError> {
    let req = parse_viewshed_request(pq, raw_query, ext)?;
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let bands = scalar_band_request_for_contours(pq, &cogs, None)?;
    let ortho = pq.ortho_options();
    let bounds =
        cogzilla_tiler::ortho::cog_wgs84_bounds_with_ortho(&engine.tiler, &cogs[0], &ortho).await?;
    compute_cog_viewshed(
        &engine.tiler,
        &cogs,
        &bands,
        pq.nodata,
        pq.unscale,
        &ortho,
        bounds,
        &req,
    )
    .await
}
