//! `/cog/tiles/WorldCRS84Quad/{z}/{x}/{y}.terrain` (Cesium Quantized-Mesh 1.0) and `/cog/layer.json`.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::terrain::{
    DEFAULT_MESH_MAX_ERROR, QUANTIZED_MESH_CONTENT_TYPE, TERRAIN_TMS, TerrainTileRequest,
    parse_terrain_grid_size, render_cog_terrain_tile, terrain_flip_y, terrain_layer_json,
};
use cogzilla_tiler::{TileCoord, TilerError};

use crate::api::parsing::{filter_tile_query, query_key};
use crate::engine::TileEngine;
use crate::http::contours::scalar_band_request_for_contours;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::open_query_urls;

fn param<'a>(raw_query: &'a str, name: &str) -> Option<&'a str> {
    raw_query
        .split('&')
        .filter_map(|kv| kv.split_once('='))
        .find(|(k, _)| query_key(k) == name)
        .map(|(_, v)| v)
}

fn require_url(pq: &ParsedQuery) -> Result<(), TilerError> {
    if pq.urls.is_empty() {
        return Err(TilerError::BadRequest(
            "missing required query parameter 'url'".into(),
        ));
    }
    Ok(())
}

/// `GET /cog/tiles/WorldCRS84Quad/{z}/{x}/{y}.terrain[?scheme=tms&mesh_error=&grid_size=]`
pub(in crate::http) async fn handle_cog_terrain_tile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    raw_query: &str,
    tms: &str,
    z: u8,
    x: u32,
    y: u32,
) -> Result<(Bytes, &'static str), TilerError> {
    require_url(pq)?;
    if tms != TERRAIN_TMS {
        return Err(TilerError::BadRequest(format!(
            ".terrain tiles are only served in {TERRAIN_TMS} (got '{tms}')"
        )));
    }
    let y = match param(raw_query, "scheme") {
        Some("tms") => terrain_flip_y(z, y)?,
        None | Some("xyz") => y,
        Some(s) => {
            return Err(TilerError::BadRequest(format!(
                "scheme must be 'tms' or 'xyz' (got '{s}')"
            )));
        }
    };
    let grid_size = param(raw_query, "grid_size")
        .map(|v| {
            v.parse::<u32>()
                .map_err(|_| TilerError::BadRequest(format!("invalid grid_size '{v}'")))
        })
        .transpose()?;
    let max_error = match param(raw_query, "mesh_error") {
        None => DEFAULT_MESH_MAX_ERROR,
        Some(v) => v
            .parse::<f32>()
            .ok()
            .filter(|e| e.is_finite() && *e >= 0.0)
            .ok_or_else(|| {
                TilerError::BadRequest(format!(
                    "mesh_error must be a non-negative number (got '{v}')"
                ))
            })?,
    };
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let bands = scalar_band_request_for_contours(pq, &cogs, None)?;
    let req = TerrainTileRequest {
        tile: TileCoord::new(z, x, y),
        grid_size: parse_terrain_grid_size(grid_size)?,
        max_error,
        bands: &bands,
        nodata: pq.nodata,
        unscale: pq.unscale,
        ortho: &pq.ortho_options(),
    };
    match render_cog_terrain_tile(&engine.tiler, &cogs, &req).await? {
        Some(bytes) => Ok((bytes, QUANTIZED_MESH_CONTENT_TYPE)),
        None => Err(TilerError::Empty),
    }
}

/// `GET /cog/layer.json` — Cesium terrain provider metadata.
pub(in crate::http) async fn handle_cog_layer_json(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    host: &str,
    forwarded_prefix: &str,
    raw_query: &str,
) -> Result<(Bytes, &'static str), TilerError> {
    require_url(pq)?;
    let ortho = pq.ortho_options();
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let rpc = cogzilla_tiler::ortho::resolve_cog_rpc_with_terrain(&engine.tiler, &cogs[0], &ortho)
        .await?;
    let bounds = super::cog_reader(engine, &cogs[0])
        .info_resolved(rpc.clone())?
        .bounds_wgs84;
    let (_, maxz) = cogzilla_tiler::ortho::cog_tms_zoom_range_resolved(
        &engine.tiler,
        &cogs[0],
        TERRAIN_TMS,
        rpc.as_ref(),
    )?;
    let maxz = pq.maxzoom.unwrap_or(maxz);
    let query = filter_tile_query(raw_query, &["scheme", "minzoom", "maxzoom"]);
    let origin = crate::api::normalize_http_origin_with_prefix(host, forwarded_prefix);
    let url =
        format!("{origin}/cog/tiles/{TERRAIN_TMS}/{{z}}/{{x}}/{{y}}.terrain?{query}&scheme=tms");
    crate::http::responses::json_payload_ok(terrain_layer_json(bounds, maxz, url))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bytes::Bytes;
    use cogzilla_tiler::SampleType;
    use hyper::{Method, StatusCode};

    use crate::engine::TileEngine;
    use crate::http::test_support::{TempTestFile, send_req};

    #[tokio::test]
    async fn terrain_tile_layer_json_and_errors() {
        let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
        let values: Vec<f64> = (0..64)
            .map(|i| f64::from(10 + (i % 8) * 20 + (i / 8) * 3))
            .collect();
        let tif = TempTestFile::write_geotiff(
            "terrain",
            4326,
            [-10.0, -10.0, 10.0, 10.0],
            1,
            SampleType::Uint8,
            &values,
            8,
            8,
        );
        let url = tif.url();
        let get = |uri: String| {
            let engine = Arc::clone(&engine);
            async move { send_req(&engine, Method::GET, &uri, &[], Bytes::new()).await }
        };

        let (status, headers, body) = get(format!(
            "/cog/tiles/WorldCRS84Quad/0/0/0.terrain?url={url}&grid_size=33"
        ))
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        assert!(
            headers["content-type"]
                .to_str()
                .unwrap()
                .starts_with("application/vnd.quantized-mesh")
        );
        let f32_at = |o: usize| f32::from_le_bytes(body[o..o + 4].try_into().unwrap());
        assert!(f32_at(24) >= 0.0 && f32_at(28) <= 255.0 && f32_at(24) < f32_at(28));
        let nv = u32::from_le_bytes(body[88..92].try_into().unwrap()) as usize;
        let tri_at = 92 + nv * 6;
        let nt = u32::from_le_bytes(body[tri_at..tri_at + 4].try_into().unwrap()) as usize;
        assert!(nv > 4 && nt >= 2 && body.len() > tri_at + 4 + nt * 6);

        // Same tile addressed in TMS rows (z=0 has a single row) and outside the data.
        assert_eq!(
            get(format!(
                "/cog/tiles/WorldCRS84Quad/0/0/0.terrain?url={url}&grid_size=33&scheme=tms"
            ))
            .await
            .2,
            body
        );
        assert_eq!(
            get(format!("/cog/tiles/WorldCRS84Quad/2/0/0.terrain?url={url}"))
                .await
                .0,
            StatusCode::NO_CONTENT
        );
        let nodata = TempTestFile::write_geotiff(
            "terrain_nd",
            4326,
            [-10.0, -10.0, 10.0, 10.0],
            1,
            SampleType::Uint8,
            &[0.0; 64],
            8,
            8,
        );
        let (status, _, body) = get(format!(
            "/cog/tiles/WorldCRS84Quad/0/0/0.terrain?url={}&nodata=0",
            nodata.url()
        ))
        .await;
        assert_eq!((status, body.len()), (StatusCode::NO_CONTENT, 0));

        let (status, _, body) = get(format!("/cog/layer.json?url={url}")).await;
        assert_eq!(status, StatusCode::OK);
        let j: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            (
                j["format"].as_str(),
                j["scheme"].as_str(),
                j["projection"].as_str()
            ),
            (Some("quantized-mesh-1.0"), Some("tms"), Some("EPSG:4326"))
        );
        assert!(
            j["tiles"][0]
                .as_str()
                .unwrap()
                .contains("/cog/tiles/WorldCRS84Quad/{z}/{x}/{y}.terrain?url=")
        );
        assert!(!j["available"].as_array().unwrap().is_empty());

        let (status, _, body) = get(format!("/cog/layer.json?url={url}&maxzoom=4")).await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        let j: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            (
                j["maxzoom"].as_u64(),
                j["available"].as_array().unwrap().len()
            ),
            (Some(4), 5)
        );
        assert!(!j["tiles"][0].as_str().unwrap().contains("maxzoom"));

        for uri in ["/cog/layer.json", "/cog/tiles/WorldCRS84Quad/0/0/0.terrain"] {
            assert_eq!(
                get(uri.to_string()).await.0,
                StatusCode::BAD_REQUEST,
                "{uri}"
            );
        }
        for q in ["grid_size=64", "mesh_error=-1", "scheme=foo"] {
            assert_eq!(
                get(format!(
                    "/cog/tiles/WorldCRS84Quad/0/0/0.terrain?url={url}&{q}"
                ))
                .await
                .0,
                StatusCode::BAD_REQUEST,
                "{q}"
            );
        }
        assert_eq!(
            get(format!(
                "/cog/tiles/WebMercatorQuad/0/0/0.terrain?url={url}"
            ))
            .await
            .0,
            StatusCode::BAD_REQUEST
        );
    }
}
