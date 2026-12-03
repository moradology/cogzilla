use bytes::Bytes;
use cogzilla_pgstac::{PgStac, SearchRecord};
use crate::pgstac_http::query_params::query_value;
use crate::pgstac_http::search_meta::{build_collection_search, tile_limits};
use cogzilla_tiler::pgstac_ops::{tms_tile_limits, tms_tilejson_extent};
use crate::http::Resp;
use crate::http::pgstac::{Ctx, db_error, detail, invalid_param, json_resp, missing_query_param, param_error};
use http_body_util::Full;
use hyper::{Response, StatusCode};
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use serde_json::Value;
use std::sync::Arc;
use crate::http::query::looks_like_rfc3339_datetime as looks_like_datetime;
use crate::pgstac_http::mosaic_meta::{
    build_tilejson_doc, build_tileset_doc, build_tilesets_doc, build_wmts_xml,
};

pub(super) fn collection_search(
    id: &str,
    collection: &Value,
    pairs: &[(String, String)],
) -> Result<(Value, Value), Resp> {
    build_collection_search(
        id,
        collection,
        pairs,
        looks_like_datetime,
        cogzilla_tiler::deps::catalog::cql2::text::to_json,
        cogzilla_tiler::deps::catalog::cql2::text::json_to_json,
    )
    .map_err(param_error)
}

const COLLECTION_SEARCH_NARROWING_KEYS: [&str; 7] =
    ["ids", "bbox", "datetime", "sortby", "query", "filter", "filter-lang"];

/// Build an unambiguous, length-prefixed cache key for a collection's derived pgSTAC search.
pub(super) fn collection_search_cache_key(
    collection_id: &str,
    pairs: &[(String, String)],
) -> String {
    use std::fmt::Write;

    let mut key = String::new();
    let _ = write!(key, "collection:{}:{collection_id};", collection_id.len());
    for name in COLLECTION_SEARCH_NARROWING_KEYS {
        if let Some(value) = query_value(pairs, name) {
            let _ = write!(key, "{}:{name}={}:{value};", name.len(), value.len());
        }
    }
    key
}

/// Derive a canonical compiled-collection search identity from the collection's narrowing key,
/// canonicalized STAC search payload, and canonicalized mosaic metadata (including collection
/// spatial bounds, `item_assets`, and `renders` defaults).
pub(super) fn collection_compiled_search_key(
    collection_id: &str,
    pairs: &[(String, String)],
    search: &Value,
    metadata: &Value,
) -> String {
    let base = collection_search_cache_key(collection_id, pairs);
    let canonical_search = cogzilla_pgstac::canonical_json(search);
    let canonical_metadata = cogzilla_pgstac::canonical_json(metadata);
    format!(
        "{base}search:{}:{canonical_search};meta:{}:{canonical_metadata};",
        canonical_search.len(),
        canonical_metadata.len()
    )
}

pub(super) async fn collection_mosaic(
    pg: &PgStac,
    id: &str,
    pairs: &[(String, String)],
) -> Result<Arc<SearchRecord>, Resp> {
    let collection = match pg.get_collection_cached(id).await {
        Ok(Some(c)) => c,
        Ok(None) => return Err(detail(StatusCode::NOT_FOUND, format!("CollectionId `{id}` not found"))),
        Err(e) => return Err(db_error(&e)),
    };
    let (search, metadata) = collection_search(id, &collection, pairs)?;
    let key = collection_compiled_search_key(id, pairs, &search, &metadata);
    pg.compile_search_cached(&key, &search, &metadata)
        .await
        .map_err(|e| db_error(&e))
}

pub(super) fn mosaic_extent(
    metadata: &Value,
    pairs: &[(String, String)],
) -> Result<(i64, i64, [f64; 4]), Resp> {
    crate::pgstac_http::search_meta::mosaic_extent(metadata, pairs).map_err(param_error)
}

pub(super) fn tileset(
    ctx: &Ctx<'_>,
    base: &str,
    metadata: &Value,
    tms: &str,
    pairs: &[(String, String)],
) -> Resp {
    let Some(tms_def) = cogzilla_tiler::deps::tms::lookup_tms(tms) else {
        return invalid_param("path", "tileMatrixSetId", "Input should be a supported TileMatrixSet");
    };
    let (minzoom, maxzoom, bounds) = match mosaic_extent(metadata, pairs) {
        Ok(e) => e,
        Err(r) => return r,
    };
    let limits: Vec<Value> = if tms == "WebMercatorQuad" {
        (minzoom.clamp(0, 30)..=maxzoom.clamp(0, 30)).map(|z| tile_limits(z, bounds)).collect()
    } else {
        tms_tile_limits(tms_def, minzoom, maxzoom, bounds)
    };
    json_resp(
        StatusCode::OK,
        &build_tileset_doc(ctx.host, base, tms, tms_def.crs_uri, limits, bounds, pairs),
    )
}

pub(super) fn tilesets(ctx: &Ctx<'_>, base: &str, metadata: &Value, pairs: &[(String, String)]) -> Resp {
    let (_, _, bounds) = match mosaic_extent(metadata, &[]) {
        Ok(e) => e,
        Err(r) => return r,
    };
    let ordered = cogzilla_tiler::deps::tms::lookup_tms("WebMercatorQuad")
        .into_iter()
        .chain(cogzilla_tiler::deps::tms::ALL_TMS.iter().filter(|t| t.id != "WebMercatorQuad"))
        .map(|t| (t.id, t.crs_uri));
    json_resp(StatusCode::OK, &build_tilesets_doc(ctx.host, base, ordered, bounds, pairs))
}

pub(super) struct WmtsSource<'a> {
    pub(super) title: &'a str,
    pub(super) bounds: [f64; 4],
    pub(super) minzoom: i64,
    pub(super) maxzoom: i64,
    pub(super) default_layers: Vec<(String, String)>,
}

pub(super) fn wmts(ctx: &Ctx<'_>, base: &str, source: WmtsSource<'_>, pairs: &[(String, String)]) -> Resp {
    let xml = match build_wmts_xml(
        &crate::pgstac_http::mosaic_meta::PgStacWmtsRequest {
            host: ctx.host,
            base,
            raw_query: ctx.raw_query,
            title: source.title,
            bounds: source.bounds,
            minzoom: source.minzoom,
            maxzoom: source.maxzoom,
        },
        source.default_layers,
        pairs,
        |k| crate::http::query_key(k).into_owned(),
    ) {
        Ok(xml) => xml,
        Err(e) => return param_error(e),
    };
    let mut resp = Response::new(crate::http::RespBody::Full(Full::new(Bytes::from(xml))));
    resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static("application/xml"));
    resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    resp
}

pub(super) fn tilejson(
    ctx: &Ctx<'_>,
    base: &str,
    rec: &SearchRecord,
    tms: &str,
    pairs: &[(String, String)],
) -> Resp {
    if !pairs.iter().any(|(k, _)| k == "assets") {
        return missing_query_param("assets");
    }
    let (mut minzoom, mut maxzoom, mut bounds) = match mosaic_extent(&rec.metadata, pairs) {
        Ok(e) => e,
        Err(r) => return r,
    };
    if tms != "WebMercatorQuad"
        && let Some(tms_def) = cogzilla_tiler::deps::tms::lookup_tms(tms)
    {
        let has_meta_bounds = rec
            .metadata
            .get("bounds")
            .and_then(Value::as_array)
            .is_some_and(|a| a.len() == 4 && a.iter().all(|v| v.as_f64().is_some()));
        (minzoom, maxzoom, bounds) = tms_tilejson_extent(
            tms_def,
            minzoom,
            maxzoom,
            has_meta_bounds,
            bounds,
            |b, crs| crate::http::geo::bbox_to_wgs84(b, Some(crs)).ok(),
        );
    }
    json_resp(StatusCode::OK, &build_tilejson_doc(ctx.host, base, tms, minzoom, maxzoom, bounds, pairs))
}

#[cfg(test)]
mod tests {
    use super::{collection_compiled_search_key, collection_search, collection_search_cache_key};
    use serde_json::json;

    fn pairs(items: &[(&str, &str)]) -> Vec<(String, String)> {
        items.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect()
    }

    #[test]
    fn issue_1196_percent_decoded_delimiters_cannot_collide() {
        let separate = collection_search_cache_key("c", &pairs(&[("ids", "a"), ("bbox", "0,0,1,1")]));
        let smuggled = collection_search_cache_key("c", &pairs(&[("ids", "a&bbox=0,0,1,1")]));
        assert_ne!(separate, smuggled);

        let forged_len_prefix =
            collection_search_cache_key("c", &pairs(&[("ids", "a;4:bbox=7:0,0,1,1;")]));
        assert_ne!(separate, forged_len_prefix);
    }

    #[test]
    fn collection_id_delimiters_and_null_bytes_cannot_collide() {
        let with_params = collection_search_cache_key("c", &pairs(&[("ids", "a")]));
        let pipe_in_id = collection_search_cache_key("c|ids=a", &[]);
        let forged_in_id = collection_search_cache_key("c;3:ids=1:a;", &[]);
        assert_ne!(with_params, pipe_in_id);
        assert_ne!(with_params, forged_in_id);

        let null_in_id = collection_search_cache_key("c\0ids=a", &[]);
        let null_in_param = collection_search_cache_key("c", &pairs(&[("ids", "\0a")]));
        assert_ne!(with_params, null_in_id);
        assert_ne!(null_in_id, null_in_param);
    }

    #[test]
    fn equal_decoded_params_produce_identical_cache_keys() {
        let a = collection_search_cache_key(
            "sentinel-2",
            &pairs(&[("ids", "item-1"), ("bbox", "0,0,1,1"), ("assets", "visual")]),
        );
        let b = collection_search_cache_key(
            "sentinel-2",
            &pairs(&[("bbox", "0,0,1,1"), ("ids", "item-1"), ("bidx", "1")]),
        );
        assert_eq!(a, b);

        // Duplicate narrowing params use last-value-wins, matching `query_value`.
        let dup = collection_search_cache_key(
            "sentinel-2",
            &pairs(&[("ids", "ignored"), ("ids", "item-1"), ("bbox", "0,0,1,1")]),
        );
        assert_eq!(a, dup);

        // Empty value is distinct from an omitted narrowing param.
        let omitted = collection_search_cache_key("sentinel-2", &[]);
        let empty = collection_search_cache_key("sentinel-2", &pairs(&[("ids", "")]));
        assert_ne!(omitted, empty);
    }

    #[test]
    fn issue_1704_compiled_collection_identity_changes_on_bounds_assets_or_render_defaults() {
        let base_col = json!({
            "id": "sentinel-2",
            "extent": { "spatial": { "bbox": [[-10.0, -10.0, 10.0, 10.0]] } },
            "item_assets": { "visual": { "type": "image/tiff" } },
            "renders": {
                "rgb": { "assets": ["visual"], "rescale": [[0, 255]] }
            }
        });
        let changed_bounds = json!({
            "id": "sentinel-2",
            "extent": { "spatial": { "bbox": [[-20.0, -10.0, 20.0, 10.0]] } },
            "item_assets": { "visual": { "type": "image/tiff" } },
            "renders": {
                "rgb": { "assets": ["visual"], "rescale": [[0, 255]] }
            }
        });
        let changed_renders = json!({
            "id": "sentinel-2",
            "extent": { "spatial": { "bbox": [[-10.0, -10.0, 10.0, 10.0]] } },
            "item_assets": { "visual": { "type": "image/tiff" } },
            "renders": {
                "rgb": { "assets": ["visual"], "rescale": [[0, 1000]] }
            }
        });
        let changed_assets = json!({
            "id": "sentinel-2",
            "extent": { "spatial": { "bbox": [[-10.0, -10.0, 10.0, 10.0]] } },
            "item_assets": {
                "visual": { "type": "image/tiff" },
                "nir": { "type": "image/tiff" }
            },
            "renders": {
                "rgb": { "assets": ["visual"], "rescale": [[0, 255]] }
            }
        });

        let p: Vec<(String, String)> = Vec::new();
        let (s_base, m_base) = collection_search("sentinel-2", &base_col, &p).unwrap();
        let (s_bounds, m_bounds) = collection_search("sentinel-2", &changed_bounds, &p).unwrap();
        let (s_renders, m_renders) = collection_search("sentinel-2", &changed_renders, &p).unwrap();
        let (s_assets, m_assets) = collection_search("sentinel-2", &changed_assets, &p).unwrap();

        let k_base = collection_compiled_search_key("sentinel-2", &p, &s_base, &m_base);
        let k_bounds = collection_compiled_search_key("sentinel-2", &p, &s_bounds, &m_bounds);
        let k_renders = collection_compiled_search_key("sentinel-2", &p, &s_renders, &m_renders);
        let k_assets = collection_compiled_search_key("sentinel-2", &p, &s_assets, &m_assets);

        assert_ne!(k_base, k_bounds, "changing only collection bounds must yield a new compiled key");
        assert_ne!(k_base, k_renders, "changing only render defaults must yield a new compiled key");
        assert_ne!(k_base, k_assets, "changing only item_assets must yield a new compiled key");
        assert_ne!(k_bounds, k_renders);
    }
}
