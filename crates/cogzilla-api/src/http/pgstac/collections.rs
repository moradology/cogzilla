use crate::http::Resp;
use crate::http::pgstac::{
    Ctx, db_error, detail, invalid_param, json_resp, missing_query_param, param_error,
};
use crate::http::query::looks_like_rfc3339_datetime as looks_like_datetime;
use crate::pgstac_http::mosaic_meta::{
    build_tilejson_doc, build_tileset_doc, build_tilesets_doc, build_wmts_xml,
};
use crate::pgstac_http::query_params::query_value;
use crate::pgstac_http::search_meta::{
    build_collection_search, mosaic_bounds, pgstac_tile_matrix_set_limits,
};
use crate::pgstac_http::track_pgstac_wait;
use bytes::Bytes;
use cogzilla_pgstac::{PgStac, SearchRecord};
use cogzilla_tiler::pgstac_ops::tms_tilejson_extent;
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use serde_json::Value;
use std::sync::Arc;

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
        cogzilla_tiler::cql2::text::to_json,
        cogzilla_tiler::cql2::text::json_to_json,
    )
    .map_err(param_error)
}

const COLLECTION_SEARCH_NARROWING_KEYS: [&str; 7] = [
    "ids",
    "bbox",
    "datetime",
    "sortby",
    "query",
    "filter",
    "filter-lang",
];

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
    let collection = match track_pgstac_wait(pg.get_collection_cached(id)).await {
        Ok(Some(c)) => c,
        Ok(None) => {
            return Err(detail(
                StatusCode::NOT_FOUND,
                format!("CollectionId `{id}` not found"),
            ));
        }
        Err(e) => return Err(db_error(&e)),
    };
    let (search, metadata) = collection_search(id, &collection, pairs)?;
    let key = collection_compiled_search_key(id, pairs, &search, &metadata);
    track_pgstac_wait(pg.compile_search_cached(&key, &search, &metadata))
        .await
        .map_err(|e| db_error(&e))
}

pub(super) fn mosaic_extent(
    search: &Value,
    metadata: &Value,
    pairs: &[(String, String)],
) -> Result<(i64, i64, [f64; 4]), Resp> {
    crate::pgstac_http::search_meta::mosaic_extent(search, metadata, pairs).map_err(param_error)
}

pub(super) fn tileset(
    ctx: &Ctx<'_>,
    base: &str,
    search: &Value,
    metadata: &Value,
    tms: &str,
    pairs: &[(String, String)],
) -> Resp {
    let Some(tms_def) = cogzilla_tiler::lookup_tms(tms) else {
        return invalid_param(
            "path",
            "tileMatrixSetId",
            "Input should be a supported TileMatrixSet",
        );
    };
    let (minzoom, maxzoom, bounds) = match mosaic_extent(search, metadata, pairs) {
        Ok(e) => e,
        Err(r) => return r,
    };
    let limits = pgstac_tile_matrix_set_limits(tms_def, minzoom, maxzoom, bounds);
    json_resp(
        StatusCode::OK,
        &build_tileset_doc(ctx.host, base, tms, tms_def.crs_uri, limits, bounds, pairs),
    )
}

pub(super) fn tilesets(
    ctx: &Ctx<'_>,
    base: &str,
    search: &Value,
    metadata: &Value,
    pairs: &[(String, String)],
) -> Resp {
    let (_, _, bounds) = match mosaic_extent(search, metadata, &[]) {
        Ok(e) => e,
        Err(r) => return r,
    };
    let ordered = cogzilla_tiler::lookup_tms("WebMercatorQuad")
        .into_iter()
        .chain(
            cogzilla_tiler::ALL_TMS
                .iter()
                .filter(|t| t.id != "WebMercatorQuad"),
        )
        .map(|t| (t.id, t.crs_uri));
    json_resp(
        StatusCode::OK,
        &build_tilesets_doc(ctx.host, base, ordered, bounds, pairs),
    )
}

pub(super) struct WmtsSource<'a> {
    pub(super) title: &'a str,
    pub(super) bounds: [f64; 4],
    pub(super) minzoom: i64,
    pub(super) maxzoom: i64,
    pub(super) default_layers: Vec<(String, String)>,
}

pub(super) fn wmts(
    ctx: &Ctx<'_>,
    base: &str,
    source: WmtsSource<'_>,
    pairs: &[(String, String)],
) -> Resp {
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
    ) {
        Ok(xml) => xml,
        Err(e) => return param_error(e),
    };
    let mut resp = Response::new(crate::http::RespBody::Full(Full::new(Bytes::from(xml))));
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/xml"));
    resp.headers_mut()
        .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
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
    let (mut minzoom, mut maxzoom, mut bounds) =
        match mosaic_extent(&rec.search, &rec.metadata, pairs) {
            Ok(e) => e,
            Err(r) => return r,
        };
    if tms != "WebMercatorQuad"
        && let Some(tms_def) = cogzilla_tiler::lookup_tms(tms)
    {
        let has_own_bounds = mosaic_bounds(&rec.search, &rec.metadata).is_some();
        (minzoom, maxzoom, bounds) = tms_tilejson_extent(
            tms_def,
            minzoom,
            maxzoom,
            has_own_bounds,
            bounds,
            |b, crs| crate::http::geo::bbox_to_wgs84(b, Some(crs)).ok(),
        );
    }
    json_resp(
        StatusCode::OK,
        &build_tilejson_doc(ctx.host, base, tms, minzoom, maxzoom, bounds, pairs),
    )
}

#[cfg(test)]
mod tests;
