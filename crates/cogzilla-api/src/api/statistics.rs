//! Pure GeoJSON / NDJSON statistics HTTP payload formatting helpers.

use bytes::Bytes;

use cogzilla_tiler::TilerError;

/// Return `true` when the client requested Newline-Delimited JSON via `Accept` header
/// (`application/x-ndjson` or `application/ndjson`) or `?format=ndjson` / `?f=ndjson`.
pub fn wants_ndjson(accept_header: Option<&str>, format_param: Option<&str>) -> bool {
    if format_param.is_some_and(|f| f.eq_ignore_ascii_case("ndjson")) {
        return true;
    }
    let Some(hdr) = accept_header else {
        return false;
    };
    hdr.split(',').any(|item| {
        let media = item.split(';').next().unwrap_or("").trim();
        media.eq_ignore_ascii_case("application/x-ndjson")
            || media.eq_ignore_ascii_case("application/ndjson")
    })
}

/// Reject ambiguous POST requests that provide both `?zones_url=` and a non-empty body.
pub fn reject_zones_url_with_body(
    zones_url: Option<&str>,
    body: &[u8],
) -> Result<(), TilerError> {
    if zones_url.is_some() && !body.is_empty() {
        return Err(TilerError::BadRequest(
            "cannot specify both 'zones_url' query parameter and a POST GeoJSON body".into(),
        ));
    }
    Ok(())
}

/// Format an existing `POST /*/statistics` GeoJSON value (`FeatureCollection` or single `Feature`)
/// into `(body_bytes, content_type)` honoring `return_geometry` and `ndjson`.
pub fn format_statistics_payload(
    mut geojson: serde_json::Value,
    return_geometry: bool,
    ndjson: bool,
) -> (Bytes, &'static str) {
    if ndjson {
        let mut out = String::new();
        match geojson.get_mut("features").and_then(|v| v.as_array_mut()) {
            Some(feats) => {
                for feat in feats.drain(..) {
                    append_geojson_feature_ndjson(&mut out, feat, return_geometry);
                }
            }
            None => append_geojson_feature_ndjson(&mut out, geojson, return_geometry),
        }
        (Bytes::from(out), "application/x-ndjson")
    } else {
        if !return_geometry {
            strip_geojson_geometry(&mut geojson);
        }
        (Bytes::from(geojson.to_string()), "application/geo+json")
    }
}

fn strip_geojson_geometry(val: &mut serde_json::Value) {
    if let Some(feats) = val.get_mut("features").and_then(|v| v.as_array_mut()) {
        for f in feats {
            if let Some(obj) = f.as_object_mut() {
                obj.insert("geometry".into(), serde_json::Value::Null);
            }
        }
    } else if let Some(obj) = val.as_object_mut()
        && obj.contains_key("geometry")
    {
        obj.insert("geometry".into(), serde_json::Value::Null);
    }
}

fn append_geojson_feature_ndjson(
    out: &mut String,
    mut feat: serde_json::Value,
    return_geometry: bool,
) {
    let id = feat.get("id").cloned();
    let geom = if return_geometry {
        feat.get("geometry").cloned()
    } else {
        None
    };
    let mut stats = serde_json::Value::Null;
    let mut props_map = serde_json::Map::new();
    if let Some(props) = feat.get_mut("properties").and_then(|p| p.as_object_mut()) {
        if let Some(s) = props.remove("statistics") {
            stats = s;
        }
        props_map = std::mem::take(props);
    }
    let mut line = serde_json::Map::new();
    if let Some(id_val) = id
        && !id_val.is_null()
    {
        line.insert("id".into(), id_val);
    }
    if let Some(g) = geom {
        line.insert("geometry".into(), g);
    }
    line.insert("properties".into(), serde_json::Value::Object(props_map));
    line.insert("statistics".into(), stats);
    if let Ok(s) = serde_json::to_string(&serde_json::Value::Object(line)) {
        out.push_str(&s);
        out.push('\n');
    }
}
