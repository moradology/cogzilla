#![forbid(unsafe_code)]

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_api::{Config, TileEngine, boot_engine, handle_bytes_request, is_binary_content_type};
use lambda_http::{
    Body, Error, Request, RequestExt, Response, request::RequestContext, run, service_fn,
};

/// Strip a leading `/{stage}` prefix added by API Gateway v1 (REST) or API Gateway v2 named stages
/// (anything other than `$default`), preserving any query string and mapping `/{stage}` -> `/`.
/// Returns `(rewritten_uri, Some("/{stage}"))` when a stage prefix was stripped so downstream
/// URL builders (TileJSON, `/docs`, `/colorMaps`, etc.) preserve the public stage prefix.
fn strip_stage_prefix(
    uri: &lambda_http::http::Uri,
    stage: Option<&str>,
) -> (lambda_http::http::Uri, Option<String>) {
    let Some(s) = stage.filter(|s| !s.is_empty() && *s != "$default") else {
        return (uri.clone(), None);
    };
    let path = uri.path();
    let prefix = format!("/{s}");
    let stripped = if let Some(rest) = path.strip_prefix(&prefix) {
        if rest.is_empty() {
            "/"
        } else if rest.starts_with('/') {
            rest
        } else {
            return (uri.clone(), None);
        }
    } else {
        return (uri.clone(), None);
    };
    let new_pq = match uri.query() {
        Some(q) => format!("{stripped}?{q}"),
        None => stripped.to_string(),
    };
    let mut parts = uri.clone().into_parts();
    if let Ok(pq) = new_pq.parse() {
        parts.path_and_query = Some(pq);
        if let Ok(u) = lambda_http::http::Uri::from_parts(parts) {
            return (u, Some(prefix));
        }
    }
    (uri.clone(), None)
}

/// Core AWS Lambda HTTP handler: translates `lambda_http::Request` into `cogzilla-api`'s
/// shared `handle_bytes_request` and encodes binary image/raster payloads as `Body::Binary`
/// (automatic `isBase64Encoded: true` for Function URLs, API Gateway v1/v2, and ALB).
async fn lambda_handler(engine: Arc<TileEngine>, event: Request) -> Result<Response<Body>, Error> {
    let (stage, public_path) = match event.request_context_ref() {
        Some(RequestContext::ApiGatewayV1(c)) => (c.stage.clone(), c.path.clone()),
        Some(RequestContext::ApiGatewayV2(c)) => (c.stage.clone(), c.http.path.clone()),
        _ => (None, None),
    };
    let (mut parts, body) = event.into_parts();
    let (mut new_uri, stage_prefix) = strip_stage_prefix(&parts.uri, stage.as_deref());
    // API GW v2 stage root without trailing slash (`rawPath == "/{stage}"`): `lambda_http`
    // prepends `/{stage}` to produce `/{stage}/{stage}`, so strip the second copy cleanly.
    if let Some(ref prefix) = stage_prefix
        && public_path.as_deref() == Some(prefix.as_str()) && new_uri.path() == prefix.as_str() {
            let (norm_uri, _) = strip_stage_prefix(&new_uri, stage.as_deref());
            new_uri = norm_uri;
        }
    parts.uri = new_uri;
    // Only inject `x-forwarded-prefix: /{stage}` when the public request path actually begins
    // with `/{stage}` (avoids breaking custom domains mapped to a named stage).
    if let Some(prefix) = stage_prefix {
        let public_has_stage = match public_path.as_deref() {
            Some(p) => {
                p == prefix.as_str()
                    || p.strip_prefix(prefix.as_str())
                        .is_some_and(|rest| rest.starts_with('/'))
            }
            None => true,
        };
        if public_has_stage && !parts.headers.contains_key("x-forwarded-prefix")
            && let Ok(hv) = lambda_http::http::HeaderValue::from_str(&prefix) {
                parts.headers.insert("x-forwarded-prefix", hv);
            }
    }
    let req_bytes = match body {
        Body::Empty => Bytes::new(),
        Body::Text(s) => Bytes::from(s),
        Body::Binary(b) => Bytes::from(b),
    };
    let req = lambda_http::http::Request::from_parts(parts, req_bytes);
    let resp = handle_bytes_request(engine, req).await;

    let (rparts, rbytes) = resp.into_parts();
    let ct = rparts
        .headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");

    let out_body = if rbytes.is_empty() {
        Body::Empty
    } else if is_binary_content_type(ct) {
        Body::Binary(Vec::from(rbytes))
    } else {
        match String::from_utf8(Vec::from(rbytes)) {
            Ok(s) => Body::Text(s),
            Err(e) => Body::Binary(e.into_bytes()),
        }
    };

    Ok(Response::from_parts(rparts, out_body))
}

#[tokio::main]
async fn main() -> Result<(), Error> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .without_time()
        .init();

    let engine = boot_engine(None, &[], false)
        .await
        .expect("non-strict Lambda boot cannot fail");
    tracing::info!(
        cache_mb = Config::global().cache_mb,
        "cogzilla-lambda initialized"
    );

    run(service_fn(move |event: Request| {
        let eng = engine.clone();
        async move { lambda_handler(eng, event).await }
    }))
    .await
}

#[cfg(test)]
mod tests;
