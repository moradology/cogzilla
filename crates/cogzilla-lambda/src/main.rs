#![forbid(unsafe_code)]

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_api::{Config, TileEngine, boot_engine, handle_bytes_request, is_binary_content_type};
use lambda_http::{
    Body, Error, Request, RequestExt, Response, request::RequestContext, run, service_fn,
};

fn stage_remainder<'a>(path: &'a str, prefix: &str) -> Option<&'a str> {
    match path.strip_prefix(prefix)? {
        "" => Some("/"),
        rest if rest.starts_with('/') => Some(rest),
        _ => None,
    }
}

/// Whether `lambda_http` prepended `/{stage}` to the event path when building `uri()`
/// (mirrors `lambda_http::request::apigw_path_with_stage`, which only skips the prepend when the
/// raw path already starts with `/{stage}/` or `AWS_LAMBDA_HTTP_IGNORE_STAGE_IN_PATH` is set).
fn lambda_http_prepended_stage(raw_path: &str, stage: &str) -> bool {
    std::env::var("AWS_LAMBDA_HTTP_IGNORE_STAGE_IN_PATH").is_err()
        && !raw_path.starts_with(&format!("/{stage}/"))
}

/// Whether `domain` is an AWS API Gateway default `execute-api` endpoint (across commercial,
/// China, and GovCloud/IC partitions), rather than a custom domain name.
fn is_execute_api_domain(domain: &str) -> bool {
    let host = domain
        .split(':')
        .next()
        .unwrap_or(domain)
        .trim_end_matches('.')
        .to_ascii_lowercase();
    let Some((_, after)) = host.split_once(".execute-api.") else {
        return false;
    };
    after.ends_with(".amazonaws.com")
        || after.ends_with(".amazonaws.com.cn")
        || after.ends_with(".c2s.ic.gov")
        || after.ends_with(".sc2s.sgov.gov")
}

/// Resolve the application route path and public stage prefix for an API Gateway event.
///
/// `uri_path` is the (percent-encoded) path `lambda_http` built, `raw_path` the event path.
/// - v1 REST: `event.path` is always stage-relative, so the route is the raw path; the prefix
///   `/{stage}` is public when `requestContext.path` is `/{stage}` + route (or, when
///   `requestContext.path` is absent, when `domainName` is absent or an AWS `execute-api` host).
/// - v2 HTTP: `rawPath` carries `/{stage}` on the execute-api domain only (or when `domainName`
///   is absent), so a named stage is stripped there and left alone on custom domains.
///
/// Returns `None` when the URI should be forwarded unchanged.
fn resolve_stage_route(
    uri_path: &str,
    raw_path: &str,
    ctx: &RequestContext,
) -> Option<(String, Option<String>)> {
    let (stage, public_v1_path, execute_api) = match ctx {
        RequestContext::ApiGatewayV1(c) => (
            c.stage.as_deref(),
            Some(c.path.as_deref()),
            c.domain_name.as_deref().is_none_or(is_execute_api_domain),
        ),
        RequestContext::ApiGatewayV2(c) => (
            c.stage.as_deref(),
            None,
            c.domain_name.as_deref().is_none_or(is_execute_api_domain),
        ),
        _ => return None,
    };
    let stage = stage.filter(|s| *s != "$default")?;
    let prefix = format!("/{stage}");
    // Undo `lambda_http`'s own prepend on the encoded path, keeping its percent-encoding
    // (an empty stage is prepended too, yielding `//path`).
    let route = if lambda_http_prepended_stage(raw_path, stage) {
        stage_remainder(uri_path, &prefix)?
    } else {
        uri_path
    };
    if stage.is_empty() {
        return Some((route.to_string(), None));
    }
    match public_v1_path {
        Some(Some(public)) => {
            let public_has_stage =
                stage_remainder(public, &prefix).is_some_and(|rest| rest == raw_path);
            Some((route.to_string(), public_has_stage.then_some(prefix)))
        }
        Some(None) => Some((route.to_string(), execute_api.then_some(prefix))),
        None if execute_api => match stage_remainder(route, &prefix) {
            Some(rest) => Some((rest.to_string(), Some(prefix))),
            None => Some((route.to_string(), None)),
        },
        None => Some((route.to_string(), None)),
    }
}

/// Replace the path of `uri`, keeping scheme, authority, and query string.
fn with_path(uri: &lambda_http::http::Uri, path: &str) -> Option<lambda_http::http::Uri> {
    let pq = match uri.query() {
        Some(q) => format!("{path}?{q}"),
        None => path.to_string(),
    };
    let mut parts = uri.clone().into_parts();
    parts.path_and_query = Some(pq.parse().ok()?);
    lambda_http::http::Uri::from_parts(parts).ok()
}

/// Rewrite an API Gateway event to its stage-relative route and inject the public stage prefix.
fn apply_stage_routing(event: Request) -> (lambda_http::http::request::Parts, Body) {
    let resolved = event
        .request_context_ref()
        .and_then(|ctx| resolve_stage_route(event.uri().path(), event.raw_http_path(), ctx));
    let (mut parts, body) = event.into_parts();
    if let Some((route, stage_prefix)) = resolved {
        if let Some(uri) = with_path(&parts.uri, &route) {
            parts.uri = uri;
        }
        // Inject `x-forwarded-prefix: /{stage}` only when the public URL carries the stage, and
        // never override a caller-supplied value (trust is decided by the engine downstream).
        if let Some(prefix) = stage_prefix
            && !parts.headers.contains_key("x-forwarded-prefix")
            && let Ok(hv) = lambda_http::http::HeaderValue::from_str(&prefix)
        {
            parts.headers.insert("x-forwarded-prefix", hv);
        }
    }
    (parts, body)
}

/// Core AWS Lambda HTTP handler: translates `lambda_http::Request` into `cogzilla-api`'s
/// shared `handle_bytes_request` and encodes binary image/raster payloads as `Body::Binary`
/// (automatic `isBase64Encoded: true` for Function URLs, API Gateway v1/v2, and ALB).
async fn lambda_handler(engine: Arc<TileEngine>, event: Request) -> Result<Response<Body>, Error> {
    let (parts, body) = apply_stage_routing(event);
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
