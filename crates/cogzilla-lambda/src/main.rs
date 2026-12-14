#![forbid(unsafe_code)]

use std::sync::Arc;

use base64::{Engine, engine::general_purpose::STANDARD};
use bytes::Bytes;
use cogzilla_api::{Config, TileEngine, boot_engine, handle_bytes_request, is_binary_content_type};
use lambda_http::{
    Body, Error, LambdaEvent, Request, RequestExt, Response, TransformResponse,
    aws_lambda_events::query_map::QueryMap,
    http::{self, HeaderMap, Uri},
    lambda_runtime,
    request::{LambdaRequest, RequestContext},
    service_fn,
};
use url::Url;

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

/// Mirror lambda_http 0.14.0's build_request_uri before its infallible conversion.
/// Only single-value headers participate here, even for ALB.
fn request_base(
    headers: &HeaderMap,
    domain: Option<&str>,
    path: Option<&str>,
    stage: Option<&str>,
) -> Option<String> {
    let raw = path.unwrap_or_default();
    if !raw.is_empty() && !raw.starts_with('/') {
        return None;
    }
    let path = match stage {
        Some(s) if s != "$default" && lambda_http_prepended_stage(raw, s) => format!("/{s}{raw}"),
        _ => raw.to_owned(),
    };
    let host = headers.get("host").and_then(|h| h.to_str().ok()).or(domain);
    if let Some(host) = host {
        let scheme = headers
            .get("x-forwarded-proto")
            .and_then(|h| h.to_str().ok())
            .unwrap_or("https");
        host.parse::<http::uri::Authority>().ok()?;
        scheme.parse::<http::uri::Scheme>().ok()?;
        Some(Url::parse(&format!("{scheme}://{host}{path}")).ok()?.into())
    } else {
        Some(
            Url::parse(&format!("http://localhost{path}"))
                .ok()?
                .path()
                .to_owned(),
        )
    }
}

const MAX_URI_LEN: usize = 65_534;

fn query_fits(base: &str, map: &QueryMap) -> bool {
    if map.is_empty() {
        return true;
    }
    // QueryMap::iter indexes values[0] even for an empty array. Its serialized
    // representation exposes the lists without invoking that iterator.
    let Ok(serde_json::Value::Object(entries)) = serde_json::to_value(map) else {
        return false;
    };
    let mut len = base.len();
    for (key, values) in entries {
        let Some(values) = values.as_array().filter(|v| !v.is_empty()) else {
            return false;
        };
        for value in values {
            let Some(value) = value.as_str() else {
                return false;
            };
            // Worst-case percent encoding plus '?' or '&' and '=' per pair.
            len += 3 * (key.len() + value.len()) + 2;
            if len > MAX_URI_LEN {
                return false;
            }
        }
    }
    true
}

fn event_is_convertible(event: &LambdaRequest) -> bool {
    let (uri_ok, encoded, body) = match event {
        LambdaRequest::ApiGatewayV1(e) => {
            let ctx = &e.request_context;
            let base = request_base(
                &e.headers,
                ctx.domain_name.as_deref(),
                e.path.as_deref(),
                ctx.stage.as_deref(),
            );
            let query = if e.multi_value_query_string_parameters.is_empty() {
                &e.query_string_parameters
            } else {
                &e.multi_value_query_string_parameters
            };
            (
                base.is_some_and(|s| query_fits(&s, query) && Uri::try_from(s).is_ok()),
                e.is_base64_encoded,
                &e.body,
            )
        }
        LambdaRequest::ApiGatewayV2(e) => {
            let ctx = &e.request_context;
            let base = request_base(
                &e.headers,
                ctx.domain_name.as_deref(),
                e.raw_path.as_deref(),
                ctx.stage.as_deref(),
            );
            let valid = base.is_some_and(|mut uri| {
                if let Some(q) = e.raw_query_string.as_deref().filter(|q| !q.is_empty()) {
                    uri.push('?');
                    uri.push_str(q);
                }
                Uri::try_from(uri).is_ok()
            });
            (valid, e.is_base64_encoded, &e.body)
        }
        LambdaRequest::Alb(e) => {
            // The adapter decodes both maps before selecting the multi-value map.
            let base = request_base(&e.headers, None, e.path.as_deref(), None);
            let valid = base.is_some_and(|s| {
                query_fits(&s, &e.multi_value_query_string_parameters)
                    && query_fits(&s, &e.query_string_parameters)
                    && Uri::try_from(s).is_ok()
            });
            (valid, e.is_base64_encoded, &e.body)
        }
    };
    uri_ok && (!encoded || body.as_ref().is_none_or(|b| STANDARD.decode(b).is_ok()))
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
    // ALB multi-value headers are merged only after lambda_http builds the URI.
    if parts.uri.scheme().is_none()
        && let Some(host) = parts.headers.get("host").and_then(|v| v.to_str().ok())
    {
        let proto = parts
            .headers
            .get("x-forwarded-proto")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(',').next())
            .map(str::trim)
            .filter(|p| matches!(*p, "http" | "https"))
            .unwrap_or("https");
        if let Ok(uri) = Uri::builder()
            .scheme(proto)
            .authority(host)
            .path_and_query(parts.uri.path_and_query().map_or("/", |p| p.as_str()))
            .build()
        {
            parts.uri = uri;
        }
    }
    (parts, body)
}

/// Keep in sync with lambda_http 0.14.0's ConvertBody, which reclassifies
/// even Body::Text and Body::Binary based on the response headers.
fn lambda_http_sends_text(headers: &HeaderMap) -> bool {
    if headers.contains_key("content-encoding") {
        return false;
    }
    let Some(ct) = headers.get("content-type") else {
        return true;
    };
    let ct = ct.to_str().unwrap_or_default();
    let mime = ct.trim().split(';').next().unwrap_or_default();
    [
        "text",
        "application/json",
        "application/javascript",
        "application/xml",
        "application/yaml",
    ]
    .iter()
    .any(|p| ct.starts_with(p))
        || ["+xml", "+yaml", "+json"].iter().any(|s| mime.ends_with(s))
        || headers
            .get("x-lambda-http-content-encoding")
            .is_some_and(|v| v == "text")
}

fn guard_response(response: Response<Body>, is_alb: bool) -> Result<Response<Body>, Error> {
    let headers = response.headers();
    let bytes = response.body().as_ref();
    let encoded_len = if lambda_http_sends_text(headers) {
        bytes
            .iter()
            .map(|b| match b {
                b'"' | b'\\' => 2,
                0..=0x1f => 6,
                _ => 1,
            })
            .sum::<usize>()
    } else {
        4 * bytes.len().div_ceil(3)
    };
    // ALB emits both headers and multiValueHeaders.
    let (limit, copies) = if is_alb {
        (1_048_576, 2)
    } else {
        (6_291_456, 1)
    };
    let header_len: usize = headers
        .iter()
        .map(|(k, v)| k.as_str().len() + v.len() + 8)
        .sum();
    if encoded_len + copies * header_len + 512 <= limit {
        return Ok(response);
    }
    let mut error = Response::builder()
        .status(413)
        .header("content-type", "application/json")
        .header("cache-control", "no-store")
        .body(Body::Text(
            r#"{"detail":"Response exceeds the Lambda payload limit"}"#.into(),
        ))?;
    for (name, value) in headers {
        if name == "vary" || name.as_str().starts_with("access-control-") {
            error.headers_mut().append(name, value.clone());
        }
    }
    Ok(error)
}

/// Core AWS Lambda HTTP handler: translates `lambda_http::Request` into `cogzilla-api`'s
/// shared `handle_bytes_request` and encodes binary image/raster payloads as `Body::Binary`
/// (automatic `isBase64Encoded: true` for Function URLs, API Gateway v1/v2, and ALB).
async fn lambda_handler(engine: Arc<TileEngine>, event: Request) -> Result<Response<Body>, Error> {
    let (parts, body) = apply_stage_routing(event);
    let is_alb = matches!(
        parts.extensions.get::<RequestContext>(),
        Some(RequestContext::Alb(_))
    );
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

    guard_response(Response::from_parts(rparts, out_body), is_alb)
}

async fn handle_event(
    engine: Arc<TileEngine>,
    ev: LambdaEvent<LambdaRequest>,
) -> Result<Response<Body>, Error> {
    if !event_is_convertible(&ev.payload) {
        return Ok(Response::builder()
            .status(400)
            .header("content-type", "application/json")
            .body(Body::Text(
                r#"{"detail":"Invalid Lambda HTTP request"}"#.into(),
            ))?);
    }
    let req = Request::from(ev.payload).with_lambda_context(ev.context);
    lambda_handler(engine, req).await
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

    lambda_runtime::run(service_fn(move |ev: LambdaEvent<LambdaRequest>| {
        TransformResponse::Request(
            ev.payload.request_origin(),
            Box::pin(handle_event(engine.clone(), ev)),
        )
    }))
    .await
}

#[cfg(test)]
mod tests;
