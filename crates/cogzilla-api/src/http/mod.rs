use std::sync::Arc;

use bytes::Bytes;
use http_body_util::Full;
use hyper::Response;

use crate::engine::TileEngine;

mod accept;
mod algorithm_params;
#[cfg(test)]
mod alpha_band_tests;
mod analytics;
mod array_resolve;
pub(crate) mod array_type;
#[cfg(test)]
mod asset_query_pins;
mod band_request;
#[cfg(test)]
mod codec_3274_tests;
mod cog;
#[cfg(test)]
mod conformance;
mod contours;
mod coverages;
mod custom_dataset;
#[cfg(test)]
mod discovery_tests;
mod dispatch;
mod finalize;
mod format;
pub(crate) mod geo;
mod html;
#[cfg(test)]
mod issue_3110_tests;
mod metrics;
mod mosaic_bitemporal;
mod mosaic_composite;
mod mosaic_render;
mod mosaicjson;
mod ogc;
mod paint;
mod parsing;
#[cfg(feature = "pgstac")]
mod pgstac;
mod pmtiles;
#[cfg(test)]
mod point_band_description_tests;
pub(crate) mod query;
#[cfg(test)]
mod regional_zoom_antimeridian_tests;
mod request_helpers;
mod responses;
mod router;
mod stac;
mod statistics;
#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;
mod vector_field;
mod vertical;
mod viewshed;
mod wms;
pub(crate) mod zarr;

/// Short 7-character git commit SHA baked into container builds (`COGZILLA_GIT_SHA`), when set.
fn build_git_sha() -> Option<String> {
    let raw = std::env::var("COGZILLA_GIT_SHA").ok()?;
    let trimmed = raw.trim();
    if trimmed.len() >= 7 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(trimmed[..7].to_ascii_lowercase())
    } else {
        None
    }
}

/// Streaming response body wrapper holding an optional AIMD admission permit until completion.
pub struct StreamBody {
    cancel: Option<cogzilla_tiler::CancelTrigger>,
    stream: Option<futures_util::stream::BoxStream<'static, Result<Bytes, std::io::Error>>>,
    permit: Option<crate::aimd::OwnedAimdPermit>,
    ignore_rtt: bool,
    settled: bool,
}

impl std::fmt::Debug for StreamBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamBody")
            .field("has_permit", &self.permit.is_some())
            .field("ignore_rtt", &self.ignore_rtt)
            .finish_non_exhaustive()
    }
}

impl StreamBody {
    pub(super) fn new<S>(stream: S) -> Self
    where
        S: futures_util::Stream<Item = Result<Bytes, std::io::Error>> + Send + 'static,
    {
        Self {
            cancel: None,
            stream: Some(Box::pin(stream)),
            permit: None,
            ignore_rtt: false,
            settled: false,
        }
    }

    fn record_completion(&mut self, outcome: crate::engine::StreamCompletionOutcome) {
        if !self.settled {
            self.settled = true;
            if let Some(permit) = self.permit.as_ref() {
                permit
                    .engine()
                    .http_telemetry
                    .record_stream_completion(outcome);
            }
        }
    }

    pub(super) fn with_ignore_rtt(mut self) -> Self {
        self.ignore_rtt = true;
        self
    }

    pub(super) fn attach_permit(&mut self, permit: crate::aimd::OwnedAimdPermit) {
        self.permit = Some(permit);
    }
}

impl Drop for StreamBody {
    fn drop(&mut self) {
        self.record_completion(crate::engine::StreamCompletionOutcome::Dropped);
    }
}

/// Unified HTTP response body supporting buffered payloads (`Full`) and chunked streaming (`Stream`).
pub enum RespBody {
    Full(Full<Bytes>),
    Stream(StreamBody),
}

impl std::fmt::Debug for RespBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Full(full) => f.debug_tuple("RespBody::Full").field(full).finish(),
            Self::Stream(_) => f.write_str("RespBody::Stream(..)"),
        }
    }
}

impl RespBody {
    pub(super) fn empty() -> Self {
        Self::Full(Full::new(Bytes::new()))
    }

    pub(super) fn is_full(&self) -> bool {
        matches!(self, Self::Full(_))
    }
}

impl From<Full<Bytes>> for RespBody {
    fn from(full: Full<Bytes>) -> Self {
        Self::Full(full)
    }
}

impl hyper::body::Body for RespBody {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<hyper::body::Frame<Bytes>, std::io::Error>>> {
        use std::task::Poll;
        match &mut *self {
            Self::Full(full) => match std::pin::Pin::new(full).poll_frame(cx) {
                Poll::Ready(Some(Ok(f))) => Poll::Ready(Some(Ok(f))),
                Poll::Ready(Some(Err(inf))) => match inf {},
                Poll::Ready(None) => Poll::Ready(None),
                Poll::Pending => Poll::Pending,
            },
            Self::Stream(sb) => {
                let Some(stream) = sb.stream.as_mut() else {
                    return Poll::Ready(None);
                };
                let frame = match &sb.cancel {
                    Some(guard) => cogzilla_tiler::cancellation::with_probe(guard.probe(), || {
                        stream.as_mut().poll_next(cx)
                    }),
                    None => stream.as_mut().poll_next(cx),
                };
                match frame {
                    Poll::Ready(Some(Ok(chunk))) => {
                        Poll::Ready(Some(Ok(hyper::body::Frame::data(chunk))))
                    }
                    Poll::Ready(Some(Err(err))) => {
                        sb.record_completion(crate::engine::StreamCompletionOutcome::Error);
                        drop(sb.cancel.take());
                        sb.stream = None;
                        drop(sb.permit.take());
                        Poll::Ready(Some(Err(err)))
                    }
                    Poll::Ready(None) => {
                        sb.record_completion(crate::engine::StreamCompletionOutcome::Eof);
                        if let Some(guard) = sb.cancel.take() {
                            guard.disarm();
                        }
                        sb.stream = None;
                        if let Some(permit) = sb.permit.take() {
                            permit.finish_stream();
                        }
                        Poll::Ready(None)
                    }
                    Poll::Pending => Poll::Pending,
                }
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        match self {
            Self::Full(full) => full.is_end_stream(),
            Self::Stream(sb) => sb.stream.is_none(),
        }
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        match self {
            Self::Full(full) => full.size_hint(),
            Self::Stream(_) => hyper::body::SizeHint::default(),
        }
    }
}

/// Shared HTTP response type returned by every route-family handler.
pub(super) type Resp = Response<RespBody>;

/// Request extension for a public path prefix supplied by a trusted runtime adapter.
/// A configured public URL takes precedence. Otherwise this replaces any
/// `X-Forwarded-Prefix`, independently of proxy-header trust.
#[derive(Clone, Debug)]
pub struct TrustedPathPrefix(pub String);

/// Request context shared by all route-family handlers (`/cog`, `/stac`,
/// `/mosaicjson`/`/mosaic`, `/zarr`, `/searches`/`/collections`).
#[derive(Clone, Copy)]
pub(super) struct RequestCtx<'a> {
    pub(super) engine: &'a Arc<TileEngine>,
    pub(super) path: &'a str,
    pub(super) raw_query: &'a str,
    #[cfg(feature = "pgstac")]
    pub(super) query_pairs: &'a [(String, String)],
    pub(super) host: &'a str,
    pub(super) forwarded_prefix: &'a str,
    pub(super) if_none_match: Option<&'a str>,
}

pub(crate) use self::band_request::to_auto_channel_query;
pub use self::cog::bake::{BakeRequest, bake_cog_pmtiles};
pub(crate) use self::geo::parse_coord_crs_with_epsg;
pub(crate) use self::parsing::query_key;
pub(crate) use self::responses::HttpErrorClass;
pub use self::router::{handle_bytes_request, handle_request};
