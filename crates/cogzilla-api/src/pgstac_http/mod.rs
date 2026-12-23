//! TiTiler-pgSTAC HTTP compatibility helpers (query parsing, validation, and JSON/XML shaping).
//!
//! Pure HTTP query parameter parsing/validation and TiTiler JSON/WMTS response shaping,
//! plus thin mosaic orchestration helpers that call into [`cogzilla_pgstac::PgStac`].

pub mod item_meta;
pub mod mosaic_meta;
pub mod query_params;
pub mod search_meta;

/// Await a [`cogzilla_pgstac::PgStac`] call, counting the time it is suspended as upstream wait.
///
/// `cogzilla-pgstac` cannot see the wait tracker, so every call made for a request goes through
/// here. The wait is closed while the call itself runs: a cache hit records none, and decoding
/// rows or testing footprint coverage stays local work.
pub(crate) async fn track_pgstac_wait<F: Future>(call: F) -> F::Output {
    let mut call = std::pin::pin!(call);
    let mut wait = None;
    std::future::poll_fn(|cx| {
        wait = None;
        let polled = call.as_mut().poll(cx);
        if polled.is_pending() {
            wait = Some(cogzilla_tiler::track_upstream_wait());
        }
        polled
    })
    .await
}

#[cfg(test)]
mod tests;
