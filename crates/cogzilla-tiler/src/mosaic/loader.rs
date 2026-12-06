//! Bounded, ordered, pull-driven read-ahead loader shared across mosaic frontends.

use std::future::Future;

use futures_util::stream::{FuturesOrdered, StreamExt};

/// Pull-driven, bounded, strictly ordered future loader for front-to-back mosaic scene reads.
///
/// Construction admits nothing. Each [`Self::next`] pull admits only as many new futures from
/// `source` as needed to bring the in-flight queue up to `ahead.max(1)`, awaits the head future
/// in insertion order, and returns without refilling. Dropping `OrderedLoads` (or cancelling the
/// enclosing request future that owns it) synchronously drops [`FuturesOrdered`], all queued
/// futures, and any leases they hold without starting additional reads.
pub(crate) struct OrderedLoads<I: Iterator>
where
    I::Item: Future,
{
    source: I,
    pending: FuturesOrdered<I::Item>,
}

impl<I: Iterator> OrderedLoads<I>
where
    I::Item: Future,
{
    /// Wrap a lazy iterator of scene-read futures without admitting any work yet.
    #[inline]
    pub(crate) fn new(source: I) -> Self {
        Self {
            source,
            pending: FuturesOrdered::new(),
        }
    }

    /// Admit up to `ahead.max(1)` total in-flight reads and await the next result in order.
    ///
    /// If the caller lowers `ahead` below the current number of pending reads, no new reads are
    /// admitted and existing in-flight reads drain in order without discarding completed results.
    pub(crate) async fn next(&mut self, ahead: usize) -> Option<<I::Item as Future>::Output> {
        let vacancies = ahead.max(1).saturating_sub(self.pending.len());
        for read in self.source.by_ref().take(vacancies) {
            self.pending.push_back(read);
        }
        self.pending.next().await
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[cfg_attr(not(feature = "server-compat"), allow(unreachable_pub))]
pub(crate) mod headers {
    use std::collections::{HashMap, HashSet};
    use std::sync::Arc;

    use cogzilla_io::{IoError, OpenedCog};
    use futures_util::{StreamExt, stream};

    use crate::array_type::DtypeRule;
    use crate::block_store::CogBlockStore;
    use crate::{TilerContext, TilerError};

    const HEADER_OPENS_AHEAD: usize = 8;

    /// The header results observed by one mosaic request. The renderer consumes
    /// failures in scene order and applies its own scene-error policy.
    #[derive(Debug, Default)]
    pub struct MosaicHeaders {
        by_href: HashMap<String, Result<Arc<OpenedCog>, Arc<IoError>>>,
        sample_types: DtypeRule,
    }

    impl MosaicHeaders {
        /// Probe the caller's admitted assets, with bounded in-flight opens.
        /// Precision-only callers can stop at the first wide type. A complete
        /// scan is required when using the combined rule to choose an output dtype.
        pub async fn scan<S: CogBlockStore>(
            tiler: &TilerContext<S>,
            mut hrefs: Vec<String>,
            first: &[Arc<OpenedCog>],
            stop_at_wide: bool,
        ) -> Self {
            let mut headers = Self::default();
            for cog in first {
                headers.record(cog.uri.clone(), Ok(Arc::clone(cog)));
            }
            if stop_at_wide && headers.needs_f64() {
                return headers;
            }
            let mut seen: HashSet<_> = first.iter().map(|cog| cog.uri.clone()).collect();
            hrefs.retain(|href| seen.insert(href.clone()));
            let mut opens = stream::iter(hrefs)
                .map(|href| async move {
                    let result = tiler.open_cog_io(&href).await;
                    (href, result)
                })
                .buffer_unordered(HEADER_OPENS_AHEAD);
            while let Some((href, result)) = opens.next().await {
                headers.record(href, result);
                if stop_at_wide && headers.needs_f64() {
                    break;
                }
            }
            headers
        }

        fn record(&mut self, href: String, result: Result<Arc<OpenedCog>, IoError>) {
            if let Ok(cog) = &result {
                self.sample_types.insert(cog.index.full_res().sample_type);
            }
            self.by_href.insert(href, result.map_err(Arc::new));
        }

        pub const fn sample_types(&self) -> DtypeRule {
            self.sample_types
        }

        pub(crate) fn needs_f64(&self) -> bool {
            self.sample_types.has_wide_input()
        }

        /// Return the recorded open result, if this asset was probed.
        pub fn get(&self, href: &str) -> Option<Result<Arc<OpenedCog>, IoError>> {
            self.by_href
                .get(href)
                .map(|result| result.clone().map_err(IoError::Shared))
        }

        pub(crate) async fn open<S: CogBlockStore>(
            &self,
            tiler: &TilerContext<S>,
            href: &str,
            nodata: Option<f64>,
        ) -> Result<Arc<OpenedCog>, TilerError> {
            let cog = match self.get(href) {
                Some(result) => result?,
                None => tiler.open_cog(href).await?,
            };
            Ok(tiler.store.with_nodata(&cog, nodata))
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) mod gated_store;
