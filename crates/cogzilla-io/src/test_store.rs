//! Composable [`ByteStore`] test double (`test-util` feature): a [`MemoryByteStore`] plus optional
//! per-operation hooks (gates, delays, faults), per-op call counters, response tweaks, a fixed
//! validator, so tests state only the behavior they care about.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;
use tokio::sync::Notify;

use crate::{
    ByteStore, ConditionalBytes, IoError, MemoryByteStore, RangeResponse, RemoteValidator,
};

/// Hookable [`ByteStore`] operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Range,
    Object,
    Conditional,
    Head,
    Unchanged,
}

type Hook =
    Arc<dyn Fn(String) -> Pin<Box<dyn Future<Output = Result<(), IoError>> + Send>> + Send + Sync>;

type Tweak = Arc<dyn Fn(&str, &mut RangeResponse) + Send + Sync>;

/// [`MemoryByteStore`] wrapper with optional hooks; see the module docs. Clones share counters.
#[derive(Clone)]
pub struct HookByteStore {
    mem: MemoryByteStore,
    counts: Arc<[AtomicUsize; 5]>,
    hooks: Vec<(Op, Hook)>,
    tweak: Option<Tweak>,
    etag: Option<String>,
    unchanged: bool,
}

impl std::fmt::Debug for HookByteStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HookByteStore")
            .field("mem", &self.mem)
            .finish_non_exhaustive()
    }
}

impl HookByteStore {
    pub fn new(mem: MemoryByteStore) -> Self {
        Self {
            mem,
            counts: Default::default(),
            hooks: Vec::new(),
            tweak: None,
            etag: None,
            unchanged: false,
        }
    }

    /// Run `f(uri)` before every `op`; an `Err` fails the call (`Head` ignores it).
    pub fn on<F, Fut>(mut self, op: Op, f: F) -> Self
    where
        F: Fn(String) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), IoError>> + Send + 'static,
    {
        self.hooks.push((op, Arc::new(move |u| Box::pin(f(u)))));
        self
    }

    /// Park every `op` on `gate` until [`Gate::release`] fires.
    pub fn gate(self, op: Op, gate: &Arc<Gate>) -> Self {
        let gate = Arc::clone(gate);
        self.on(op, move |_| {
            let gate = Arc::clone(&gate);
            async move {
                gate.pass().await;
                Ok(())
            }
        })
    }

    /// Mutate every `get_range` response given its URI (e.g. switch its `etag`).
    pub fn tweak(mut self, f: impl Fn(&str, &mut RangeResponse) + Send + Sync + 'static) -> Self {
        self.tweak = Some(Arc::new(f));
        self
    }

    /// Validator reported by `head_validator` and `get_object_conditional`.
    pub fn etag(mut self, etag: &str) -> Self {
        self.etag = Some(etag.into());
        self
    }

    /// Answer to `is_unchanged`.
    pub fn unchanged(mut self, unchanged: bool) -> Self {
        self.unchanged = unchanged;
        self
    }

    /// Calls seen so far for `op` (counted before hooks run).
    pub fn count(&self, op: Op) -> usize {
        self.counts[op as usize].load(Ordering::SeqCst)
    }

    async fn pre(&self, op: Op, uri: &str) -> Result<(), IoError> {
        self.counts[op as usize].fetch_add(1, Ordering::SeqCst);
        for (o, h) in &self.hooks {
            if *o == op {
                h(uri.to_string()).await?;
            }
        }
        Ok(())
    }
}

impl ByteStore for HookByteStore {
    async fn get_range(&self, uri: &str, offset: u64, len: u64) -> Result<RangeResponse, IoError> {
        self.pre(Op::Range, uri).await?;
        let mut resp = self.mem.get_range(uri, offset, len).await?;
        if let Some(t) = &self.tweak {
            t(uri, &mut resp);
        }
        Ok(resp)
    }

    async fn get_suffix(&self, uri: &str, n: u64) -> Result<Option<RangeResponse>, IoError> {
        self.mem.get_suffix(uri, n).await
    }

    async fn get_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
        self.mem.get_size(uri).await
    }

    async fn get_bytes_capped(&self, uri: &str, max: usize) -> Result<Bytes, IoError> {
        self.pre(Op::Object, uri).await?;
        self.mem.get_bytes_capped(uri, max).await
    }

    async fn get_object_conditional(
        &self,
        uri: &str,
        max: usize,
        _validator: Option<&RemoteValidator>,
    ) -> Result<ConditionalBytes, IoError> {
        self.pre(Op::Conditional, uri).await?;
        Ok(ConditionalBytes::Modified {
            bytes: self.mem.get_bytes_capped(uri, max).await?,
            validator: self.etag.clone().map(|e| RemoteValidator {
                etag: Some(e),
                last_modified: None,
            }),
        })
    }

    async fn head_validator(&self, uri: &str) -> Option<String> {
        self.pre(Op::Head, uri).await.ok().and(self.etag.clone())
    }

    async fn is_unchanged(&self, uri: &str, _validator: &RemoteValidator) -> Result<bool, IoError> {
        self.pre(Op::Unchanged, uri).await?;
        Ok(self.unchanged)
    }

    fn store_id(&self) -> u64 {
        self.mem.store_id()
    }
}

/// Parks callers until released; reports whether a parked caller was dropped (cancelled).
#[derive(Debug, Default)]
pub struct Gate {
    pub entered: Notify,
    pub release: Notify,
    aborted: AtomicBool,
}

impl Gate {
    pub async fn pass(&self) {
        struct OnDrop<'a>(&'a AtomicBool, bool);
        impl Drop for OnDrop<'_> {
            fn drop(&mut self) {
                if self.1 {
                    self.0.store(true, Ordering::SeqCst);
                }
            }
        }
        let mut armed = OnDrop(&self.aborted, true);
        self.entered.notify_waiters();
        self.release.notified().await;
        armed.1 = false;
    }

    pub fn aborted(&self) -> bool {
        self.aborted.load(Ordering::SeqCst)
    }
}

/// Tracks peak concurrent [`Peak::hold`] calls.
#[derive(Debug, Default)]
pub struct Peak {
    cur: AtomicUsize,
    max: AtomicUsize,
}

impl Peak {
    /// Occupy one slot for `delay`.
    pub async fn hold(&self, delay: Duration) {
        let cur = self.cur.fetch_add(1, Ordering::SeqCst) + 1;
        self.max.fetch_max(cur, Ordering::SeqCst);
        tokio::time::sleep(delay).await;
        self.cur.fetch_sub(1, Ordering::SeqCst);
    }

    pub fn max(&self) -> usize {
        self.max.load(Ordering::SeqCst)
    }
}

/// Build `(offset, len)` pairs into the requests [`ByteStore::get_ranges`] takes.
#[cfg(test)]
pub(crate) fn tile_reqs(ranges: &[(u64, u32)]) -> Vec<crate::TileByteReq> {
    ranges
        .iter()
        .enumerate()
        .map(|(slot, &(offset, len))| crate::TileByteReq { slot, offset, len })
        .collect()
}
