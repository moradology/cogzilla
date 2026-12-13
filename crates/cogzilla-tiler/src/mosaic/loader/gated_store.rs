use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::CogBlockStore;
use cogzilla_io::{ByteStore, IoError, MemoryByteStore, RangeResponse};
use tokio::sync::Notify;

#[derive(Clone)]
pub(crate) enum GateMode {
    Disabled,
    Exact(String),
    #[cfg(feature = "native-io")]
    Prefix(String),
}

struct InFlightGuard(Arc<AtomicUsize>);
impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Clone)]
pub(crate) struct GatedStore {
    inner: MemoryByteStore,
    pub(crate) opened: Arc<Mutex<Vec<String>>>,
    pub(crate) active: Arc<AtomicUsize>,
    gate_mode: GateMode,
    signal_uri: Option<String>,
    released: Arc<AtomicBool>,
    gate: Arc<Notify>,
    pub(crate) entered: Arc<Notify>,
    pub(crate) signaled: Arc<Notify>,
}

impl GatedStore {
    pub(crate) fn new(
        inner: MemoryByteStore,
        gate_mode: GateMode,
        signal_uri: Option<&str>,
    ) -> Self {
        let released = matches!(gate_mode, GateMode::Disabled);
        Self {
            inner,
            opened: Arc::new(Mutex::new(Vec::new())),
            active: Arc::new(AtomicUsize::new(0)),
            gate_mode,
            signal_uri: signal_uri.map(str::to_string),
            released: Arc::new(AtomicBool::new(released)),
            gate: Arc::new(Notify::new()),
            entered: Arc::new(Notify::new()),
            signaled: Arc::new(Notify::new()),
        }
    }

    pub(crate) fn release(&self) {
        self.released.store(true, Ordering::SeqCst);
        self.gate.notify_waiters();
    }

    pub(crate) fn spawn_release_after_signal(
        self,
        timeout_msg: &'static str,
    ) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            let res = tokio::time::timeout(std::time::Duration::from_secs(5), async {
                self.entered.notified().await;
                self.signaled.notified().await;
            })
            .await;
            self.release();
            res.expect(timeout_msg);
        })
    }

    fn matches_gate(&self, uri: &str) -> bool {
        match &self.gate_mode {
            GateMode::Disabled => false,
            GateMode::Exact(target) => uri == target,
            #[cfg(feature = "native-io")]
            GateMode::Prefix(prefix) => uri.starts_with(prefix),
        }
    }

    async fn maybe_gate(&self, uri: &str) -> InFlightGuard {
        self.opened.lock().unwrap().push(uri.to_string());
        self.active.fetch_add(1, Ordering::SeqCst);
        let guard = InFlightGuard(Arc::clone(&self.active));
        if self.matches_gate(uri) && !self.released.load(Ordering::SeqCst) {
            let notified = self.gate.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if !self.released.load(Ordering::SeqCst) {
                self.entered.notify_one();
                notified.await;
            }
        }
        guard
    }

    fn maybe_signal(&self, uri: &str) {
        if self.signal_uri.as_deref() == Some(uri) {
            self.signaled.notify_one();
        }
    }
}

impl ByteStore for GatedStore {
    async fn get_range(&self, uri: &str, offset: u64, len: u64) -> Result<RangeResponse, IoError> {
        let _g = self.maybe_gate(uri).await;
        let res = self.inner.get_range(uri, offset, len).await;
        self.maybe_signal(uri);
        res
    }
    async fn get_suffix(&self, uri: &str, len: u64) -> Result<Option<RangeResponse>, IoError> {
        let _g = self.maybe_gate(uri).await;
        let res = self.inner.get_suffix(uri, len).await;
        self.maybe_signal(uri);
        res
    }
    async fn get_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
        let _g = self.maybe_gate(uri).await;
        let res = self.inner.get_size(uri).await;
        self.maybe_signal(uri);
        res
    }
    async fn get_bytes_capped(&self, uri: &str, max_bytes: usize) -> Result<bytes::Bytes, IoError> {
        let _g = self.maybe_gate(uri).await;
        let res = self.inner.get_bytes_capped(uri, max_bytes).await;
        self.maybe_signal(uri);
        res
    }
}
impl CogBlockStore for GatedStore {}
