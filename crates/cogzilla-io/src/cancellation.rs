//! Request-scoped cooperative cancellation.
use cogzilla_raster::work::{CancelProbe, CancelTrigger};
use std::future::Future;

enum Scope {
    Owner(CancelTrigger),
    Worker(CancelProbe),
}

tokio::task_local! { static SCOPE: Scope; }

/// The enclosing request or worker probe, or an inert probe for standalone callers.
pub fn current_probe() -> CancelProbe {
    SCOPE
        .try_with(|scope| match scope {
            Scope::Owner(owner) => owner.probe(),
            Scope::Worker(probe) => probe.clone(),
        })
        .unwrap_or_default()
}

/// Cancel on future drop, returning the armed trigger on normal completion.
pub async fn request<F: Future>(f: F) -> (F::Output, CancelTrigger) {
    let mut future = std::pin::pin!(SCOPE.scope(Scope::Owner(CancelTrigger::default()), f));
    let value = future.as_mut().await;
    let Some(Scope::Owner(owner)) = future.take_value() else {
        unreachable!("request scope owns the trigger")
    };
    (value, owner)
}

/// Poll a streaming response under the same scope as its original handler.
pub fn with_probe<R>(probe: CancelProbe, f: impl FnOnce() -> R) -> R {
    SCOPE.sync_scope(Scope::Worker(probe), f)
}

/// Run a worker with its parent request probe.
pub async fn worker<F: Future>(probe: CancelProbe, f: F) -> F::Output {
    SCOPE.scope(Scope::Worker(probe), f).await
}
