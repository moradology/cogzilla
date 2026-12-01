//! In-process driver for the cogzilla HTTP API, used by the `http_file` target.
use std::sync::{Arc, OnceLock};

pub struct Http {
    pub rt: tokio::runtime::Runtime,
    pub engine: Arc<cogzilla_api::TileEngine>,
}
pub fn http() -> &'static Http {
    static H: OnceLock<Http> = OnceLock::new();
    H.get_or_init(|| {
        // Mirrors cogzilla-server main.rs: multi-thread runtime, 16 MiB worker stacks.
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .max_blocking_threads(4)
            .thread_stack_size(16 * 1024 * 1024)
            .enable_all()
            .build()
            .unwrap();
        let engine = rt.block_on(async { Arc::new(cogzilla_api::TileEngine::new(64 * 1024 * 1024)) });
        Http { rt, engine }
    })
}
pub fn verbose() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var_os("COGZILLA_FUZZ_VERBOSE").is_some())
}
/// GET `uri` through the real router on a runtime worker thread; returns the status code.
pub fn get(uri: &str) -> u16 {
    let h = http();
    let Ok(req) = hyper::Request::builder().method("GET").uri(uri).header("host", "localhost").body(bytes::Bytes::new()) else {
        return 0;
    };
    let engine = Arc::clone(&h.engine);
    let jh = h.rt.spawn(async move { cogzilla_api::handle_bytes_request(engine, req).await });
    match h.rt.block_on(jh) {
        Ok(resp) => {
            if verbose() {
                let b = resp.body();
                eprintln!("{} {} len={} {:?}", resp.status().as_u16(), uri, b.len(), String::from_utf8_lossy(&b[..b.len().min(160)]));
            }
            resp.status().as_u16()
        }
        Err(e) => {
            eprintln!("TASK PANIC on {uri}: {e}");
            std::process::abort();
        }
    }
}
