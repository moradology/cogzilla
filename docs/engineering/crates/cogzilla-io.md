---
title: cogzilla-io
kind: crate
crates:
  - cogzilla-io
paths:
  - crates/cogzilla-io
---

# `cogzilla-io`

Owns async range-read storage: the `ByteStore` abstraction, HTTP/S3/GCS/Azure/local backends, range coalescing, AIMD upstream limiting, and L1/L2/disk byte and block caching. It does not own TIFF/codec decoding (delegated to `cogzilla-tiff` and `cogzilla-codec`) or HTTP request handling (lives in the server frontends).

## Module map

- `src/byte_store.rs` — `ByteStore` trait, `MemoryByteStore`, `FetchByteStore` (wasm32)
- `src/store.rs`, `src/store/` — `CogStore` / `CogStoreBuilder`, block fetch, header open, URI parsing, registry
- `src/backend.rs` — `CogSource` and reqwest error mapping
- `src/cloud.rs`, `src/s3.rs` — GCS/Azure config and S3 config, credentials, URI parsing
- `src/allowlist.rs` — `UrlAllowlist` (SSRF/prefix checks, redirect enforcement)
- `src/coalescer.rs` — in-flight range merging and cancellation
- `src/range_classify.rs` — conditional-read classification, `ReadDecision`
- `src/cache.rs`, `src/disk_cache.rs`, `src/budget.rs` — singleflight LRU, `DiskBlockCache`, `ByteBudget`
- `src/limiter.rs`, `src/upstream_wait.rs` — AIMD limiter and wait-time tracking
- `src/retry.rs`, `src/sync_map.rs`, `src/fork_safe.rs` — retry backoff, telemetry map, fork safety
- `src/cancellation.rs`, `src/error.rs`, `src/env_parse.rs` — cancel probe, `IoError`, env config
- `src/xml.rs`, `src/test_http.rs` — S3/GCS XML parsing; test HTTP server (`test-util`)

## Key types and entrypoints

- `ByteStore` — target-portable async `get_range` / `get_ranges` trait
- `CogStore::builder()` → `CogStoreBuilder` — native store with allowlist, caches, coalescing
- `CogStore::open_uri` / `get_blocks` — open a COG and fetch decoded blocks
- `OpenedCog` — parsed TIFF IFD index + validators; `block_indices_for_window`
- `coalesce_ranges`, `CoalescedSpan`, `classify_read` — range merging and conditional reads
- `SingleflightBlockCache`, `SingleflightLruCache`, `ByteBudget` — bounded caches
- `DiskBlockCache` — disk tier; call `flush()` on shutdown
- `AimdLimiter`, `OriginLimiterPool` — per-origin admission control
- `UrlAllowlist`, `check_uri_allowed` — SSRF guard

## Related invariants

- [Cooperative CancelProbe checkpoints, lease release, and singleflight isolation](../invariants/cooperative-cancel-probe.md)
- [HTTP range coalescing, EOF truncation, and cancellation (native & WASM)](../invariants/range-coalescing.md)
- [URL allowlist, SSRF boundaries, and remote-to-local child URI blocking](../invariants/io-url-allowlist-and-ssrf.md)
- [Cache generation linearizability and scoped invalidation](../invariants/cache-generation-and-invalidation.md)
- [HTTP AIMD admission measures local work, not origin latency](../invariants/http-aimd-admission-control.md)

## Verify

```bash
cargo test -p cogzilla-io --locked --features test-util
```
