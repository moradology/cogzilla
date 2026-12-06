---
title: WASM range coalescer cancellation and flight abort semantics
kind: invariant
crates:
  - cogzilla-wasm
  - cogzilla-io
paths:
  - crates/cogzilla-wasm/src/coalescer.rs
  - crates/cogzilla-wasm/src/coalescer/tests.rs
enforced_by:
  - crates/cogzilla-wasm/src/coalescer/tests.rs::coalescing_near_u64_max_does_not_wrap_or_panic_1665
  - unenforced
---

# WASM range coalescer cancellation and flight abort semantics

`cogzilla-wasm` batches concurrent tile range requests into merged HTTP fetches while keeping cancellation responsive during rapid map panning. For the core EOF/truncation rules shared with `cogzilla-io`, see [range-coalescing-and-eof.md](range-coalescing-and-eof.md).

> Note: `enforced_by` includes `unenforced` because `SpanFlight` and JS `AbortController` abort behavior are `wasm32`-only and are not yet covered by native `cargo test`.

## Invariants

1. **Abort only when the last live waiter cancels:** `SpanFlight.live_waiters` tracks how many tiles share a merged span. `release_one(cancelled=true)` must call `AbortController.abort()` only when the count hits zero—aborting on the first cancel starves neighbouring viewport tiles sharing that span, while never aborting leaks network fetches for obsolete tiles.
2. **Prune cancelled callers before dispatch:** Callers cancelled during the batch window must be removed before building merged spans so they neither widen a span nor keep an unneeded merge alive; `WaiterState::Cancelled` must never be promoted to `Ready`.
3. **Overflow-safe span merging:** Offsets near `u64::MAX` must not wrap or panic; span merging delegates to `cogzilla_io::coalesce_ranges` (#1665).

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-wasm --locked coalescing
cargo test -p cogzilla-io --locked
```
