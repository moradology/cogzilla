---
title: WASM cancelable render registry ordering and ID reuse
kind: invariant
crates:
  - cogzilla-wasm
paths:
  - crates/cogzilla-wasm/src/lib.rs
  - crates/cogzilla-wasm/src/cancel_registry_tests.rs
enforced_by:
  - crates/cogzilla-wasm/src/cancel_registry_tests.rs::immediate_cancel_same_tick_reuse_and_cancel_biased_select_1664
---

# WASM cancelable render registry ordering and ID reuse

Browser tile schedulers (e.g. MapLibre pan/zoom) cancel in-flight tile renders synchronously and immediately reuse small numeric `request_id`s on the same JS tick (#1664).

## Invariants

1. **Register before returning the future:** `ActiveRenderRegistry::start()` must insert `request_id` into the active map synchronously before returning. Lazy registration on first poll causes same-tick `cancel_render(id)` calls to return `false` and render stale tiles. Live duplicate IDs must return `Err`.
2. **Detach on cancel, guard on drop with `Rc::ptr_eq`:** `cancel()` removes the ID and flags the slot synchronously (a second `cancel()` returns `false`). `CancelGuard::drop` may remove the map entry only if `Rc::ptr_eq` matches, so a stale future dropped after same-tick ID reuse cannot evict the newer render.
3. **Cancellation wins ties:** Poll with cancel-biased `select(cancel_fut, fut)` and re-check `slot.cancelled` after completion so a render cancelled on its final tick always aborts instead of resolving stale pixels.
4. **Use the shared registry for cancelable exports.** Use `start_cancelable` for single futures. Streaming sessions call `register` synchronously, use `CancelGuard::run` during asynchronous setup, and retain the guard until the session closes. Keep `cancel_registry` compiled under `#[cfg(any(test, target_arch = "wasm32"))]` so native tests exercise the exact browser state machine.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-wasm --locked cancel_registry
```
