---
title: HTTP AIMD admission measures local work, not origin latency
kind: invariant
crates:
  - cogzilla-api
  - cogzilla-server
  - cogzilla-io
paths:
  - crates/cogzilla-api/src/aimd.rs
  - crates/cogzilla-api/src/http/router.rs
  - crates/cogzilla-api/src/pgstac_http/mod.rs
  - crates/cogzilla-io/src/limiter.rs
  - crates/cogzilla-server/tests/aimd_origin_latency_1212.rs
enforced_by:
  - crates/cogzilla-server/tests/aimd_origin_latency_1212.rs::cold_4vcpu_defaults_serve_16_tile_viewport_from_250ms_origin_with_zero_429s
  - crates/cogzilla-server/tests/aimd_origin_latency_1212.rs::tight_16_limit_does_not_shrink_across_multiple_cold_viewports_from_250ms_origin
  - crates/cogzilla-server/tests/aimd_origin_latency_1212.rs::six_cold_viewports_at_once_are_not_shed_on_6_cores
  - crates/cogzilla-api/src/http/pgstac/tests_mod.rs::requests_blocked_on_postgres_are_waiting_not_running_3479
  - crates/cogzilla-api/src/http/pgstac/tests_mod.rs::postgres_wait_is_not_local_work_3479
  - crates/cogzilla-api/src/http/router/tests.rs::compressed_responses_give_one_latency_sample_like_identity_3479
---

# HTTP AIMD admission measures local work, not origin latency

Cogzilla's AIMD overload protection sheds excess load with HTTP `429` when local CPU/GPU work saturates—never merely because S3/GCS/HTTP origins are slow (#1212).

## Invariants

1. **Feedback signal is wall-clock minus upstream wait:** `local_work = rtt - tracker.finish()`. Any route performing remote origin I/O must wire into `UpstreamWaitTracker` (`track_upstream_waits`); otherwise slow origins look like local saturation, shrink the limit, and shed `429`s while CPUs sit idle. Postgres is an origin too: every pgSTAC call made for an admitted request goes through `track_pgstac_wait`, because `cogzilla-pgstac` cannot see the tracker (#3479).
2. **Origin-waiting requests yield active slots up to a bounded room:** Tile and Metadata requests waiting solely on remote I/O may exceed the active class limit up to `EXTRA_WAITING_PER_IDLE_SLOT` per idle slot, shrinking as active local work fills the window. Keep this bounded—never turn it into an unbounded queue.
3. **Three isolated `WorkloadClass` windows (`Metadata`, `Tile`, `Heavy`):** Every new route must be classified explicitly in `classify_path`. Misclassifying a heavy analytics route into `Tile` lets analytics bursts collapse tile concurrency.
4. **Core-count defaults and test serialization:** Concurrency defaults scale with CPU cores (and GPU presence); changing them requires re-checking the cold 16-tile viewport tests. Keep `VIEWPORT_TEST_LOCK` in [aimd_origin_latency_1212.rs](../../../crates/cogzilla-server/tests/aimd_origin_latency_1212.rs) so concurrent tests do not create real CPU saturation on 2-vCPU CI runners.
5. **Unsettled router permits prevent cancellation & HEAD RTT pollution:** The HTTP router acquires permits via `try_acquire_class_unsettled` (`Feedback::None` by default) and calls `permit.record_rtt()` only upon settling a non-error, non-304/204, non-`ignore_rtt` response. Aborted/cancelled requests, consumer-paced streams (NDJSON, Zarr timeseries), and `HEAD` requests on consumer-paced streams release their concurrency slot cleanly with zero RTT sample delta.
6. **Compression holds the slot but is not local work:** Before compressing, the router fixes the sample with `freeze_local_work()`, which also closes the wait tracker. The slot stays held until compression ends (#1691), then `finish_stream()` reports the fixed value, so a compressed response gives the same one sample as an identity one (#3479). A request cancelled while compressing, or answered `406`, gives none.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --locked --test aimd_origin_latency_1212
```
