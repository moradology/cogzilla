---
title: cogzilla-rt
kind: crate
crates:
  - cogzilla-rt
paths:
  - crates/cogzilla-rt
---

# `cogzilla-rt`

Owns low-level runtime and process-boundary primitives shared across Cogzilla crates: `WorkingMemoryBudget` / `WorkingMemoryLease`, `CancelProbe` / `WorkError`, `LocalFileIdentity`, URI/text normalization, async `BoxFuture` helpers, and telemetry hooks (extracted from `cogzilla-raster` in #2621). Does not own raster pixel types, I/O backends, or HTTP routing.

## Module map

- `src/work.rs`, `src/work/` — `WorkingMemoryBudget`, `WorkingMemoryLease`, `WorkingMemorySite`, `CancelProbe`, `WorkError`
- `src/uri.rs`, `src/uri/` — URI parsing, normalization, and scheme helpers
- `src/text.rs`, `src/text/` — percent-encoding, XML escaping, path normalization
- `src/fs_identity.rs`, `src/fs_identity/` — `LocalFileIdentity` for atomic-replacement detection
- `src/future.rs` — target-portable `BoxFuture` type aliases
- `src/telemetry.rs`, `src/telemetry/` — doc-hidden telemetry hooks

## Key types and entrypoints

- `WorkingMemoryBudget`, `WorkingMemoryLease`, `checked_working_bytes` — bounded working-memory reservations and reclaimers
- `CancelProbe`, `WorkError` — cooperative cancellation and `Busy` / `TooLarge` / `Cancelled` errors
- `LocalFileIdentity` — inode/mtime identity for local file replacement checks

## Related invariants

- [WorkingMemoryBudget leases, reclaimer eviction, and Busy vs. TooLarge accounting](../invariants/working-memory-budget.md)
- [Cooperative CancelProbe checkpoints, lease release, and singleflight isolation](../invariants/cooperative-cancel-probe.md)

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-rt --locked
```
