---
title: cogzilla-lambda
kind: crate
crates:
  - cogzilla-lambda
paths:
  - crates/cogzilla-lambda
---

# `cogzilla-lambda`

A thin AWS Lambda adapter (`lambda_http`) around `cogzilla-api`. It owns API Gateway v1/v2 stage-prefix handling, `x-forwarded-prefix` injection, and body/base64 encoding for responses. It does NOT own routing, tile rendering, caching, or config parsing; those live in `cogzilla-api` (`boot_engine`, `handle_bytes_request`).

## Module map

- `src/main.rs` — binary entrypoint: tracing init, `boot_engine`, `lambda_http::run` loop, request/response translation.
- `src/tests.rs` — unit tests for the stage-prefix and handler logic (`#[cfg(test)]`).

## Key types and entrypoints

- `main` — boots a shared `Arc<TileEngine>` once per cold start, then serves each event.
- `lambda_handler` — maps a `lambda_http::Request` into `handle_bytes_request` and back; picks `Body::Binary` vs `Body::Text` via `is_binary_content_type`.
- `strip_stage_prefix` — removes a leading `/{stage}` from the URI (skips `$default` and empty stages), returning the prefix for URL builders.
- `stage_remainder` — pure helper: matches `/{stage}` exactly or `/{stage}/...`, so `/stageX` is not stripped.
- `Config` / `boot_engine` / `is_binary_content_type` (from `cogzilla-api`) — imported, not defined here.

## Related invariants

- [Crate dependency boundaries and ratchets](../invariants/crate-boundaries.md)

## Verify

```bash
cargo test -p cogzilla-lambda
```
