# AGENTS.md

Operational entrypoint for coding agents working in `cogzilla`.

Before editing unfamiliar files, check which invariants and runbooks apply to them:

```bash
python3 scripts/check_wiki.py for <path/to/file> [<more-paths>...]
python3 scripts/check_wiki.py list
```

## Route by Task

| Task | Start here | Verify with |
| :--- | :--- | :--- |
| Understand crate layering or add a dependency | [docs/architecture.md](docs/architecture.md), [docs/engineering/invariants/crate-boundaries.md](docs/engineering/invariants/crate-boundaries.md), [scripts/crate_boundaries.json](scripts/crate_boundaries.json) | `python3 scripts/check_crate_boundaries.py` |
| Work inside a specific crate | `crates/<crate>/README.md` (19 crate READMEs sit beside the code) | `RUST_MIN_STACK=8388608 cargo test -p <crate> --locked` |
| Change HTTP range I/O, coalescing, or `ByteStore` | [range-coalescing.md](docs/engineering/invariants/range-coalescing.md) | `cargo test -p cogzilla-io --locked` |
| Debug cache lookup, freshness, or invalidation | [docs/cache-tiers.md](docs/cache-tiers.md), [cache-generation-and-invalidation.md](docs/engineering/invariants/cache-generation-and-invalidation.md) | `RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --test http_suite scoped_invalidation` |
| Change MosaicJSON / STAC scene selection | [mosaic-selection.md](docs/engineering/invariants/mosaic-selection.md) | `RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --test http_suite mosaic_selection` |
| Work on Zarr fill values, nodata, or `sel=` | [docs/zarr-integration.md](docs/zarr-integration.md), [zarr-fill-value-and-nodata.md](docs/engineering/invariants/zarr-fill-value-and-nodata.md), [zarr-sel-index-and-tie-breaking.md](docs/engineering/invariants/zarr-sel-index-and-tie-breaking.md) | `RUST_MIN_STACK=8388608 cargo test -p cogzilla-zarr --locked` |
| Change CRS/antimeridian or nodata/mask precision | [proj-antimeridian-lon-wrapping.md](docs/engineering/invariants/proj-antimeridian-lon-wrapping.md), [raster-nodata-mask-precision.md](docs/engineering/invariants/raster-nodata-mask-precision.md) | `RUST_MIN_STACK=8388608 cargo test -p cogzilla-proj -p cogzilla-kernel -p cogzilla-raster --locked` |
| Work on `cogzilla-gpu` or HTTP AIMD overload | [gpu-health-and-cpu-fallback.md](docs/engineering/invariants/gpu-health-and-cpu-fallback.md), [http-aimd-admission-control.md](docs/engineering/invariants/http-aimd-admission-control.md) | `RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --test aimd_origin_latency_1212` |
| Work on `cogzilla-wasm` cancellation or coalescing | [wasm-cancelable-render-registry.md](docs/engineering/invariants/wasm-cancelable-render-registry.md), [range-coalescing.md](docs/engineering/invariants/range-coalescing.md) | `RUST_MIN_STACK=8388608 cargo test -p cogzilla-wasm --locked` |
| Investigate TiTiler API parity | [docs/titiler-divergences.md](docs/titiler-divergences.md), [docs/api.md](docs/api.md) | [benchmarks-and-oracles.md](docs/engineering/runbooks/benchmarks-and-oracles.md) |
| Run tests, fixtures, Python bindings, or MSRV | [docs/engineering/runbooks/local-testing-and-fixtures.md](docs/engineering/runbooks/local-testing-and-fixtures.md) | `python3 scripts/check_wiki.py` |
| Run benchmarks, differential oracles, or WASM builds | [docs/engineering/runbooks/benchmarks-and-oracles.md](docs/engineering/runbooks/benchmarks-and-oracles.md) | See runbook |

## High-Signal Gotchas

- **Stack size:** Workspace tests require `RUST_MIN_STACK=8388608` (use `16777216` on ARM64 NEON codec/kernel tests).
- **Fixtures:** Integration tests expect `benches/fixtures/`; generate them once with the `uv run` commands in [local-testing-and-fixtures.md](docs/engineering/runbooks/local-testing-and-fixtures.md).
- **pgSTAC tests:** `/searches` HTTP tests silently skip unless `COGZILLA_TEST_DATABASE_URL` is set.
- **Portable vs. native builds:** [.cargo/config.toml](.cargo/config.toml) sets `-C target-cpu=native` for local benchmarking; pass `RUSTFLAGS=""` when matching CI or building portable binaries.
- **Clippy parity with CI:** Run `cargo clippy --workspace --all-targets --locked -- -D warnings -A clippy::chunks_exact_to_as_chunks`.

## Maintaining Engineering Notes

- Do **not** duplicate [docs/](docs) or crate READMEs—link to them.
- **Organize by concept, not by crate or PR:** Check `python3 scripts/check_wiki.py list` first and add a section to an existing page (e.g., Server vs. WASM in [range-coalescing.md](docs/engineering/invariants/range-coalescing.md)) rather than spawning overlapping pages.
- Add or update a page under `docs/engineering/` **in the same PR** when a change establishes a cross-route invariant, invalidates existing advice, or changes a verification command.
- Every invariant page must declare `paths:` and `enforced_by:` (a real file/test target or explicit `unenforced`).
- Validate before pushing: `python3 scripts/check_wiki.py`.
