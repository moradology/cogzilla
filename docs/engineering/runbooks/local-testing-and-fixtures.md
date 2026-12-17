---
title: Local testing, fixtures, Python bindings, and MSRV
kind: runbook
paths:
  - .github/workflows/ci.yml
  - benches/generate_fixtures.py
  - benches/generate_landsat_sar_fixtures.py
  - benches/generate_zarr_fixtures.py
  - crates/cogzilla-py
---

# Local testing, fixtures, Python bindings, and MSRV

Commands matching [.github/workflows/ci.yml](../../../.github/workflows/ci.yml) so local runs do not silently skip suites or hit stack overflows.

## 1. Generate synthetic test fixtures (one-time per worktree)

Integration tests expect `benches/fixtures/` to exist:

```bash
uv run --no-project --python 3.12 --with rasterio==1.5.2 --with numpy==2.5.5 benches/generate_fixtures.py
uv run --no-project --python 3.12 --with rasterio==1.5.2 --with numpy==2.5.5 benches/generate_landsat_sar_fixtures.py
uv run --no-project --python 3.12 --with zarr==3.4.2 --with numcodecs==0.17.1 --with numpy==2.5.5 --with rasterio==1.5.2 benches/generate_zarr_fixtures.py
```

## 2. Workspace unit, integration, and doctests

Always set `RUST_MIN_STACK`:

```bash
RUST_MIN_STACK=8388608 cargo test --workspace --lib --bins --tests --locked
RUST_MIN_STACK=8388608 cargo test --workspace --doc --locked
```

- On **ARM64 (NEON)** for `cogzilla-codec` and `cogzilla-kernel`, use `RUST_MIN_STACK=16777216`.
- `/searches` pgSTAC HTTP tests skip themselves unless `COGZILLA_TEST_DATABASE_URL` points to a PostGIS + pgSTAC database.

### Projected zonal geometry

When the input CRS matches an affine raster's projected CRS, preserve the
input edges in that coordinate system. A round trip through WGS84 can turn
a straight grid boundary into a curve that touches adjacent cells. Exercise
both typed and GeoJSON inputs with `cargo test -p cogzilla-zonal --locked
matching_utm_grid`. The HTTP cases in `cargo test -p cogzilla-server --locked
--test http_suite -- sweep11 sweep15 sweep16 audit53` cover the CRS hint,
categorical pixels and expression statistics on the COG and STAC routes.

## 3. Clippy, rustdoc, and feature-matrix checks

```bash
python3 scripts/check_crate_boundaries.py
python3 scripts/check_wiki.py
cargo clippy --workspace --all-targets --locked -- -D warnings -A clippy::chunks_exact_to_as_chunks
cargo clippy -p cogzilla-server --no-default-features --all-targets --locked -- -D warnings -A clippy::chunks_exact_to_as_chunks
cargo clippy -p cogzilla-lambda --all-targets --locked -- -D warnings -A clippy::chunks_exact_to_as_chunks
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked
```

Run the [standalone feature checks](../../../scripts/check_breakout.py) in separate Cargo invocations to prevent feature unification across packages. The script reads the standalone wave from Cargo metadata, checks normal dependency trees without test helpers and runs an independent [consumer](../../../scripts/breakout_consumer.rs) against the checkout. The comparison checkout needs its locked dependencies fetched before the offline consumer run. A successful smoke test covers only the imports and operations used by that program. CI checks the default and Deflate-only WASM builds separately with and without SIMD. The [EPSG job](../../../.github/workflows/epsg-table-check.yml) tests the locked pure-proj package and the Cogzilla adapter. [Regenerate the tables upstream](../../architecture.md#regenerating-the-epsg-tables).

```sh
# Parse the whole workspace with the minimum supported Cargo before building.
cargo +1.88.0 metadata --locked --no-deps --format-version 1 > /dev/null
python3 scripts/check_breakout.py
# Compare a second checkout with the same consumer
python3 scripts/check_breakout.py --consumer-only /path/to/checkout
cargo test -p cogzilla-catalog --lib --locked parquet_fixture::catalog_reads_brotli_pages
```

Pull requests also compile the test targets under each reduced feature set (`feature-matrix` job in [.github/workflows/ci.yml](../../../.github/workflows/ci.yml); `main` runs them). A test that needs an optional feature must be gated on it. The largest set:

```bash
cargo check -p cogzilla-tiler --no-default-features --features full-codecs,expr-vm,vector,writer --tests --locked
```

## 4. Python bindings (`cogzilla-py`)

```bash
.venv/bin/maturin develop --manifest-path crates/cogzilla-py/Cargo.toml --profile ci-release --locked
.venv/bin/pytest -v crates/cogzilla-py/tests
```

## 5. MSRV check (Rust 1.88)

Override [rust-toolchain.toml](../../../rust-toolchain.toml) with `RUSTUP_TOOLCHAIN=1.88.0` when checking publishable crates (see the `msrv` job in [.github/workflows/ci.yml](../../../.github/workflows/ci.yml) for the exact `-p` list).

## 6. Stacked PR workflow

When maintaining stacked PRs, rebase the entire stack cleanly with `git rebase --update-refs origin/main` instead of clicking GitHub's "Update branch" button (which injects merge commits into child branches and creates rebase conflicts once the parent squash-merges). On pull requests, `Docker build` is scoped to packaging/server/lockfile changes (`Dockerfile*`, `.dockerignore`, `crates/cogzilla-server/**`, `Cargo.toml`, `Cargo.lock`) and runs unconditionally on `push` to `main`.
