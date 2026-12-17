#!/usr/bin/env bash
# Fast local verification of cogzilla's canonical feature-gate profiles (#3436).
# Mirrors CI's Pure-Rust Feature Matrix, CPU-only server, and WASM32 checks so
# missing #[cfg(...)] gates or Cargo feature dependencies are caught before push.
set -euo pipefail

run_check() {
  echo "==> $*"
  RUSTFLAGS="${RUSTFLAGS:-} -D warnings" "$@"
}

run_check_tests() {
  echo "==> $*"
  "$@"
}

run_check cargo check -p cogzilla-tiler --no-default-features --locked
run_check cargo check -p cogzilla-tiler --no-default-features --features stac --locked
run_check cargo check -p cogzilla-tiler --no-default-features --features mosaic --locked
run_check cargo check -p cogzilla-tiler --no-default-features --features zonal --locked
run_check cargo check -p cogzilla-tiler --no-default-features --features zones --locked
run_check cargo check -p cogzilla-tiler --no-default-features --features zarr --locked
run_check cargo check -p cogzilla-tiler --no-default-features --features pmtiles --locked
run_check cargo check -p cogzilla-tiler --no-default-features --features mosaic,zonal --locked
run_check cargo check -p cogzilla-tiler --no-default-features --features native-io --locked
run_check_tests cargo check -p cogzilla-tiler --no-default-features --features full-codecs,expr-vm,vector,writer --tests --locked
run_check cargo check -p cogzilla-server --no-default-features --locked

if rustup target list --installed 2>/dev/null | grep -q '^wasm32-unknown-unknown$'; then
  run_check cargo check -p cogzilla-wasm --target wasm32-unknown-unknown --locked
  run_check cargo check -p cogzilla-tiler --target wasm32-unknown-unknown --no-default-features --features mosaic,zonal --locked
else
  echo "==> Skipping wasm32 checks (target wasm32-unknown-unknown not installed)"
fi

echo "OK: all feature-gate profiles compiled cleanly."
