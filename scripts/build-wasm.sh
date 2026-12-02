#!/usr/bin/env bash
# Build cogzilla-wasm for a specific WebAssembly feature tier:
#   scalar        - Portable baseline (zero simd128 instructions)
#   simd128       - Modern browser default (+simd128)
#   relaxed-simd  - Opt-in relaxed SIMD (+simd128,+relaxed-simd)
#   threads       - Opt-in SharedArrayBuffer/atomics (+simd128,+atomics,+bulk-memory,+mutable-globals)
#   dual          - Builds both examples/wasm-demo/pkg (simd128) and examples/wasm-demo/pkg-scalar (scalar)
#
# Usage:
#   scripts/build-wasm.sh [simd128|scalar|relaxed-simd|threads|dual] [out-dir]
set -euo pipefail

VARIANT="${1:-simd128}"
OUT_DIR="${2:-examples/wasm-demo/pkg}"
PROFILE="${WASM_PROFILE:-wasm-release}"

build_one() {
  local variant="$1"
  local out_dir="$2"
  local rustflags=""
  local wasm_opt_flags="--enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext"

  case "$variant" in
    scalar)
      rustflags=""
      ;;
    simd128)
      rustflags="-C target-feature=+simd128"
      wasm_opt_flags="$wasm_opt_flags --enable-simd"
      ;;
    relaxed-simd)
      rustflags="-C target-feature=+simd128,+relaxed-simd"
      wasm_opt_flags="$wasm_opt_flags --enable-simd --enable-relaxed-simd"
      ;;
    threads)
      rustflags="-C target-feature=+simd128,+atomics,+bulk-memory,+mutable-globals"
      wasm_opt_flags="$wasm_opt_flags --enable-simd --enable-threads"
      ;;
    *)
      echo "Unknown WASM variant: $variant (expected: scalar, simd128, relaxed-simd, threads, dual)" >&2
      exit 1
      ;;
  esac

  echo "==> Building cogzilla-wasm ($variant, profile=$PROFILE) -> $out_dir"
  RUSTFLAGS="$rustflags" cargo build \
    --target wasm32-unknown-unknown \
    --profile "$PROFILE" \
    --locked \
    -p cogzilla-wasm

  local target_dir="${CARGO_TARGET_DIR:-target}"
  local profile_dir="$PROFILE"
  if [ "$PROFILE" = "dev" ]; then profile_dir="debug"; fi
  local wasm_in="$target_dir/wasm32-unknown-unknown/$profile_dir/cogzilla_wasm.wasm"

  mkdir -p "$out_dir"
  wasm-bindgen --target web --out-dir "$out_dir" "$wasm_in"

  local wasm_out="$out_dir/cogzilla_wasm_bg.wasm"
  if command -v wasm-opt >/dev/null 2>&1; then
    # shellcheck disable=SC2086
    wasm-opt -O3 $wasm_opt_flags --strip-debug --strip-producers \
      -o "${wasm_out}.opt" "$wasm_out"
    mv "${wasm_out}.opt" "$wasm_out"
  fi

  cp LICENSE NOTICE "$out_dir/"
  if [ -f "scripts/generate_third_party_licenses.py" ] && command -v python3 >/dev/null 2>&1; then
    python3 scripts/generate_third_party_licenses.py \
      --package cogzilla-wasm \
      --target wasm32-unknown-unknown \
      --output "$out_dir/THIRD-PARTY-LICENSES.txt"
  fi

  if [ -f "benches/wasm/inspect_wasm.py" ] && command -v python3 >/dev/null 2>&1; then
    local inspect_json="${out_dir}/.inspect.json"
    python3 benches/wasm/inspect_wasm.py "$wasm_out" --json "$inspect_json"
    if [ "$variant" = "scalar" ]; then
      python3 - "$inspect_json" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    report = json.load(fh)
simd = report["instructions"]["simd128_ops"]
if simd != 0:
    raise SystemExit(f"ERROR: scalar build emitted {simd} simd128 ops (expected 0)")
print("Verified portable scalar build: 0 simd128 ops.")
PY
    fi
    rm -f "$inspect_json"
  fi
}

if [ "$VARIANT" = "dual" ]; then
  build_one simd128 "examples/wasm-demo/pkg"
  build_one scalar "examples/wasm-demo/pkg-scalar"
else
  build_one "$VARIANT" "$OUT_DIR"
fi
