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
WASM_SPLIT="${WASM_SPLIT:-auto}"
WASM_BROTLI="${WASM_BROTLI:-1}"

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

  local use_split=0
  if [ "$WASM_SPLIT" = "1" ] || { [ "$WASM_SPLIT" = "auto" ] && command -v wasm-split-cli >/dev/null 2>&1; }; then
    if ! command -v wasm-split-cli >/dev/null 2>&1; then
      echo "ERROR: WASM_SPLIT=1 requested but wasm-split-cli is not installed (cargo install wasm_split_cli_support --version 0.2.5 --features build-binary --locked)" >&2
      exit 1
    fi
    use_split=1
  fi

  local cargo_features=()
  if [ "$use_split" -eq 1 ]; then
    rustflags="${rustflags:+$rustflags }-C link-arg=--emit-relocs"
    cargo_features=(--features wasm-split)
  fi

  echo "==> Building cogzilla-wasm ($variant, profile=$PROFILE, split=$use_split) -> $out_dir"
  # In debug builds zlib-rs needs optimization to eliminate its unreachable SIMD paths.
  RUSTFLAGS="$rustflags" cargo build \
    --config 'profile.dev.package.zlib-rs.opt-level=1' \
    --target wasm32-unknown-unknown \
    --profile "$PROFILE" \
    --locked \
    ${cargo_features[@]+"${cargo_features[@]}"} \
    -p cogzilla-wasm

  local target_dir="${CARGO_TARGET_DIR:-target}"
  local profile_dir="$PROFILE"
  if [ "$PROFILE" = "dev" ]; then profile_dir="debug"; fi
  local wasm_in="$target_dir/wasm32-unknown-unknown/$profile_dir/cogzilla_wasm.wasm"

  mkdir -p "$out_dir"
  rm -f "$out_dir"/__wasm_split.js "$out_dir"/split_*.wasm "$out_dir"/chunk_*.wasm "$out_dir"/*.wasm.br

  if [ "$use_split" -eq 1 ]; then
    local split_dir
    split_dir="$(mktemp -d "${TMPDIR:-/tmp}/cogzilla-wasm-split.XXXXXX")"
    wasm-split-cli --target web --out-name cogzilla_wasm "$wasm_in" "$split_dir"
    wasm-bindgen --keep-lld-exports --target web --out-dir "$out_dir" "$split_dir/cogzilla_wasm.wasm"
    cp "$split_dir/__wasm_split.js" "$out_dir/"
    for chunk in "$split_dir"/*.wasm; do
      [ -e "$chunk" ] || continue
      [ "${chunk##*/}" != "cogzilla_wasm.wasm" ] && cp "$chunk" "$out_dir/"
    done
    rm -rf "$split_dir"
  else
    wasm-bindgen --target web --out-dir "$out_dir" "$wasm_in"
  fi

  # Build the app-facing entry point from the binding signatures. wasm-bindgen
  # shares the in-flight initialization and allows a retry if loading fails.
  if [ "$VARIANT/$variant" = "dual/simd128" ]; then
    cp examples/wasm-demo/wasm-features.js "$out_dir/"
    cat > "$out_dir/cogzilla.js" <<'JS'
import { supportsSimd128 } from './wasm-features.js';

const loadBindings = () => supportsSimd128()
  ? import('./cogzilla_wasm.js')
  : import('../pkg-scalar/cogzilla_wasm.js');
JS
  else
    printf "const loadBindings = () => import('./cogzilla_wasm.js');\n" > "$out_dir/cogzilla.js"
  fi
  cat >> "$out_dir/cogzilla.js" <<'JS'

let selectedBindings;
const lazy = (name) => async (...args) => {
  const bindings = await (selectedBindings ??= loadBindings().catch((e) => {
    selectedBindings = undefined;
    throw e;
  }));
  await bindings.default();
  return bindings[name](...args);
};
JS
  cat > "$out_dir/cogzilla.d.ts" <<'TS'
import type * as bindings from './cogzilla_wasm.js';

type Lazy<F extends (...args: any[]) => unknown> =
  (...args: Parameters<F>) => Promise<Awaited<ReturnType<F>>>;
TS
  sed -n 's/^export function \([a-zA-Z_][a-zA-Z0-9_]*\)(.*/\1/p' "$out_dir/cogzilla_wasm.d.ts" |
    while IFS= read -r name; do
      [ "$name" != initSync ] || continue
      printf "export const %s = lazy('%s');\n" "$name" "$name" >> "$out_dir/cogzilla.js"
      printf 'export const %s: Lazy<typeof bindings.%s>;\n' "$name" "$name" >> "$out_dir/cogzilla.d.ts"
    done

  local wasm_out="$out_dir/cogzilla_wasm_bg.wasm"
  if command -v wasm-opt >/dev/null 2>&1; then
    for module in "$out_dir"/*.wasm; do
      [ -e "$module" ] || continue
      # shellcheck disable=SC2086
      wasm-opt -O3 $wasm_opt_flags --strip-debug --strip-producers \
        -o "${module}.opt" "$module"
      mv "${module}.opt" "$module"
    done
  fi
  if [ "$WASM_BROTLI" != "0" ] && command -v brotli >/dev/null 2>&1; then
    for module in "$out_dir"/*.wasm; do
      [ -e "$module" ] || continue
      brotli -q 11 -f -o "${module}.br" "$module"
    done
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
