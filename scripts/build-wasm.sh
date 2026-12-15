#!/usr/bin/env bash
# Build cogzilla-wasm for a specific WebAssembly feature tier:
#   scalar        - Portable baseline (zero simd128 instructions)
#   simd128       - Modern browser default (+simd128)
#   relaxed-simd  - Opt-in relaxed SIMD (+simd128,+relaxed-simd)
#   threads       - Opt-in SharedArrayBuffer/atomics (+simd128,+atomics,+bulk-memory,+mutable-globals)
#   dual          - Builds pkg/ (simd128) and pkg-scalar/ (scalar) under out-dir
#
# Usage:
#   scripts/build-wasm.sh [simd128|scalar|relaxed-simd|threads|dual] [out-dir]
#
# Single variants default to examples/wasm-demo/pkg. Dual defaults to examples/wasm-demo.
#
# Environment variables:
#   WASM_PROFILE            Cargo profile (default: wasm-release)
#   WASM_SPLIT              Enable wasm-split-cli: auto|1|0 (default: auto)
#   WASM_BROTLI             Emit quality-11 .wasm.br via brotli CLI: 1|0 (default: 1)
#   WASM_SIZE_OPT           Opt-in nightly build-std size optimization: 1|0 (default: 0)
#                           Uses -Z build-std=std,panic_abort,
#                           -Z build-std-features=optimize_for_size, and
#                           RUSTFLAGS="-Zunstable-options -Cpanic=immediate-abort
#                           -Z location-detail=none -Z fmt-debug=none".
#   WASM_NIGHTLY_TOOLCHAIN  Nightly toolchain for WASM_SIZE_OPT=1 (default: nightly)
set -euo pipefail

VARIANT="${1:-simd128}"
OUT_DIR="${2:-}"
PROFILE="${WASM_PROFILE:-wasm-release}"
WASM_SPLIT="${WASM_SPLIT:-auto}"
WASM_BROTLI="${WASM_BROTLI:-1}"
WASM_SIZE_OPT="${WASM_SIZE_OPT:-0}"
WASM_NIGHTLY_TOOLCHAIN="${WASM_NIGHTLY_TOOLCHAIN:-nightly}"

validate_size_opt_toolchain() {
  local sysroot=""
  if command -v rustup >/dev/null 2>&1; then
    # Verify the exact requested toolchain is installed without triggering an implicit download.
    if ! sysroot="$(rustup run "$WASM_NIGHTLY_TOOLCHAIN" rustc --print sysroot 2>/dev/null)"; then
      echo "ERROR: WASM_SIZE_OPT=1 requires a Rust nightly toolchain ('$WASM_NIGHTLY_TOOLCHAIN'), which is not installed." >&2
      echo "Install it with: rustup toolchain install $WASM_NIGHTLY_TOOLCHAIN --component rust-src --target wasm32-unknown-unknown" >&2
      echo "Or omit WASM_SIZE_OPT=1 to build with the default stable toolchain (profile=$PROFILE)." >&2
      exit 1
    fi
  elif ! sysroot="$(rustc "+$WASM_NIGHTLY_TOOLCHAIN" --print sysroot 2>/dev/null)"; then
    echo "ERROR: WASM_SIZE_OPT=1 requires a Rust nightly toolchain ('$WASM_NIGHTLY_TOOLCHAIN'), which is not installed." >&2
    echo "Install it with: rustup toolchain install $WASM_NIGHTLY_TOOLCHAIN --component rust-src --target wasm32-unknown-unknown" >&2
    echo "Or omit WASM_SIZE_OPT=1 to build with the default stable toolchain (profile=$PROFILE)." >&2
    exit 1
  fi
  if [ -z "$sysroot" ] || [ ! -f "$sysroot/lib/rustlib/src/rust/library/std/Cargo.toml" ]; then
    echo "ERROR: WASM_SIZE_OPT=1 requires the 'rust-src' component on toolchain '$WASM_NIGHTLY_TOOLCHAIN' (for -Z build-std)." >&2
    echo "Install it with: rustup component add rust-src --toolchain $WASM_NIGHTLY_TOOLCHAIN" >&2
    exit 1
  fi
  if command -v rustup >/dev/null 2>&1 &&
    ! rustup target list --toolchain "$WASM_NIGHTLY_TOOLCHAIN" --installed 2>/dev/null | grep -qx 'wasm32-unknown-unknown'; then
    echo "ERROR: WASM_SIZE_OPT=1 requires the 'wasm32-unknown-unknown' target on toolchain '$WASM_NIGHTLY_TOOLCHAIN'." >&2
    echo "Install it with: rustup target add wasm32-unknown-unknown --toolchain $WASM_NIGHTLY_TOOLCHAIN" >&2
    exit 1
  fi
}

print_size_summary() {
  local dir="$1"
  echo "==> WASM size summary ($dir):"
  if command -v python3 >/dev/null 2>&1; then
    python3 - "$dir" <<'PY'
import gzip, os, sys
from pathlib import Path

out_dir = Path(sys.argv[1])

def fmt(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MiB ({n:,} B)"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB ({n:,} B)"
    return f"{n:,} B"

for wasm_path in sorted(out_dir.glob("*.wasm")):
    raw = wasm_path.read_bytes()
    raw_len = len(raw)
    gz_len = len(gzip.compress(raw, compresslevel=9, mtime=0))
    br_path = Path(f"{wasm_path}.br")
    if br_path.exists():
        br_len = br_path.stat().st_size
        delta_pct = (100.0 * (br_len - gz_len) / gz_len) if gz_len else 0.0
        br_str = f"brotli -11 {fmt(br_len)} ({delta_pct:+.1f}% vs gzip)"
    else:
        br_str = "brotli -11 n/a"
    print(f"  {wasm_path.name}: raw {fmt(raw_len)} | gzip -9 {fmt(gz_len)} | {br_str}")
PY
  else
    for module in "$dir"/*.wasm; do
      [ -e "$module" ] || continue
      local raw_bytes gz_bytes br_bytes
      raw_bytes="$(wc -c < "$module" | tr -d ' ')"
      gz_bytes="$(gzip -9 -c "$module" | wc -c | tr -d ' ')"
      if [ -f "${module}.br" ]; then
        br_bytes="$(wc -c < "${module}.br" | tr -d ' ')"
        echo "  ${module##*/}: raw ${raw_bytes} B | gzip -9 ${gz_bytes} B | brotli -11 ${br_bytes} B"
      else
        echo "  ${module##*/}: raw ${raw_bytes} B | gzip -9 ${gz_bytes} B | brotli -11 n/a"
      fi
    done
  fi
}

if [ "$WASM_SIZE_OPT" = "1" ]; then
  validate_size_opt_toolchain
fi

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

  local cargo_cmd=(cargo)
  local cargo_extra_args=()
  if [ "$WASM_SIZE_OPT" = "1" ]; then
    cargo_cmd=(cargo "+$WASM_NIGHTLY_TOOLCHAIN")
    cargo_extra_args=(
      -Z build-std=std,panic_abort
      -Z build-std-features=optimize_for_size
    )
    rustflags="${rustflags:+$rustflags }-Zunstable-options -Cpanic=immediate-abort -Z location-detail=none -Z fmt-debug=none"
  fi

  local cargo_features=()
  if [ "$use_split" -eq 1 ]; then
    rustflags="${rustflags:+$rustflags }-C link-arg=--emit-relocs"
    cargo_features=(--features wasm-split)
  fi

  echo "==> Building cogzilla-wasm ($variant, profile=$PROFILE, split=$use_split, size_opt=$WASM_SIZE_OPT) -> $out_dir"
  # In debug builds zlib-rs needs optimization to eliminate its unreachable SIMD paths.
  RUSTFLAGS="$rustflags" "${cargo_cmd[@]}" build \
    --config 'profile.dev.package.zlib-rs.opt-level=1' \
    --target wasm32-unknown-unknown \
    --profile "$PROFILE" \
    --locked \
    ${cargo_extra_args[@]+"${cargo_extra_args[@]}"} \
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
// Synchronously snapshot packed [z, x, y] coordinate Uint32Arrays (<= MAX_BATCH_TILES * 3) on
// batched tile render entrypoints before awaiting dynamic WASM module initialization (#1323).
const MAX_BATCH_COORD_WORDS = 256 * 3;
const isUint32Coords = (a) =>
  ArrayBuffer.isView(a) && Object.prototype.toString.call(a) === '[object Uint32Array]';
const lazy = (name) => {
  const snapshotCoords = name.includes('_tiles_batch_');
  return async (...args) => {
    const safeArgs = snapshotCoords
      ? args.map((a) =>
          isUint32Coords(a) && a.length <= MAX_BATCH_COORD_WORDS ? new Uint32Array(a) : a
        )
      : args;
    const bindings = await (selectedBindings ??= loadBindings().catch((e) => {
      selectedBindings = undefined;
      throw e;
    }));
    await bindings.default();
    return bindings[name](...safeArgs);
  };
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
  sed -n 's/^export class \([a-zA-Z_][a-zA-Z0-9_]*\)[ {].*/\1/p' "$out_dir/cogzilla_wasm.d.ts" |
    while IFS= read -r cls; do
      printf "export type { %s } from './cogzilla_wasm.js';\n" "$cls" >> "$out_dir/cogzilla.d.ts"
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
  if [ "$WASM_BROTLI" != "0" ]; then
    if command -v brotli >/dev/null 2>&1; then
      for module in "$out_dir"/*.wasm; do
        [ -e "$module" ] || continue
        brotli -q 11 -f -o "${module}.br" "$module"
      done
    else
      echo "NOTE: 'brotli' CLI not found; skipping quality-11 .wasm.br pre-compression (set WASM_BROTLI=0 to silence)." >&2
    fi
  fi
  print_size_summary "$out_dir"

  cp LICENSE NOTICE "$out_dir/"
  if [ -f "scripts/generate_third_party_licenses.py" ] && command -v python3 >/dev/null 2>&1; then
    python3 scripts/generate_third_party_licenses.py \
      --package cogzilla-wasm \
      --target wasm32-unknown-unknown \
      ${cargo_features[@]+"${cargo_features[@]}"} \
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
  OUT_DIR="${OUT_DIR:-examples/wasm-demo}"
  build_one simd128 "$OUT_DIR/pkg"
  build_one scalar "$OUT_DIR/pkg-scalar"
else
  build_one "$VARIANT" "${OUT_DIR:-examples/wasm-demo/pkg}"
fi
