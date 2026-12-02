/**
 * Lightweight zero-dependency WebAssembly runtime feature detection using
 * `WebAssembly.validate()` on minimal spec-compliant binary probes.
 */

// Minimal valid WASM module containing `v128.const 0` (0xFD 0x0C) + `drop` (0x1A).
const SIMD128_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
  0x01, 0x04, 0x01, 0x60, 0x00, 0x00,             // type section: () -> ()
  0x03, 0x02, 0x01, 0x00,                         // func section: 1 func of type 0
  0x0a, 0x17, 0x01, 0x15, 0x00,                   // code section: 1 body, 21 bytes, 0 locals
  0xfd, 0x0c,                                     // v128.const
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x1a,                                           // drop
  0x0b,                                           // end
]);

// Minimal valid WASM module containing `i8x16.relaxed_swizzle` (0xFD 0x80 0x02).
const RELAXED_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
  0x01, 0x04, 0x01, 0x60, 0x00, 0x00,             // type section: () -> ()
  0x03, 0x02, 0x01, 0x00,                         // func section: 1 func of type 0
  0x0a, 0x2c, 0x01, 0x2a, 0x00,                   // code section: 1 body, 42 bytes, 0 locals
  0xfd, 0x0c,                                     // v128.const
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0xfd, 0x0c,                                     // v128.const
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0xfd, 0x80, 0x02,                               // i8x16.relaxed_swizzle
  0x1a,                                           // drop
  0x0b,                                           // end
]);

// Minimal valid WASM module declaring a shared memory (min=1, max=1, shared=1).
const THREADS_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
  0x05, 0x04, 0x01, 0x03, 0x01, 0x01,             // memory section: 1 shared memory [1, 1]
]);

function validateBytes(bytes) {
  if (typeof WebAssembly === 'undefined' || typeof WebAssembly.validate !== 'function') {
    return false;
  }
  try {
    return WebAssembly.validate(bytes);
  } catch {
    return false;
  }
}

export function supportsSimd128() {
  return validateBytes(SIMD128_PROBE);
}

export function supportsRelaxedSimd() {
  return validateBytes(RELAXED_SIMD_PROBE);
}

export function supportsThreads() {
  if (typeof SharedArrayBuffer === 'undefined') return false;
  if (typeof globalThis !== 'undefined' && globalThis.crossOriginIsolated === false) {
    return false;
  }
  return validateBytes(THREADS_PROBE);
}

export function detectWasmFeatures() {
  return {
    simd128: supportsSimd128(),
    relaxedSimd: supportsRelaxedSimd(),
    threads: supportsThreads(),
  };
}

/**
 * Select the fastest supported `cogzilla-wasm` package directory for the current runtime.
 *
 * Defaults to `./pkg` (SIMD128) when `simd128` is supported and `./pkg-scalar` (portable
 * scalar fallback) otherwise. Optional `relaxedSimdDir` can be provided to opt into a
 * `+simd128,+relaxed-simd` build when supported.
 */
export function selectWasmPackage({
  baseUrl = import.meta.url,
  simdDir = './pkg',
  scalarDir = './pkg-scalar',
  relaxedSimdDir = null,
  features = detectWasmFeatures(),
} = {}) {
  let variant = 'scalar';
  let dir = scalarDir;
  if (relaxedSimdDir && features.relaxedSimd) {
    variant = 'relaxed-simd';
    dir = relaxedSimdDir;
  } else if (features.simd128) {
    variant = 'simd128';
    dir = simdDir;
  }
  const normalized = dir.endsWith('/') ? dir : `${dir}/`;
  return {
    variant,
    jsUrl: new URL(`${normalized}cogzilla_wasm.js`, baseUrl).href,
    wasmUrl: new URL(`${normalized}cogzilla_wasm_bg.wasm`, baseUrl).href,
  };
}
