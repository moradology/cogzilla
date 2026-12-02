import assert from 'node:assert/strict';
import test from 'node:test';
import {
  detectWasmFeatures,
  selectWasmPackage,
  supportsRelaxedSimd,
  supportsSimd128,
  supportsThreads,
} from '../../examples/wasm-demo/wasm-features.js';

test('supportsSimd128 returns true on modern V8/Node', () => {
  assert.equal(supportsSimd128(), true);
});

test('supportsRelaxedSimd and supportsThreads return booleans without throwing', () => {
  assert.equal(typeof supportsRelaxedSimd(), 'boolean');
  assert.equal(typeof supportsThreads(), 'boolean');
  const f = detectWasmFeatures();
  assert.equal(f.simd128, true);
  assert.equal(typeof f.relaxedSimd, 'boolean');
  assert.equal(typeof f.threads, 'boolean');
});

test('selectWasmPackage picks simd128 when supported and scalar fallback otherwise', () => {
  const baseUrl = 'https://example.com/demo/worker-pool.js';

  const simdPkg = selectWasmPackage({
    baseUrl,
    features: { simd128: true, relaxedSimd: false, threads: false },
  });
  assert.equal(simdPkg.variant, 'simd128');
  assert.equal(simdPkg.jsUrl, 'https://example.com/demo/pkg/cogzilla_wasm.js');
  assert.equal(simdPkg.wasmUrl, 'https://example.com/demo/pkg/cogzilla_wasm_bg.wasm');

  const scalarPkg = selectWasmPackage({
    baseUrl,
    features: { simd128: false, relaxedSimd: false, threads: false },
  });
  assert.equal(scalarPkg.variant, 'scalar');
  assert.equal(scalarPkg.jsUrl, 'https://example.com/demo/pkg-scalar/cogzilla_wasm.js');
  assert.equal(scalarPkg.wasmUrl, 'https://example.com/demo/pkg-scalar/cogzilla_wasm_bg.wasm');

  const relaxedPkg = selectWasmPackage({
    baseUrl,
    relaxedSimdDir: './pkg-relaxed',
    features: { simd128: true, relaxedSimd: true, threads: false },
  });
  assert.equal(relaxedPkg.variant, 'relaxed-simd');
  assert.equal(relaxedPkg.jsUrl, 'https://example.com/demo/pkg-relaxed/cogzilla_wasm.js');
});
