import test from 'node:test';
import assert from 'node:assert/strict';
import {
  percentile,
  summarizeTrace,
  runBoundaryCopyExperiment,
  checkJspiSupport,
} from './bench_wasm_worker_sched.mjs';

test('percentile and summarizeTrace compute exact p50/p95/max', () => {
  const vals = [1, 2, 3, 4, 5, 6, 7, 8, 9, 100];
  assert.equal(percentile(vals, 50), 5);
  assert.equal(percentile(vals, 95), 100);
  const s = summarizeTrace(vals);
  assert.equal(s.count, 10);
  assert.equal(s.p50Ms, 5);
  assert.equal(s.p95Ms, 100);
  assert.equal(s.maxMs, 100);
});

test('boundary copy benchmark preserves parity across all span sizes', () => {
  const rows = runBoundaryCopyExperiment();
  assert.equal(rows.length, 4);
  for (const r of rows) {
    assert.equal(r.parity, true);
    assert.ok(r.allocCopyUs >= 0);
    assert.ok(r.reuseCopyUs >= 0);
  }
});

test('checkJspiSupport returns structured runtime audit', () => {
  const info = checkJspiSupport();
  assert.equal(typeof info.webAssemblySuspending, 'boolean');
  assert.equal(typeof info.webAssemblyPromising, 'boolean');
  assert.ok(info.recommendation.length > 20);
});
