import assert from 'node:assert/strict';
import test from 'node:test';
import { instrumentWasmMemoryGrow } from './bench_wasm_alloc.mjs';

test('instrumentWasmMemoryGrow counts exact memory.grow opcodes and preserves return value', async () => {
  const sec = (id, bytes) => [id, bytes.length, ...bytes];
  const body = [
    0x00, // 0 local decls
    0x20, 0x00, 0x40, 0x00, // local.get 0; memory.grow 0
    0x20, 0x00, 0x40, 0x00, // local.get 0; memory.grow 0
    0x6a, 0x0b, // i32.add; end
  ];
  const minimalWasm = Uint8Array.from([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...sec(0x01, [0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f]), // (i32) -> (i32)
    ...sec(0x03, [0x01, 0x00]),
    ...sec(0x05, [0x01, 0x00, 0x01]),
    ...sec(0x07, [
      0x02,
      0x06, ...Buffer.from('memory'), 0x02, 0x00,
      0x05, ...Buffer.from('grow2'), 0x00, 0x00,
    ]),
    ...sec(0x0a, [0x01, body.length, ...body]),
  ]);
  assert.equal(WebAssembly.validate(minimalWasm), true);

  const { instrumented, growSitesFound } = instrumentWasmMemoryGrow(minimalWasm);
  assert.equal(growSitesFound, 2);
  assert.equal(WebAssembly.validate(instrumented), true);

  const { instance } = await WebAssembly.instantiate(instrumented);
  const { memory, grow2, __cogzilla_mem_grow_count } = instance.exports;
  assert.equal(__cogzilla_mem_grow_count.value, 0);
  assert.equal(memory.buffer.byteLength, 65536);

  // Grow by 2 pages twice: first returns old=1 (1->3), second returns old=3 (3->5), sum = 4.
  assert.equal(grow2(2), 4);
  assert.equal(__cogzilla_mem_grow_count.value, 2);
  assert.equal(memory.buffer.byteLength, 5 * 65536);
});

test('instrumentWasmMemoryGrow ignores literal 0x40 immediates and throws on unknown opcodes', () => {
  const sec = (id, bytes) => [id, bytes.length, ...bytes];
  // `block (empty=0x40); i32.const 64 (0x41 0xc0 0x00 / 0x40); drop; end; end` -> 0 grow sites.
  const safeBody = [0x00, 0x02, 0x40, 0x41, 0xc0, 0x00, 0x1a, 0x0b, 0x0b];
  const safeWasm = Uint8Array.from([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...sec(0x01, [0x01, 0x60, 0x00, 0x00]),
    ...sec(0x03, [0x01, 0x00]),
    ...sec(0x0a, [0x01, safeBody.length, ...safeBody]),
  ]);
  assert.equal(WebAssembly.validate(safeWasm), true);
  const res = instrumentWasmMemoryGrow(safeWasm);
  assert.equal(res.growSitesFound, 0);
  assert.equal(WebAssembly.validate(res.instrumented), true);

  // Unknown primary opcode `0xff` and unknown `0xfc` sub-opcode `99` must throw explicitly.
  const badPrimaryBody = [0x00, 0xff, 0x0b];
  const badPrimaryWasm = Uint8Array.from([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...sec(0x01, [0x01, 0x60, 0x00, 0x00]),
    ...sec(0x03, [0x01, 0x00]),
    ...sec(0x0a, [0x01, badPrimaryBody.length, ...badPrimaryBody]),
  ]);
  assert.throws(() => instrumentWasmMemoryGrow(badPrimaryWasm), /Unsupported WASM opcode 0xff/);

  const badFcBody = [0x00, 0xfc, 0x63, 0x0b];
  const badFcWasm = Uint8Array.from([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...sec(0x01, [0x01, 0x60, 0x00, 0x00]),
    ...sec(0x03, [0x01, 0x00]),
    ...sec(0x0a, [0x01, badFcBody.length, ...badFcBody]),
  ]);
  assert.throws(() => instrumentWasmMemoryGrow(badFcWasm), /Unsupported WASM 0xfc sub-opcode/);
});
