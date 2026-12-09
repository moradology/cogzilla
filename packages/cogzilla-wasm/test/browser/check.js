import { createRenderer } from '@cogzilla/wasm';
const tile = { z: 0, x: 0, y: 0 };
const style = { kind: 'band', band: 1, colormap: 'gray', rescale: [0, 255] };
function check(ok, message) { if (!ok) throw new Error(message); }
function png(buffer) {
  check(buffer instanceof ArrayBuffer, 'Expected ArrayBuffer');
  const bytes = new Uint8Array(buffer), header = new DataView(buffer);
  check(bytes.slice(0, 8).join() === '137,80,78,71,13,10,26,10', 'Invalid PNG signature');
  check(header.getUint32(16) === 256 && header.getUint32(20) === 256, 'Invalid PNG dimensions');
  return bytes;
}
function equal(a, b) { return a.length === b.length && a.every((x, i) => x === b[i]); }
async function rejects(promise, code) {
  try { await promise; } catch (error) {
    check(error instanceof Error && error.code === code, 'Unexpected rejection ' + error);
    return;
  }
  throw new Error('Expected rejection ' + code);
}
export async function checkPackage(base, rendererOptions = {}) {
  const renderer = await createRenderer(rendererOptions), other = await createRenderer(rendererOptions);
  const get = path => fetch(base + path).then(r => r.json());
  const openFile = async (r, path) => r.openCog(new File([await (await fetch(base + path)).blob()], 'scene.tif'));
  try {
    const remote = await renderer.openCog(base + '/first');
    const first = await openFile(renderer, '/first'), second = await openFile(renderer, '/second');
    const independent = await openFile(other, '/second');
    check(first.metadata.width === 16 && second.metadata.width === 8, 'Wrong local metadata');
    const firstPng = png(await first.renderTile(tile, {style}));
    check(equal(png(await remote.renderTile(tile, {style})), firstPng), 'Remote/local PNG mismatch');
    const secondPng = png(await second.renderTile(tile, {style}));
    check(!equal(secondPng, firstPng), 'Aliased local sources');
    const before = await get('/control/counts');
    check(before.ranges > 0, 'Missing Range GET');
    for (const bad of [{ ...tile, z: 256 }, { ...tile, x: 2 ** 32 }, { ...tile, z: 0.5 }]) {
      await rejects(remote.renderTile(bad), 'INVALID_TILE');
    }
    await rejects(remote.renderTile(tile, { style: { ...style, colormpa: 'gray' } }), 'BAD_REQUEST');
    check((await get('/control/counts')).requests === before.requests, 'Invalid tile performed I/O');

    const forecast = await renderer.openZarr(base + '/forecast', {
      variable: 'temperature_2m', select: { init_time: { by: 'latest' } },
    });
    const original = png(await forecast.renderTile(tile, { style }));
    await get('/control/append');
    const updated = await forecast.refresh();
    check(forecast.metadata.selection.init_time.label === '2026-01-02T00:00:00Z', 'Wrong initial label');
    check(updated.metadata.selection.init_time.label === '2026-01-03T00:00:00Z', 'Wrong updated label');
    check(updated.metadata.selection.init_time.index === 2 && forecast.metadata.selection.init_time.index === 1, 'Wrong slice');
    check(!equal(original, png(await updated.renderTile(tile, { style }))), 'New view returned old pixels');
    check(equal(original, png(await forecast.renderTile(tile, { style }))), 'Old view changed after append');

    const gated = await renderer.openCog(base + '/gated');
    const ac = new AbortController();
    const canceled = rejects(gated.renderTile(tile, { signal: ac.signal }), 'ABORTED');
    const surviving = gated.renderTile(tile);
    await get('/control/requested');
    ac.abort(); await canceled; await get('/control/release');
    png(await surviving);
    check(await get('/control/payloads') === 1, 'Duplicate shared payload request');

    renderer.dispose();
    await rejects(first.renderTile(tile), 'DISPOSED');
    check(equal(secondPng, png(await independent.renderTile(tile, {style}))), 'Other renderer was disposed');
    png(firstPng.buffer);
  } finally {
    await get('/control/release');
    renderer.dispose(); other.dispose();
  }
}
