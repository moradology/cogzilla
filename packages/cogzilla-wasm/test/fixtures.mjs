// Little-endian, untiled GeoTIFF with one strip beyond the speculative header read.
export const payloadOffset = 1024 * 1024;
export function geotiff(width, sample) {
  const height = 16, extent = 20037508.342789244;
  const tags = [
    [256, 4, [width]], [257, 4, [height]], [258, 3, [8]], [259, 3, [1]], [262, 3, [1]],
    [273, 4, [payloadOffset]], [277, 3, [1]], [278, 4, [height]], [279, 4, [width * height]],
    [284, 3, [1]], [33550, 12, [2 * extent / width, 2 * extent / height, 0]],
    [33922, 12, [0, 0, 0, -extent, extent, 0]],
    [34735, 3, [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857]],
  ];
  const buffer = new ArrayBuffer(payloadOffset + width * height);
  const view = new DataView(buffer), bytes = new Uint8Array(buffer);
  bytes.set([73, 73, 42, 0, 8, 0, 0, 0]);
  view.setUint16(8, tags.length, true);
  let cursor = 10 + tags.length * 12 + 4;
  tags.forEach(([tag, type, values], i) => {
    const p = 10 + i * 12, size = {3: 2, 4: 4, 12: 8}[type];
    view.setUint16(p, tag, true); view.setUint16(p + 2, type, true); view.setUint32(p + 4, values.length, true);
    let start = p + 8;
    if (values.length * size > 4) {
      view.setUint32(start, cursor, true); start = cursor; cursor += values.length * size;
    }
    values.forEach((value, j) => view[{3:'setUint16',4:'setUint32',12:'setFloat64'}[type]](start + j * size, value, true));
  });
  bytes.fill(sample, payloadOffset);
  return bytes;
}

function arrayMetadata(shape, chunks, dimensions, type, attributes = {}) {
  return { zarr_format: 3, node_type: 'array', shape,
    chunk_grid: { name: 'regular', configuration: { chunk_shape: chunks } },
    chunk_key_encoding: { name: 'default', configuration: { separator: '/' } },
    dimension_names: dimensions, data_type: type, fill_value: 0, attributes,
    codecs: [{ name: 'bytes', configuration: { endian: 'little' } }] };
}

export function fixtureStore({ numericTime = false, timeLabels } = {}) {
  const assets = new Map(), counts = new Map();
  let n = 2;
  function forecast() {
    const axes = ['init_time', 'latitude', 'longitude'];
    const metadata = {
      latitude: arrayMetadata([4], [4], ['latitude'], 'float64', { standard_name: 'latitude' }),
      longitude: arrayMetadata([4], [4], ['longitude'], 'float64', { standard_name: 'longitude' }),
      init_time: { ...arrayMetadata([n], [n], ['init_time'], 'string'), fill_value: '', codecs: [{ name: 'vlen-utf8' }] },
      temperature_2m: arrayMetadata([n,4,4], [1,4,4], axes, 'float32'),
    };
    if (numericTime) metadata.init_time = arrayMetadata([n], [n], ['init_time'], 'uint64');
    const put = (path, data) => assets.set('/forecast/' + path, new Uint8Array(data));
    put('zarr.json', new TextEncoder().encode(JSON.stringify({ zarr_format: 3, node_type: 'group', attributes: {},
      consolidated_metadata: { kind: 'inline', must_understand: false, metadata } })));
    put('latitude/c/0', new Float64Array([60,20,-20,-60]).buffer);
    put('longitude/c/0', new Float64Array([-120,-40,40,120]).buffer);
    const encoded = Array.from({length: n}, (_, i) => new TextEncoder().encode(
      timeLabels?.[i] ?? ('2026-01-' + String(i + 1).padStart(2, '0') + 'T00:00:00Z')));
    const labels = new Uint8Array(4 + encoded.reduce((sum, text) => sum + 4 + text.length, 0));
    const lengths = new DataView(labels.buffer);
    lengths.setUint32(0, n, true);
    let offset = 4;
    for (const text of encoded) {
      lengths.setUint32(offset, text.length, true);
      labels.set(text, offset + 4);
      offset += 4 + text.length;
    }
    const ints = BigUint64Array.from({length: n}, (_, i) => 9007199254740993n + BigInt(i) * 4n);
    put('init_time/c/0', numericTime ? ints.buffer : labels);
    for (let i = 0; i < n; ++i) put('temperature_2m/c/' + i + '/0/0', new Float32Array(16).fill(40+i*60).buffer);
  }
  forecast();
  for (const [url,width,value] of [['/first',16,37], ['/second',8,193], ['/gated',16,49]]) {
    assets.set(url, geotiff(width, value));
  }
  const gate = Promise.withResolvers(), requested = Promise.withResolvers();
  let payloads = 0;
  return {
    append() { ++n; forecast(); }, counts,
    requested: requested.promise, release: gate.resolve, payloads: () => payloads,
    async fetch(input, init) {
      const request = new Request(input, init), path = new URL(request.url).pathname;
      const bytes = assets.get(path);
      if (!bytes) return new Response(null, { status: 404 });
      const headers = { 'Cache-Control': path.startsWith('/forecast/') ? 'no-store' : 'public, max-age=3600', 'Accept-Ranges': 'bytes', 'ETag': '"' + path + '-' + bytes.length + '"',
        'Content-Length': String(bytes.length), 'Access-Control-Allow-Origin': '*',
        'Access-Control-Expose-Headers': 'Content-Range, Content-Length, ETag, Accept-Ranges' };
      const c = counts.get(path) ?? { requests: 0, ranges: 0 };
      counts.set(path, c); ++c.requests;
      if (request.method === 'HEAD') return new Response(null, { headers });
      const range = request.headers.get('range');
      if (!range) return new Response(bytes, { headers });
      ++c.ranges;
      const [, left, right] = /^bytes=(\d*)-(\d*)$/.exec(range);
      const start = left ? Number(left) : Math.max(0, bytes.length - Number(right));
      const end = Math.min(left && right ? Number(right) : bytes.length - 1, bytes.length - 1);
      if (start > end) return new Response(null, { status: 416, headers });
      if (path === '/gated' && start >= payloadOffset) { ++payloads; requested.resolve(); await gate.promise; }
      headers['Content-Range'] = 'bytes ' + start + '-' + end + '/' + bytes.length;
      headers['Content-Length'] = String(end-start+1);
      return new Response(bytes.subarray(start,end+1), { headers, status: 206 });
    },
  };
}
