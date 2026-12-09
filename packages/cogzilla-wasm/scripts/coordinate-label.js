// The web ABI predating positional selectors accepts an exact coordinate label.
// Read just the requested coordinate chunk when translating an explicit position.
import { CogzillaError } from '../src/index.js';

const scalarTypes = {
  int8: [1, 'getInt8'], uint8: [1, 'getUint8'], int16: [2, 'getInt16'], uint16: [2, 'getUint16'],
  int32: [4, 'getInt32'], uint32: [4, 'getUint32'], int64: [8, 'getBigInt64'], uint64: [8, 'getBigUint64'],
  float32: [4, 'getFloat32'], float64: [8, 'getFloat64'],
};
const v2Types = { i1: 'int8', u1: 'uint8', i2: 'int16', u2: 'uint16', i4: 'int32', u4: 'uint32',
  i8: 'int64', u8: 'uint64', f4: 'float32', f8: 'float64' };
function invalid(message) { throw new CogzillaError('BAD_REQUEST', message); }

async function optionalJson(fetch, url) {
  const response = await fetch(url);
  if (response.status === 404) return undefined;
  if (!response.ok) throw new CogzillaError('IO', 'Could not read ' + url + ' (HTTP ' + response.status + ')');
  return response.json();
}

export async function coordinateLabel(fetch, store, dim, index) {
  const base = store.replace(/\/$/, '');
  const path = base + '/' + dim.split('/').map(encodeURIComponent).join('/');
  const root = await optionalJson(fetch, base + '/zarr.json');
  let meta, attributes, size, key, scalar, endian, codecs;
  if (root) {
    meta = root.consolidated_metadata?.metadata?.[dim] ?? await optionalJson(fetch, path + '/zarr.json');
    if (!meta) invalid('Missing coordinate array ' + dim);
    attributes = meta.attributes;
    size = meta.chunk_grid?.configuration?.chunk_shape?.[0];
    const encoding = meta.chunk_key_encoding;
    const separator = encoding?.configuration?.separator ?? (encoding?.name === 'v2' ? '.' : '/');
    key = (encoding?.name === 'v2' ? '' : 'c' + separator) + Math.floor(index / size);
    scalar = meta.data_type;
    codecs = meta.codecs ?? [];
    endian = codecs.find(c => c.name === 'bytes')?.configuration?.endian;
  } else {
    const consolidated = (await optionalJson(fetch, base + '/.zmetadata'))?.metadata;
    meta = consolidated?.[dim + '/.zarray'] ?? await optionalJson(fetch, path + '/.zarray');
    if (!meta) invalid('Missing coordinate array ' + dim);
    attributes = consolidated?.[dim + '/.zattrs'] ?? await optionalJson(fetch, path + '/.zattrs');
    size = meta.chunks[0];
    scalar = v2Types[meta.dtype.slice(1)];
    endian = meta.dtype[0] === '>' ? 'big' : 'little';
    key = String(Math.floor(index / size));
    codecs = [...(meta.filters ?? []), ...(meta.compressor ? [meta.compressor] : [])].map(c => ({name: c.id}));
  }
  if (meta.shape.length !== 1 || index >= meta.shape[0]) invalid('Index out of range for ' + dim);
  const response = await fetch(path + '/' + key);
  if (!response.ok) throw new CogzillaError('IO', 'Could not read coordinate chunk for ' + dim);
  let stream = response.body;
  for (const {name} of codecs.slice().reverse()) {
    if (name === 'bytes' || name === 'vlen-utf8') continue;
    const format = { gzip: 'gzip', zlib: 'deflate', zstd: 'zstd' }[name];
    if (!format) invalid('Positional coordinate lookup requires support for codec ' + name);
    stream = stream.pipeThrough(new DecompressionStream(format));
  }
  const bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  const view = new DataView(bytes.buffer), pos = index % size;
  if (codecs.some(c => c.name === 'vlen-utf8')) {
    let offset = 4;
    for (let i = 0; i <= pos; ++i) {
      const length = view.getUint32(offset, true);
      offset += 4;
      if (i === pos) return new TextDecoder().decode(bytes.subarray(offset, offset + length));
      offset += length;
    }
  }
  if (!Object.hasOwn(scalarTypes, scalar)) invalid('Unsupported coordinate dtype ' + scalar);
  const [width, getter] = scalarTypes[scalar];
  const value = view[getter](pos * width, endian !== 'big');
  const units = attributes?.units;
  if (typeof units === 'string' && / since /i.test(units)) {
    const parts = /^(seconds?|minutes?|hours?|days?|milliseconds?) since (.+)$/i.exec(units);
    if (!parts || !['standard','gregorian','proleptic_gregorian'].includes(attributes.calendar ?? 'standard')) {
      invalid('Unsupported positional lookup for CF units ' + units);
    }
    let origin = parts[2].trim().replace(' ', 'T');
    if (origin.includes('T') && !/(Z|[+-]\d\d:?\d\d)$/i.test(origin)) origin += 'Z';
    const factor = {second:1000,minute:60000,hour:3600000,day:86400000,millisecond:1}[parts[1].toLowerCase().replace(/s$/, '')];
    return new Date(Date.parse(origin) + Number(value) * factor).toISOString();
  }
  return String(value);
}
