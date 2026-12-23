import { SharedFetchPool } from './shared-fetch-pool.js';
export { SharedFetchPool };

export class CogzillaError extends Error {
  constructor(code, message, options) {
    super(message, options);
    this.name = 'CogzillaError';
    this.code = code;
  }
}

function bindingError(error) {
  if (error instanceof CogzillaError || error?.name === 'AbortError' || typeof error?.code !== 'string') {
    return error;
  }
  const wrapped = new CogzillaError(error.code, error.message, { cause: 'cause' in error ? error.cause : error });
  if (error.stack !== undefined) wrapped.stack = error.stack;
  return wrapped;
}

function requireValue(ok, message) {
  if (!ok) throw new CogzillaError('BAD_REQUEST', message);
}

function keys(value, allowed, context) {
  requireValue(Object.prototype.toString.call(value) === '[object Object]', context + ' must be an object');
  for (const key of Reflect.ownKeys(value)) {
    requireValue(allowed.includes(key), 'Unknown ' + context + ' property ' + String(key));
  }
}

function nonempty(value, key) {
  requireValue(typeof value === 'string' && value.trim().length > 0, key + ' must be a non-empty string');
}

function abortError() {
  const error = new DOMException('Aborted', 'AbortError');
  Object.defineProperty(error, 'code', { value: 'ABORTED' });
  return error;
}

function checkSignal(signal) {
  if (signal === undefined) return;
  requireValue(typeof signal?.aborted === 'boolean' && typeof signal.addEventListener === 'function' &&
    typeof signal.removeEventListener === 'function', 'Invalid AbortSignal');
  if (signal.aborted) throw abortError();
}

function validateTile(tile, tms) {
  const { z, x, y } = tile ?? {};
  const matrixSet = tms?.trim() ?? 'WebMercatorQuad';
  const geographic = matrixSet === 'WorldCRS84Quad' || matrixSet === 'WGS1984Quad';
  const mercator = matrixSet === 'WebMercatorQuad' || matrixSet === 'WorldMercatorWGS84Quad';
  // Other registered grids have per-level matrix sizes checked by the native TMS.
  const height = (geographic || mercator) && Number.isInteger(z) ? 2 ** z : 2 ** 32;
  const width = geographic ? 2 * height : height;
  if (!Number.isInteger(z) || z < 0 || z > 30 ||
      !Number.isInteger(x) || x < 0 || x >= width ||
      !Number.isInteger(y) || y < 0 || y >= height) {
    throw new CogzillaError('INVALID_TILE', 'Expected integer XYZ coordinates within zoom 0–30');
  }
}

const demNumbers = ['azimuth', 'altitude', 'zFactor', 'blendIntensity', 'ambientSvf', 'penumbraDeg',
  'radiusM', 'interval', 'contourMinz', 'contourMaxz', 'nodataHeight'];
const demIntegers = ['shadowRadius', 'radius', 'contourThickness'];
const demFlags = ['multidirectional', 'castShadows', 'normalize'];
const styleKeys = {
  band: ['band', 'colormap', 'rescale', 'customColormap'],
  rgb: ['bands', 'rescale'],
  expression: ['expression', 'colormap', 'rescale'],
  dem: ['algorithm', ...demNumbers, ...demIntegers, ...demFlags, 'curvatureKind', 'colormap', 'rescale'],
};
const isBand = n => Number.isInteger(n) && n >= 1 && n <= 65535;
const isPair = a => Array.isArray(a) && a.length === 2 && Number.isFinite(a[0]) && Number.isFinite(a[1]);
const snake = key => key.replace(/[A-Z]/g, c => '_' + c.toLowerCase());

function styleOptions(style, zarr) {
  requireValue(style && Object.hasOwn(styleKeys, style.kind), 'Unknown style kind');
  const kind = style.kind;
  keys(style, ['kind', ...styleKeys[kind]], 'style');
  const out = {};
  if (zarr) requireValue(kind === 'band' && style.band === 1, 'Zarr variable styles select band 1');
  if (kind === 'band') {
    requireValue(isBand(style.band), 'band must be a positive 16-bit integer');
    if (!zarr) out.bidx = style.band;
  }
  if (kind === 'rgb') {
    requireValue(Array.isArray(style.bands) && style.bands.length === 3 &&
      Array.from(style.bands).every(isBand), 'RGB requires three one-based bands');
    out.bidx = style.bands;
  }
  if (kind === 'expression' || kind === 'dem') {
    const key = kind === 'expression' ? 'expression' : 'algorithm';
    nonempty(style[key], key);
    out[key] = style[key];
  }
  if (style.colormap !== undefined) {
    nonempty(style.colormap, 'colormap');
    out.colormap_name = style.colormap;
  }
  if (style.customColormap !== undefined) {
    const map = style.customColormap;
    let parsed = map;
    if (typeof map === 'string') {
      try { parsed = JSON.parse(map); }
      catch { throw new CogzillaError('BAD_REQUEST', 'customColormap must contain valid JSON'); }
    }
    const color = c => typeof c === 'string' || (Array.isArray(c) && [3, 4].includes(c.length) &&
      Array.from(c).every(n => Number.isInteger(n) && n >= 0 && n <= 255));
    if (Array.isArray(parsed)) {
      requireValue(Array.from(parsed).every(row => Array.isArray(row) && row.length === 2 &&
        isPair(row[0]) && color(row[1])), 'Invalid customColormap intervals');
    } else {
      requireValue(Object.prototype.toString.call(parsed) === '[object Object]' &&
        Object.values(parsed).every(color), 'Invalid customColormap entries');
    }
    out.custom_colormap = map;
  }
  if (style.rescale !== undefined) {
    if (isPair(style.rescale)) out.rescale = style.rescale;
    else {
      requireValue(kind === 'rgb' && Array.isArray(style.rescale) && style.rescale.length === 3 &&
        Array.from(style.rescale).every(isPair), 'Invalid rescale range');
      out.rescale_rgb = style.rescale;
    }
  }
  if (kind === 'dem') {
    for (const key of [...demNumbers, ...demIntegers, ...demFlags, 'curvatureKind']) {
      const value = style[key];
      if (value === undefined) continue;
      if (demFlags.includes(key)) requireValue(typeof value === 'boolean', key + ' must be boolean');
      else if (key === 'curvatureKind') nonempty(value, key);
      else if (demIntegers.includes(key)) requireValue(Number.isInteger(value) && value >= 0 &&
        value <= (key === 'contourThickness' ? 0xffffffff : 255), 'Invalid ' + key);
      else requireValue(Number.isFinite(value), key + ' must be finite');
      out[snake(key)] = value;
    }
  }
  return out;
}

const renderKeys = ['style', 'tms', 'reproject', 'nodata', 'unscale', 'colorFormula'];
function renderOptions(options, zarr = false, extra = []) {
  keys(options, [...renderKeys, ...extra], 'options');
  const out = options.style === undefined ? {} : styleOptions(options.style, zarr);
  for (const key of ['tms', 'reproject', 'colorFormula']) {
    if (options[key] !== undefined) {
      nonempty(options[key], key);
      requireValue(!(zarr && key === 'colorFormula'), 'colorFormula requires a COG');
      out[snake(key)] = options[key];
    }
  }
  if (options.unscale !== undefined) {
    requireValue(typeof options.unscale === 'boolean', 'unscale must be boolean');
    out.unscale = options.unscale;
  }
  if (options.nodata !== undefined) {
    const n = options.nodata;
    requireValue(Number.isFinite(n) || (typeof n === 'string' && n.trim() &&
      (Number.isFinite(Number(n)) || /^([+-]?inf|nan)$/i.test(n))), 'Invalid nodata');
    out.nodata = n;
  }
  return out;
}

function sourceUrl(url) {
  return globalThis.location?.href ? new URL(url, globalThis.location.href).href : url;
}

function selectors(select) {
  requireValue(Object.prototype.toString.call(select) === '[object Object]', 'select must be an object');
  return Object.entries(select).map(([dim, s]) => {
    requireValue(dim.trim() && !dim.includes('='), 'Invalid dimension name');
    let value;
    switch (s?.by) {
      case 'index':
        keys(s, ['by', 'index'], 'selector');
        requireValue(Number.isSafeInteger(s.index) && s.index >= 0, 'Invalid dimension index');
        value = 'index::' + s.index;
        break;
      case 'label':
      case 'nearest':
        keys(s, ['by', 'label'], 'selector');
        nonempty(s.label, 'label');
        value = (s.by === 'nearest' ? 'nearest::' : 'exact::') + s.label;
        break;
      case 'latest':
      case 'first':
        keys(s, ['by'], 'selector');
        value = s.by;
        break;
      default:
        throw new CogzillaError('BAD_REQUEST', 'Unknown dimension selector');
    }
    return dim + '=' + value;
  });
}

let sessionNumber = 0;
let requestNumber = 0;
const liveIds = new Set();
function allocateRequest() {
  do { requestNumber = (requestNumber + 1) >>> 0; } while (!requestNumber || liveIds.has(requestNumber));
  liveIds.add(requestNumber);
  return requestNumber;
}

export async function createRenderer(options = {}) {
  keys(options, ['wasmUrl', 'module', 'wasmModule', 'fetch', 'blockCacheBytes',
    'compressedRangeCacheBytes', 'zarrLatestTtlMs'], 'renderer options');
  const settings = { blockCacheBytes: 'set_block_cache_bytes',
    compressedRangeCacheBytes: 'set_compressed_range_cache_bytes', zarrLatestTtlMs: 'set_zarr_latest_ttl_ms' };
  for (const key of Object.keys(settings)) {
    const n = options[key];
    requireValue(n === undefined || (Number.isInteger(n) && n >= 0 && n <= 0xffffffff), 'Invalid ' + key);
  }
  // A pool passed as an object also receives source invalidations; a bare function cannot.
  const callerPool = typeof options.fetch?.fetch === 'function' &&
    typeof options.fetch.handleInvalidation === 'function' ? options.fetch : undefined;
  const callerFetch = callerPool ? (input, init) => callerPool.fetch(input, init) : options.fetch;
  requireValue(callerFetch === undefined || typeof callerFetch === 'function', 'Invalid fetch');
  const bindings = options.wasmModule ?? await import('../pkg/cogzilla_wasm.js');
  let wasm = bindings.createSessionBindings?.() ?? bindings;
  const input = options.module ?? options.wasmUrl;
  await wasm.default?.(input === undefined ? undefined : { module_or_path: input });

  for (const [key, setter] of Object.entries(settings)) {
    if (options[key] !== undefined) wasm[setter](options[key]);
  }
  const session = ++sessionNumber;
  let localNumber = 0;
  const locals = new Set();
  const active = new Map();
  const compiled = new Map();
  const maxCompiledOptions = 64;
  const groups = new Map();
  const draining = new Set();
  // A native block-cache waiter may issue its range only after the cancelled
  // reader releases its decode lock. Keep that range joinable for the waiter.
  if (bindings.createSessionBindings) {
    const pool = new SharedFetchPool({ baseFetch: callerFetch });
    wasm.set_fetch(async (input, init) => {
      const request = new Request(input, init);
      // COG headers and Zarr reload probes run directly in the open's poll.
      // Shared native flights run separately and own their subscriber cancellation.
      const open = active.get(wasm?.current_request_id?.())?.controller;
      if (open) return pool.fetch(request, { signal: open.signal });
      const controller = new AbortController();
      let lease;
      const stop = () => controller.abort();
      const detach = () => {
        lease = [...draining].find(group => group.urls.some(url =>
          request.url === url || request.url.startsWith(url + '/')));
        if (lease) lease.done.signal.addEventListener('abort', stop, { once: true });
        else stop();
      };
      if (request.signal.aborted) detach();
      else request.signal.addEventListener('abort', detach, { once: true });
      try { return await pool.fetch(request, { signal: controller.signal }); }
      finally {
        lease?.done.signal.removeEventListener('abort', stop);
        request.signal.removeEventListener('abort', detach);
      }
    });
    // After set_fetch, which clears the hook of the transport it replaces.
    wasm.set_fetch_invalidation?.((scope, url) => {
      callerPool?.handleInvalidation(scope, url);
      pool.handleInvalidation(scope, url);
    });
  } else if (callerFetch) {
    wasm.set_fetch(callerFetch);
    if (callerPool) wasm.set_fetch_invalidation?.((scope, url) => callerPool.handleInvalidation(scope, url));
  }

  function ready() {
    if (!wasm) throw new CogzillaError('DISPOSED', 'Renderer has been disposed');
  }

  function retire(entry) {
    entry.retired = true;
    if (!entry.users) entry.drop();
  }

  async function request(signal, run, group) {
    const id = allocateRequest();
    const controller = group ? undefined : new AbortController();
    let cancel;
    try {
      return await new Promise((resolve, reject) => {
        cancel = () => {
          if (!active.delete(id)) return;
          if (group?.count > 1) draining.add(group);
          try { wasm.cancel_render(id); }
          finally {
            controller?.abort();
            reject(abortError());
          }
        };
        active.set(id, { cancel, controller });
        signal?.addEventListener('abort', cancel, { once: true });
        Promise.resolve(run(id)).then(resolve, reject);
      });
    } catch (error) {
      throw bindingError(error);
    } finally {
      active.delete(id);
      liveIds.delete(id);
      signal?.removeEventListener('abort', cancel);
    }
  }

  async function render(url, tile, opts, signal, zarr) {
    checkSignal(signal);
    let json;
    try { json = JSON.stringify(opts); }
    catch (cause) { throw new CogzillaError('BAD_REQUEST', 'Options must be JSON serializable', { cause }); }
    const prefix = zarr ? 'render_zarr_tile' : 'render_tile';
    const compile = zarr ? wasm.compile_zarr_options : wasm.compile_render_options;
    const method = wasm[prefix + (compile ? '_with_handle_cancelable' : '_cancelable')];
    requireValue(typeof method === 'function', 'Missing cancelable binding for ' + prefix);
    let entry;
    if (compile) {
      const key = prefix + json;
      entry = compiled.get(key);
      if (entry) compiled.delete(key); // Move this entry to the newest end.
      else {
        let handle;
        try { handle = compile.call(wasm, json); }
        catch (error) { throw bindingError(error); }
        const drop = zarr ? wasm.drop_zarr_options : wasm.drop_render_options;
        entry = { handle, drop: drop.bind(wasm, handle), users: 0, retired: false };
      }
      compiled.set(key, entry);
      if (compiled.size > maxCompiledOptions) {
        const oldest = compiled.keys().next().value;
        retire(compiled.get(oldest));
        compiled.delete(oldest);
      }
      ++entry.users;
    }
    const { z, x, y } = tile;
    const groupKey = JSON.stringify([url, z, x, y, opts.extra_urls, opts.tms?.trim() ?? 'WebMercatorQuad', opts.variable, opts.sel]);
    let group = groups.get(groupKey);
    if (!group) {
      group = { count: 0, urls: [url, ...(opts.extra_urls ?? [])], done: new AbortController() };
      groups.set(groupKey, group);
    }
    ++group.count;
    try {
      // Cancellation settles the caller before native work necessarily finishes.
      // Keep its handle alive until the binding has actually returned.
      const bytes = await request(signal, async id => {
        try { return await method.call(wasm, id, url, z, x, y, entry?.handle ?? json); }
        finally { if (entry && --entry.users === 0 && entry.retired) entry.drop(); }
      }, group);
      return Uint8Array.from(bytes instanceof ArrayBuffer ? new Uint8Array(bytes) : bytes).buffer;
    } finally {
      if (--group.count === 0) {
        groups.delete(groupKey);
        draining.delete(group);
        group.done.abort();
      }
    }
  }

  function handle(url, meta, base, defaults, refresh) {
    const bounds = Object.freeze([...meta.bounds]);
    const metadata = Object.freeze({ ...meta, bounds, boundsWgs84: bounds });
    return Object.freeze({ metadata, ...(refresh && { refresh }),
      async renderTile(tile, options = {}) {
        ready();
        const zarr = Boolean(refresh);
        const overrides = renderOptions(options, zarr, ['signal']);
        // A tile style replaces the whole default style, including its band selection.
        const style = options.style === undefined ? defaults.style : {};
        const effective = { ...base, ...defaults.common, ...style, ...overrides };
        validateTile(tile, effective.tms);
        return render(url, tile, effective, options.signal, zarr);
      },
    });
  }

  async function openSources(sources, options, mode) {
    ready();
    const mosaic = mode === 'mosaic';
    keys(options, [...renderKeys, 'signal', ...(mosaic ? ['pixelSelection'] : [])], 'options');
    const { style, pixelSelection, signal, ...common } = options;
    checkSignal(signal);
    const defaults = { common: renderOptions(common), style: structuredClone(renderOptions({ style })) };
    const base = {};
    if (mosaic) {
      base.pixel_selection = pixelSelection === undefined ? 'first' : pixelSelection;
      nonempty(base.pixel_selection, 'pixelSelection');
    }
    requireValue(Array.isArray(sources) && sources.length > 0, 'Expected at least one source');
    const urls = [];
    const registered = [];
    try {
      for (const source of sources) {
        if (typeof source === 'string') { nonempty(source, 'URL'); urls.push(sourceUrl(source)); continue; }
        requireValue(mode === 'cog', 'Expected a URL string');
        const url = 'local://renderer-' + session + '/source-' + (++localNumber) + '.tif';
        if (source instanceof Uint8Array || source instanceof ArrayBuffer) {
          wasm.register_local_cog(url, source instanceof ArrayBuffer ? new Uint8Array(source) : source);
        } else {
          requireValue(typeof Blob !== 'undefined' && source instanceof Blob, 'Unsupported COG source');
          wasm.register_local_file(url, source);
        }
        locals.add(url);
        registered.push(url);
        urls.push(url);
      }
      if (mode !== 'cog') base.extra_urls = urls.slice(1);
      const meta = await request(signal, id => wasm.open_cog(urls[0], id));
      ready();
      return handle(urls[0], meta, base, defaults);
    } catch (error) {
      for (const url of registered) if (locals.delete(url)) wasm.unregister_local(url);
      throw bindingError(error);
    }
  }

  async function openZarr(url, options) {
    ready();
    nonempty(url, 'URL');
    url = sourceUrl(url);
    keys(options, ['variable', 'select', 'signal'], 'Zarr options');
    const { variable } = options;
    nonempty(variable, 'variable');
    const select = options.select === undefined ? {} : options.select;
    const original = JSON.stringify(selectors(select));
    const requested = Object.entries(select).map(([dim, selector]) => [dim, { ...selector }]);
    async function open(reload, signal) {
      ready();
      checkSignal(signal);
      const meta = await request(signal, id => wasm.open_zarr(url, variable, original, reload, id));
      ready();
      const entries = Object.entries(meta.selection);
      const selection = Object.freeze(Object.fromEntries(entries.map(([dim, { index, label }]) => {
        if (!Number.isSafeInteger(index) || index < 0 || typeof label !== 'string') {
          throw new CogzillaError('INTERNAL', 'Invalid resolved selection for ' + dim);
        }
        return [dim, Object.freeze({ index, label })];
      })));
      for (const [dim, selector] of requested) {
        if (!Object.hasOwn(selection, dim) || (selector.by === 'index' && selection[dim].index !== selector.index)) {
          throw new CogzillaError('BAD_REQUEST', 'Could not pin the requested position for ' + dim);
        }
      }
      const sel = entries.map(([dim, value]) => dim + '=index::' + value.index);
      return handle(url, { ...meta, selection }, { variable, sel }, {}, async (options = {}) => {
        keys(options, ['signal'], 'refresh options');
        return open(true, options.signal);
      });
    }
    return open(false, options.signal);
  }

  return Object.freeze({
    openCog: (source, options = {}) => openSources([source], options, 'cog'),
    openBandStack: (urls, options = {}) => openSources(urls, options, 'stack'),
    openMosaic: (urls, options = {}) => openSources(urls, options, 'mosaic'),
    openZarr,
    dispose() {
      if (!wasm) return;
      for (const { cancel } of active.values()) cancel();
      for (const entry of compiled.values()) retire(entry);
      compiled.clear();
      for (const uri of locals) wasm.unregister_local(uri);
      locals.clear();
      wasm = null;
    },
  });
}
