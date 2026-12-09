import { streamStrip } from './streaming-gpu.js';

const streamControllers = new Map();
let mod = null;
let wasmMemory = null;
let initialized = false;

const nativeFetch = globalThis.fetch.bind(globalThis);
let proxyFetchInstalled = false;
let nextFetchId = 1;
const pendingFetches = new Map();

function createSharedFetchTransport() {
  return async (input, init = {}) => {
    const isReq = typeof Request !== 'undefined' && input instanceof Request;
    const url = isReq ? input.url : String(input);
    const method = (init.method || (isReq ? input.method : 'GET') || 'GET').toUpperCase();
    // Only proxy http(s) GETs through the shared main-thread pool
    if (method !== 'GET' || !/^https?:\/\//i.test(url)) {
      return nativeFetch(input, init);
    }
    const signal = init.signal || (isReq ? input.signal : undefined);
    if (signal?.aborted) {
      throw new DOMException('Aborted', 'AbortError');
    }
    const hdrObj = {};
    const hdrs = new Headers(init.headers ?? (isReq ? input.headers : undefined));
    hdrs.forEach((v, k) => {
      hdrObj[k] = v;
    });
    const rawCache = init.cache !== undefined ? init.cache : (isReq ? input.cache : undefined);
    const cache = rawCache && rawCache !== 'default' ? rawCache : undefined;
    const credentials =
      init.credentials !== undefined ? init.credentials : (isReq ? input.credentials : undefined);
    const mode = init.mode !== undefined ? init.mode : (isReq ? input.mode : undefined);
    const fetchId = nextFetchId++;
    return new Promise((resolve, reject) => {
      const onAbort = () => {
        if (!pendingFetches.has(fetchId)) return;
        pendingFetches.delete(fetchId);
        self.postMessage({ type: 'proxy_fetch_abort', fetchId });
        reject(new DOMException('Aborted', 'AbortError'));
      };
      signal?.addEventListener('abort', onAbort, { once: true });
      pendingFetches.set(fetchId, {
        resolve: (res) => {
          signal?.removeEventListener('abort', onAbort);
          resolve(res);
        },
        reject: (err) => {
          signal?.removeEventListener('abort', onAbort);
          reject(err);
        },
      });
      self.postMessage({
        type: 'proxy_fetch',
        fetchId,
        url,
        method,
        headers: hdrObj,
        ...(cache ? { cache } : {}),
        ...(credentials ? { credentials } : {}),
        ...(mode ? { mode } : {}),
      });
    });
  };
}

function installSharedFetchProxy(wasmMod) {
  if (proxyFetchInstalled) return;
  proxyFetchInstalled = true;
  const proxyFetch = createSharedFetchTransport();
  if (wasmMod && typeof wasmMod.set_fetch === 'function') {
    wasmMod.set_fetch(proxyFetch);
  } else {
    globalThis.fetch = proxyFetch;
  }
}

async function ensureInit(
  jsUrl,
  module,
  blockCacheBytes,
  useSharedFetch,
  compressedRangeCacheBytes,
  zarrLatestTtlMs,
) {
  if (!mod) {
    mod = await import(jsUrl || './pkg/cogzilla_wasm.js');
  }
  if (!initialized) {
    const exports = module
      ? await mod.default({ module_or_path: module })
      : await mod.default();
    wasmMemory = exports?.memory || null;
    if (useSharedFetch) {
      installSharedFetchProxy(mod);
    }
    if (blockCacheBytes > 0 && typeof mod.set_block_cache_bytes === 'function') {
      mod.set_block_cache_bytes(blockCacheBytes);
    }
    if (
      typeof compressedRangeCacheBytes === 'number' &&
      compressedRangeCacheBytes >= 0 &&
      typeof mod.set_compressed_range_cache_bytes === 'function'
    ) {
      mod.set_compressed_range_cache_bytes(compressedRangeCacheBytes);
    }
    if (
      typeof zarrLatestTtlMs === 'number' &&
      Number.isFinite(zarrLatestTtlMs) &&
      zarrLatestTtlMs >= 0 &&
      zarrLatestTtlMs <= 0xffff_ffff &&
      typeof mod.set_zarr_latest_ttl_ms === 'function'
    ) {
      mod.set_zarr_latest_ttl_ms(Math.floor(zarrLatestTtlMs));
    }
    initialized = true;
  }
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (msg && msg.type === 'proxy_fetch_response') {
    const entry = pendingFetches.get(msg.fetchId);
    if (!entry) return;
    pendingFetches.delete(msg.fetchId);
    if (msg.ok) {
      entry.resolve(
        new Response(msg.body, {
          status: msg.status,
          headers: msg.headers,
        }),
      );
    } else {
      const err = new Error(msg.error || 'Proxy fetch failed');
      if (msg.aborted) err.name = 'AbortError';
      entry.reject(err);
    }
    return;
  }

  const { id, op } = msg;
  if (op === 'stream-cancel') {
    streamControllers.get(msg.targetId)?.abort();
    return;
  }
  if (op === 'cancel_render') {
    if (mod && typeof mod.cancel_render === 'function') {
      mod.cancel_render(msg.targetId);
    }
    return;
  }
  try {
    if (op === 'init') {
      await ensureInit(
        msg.jsUrl,
        msg.module,
        msg.blockCacheBytes || 0,
        !!msg.useSharedFetch,
        msg.compressedRangeCacheBytes,
        msg.zarrLatestTtlMs,
      );
      self.postMessage({ id, ok: true, result: null });
      return;
    }

    await ensureInit(msg.jsUrl, null, 0, false);

    switch (op) {
      case 'probe_streaming_plan':
      case 'streaming_tile_ranges':
      case 'project_tile_mesh': {
        const result = await mod[op](...msg.args);
        self.postMessage({ id, ok: true, result }, op === 'project_tile_mesh' ? [result.buffer] : []);
        return;
      }
      case 'stream-tile': {
        const ac = new AbortController();
        streamControllers.set(id, ac);
        try {
          await streamStrip(msg, mod, ac.signal, batch => {
            self.postMessage({ id, ...batch }, [batch.rgba.buffer]);
          }, nativeFetch);
          self.postMessage({ id, ok: true });
        } finally {
          streamControllers.delete(id);
        }
        return;
      }
      case 'open_cog': {
        const meta = await mod.open_cog(msg.url);
        self.postMessage({ id, ok: true, result: meta });
        return;
      }
      case 'open_zarr': {
        const meta = await mod.open_zarr(msg.url, msg.variable || '', msg.selJson || '[]');
        self.postMessage({ id, ok: true, result: meta });
        return;
      }
      case 'register_local_cog': {
        const bytes = msg.bytes instanceof Uint8Array ? msg.bytes : new Uint8Array(msg.bytes);
        mod.register_local_cog(msg.vurl, bytes);
        self.postMessage({ id, ok: true, result: null });
        return;
      }
      case 'register_local_file': {
        mod.register_local_file(msg.vurl, msg.file);
        self.postMessage({ id, ok: true, result: null });
        return;
      }
      case 'compile_options': {
        const handle = msg.kind === 'zarr'
          ? mod.compile_zarr_options(msg.optsJson)
          : mod.compile_render_options(msg.optsJson);
        self.postMessage({ id, ok: true, result: handle });
        return;
      }
      case 'drop_options': {
        if (msg.kind === 'zarr') mod.drop_zarr_options(msg.handle);
        else mod.drop_render_options(msg.handle);
        self.postMessage({ id, ok: true, result: null });
        return;
      }
      case 'render_tile': {
        const u8 = msg.kind === 'zarr'
          ? (typeof mod.render_zarr_tile_with_handle_cancelable === 'function'
            ? await mod.render_zarr_tile_with_handle_cancelable(id, msg.url, msg.z, msg.x, msg.y, msg.handle)
            : await mod.render_zarr_tile_with_handle(msg.url, msg.z, msg.x, msg.y, msg.handle))
          : (typeof mod.render_tile_with_handle_cancelable === 'function'
            ? await mod.render_tile_with_handle_cancelable(id, msg.url, msg.z, msg.x, msg.y, msg.handle)
            : await mod.render_tile_with_handle(msg.url, msg.z, msg.x, msg.y, msg.handle));
        const buf = u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength
          ? u8.buffer
          : u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
        self.postMessage({ id, ok: true, result: buf }, [buf]);
        return;
      }
      case 'render_tile_rgba':
      case 'render_tile_bitmap': {
        const u8 = msg.kind === 'zarr'
          ? (typeof mod.render_zarr_tile_rgba_with_handle_cancelable === 'function'
            ? await mod.render_zarr_tile_rgba_with_handle_cancelable(id, msg.url, msg.z, msg.x, msg.y, msg.handle)
            : await mod.render_zarr_tile_rgba_with_handle(msg.url, msg.z, msg.x, msg.y, msg.handle))
          : (typeof mod.render_tile_rgba_with_handle_cancelable === 'function'
            ? await mod.render_tile_rgba_with_handle_cancelable(id, msg.url, msg.z, msg.x, msg.y, msg.handle)
            : await mod.render_tile_rgba_with_handle(msg.url, msg.z, msg.x, msg.y, msg.handle));
        const dim = Math.round(Math.sqrt(u8.byteLength / 4));
        if (
          op === 'render_tile_bitmap' &&
          typeof createImageBitmap === 'function' &&
          typeof ImageData === 'function' &&
          dim * dim * 4 === u8.byteLength
        ) {
          const clamped = new Uint8ClampedArray(u8.buffer, u8.byteOffset, u8.byteLength);
          const bitmap = await createImageBitmap(new ImageData(clamped, dim, dim));
          self.postMessage({ id, ok: true, result: bitmap }, [bitmap]);
          return;
        }
        const buf = u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength
          ? u8.buffer
          : u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
        self.postMessage({ id, ok: true, result: { buffer: buf, width: dim, height: dim } }, [buf]);
        return;
      }
      case 'render_tile_strip_bitmap': {
        const u8 = await mod.render_tile_strip_rgba_with_handle_cancelable(
          id,
          msg.url,
          msg.z,
          msg.minX,
          msg.maxX,
          msg.y,
          msg.handle,
        );
        const stripTiles = msg.maxX - msg.minX + 1;
        const stripW = stripTiles * 256;
        const clamped = new Uint8ClampedArray(u8.buffer, u8.byteOffset, u8.byteLength);
        const imgData = new ImageData(clamped, stripW, 256);
        const xs = msg.xs;
        const bitmaps = await Promise.all(
          xs.map((x) => createImageBitmap(imgData, (x - msg.minX) * 256, 0, 256, 256)),
        );
        self.postMessage({ id, ok: true, result: { xs, bitmaps } }, bitmaps);
        return;
      }
      case 'render_tile_strip_rgba': {
        const u8 = await mod.render_tile_strip_rgba_with_handle_cancelable(
          id,
          msg.url,
          msg.z,
          msg.minX,
          msg.maxX,
          msg.y,
          msg.handle,
        );
        const stripW = (msg.maxX - msg.minX + 1) * 256;
        const buf = u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength
          ? u8.buffer
          : u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
        self.postMessage({ id, ok: true, result: { buffer: buf, width: stripW, height: 256 } }, [buf]);
        return;
      }
      case 'render_tile_f32': {
        const u8 = await mod.render_tile_f32_with_handle_cancelable(
          id,
          msg.url,
          msg.z,
          msg.x,
          msg.y,
          msg.handle,
        );
        const buf = u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength
          ? u8.buffer
          : u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
        self.postMessage({ id, ok: true, result: buf }, [buf]);
        return;
      }
      case 'export_cog': {
        const onProgress = (stage, fraction) => {
          self.postMessage({ id, type: 'progress', stage, fraction });
        };
        const u8 =
          typeof mod.export_cog_cancelable === 'function'
            ? await mod.export_cog_cancelable(id, msg.url, msg.requestJson || '{}', onProgress)
            : await mod.export_cog(msg.url, msg.requestJson || '{}');
        const buf = u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength
          ? u8.buffer
          : u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
        self.postMessage({ id, ok: true, result: buf }, [buf]);
        return;
      }
      case 'encode_cog': {
        const dataU8 = msg.data instanceof Uint8Array ? msg.data : new Uint8Array(msg.data);
        const maskU8 = msg.mask == null
          ? undefined
          : (msg.mask instanceof Uint8Array ? msg.mask : new Uint8Array(msg.mask));
        const u8 = await mod.encode_cog(dataU8, maskU8, msg.specJson);
        const buf = u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength
          ? u8.buffer
          : u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
        self.postMessage({ id, ok: true, result: buf }, [buf]);
        return;
      }
      case 'render_terrain_tile': {
        const u8 = await mod.render_terrain_tile(
          msg.url,
          msg.z,
          msg.x,
          msg.y,
          msg.optsJson || '{}',
        );
        const buf = u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength
          ? u8.buffer
          : u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
        self.postMessage({ id, ok: true, result: buf }, [buf]);
        return;
      }
      case 'compute_viewshed_cog': {
        const u8 = await mod.compute_viewshed_cog(msg.url, msg.optsJson || '{}');
        const buf = u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength
          ? u8.buffer
          : u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
        self.postMessage({ id, ok: true, result: buf }, [buf]);
        return;
      }
      case 'cache_stats': {
        const s = mod.cache_stats();
        try {
          self.postMessage({
            id,
            ok: true,
            result: {
              tiles_rendered: s.tiles_rendered,
              cache_hits: s.cache_hits,
              cache_misses: s.cache_misses,
              remote_bytes_fetched: s.remote_bytes_fetched,
              compressed_cache_bytes: s.compressed_cache_bytes ?? 0,
              compressed_cache_cap: s.compressed_cache_cap ?? 0,
              compressed_cache_hits: s.compressed_cache_hits ?? 0,
              memory_bytes: wasmMemory ? wasmMemory.buffer.byteLength : 0,
            },
          });
        } finally {
          if (typeof s.free === 'function') s.free();
        }
        return;
      }
      case 'set_zarr_latest_ttl_ms': {
        if (typeof mod.set_zarr_latest_ttl_ms === 'function') {
          mod.set_zarr_latest_ttl_ms(msg.ms);
        }
        self.postMessage({ id, ok: true, result: null });
        return;
      }
      case 'set_range_coalescer': {
        if (typeof mod.set_range_coalescer_config === 'function') {
          mod.set_range_coalescer_config(
            !!msg.enabled,
            msg.windowMs ?? 0,
            msg.maxGapBytes ?? 32 * 1024,
            msg.maxSpanBytes ?? 2 * 1024 * 1024,
          );
        }
        self.postMessage({ id, ok: true, result: null });
        return;
      }
      case 'clear_caches': {
        mod.clear_caches();
        self.postMessage({ id, ok: true, result: null });
        return;
      }
      default:
        throw new Error(`Unknown worker op: ${op}`);
    }
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
      code: err && typeof err === 'object' ? err.code : undefined,
      name: err && typeof err === 'object' ? err.name : undefined,
    });
  }
};
