import { selectWasmPackage } from './wasm-features.js';

/**
 * Persistent Web Worker pool for cogzilla-wasm (no COOP/COEP headers required).
 *
 * - Compiles the `.wasm` binary once on the main thread via `WebAssembly.compileStreaming`
 *   and shares the compiled `WebAssembly.Module` across all workers.
 * - Routes tile requests using spatial 2x2 super-block affinity `(url, z, x >> 1, y >> 1)`
 *   so adjacent 256x256 tiles that share an underlying 512x512 COG block or Zarr chunk hit
 *   the same worker's decoded-block cache instead of re-fetching across workers.
 * - Transfers rendered PNG `ArrayBuffer`s back via zero-copy `Transferable` `postMessage`.
 */

/**
 * Deterministic spatial 2x2 super-block router mapping `(url, z, x >> 1, y >> 1)` to a worker
 * index in `[0, poolSize)`.
 *
 * - All 4 tiles inside a 2x2 super-block share `(bx, by)` and route to the SAME worker so they
 *   hit that worker's decoded COG block / Zarr chunk cache.
 * - Uses a 2D stride `(bx + by * 2 + urlZoomSalt) % poolSize` rather than hashing `(bx, by)`,
 *   eliminating birthday collisions on 4x4 tile viewports (every 2x2 grid of super-blocks hits
 *   all 4 workers with exact 1:1:1:1 balance).
 */
export function pickWorkerIndex(url, z, x, y, poolSize) {
  if (poolSize <= 1) return 0;
  let salt = 2166136261 >>> 0;
  for (let i = 0; i < url.length; i++) {
    salt ^= url.charCodeAt(i);
    salt = Math.imul(salt, 16777619) >>> 0;
  }
  salt ^= (z | 0) & 0xff;
  salt = Math.imul(salt, 16777619) >>> 0;
  const bx = Math.floor(x / 2);
  const by = Math.floor(y / 2);
  const idx = ((bx + by * 2 + (salt >>> 0)) % poolSize + poolSize) % poolSize;
  return idx;
}

export function defaultPoolSize() {
  const cores = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 4;
  return Math.max(1, Math.min(4, cores > 2 ? cores - 1 : cores));
}

async function compileWasmOnce(wasmUrl) {
  if (typeof WebAssembly === 'undefined') return null;
  try {
    if (typeof WebAssembly.compileStreaming === 'function') {
      const resp = await fetch(wasmUrl);
      if (resp.ok) {
        try {
          return await WebAssembly.compileStreaming(resp.clone());
        } catch {
          return await WebAssembly.compile(await resp.arrayBuffer());
        }
      }
    }
    const resp = await fetch(wasmUrl);
    if (!resp.ok) return null;
    return await WebAssembly.compile(await resp.arrayBuffer());
  } catch {
    return null;
  }
}

class WorkerClient {
  constructor(worker) {
    this.worker = worker;
    this.nextId = 1;
    this.pending = new Map();
    worker.onmessage = (event) => {
      const { id, ok, result, error } = event.data;
      const entry = this.pending.get(id);
      if (!entry) return;
      this.pending.delete(id);
      if (ok) entry.resolve(result);
      else entry.reject(new Error(error || 'Worker error'));
    };
    worker.onerror = (event) => {
      const err = new Error(event.message || 'Worker runtime error');
      for (const entry of this.pending.values()) entry.reject(err);
      this.pending.clear();
    };
  }

  call(payload, transfer = []) {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...payload, id }, transfer);
    });
  }

  terminate() {
    this.worker.terminate();
    const err = new Error('Worker terminated');
    for (const entry of this.pending.values()) entry.reject(err);
    this.pending.clear();
  }
}

export class CogzillaWorkerPool {
  constructor(clients) {
    this.clients = clients;
  }

  get size() {
    return this.clients.length;
  }

  static async create({
    size = defaultPoolSize(),
    pkg = selectWasmPackage({ baseUrl: import.meta.url }),
    wasmUrl = pkg.wasmUrl,
    jsUrl = pkg.jsUrl,
  } = {}) {
    const count = Math.max(1, size | 0);
    const compiled = await compileWasmOnce(wasmUrl);
    const workerUrl = new URL('./worker.js', import.meta.url);
    const clients = [];
    for (let i = 0; i < count; i++) {
      const worker = new Worker(workerUrl, { type: 'module' });
      clients.push(new WorkerClient(worker));
    }
    try {
      await Promise.all(clients.map((c) => c.call({ op: 'init', jsUrl, module: compiled })));
    } catch (err) {
      for (const c of clients) c.terminate();
      throw err;
    }
    return new CogzillaWorkerPool(clients);
  }

  async openCog(url) {
    return this.clients[0].call({ op: 'open_cog', url });
  }

  async openZarr(url, variable = '', selJson = '[]') {
    return this.clients[0].call({ op: 'open_zarr', url, variable, selJson });
  }

  async registerLocalCog(vurl, bytes) {
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    await Promise.all(
      this.clients.map((c) => {
        const copy = u8.slice();
        return c.call({ op: 'register_local_cog', vurl, bytes: copy }, [copy.buffer]);
      }),
    );
  }

  /**
   * Register a browser `File`/`Blob` across all workers via zero-copy structured clone so each
   * worker reads only the requested COG byte ranges via `Blob.slice()`.
   */
  async registerLocalFile(vurl, file) {
    await Promise.all(
      this.clients.map((c) => c.call({ op: 'register_local_file', vurl, file })),
    );
  }

  async compileOptions(kind, optsJson) {
    const handles = await Promise.all(
      this.clients.map((c) => c.call({ op: 'compile_options', kind, optsJson })),
    );
    return { kind, handles };
  }

  async dropOptions(poolHandle) {
    if (!poolHandle || !poolHandle.handles) return;
    await Promise.all(
      this.clients.map((c, idx) =>
        c.call({ op: 'drop_options', kind: poolHandle.kind, handle: poolHandle.handles[idx] }).catch(() => {}),
      ),
    );
  }

  async renderTile(url, z, x, y, poolHandle, signal) {
    if (signal && signal.aborted) {
      throw new DOMException('Aborted', 'AbortError');
    }
    const idx = pickWorkerIndex(url, z, x, y, this.clients.length);
    const handle = poolHandle.handles[idx];
    const p = this.clients[idx].call({
      op: 'render_tile',
      kind: poolHandle.kind,
      url,
      z,
      x,
      y,
      handle,
    });
    if (!signal) return p;
    return await new Promise((resolve, reject) => {
      const onAbort = () => reject(new DOMException('Aborted', 'AbortError'));
      signal.addEventListener('abort', onAbort, { once: true });
      p.then(
        (res) => {
          signal.removeEventListener('abort', onAbort);
          resolve(res);
        },
        (err) => {
          signal.removeEventListener('abort', onAbort);
          reject(err);
        },
      );
    });
  }

  async cacheStats() {
    const all = await Promise.all(this.clients.map((c) => c.call({ op: 'cache_stats' })));
    return all.reduce(
      (acc, s) => {
        acc.tiles_rendered += s.tiles_rendered;
        acc.cache_hits += s.cache_hits;
        acc.cache_misses += s.cache_misses;
        acc.remote_bytes_fetched += s.remote_bytes_fetched;
        return acc;
      },
      { tiles_rendered: 0, cache_hits: 0, cache_misses: 0, remote_bytes_fetched: 0 },
    );
  }

  async clearCaches() {
    await Promise.all(this.clients.map((c) => c.call({ op: 'clear_caches' })));
  }

  terminate() {
    for (const c of this.clients) c.terminate();
  }
}

/**
 * Create a persistent Web Worker pool when module Workers are supported, falling back
 * transparently to main-thread WASM execution in restricted environments.
 */
export async function createCogzillaEngine(opts = {}) {
  const pkg = opts.pkg || selectWasmPackage({ baseUrl: import.meta.url });
  if (typeof Worker !== 'undefined') {
    try {
      return await CogzillaWorkerPool.create({ ...opts, pkg });
    } catch (err) {
      console.warn('cogzilla-wasm: Web Worker pool unavailable, falling back to main thread:', err);
    }
  }
  const mod = await import(opts.jsUrl || pkg.jsUrl);
  await mod.default();
  return {
    size: 1,
    openCog: (url) => mod.open_cog(url),
    openZarr: (url, variable = '', selJson = '[]') => mod.open_zarr(url, variable, selJson),
    registerLocalCog: async (vurl, bytes) => {
      mod.register_local_cog(vurl, bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes));
    },
    registerLocalFile: async (vurl, file) => {
      mod.register_local_file(vurl, file);
    },
    compileOptions: async (kind, optsJson) => ({
      kind,
      handles: [
        kind === 'zarr'
          ? mod.compile_zarr_options(optsJson)
          : mod.compile_render_options(optsJson),
      ],
    }),
    dropOptions: async (poolHandle) => {
      if (!poolHandle || !poolHandle.handles) return;
      if (poolHandle.kind === 'zarr') mod.drop_zarr_options(poolHandle.handles[0]);
      else mod.drop_render_options(poolHandle.handles[0]);
    },
    renderTile: async (url, z, x, y, poolHandle) => {
      const u8 = poolHandle.kind === 'zarr'
        ? await mod.render_zarr_tile_with_handle(url, z, x, y, poolHandle.handles[0])
        : await mod.render_tile_with_handle(url, z, x, y, poolHandle.handles[0]);
      return u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength
        ? u8.buffer
        : u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
    },
    cacheStats: async () => {
      const s = mod.cache_stats();
      try {
        return {
          tiles_rendered: s.tiles_rendered,
          cache_hits: s.cache_hits,
          cache_misses: s.cache_misses,
          remote_bytes_fetched: s.remote_bytes_fetched,
        };
      } finally {
        if (typeof s.free === 'function') s.free();
      }
    },
    clearCaches: async () => { mod.clear_caches(); },
    terminate: () => {},
  };
}
