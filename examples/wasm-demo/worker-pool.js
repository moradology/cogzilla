import { selectWasmPackage } from './wasm-features.js';
import { SharedFetchPool } from './shared-fetch-pool.js';
import {
  IndexedDbBackend,
  PersistentRangeCache,
} from './persistent-cache.js';

/**
 * Persistent Web Worker pool for cogzilla-wasm (no COOP/COEP headers required).
 *
 * - Compiles the `.wasm` binary once on the main thread via `WebAssembly.compileStreaming`
 *   and shares the compiled `WebAssembly.Module` across all workers.
 * - Start-on-first-ready-worker (`#1409`): resolves `create()` as soon as worker 0 is ready
 *   while workers `1..N-1` finish instantiating in the background (cutting cold-start ready
 *   time and avoiding duplicate origin fetches across cold workers).
 * - Divides the aggregate decoded-block cache budget (`64 MiB / N`) across workers (`#1409`).
 * - Shares a main-thread `SharedFetchPool` across all workers (`#1385`) to eliminate
 *   cross-worker duplicate origin GETs and support opt-in IndexedDB persistence (`#1403`).
 * - Routes tile requests using spatial 2x2 super-block affinity `(url, z, x >> 1, y >> 1)`
 *   and transfers rendered PNG `ArrayBuffer`s back via zero-copy `Transferable` `postMessage`.
 */

const DEFAULT_AGGREGATE_BLOCK_CACHE_BYTES = 64 * 1024 * 1024;
const DEFAULT_SHARED_FETCH_CACHE_BYTES = 32 * 1024 * 1024;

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
  return (((bx + by * 2 + (salt >>> 0)) % poolSize) + poolSize) % poolSize;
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
  constructor(worker, fetchPool) {
    this.worker = worker;
    this.fetchPool = fetchPool;
    this.ready = false;
    this.draining = false;
    this.syncedEpoch = -1;
    this.nextId = 1;
    this.pending = new Map();
    this.fetchControllers = new Map();

    worker.onmessage = (event) => {
      const msg = event.data;
      if (msg && msg.type === 'proxy_fetch') {
        this._handleProxyFetch(msg);
        return;
      }
      if (msg && msg.type === 'proxy_fetch_abort') {
        const ac = this.fetchControllers.get(msg.fetchId);
        if (ac) {
          this.fetchControllers.delete(msg.fetchId);
          ac.abort();
        }
        return;
      }
      const { id, ok, result, error } = msg;
      const entry = this.pending.get(id);
      if (!entry) return;
      this.pending.delete(id);
      if (ok) entry.resolve(result);
      else entry.reject(new Error(error || 'Worker error'));
    };
    worker.onerror = (event) => {
      this.ready = false;
      const err = new Error(event.message || 'Worker runtime error');
      for (const ac of this.fetchControllers.values()) ac.abort();
      this.fetchControllers.clear();
      for (const entry of this.pending.values()) entry.reject(err);
      this.pending.clear();
    };
  }

  async _handleProxyFetch(msg) {
    const { fetchId, url, method, headers, cache } = msg;
    const ac = new AbortController();
    this.fetchControllers.set(fetchId, ac);
    try {
      const resp = await this.fetchPool.fetch(url, {
        method,
        headers,
        signal: ac.signal,
        ...(cache ? { cache } : {}),
      });
      const body = await resp.arrayBuffer();
      const respHeaders = {};
      resp.headers.forEach((v, k) => {
        respHeaders[k] = v;
      });
      this.fetchControllers.delete(fetchId);
      this.worker.postMessage(
        {
          type: 'proxy_fetch_response',
          fetchId,
          ok: true,
          status: resp.status,
          headers: respHeaders,
          body,
        },
        [body],
      );
    } catch (err) {
      this.fetchControllers.delete(fetchId);
      this.worker.postMessage({
        type: 'proxy_fetch_response',
        fetchId,
        ok: false,
        aborted: err?.name === 'AbortError',
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  get inFlightCount() {
    return this.pending.size;
  }

  call(payload, transfer = []) {
    return this.callWithId(payload, transfer).promise;
  }

  callWithId(payload, transfer = []) {
    const id = this.nextId++;
    const promise = new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...payload, id }, transfer);
    });
    return { id, promise };
  }

  cancelRender(targetId) {
    this.worker.postMessage({ op: 'cancel_render', targetId });
  }

  terminate() {
    for (const ac of this.fetchControllers.values()) ac.abort();
    this.fetchControllers.clear();
    this.worker.terminate();
    const err = new Error('Worker terminated');
    for (const entry of this.pending.values()) entry.reject(err);
    this.pending.clear();
  }
}

export class CogzillaWorkerPool {
  constructor({
    clients,
    workerUrl,
    jsUrl,
    compiled,
    blockCacheBytes,
    fetchPool,
    persistentCache,
  }) {
    this.clients = clients;
    this._workerUrl = workerUrl;
    this._jsUrl = jsUrl;
    this._compiled = compiled;
    this._blockCacheBytes = blockCacheBytes;
    this._fetchPool = fetchPool;
    this._persistentCache = persistentCache;
    this._localSources = new Map(); // vurl -> { kind: 'bytes' | 'file', bytes?, file?, rev }
    this._localRev = 0;
    this._compiledOptions = new Set(); // active poolHandle objects
    this._stateEpoch = 0;
    this._readyPromise = Promise.resolve();
  }

  get size() {
    return this.clients.length;
  }

  get readyCount() {
    return this.clients.filter((c) => c.ready && !c.draining).length;
  }

  /** Resolves once all background workers have finished initializing. */
  whenAllReady() {
    return this._readyPromise;
  }

  _pickReadyIndex(preferredIdx = 0, poolHandle = null) {
    const isUsable = (idx) => {
      const c = this.clients[idx];
      if (!c || !c.ready || c.draining) return false;
      if (poolHandle && poolHandle.handles[idx] == null) return false;
      return true;
    };
    if (isUsable(preferredIdx)) return preferredIdx;
    for (let i = 0; i < this.clients.length; i++) {
      if (isUsable(i)) return i;
    }
    return -1;
  }

  static async create({
    size = defaultPoolSize(),
    pkg = selectWasmPackage({ baseUrl: import.meta.url }),
    wasmUrl = pkg.wasmUrl,
    jsUrl = pkg.jsUrl,
    aggregateCacheBytes = DEFAULT_AGGREGATE_BLOCK_CACHE_BYTES,
    sharedFetch = true,
    sharedFetchCacheBytes = DEFAULT_SHARED_FETCH_CACHE_BYTES,
    persistentCache = false,
    persistentCacheDbName = undefined,
    startOnFirstReady = true,
  } = {}) {
    const count = Math.max(1, size | 0);
    const blockCacheBytes = Math.max(1024 * 1024, Math.floor(aggregateCacheBytes / count));
    const compiled = await compileWasmOnce(wasmUrl);
    const workerUrl = new URL('./worker.js', import.meta.url);

    let persistentCacheInst = null;
    const baseFetch = globalThis.fetch.bind(globalThis);
    if (persistentCache) {
      const backend = new IndexedDbBackend(
        persistentCacheDbName ? { dbName: persistentCacheDbName } : undefined,
      );
      persistentCacheInst = new PersistentRangeCache({ backend });
      await persistentCacheInst.hydrate();
    }

    const fetchPool = sharedFetch
      ? new SharedFetchPool({
          baseFetch,
          maxCacheBytes: sharedFetchCacheBytes,
          persistentCache: persistentCacheInst,
        })
      : null;

    const clients = [];
    for (let i = 0; i < count; i++) {
      const worker = new Worker(workerUrl, { type: 'module' });
      clients.push(new WorkerClient(worker, fetchPool));
    }

    const initMsg = {
      op: 'init',
      jsUrl,
      module: compiled,
      blockCacheBytes,
      useSharedFetch: !!fetchPool,
    };

    const pool = new CogzillaWorkerPool({
      clients,
      workerUrl,
      jsUrl,
      compiled,
      blockCacheBytes,
      fetchPool,
      persistentCache: persistentCacheInst,
    });

    try {
      // Wait for worker 0 first so the first viewport can start immediately (#1409)
      await clients[0].call(initMsg);
      clients[0].syncedEpoch = pool._stateEpoch;
      clients[0].ready = true;
    } catch (err) {
      for (const c of clients) c.terminate();
      throw err;
    }

    const restPromises = clients.slice(1).map(async (c, offset) => {
      const idx = offset + 1;
      await c.call(initMsg);
      await pool._reconcileWorker(c, idx);
      c.ready = true;
    });
    pool._readyPromise = Promise.all(restPromises).then(() => undefined);

    if (!startOnFirstReady) {
      await pool._readyPromise;
    }
    return pool;
  }

  async _reconcileWorker(client, idx) {
    const appliedRevs = new Map();
    while (client.syncedEpoch !== this._stateEpoch) {
      const targetEpoch = this._stateEpoch;
      // Replay latest local source (bytes or File/Blob) for each registered vurl
      for (const [vurl, src] of Array.from(this._localSources.entries())) {
        if (appliedRevs.get(vurl) === src.rev) continue;
        if (src.kind === 'bytes') {
          const copy = src.bytes.slice();
          await client.call({ op: 'register_local_cog', vurl, bytes: copy }, [copy.buffer]);
        } else {
          await client.call({ op: 'register_local_file', vurl, file: src.file });
        }
        appliedRevs.set(vurl, src.rev);
      }
      // Compile any active option handles missing on this worker slot
      for (const poolHandle of Array.from(this._compiledOptions)) {
        if (poolHandle.handles[idx] != null) continue;
        const h = await client.call({
          op: 'compile_options',
          kind: poolHandle.kind,
          optsJson: poolHandle.optsJson,
        });
        if (this._compiledOptions.has(poolHandle)) {
          poolHandle.handles[idx] = h;
        } else {
          client.call({ op: 'drop_options', kind: poolHandle.kind, handle: h }).catch(() => {});
        }
      }
      client.syncedEpoch = targetEpoch;
    }
  }

  async openCog(url) {
    const idx = this._pickReadyIndex(0);
    if (idx < 0) throw new Error('No ready workers available');
    return this.clients[idx].call({ op: 'open_cog', url });
  }

  async openZarr(url, variable = '', selJson = '[]') {
    const idx = this._pickReadyIndex(0);
    if (idx < 0) throw new Error('No ready workers available');
    return this.clients[idx].call({ op: 'open_zarr', url, variable, selJson });
  }

  async registerLocalCog(vurl, bytes) {
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const rev = ++this._localRev;
    this._localSources.set(vurl, { kind: 'bytes', bytes: u8, rev });
    this._stateEpoch += 1;
    await Promise.all(
      this.clients
        .filter((c) => c.ready && !c.draining)
        .map((c) => {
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
    const rev = ++this._localRev;
    this._localSources.set(vurl, { kind: 'file', file, rev });
    this._stateEpoch += 1;
    await Promise.all(
      this.clients
        .filter((c) => c.ready && !c.draining)
        .map((c) => c.call({ op: 'register_local_file', vurl, file })),
    );
  }

  async compileOptions(kind, optsJson) {
    const handles = new Array(this.clients.length).fill(null);
    const poolHandle = { kind, optsJson, handles };
    try {
      await Promise.all(
        this.clients.map(async (c, idx) => {
          if (!c.ready || c.draining) return;
          handles[idx] = await c.call({ op: 'compile_options', kind, optsJson });
        }),
      );
    } catch (err) {
      // Clean up any partial handles created on other workers before rethrowing.
      await Promise.all(
        this.clients.map((c, idx) => {
          const h = handles[idx];
          if (!c.ready || h == null) return Promise.resolve();
          return c.call({ op: 'drop_options', kind, handle: h }).catch(() => {});
        }),
      );
      throw err;
    }
    this._compiledOptions.add(poolHandle);
    this._stateEpoch += 1;
    return poolHandle;
  }

  async dropOptions(poolHandle) {
    if (!poolHandle || !poolHandle.handles) return;
    this._compiledOptions.delete(poolHandle);
    this._stateEpoch += 1;
    await Promise.all(
      this.clients.map((c, idx) => {
        if (!c.ready || poolHandle.handles[idx] == null) return Promise.resolve();
        const h = poolHandle.handles[idx];
        poolHandle.handles[idx] = null;
        return c
          .call({ op: 'drop_options', kind: poolHandle.kind, handle: h })
          .catch(() => {});
      }),
    );
  }

  async _dispatchRender(op, url, z, x, y, poolHandle, signal) {
    if (signal && signal.aborted) {
      throw new DOMException('Aborted', 'AbortError');
    }
    const targetIdx = pickWorkerIndex(url, z, x, y, this.clients.length);
    const idx = this._pickReadyIndex(targetIdx, poolHandle);
    if (idx < 0) {
      throw new Error('No ready workers available for tile render');
    }
    const handle = poolHandle.handles[idx];
    const client = this.clients[idx];
    const { id: reqId, promise: p } = client.callWithId({
      op,
      kind: poolHandle.kind,
      url,
      z,
      x,
      y,
      handle,
    });
    if (!signal) return p;
    return await new Promise((resolve, reject) => {
      const onAbort = () => {
        client.cancelRender(reqId);
        reject(new DOMException('Aborted', 'AbortError'));
      };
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

  /** Render a tile to an encoded PNG `ArrayBuffer` (transferred zero-copy). */
  async renderTile(url, z, x, y, poolHandle, signal) {
    return this._dispatchRender('render_tile', url, z, x, y, poolHandle, signal);
  }

  /**
   * Render a tile directly to a transferable `ImageBitmap` via raw RGBA8 in the worker,
   * bypassing both WASM PNG encoding (zlib/CRC32/Adler32) and browser PNG decoding.
   */
  async renderTileBitmap(url, z, x, y, poolHandle, signal) {
    return this._dispatchRender('render_tile_bitmap', url, z, x, y, poolHandle, signal);
  }

  /**
   * Render a tile directly to raw premultiplied-free RGBA8 `{ buffer, width, height }`
   * (transferred zero-copy), bypassing PNG encoding.
   */
  async renderTileRgba(url, z, x, y, poolHandle, signal) {
    return this._dispatchRender('render_tile_rgba', url, z, x, y, poolHandle, signal);
  }

  /**
   * Recycle any idle worker whose WASM linear memory exceeds `maxWorkerBytes` (`#1409`),
   * reclaiming linear memory that WASM32 cannot shrink in-place.
   */
  async recycleIdleHighWaterWorkers(maxWorkerBytes = 48 * 1024 * 1024) {
    // Never recycle in a size-1 pool so there is always at least one ready worker online.
    if (this.clients.length <= 1) return 0;
    let recycled = 0;
    for (let i = 0; i < this.clients.length; i++) {
      const c = this.clients[i];
      if (!c.ready || c.draining || c.inFlightCount > 0) continue;
      // Keep at least one ready worker online during recycling
      if (this.readyCount <= 1) break;
      c.draining = true;
      const st = await c.call({ op: 'cache_stats' }).catch(() => null);
      if (!st || (st.memory_bytes || 0) <= maxWorkerBytes || c.inFlightCount > 0) {
        // Reconcile any local sources or compiled options registered while this worker was draining
        await this._reconcileWorker(c, i);
        c.draining = false;
        continue;
      }
      c.ready = false;
      c.terminate();
      for (const poolHandle of this._compiledOptions) {
        poolHandle.handles[i] = null;
      }
      const fresh = new WorkerClient(
        new Worker(this._workerUrl, { type: 'module' }),
        this._fetchPool,
      );
      this.clients[i] = fresh;
      await fresh.call({
        op: 'init',
        jsUrl: this._jsUrl,
        module: this._compiled,
        blockCacheBytes: this._blockCacheBytes,
        useSharedFetch: !!this._fetchPool,
      });
      await this._reconcileWorker(fresh, i);
      fresh.ready = true;
      recycled += 1;
    }
    return recycled;
  }

  async cacheStats() {
    const readyClients = this.clients.filter((c) => c.ready && !c.draining);
    const all = await Promise.all(readyClients.map((c) => c.call({ op: 'cache_stats' })));
    return all.reduce(
      (acc, s) => {
        acc.tiles_rendered += s.tiles_rendered;
        acc.cache_hits += s.cache_hits;
        acc.cache_misses += s.cache_misses;
        acc.remote_bytes_fetched += s.remote_bytes_fetched;
        acc.memory_bytes += s.memory_bytes || 0;
        return acc;
      },
      {
        tiles_rendered: 0,
        cache_hits: 0,
        cache_misses: 0,
        remote_bytes_fetched: 0,
        memory_bytes: 0,
      },
    );
  }

  async clearCaches() {
    this._localSources.clear();
    this._compiledOptions.clear();
    this._stateEpoch += 1;
    this._fetchPool?.clearCache();
    await this._fetchPool?.flushPersistentWrites();
    await this._persistentCache?.clear();
    await Promise.all(
      this.clients.filter((c) => c.ready).map((c) => c.call({ op: 'clear_caches' })),
    );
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
          memory_bytes: 0,
        };
      } finally {
        if (typeof s.free === 'function') s.free();
      }
    },
    clearCaches: async () => { mod.clear_caches(); },
    terminate: () => {},
  };
}
