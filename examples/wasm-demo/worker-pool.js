import { selectWasmPackage } from './wasm-features.js';
import { SharedFetchPool, sanitizeCacheMode } from './shared-fetch-pool.js';

/**
 * Persistent Web Worker pool for cogzilla-wasm (no COOP/COEP headers required).
 *
 * - Compiles the `.wasm` binary once on the main thread via `WebAssembly.compileStreaming`
 *   and shares the compiled `WebAssembly.Module` across all workers.
 * - Start-on-first-ready-worker (`#1409`): resolves `create()` as soon as any worker is ready
 *   while remaining workers finish instantiating in the background (cutting cold-start ready
 *   time and avoiding duplicate origin fetches across cold workers).
 * - Divides the aggregate decoded-block cache budget (`64 MiB / N`) across workers (`#1409`).
 * - Shares a main-thread `SharedFetchPool` across all workers (`#1385`) to eliminate
 *   cross-worker duplicate origin GETs and hold compressed HTTP ranges once in JS memory.
 * - Routes tile requests using spatial 2x2 super-block affinity `(url, z, x >> 1, y >> 1)`
 *   and transfers rendered PNG `ArrayBuffer`s back via zero-copy `Transferable` `postMessage`.
 */

const DEFAULT_AGGREGATE_BLOCK_CACHE_BYTES = 64 * 1024 * 1024;
const DEFAULT_SHARED_FETCH_CACHE_BYTES = 32 * 1024 * 1024;
const MAX_ZARR_LATEST_TTL_MS = 0xffff_ffff;
let nextMainThreadRenderId = 1;

/**
 * Validate and normalize `zarrLatestTtlMs` to an integer in `[0, 0xFFFF_FFFF]`.
 * Rejects non-numbers, `NaN`, `Infinity`, negative values, and values exceeding `u32::MAX`
 * so `wasm-bindgen`'s `u32` conversion can never silently wrap.
 */
export function validateZarrLatestTtlMs(ms) {
  if (typeof ms !== 'number' || !Number.isFinite(ms) || ms < 0 || ms > MAX_ZARR_LATEST_TTL_MS) {
    throw new RangeError(
      `zarrLatestTtlMs must be a finite number in [0, ${MAX_ZARR_LATEST_TTL_MS}]`,
    );
  }
  return Math.floor(ms);
}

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
  constructor(worker, fetchPool, onCrash = null) {
    this.worker = worker;
    this.fetchPool = fetchPool;
    this._onCrash = onCrash;
    this.ready = false;
    this.draining = false;
    this._terminated = false;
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
      if (msg?.type === 'row-batch') {
        const entry = this.pending.get(msg.id);
        if (entry?.rowError) return;
        try {
          entry?.onProgress?.(msg);
        } catch (error) {
          this.cancelStream(msg.id);
          // Retain the slot until the worker acknowledges cleanup.
          entry.rowError = error;
        }
        return;
      }
      if (msg && msg.type === 'progress') {
        const entry = this.pending.get(msg.id);
        if (entry && typeof entry.onProgress === 'function') {
          try {
            entry.onProgress({ stage: msg.stage, fraction: msg.fraction });
          } catch {
            // Never let user progress callback break worker messaging
          }
        }
        return;
      }
      const { id, ok, result, error, code, name } = msg;
      const entry = this.pending.get(id);
      if (!entry) return;
      this.pending.delete(id);
      if (entry.rowError) entry.reject(entry.rowError);
      else if (ok) entry.resolve(result);
      else {
        let err;
        if (name === 'AbortError') {
          err = new DOMException(error || 'Aborted', 'AbortError');
        } else {
          err = new Error(error || 'Worker error');
          if (code) err.code = code;
          if (name) err.name = name;
        }
        entry.reject(err);
      }
    };
    worker.onerror = (event) => {
      if (this._terminated) return;
      this._terminated = true;
      this.ready = false;
      this.draining = false;
      for (const ac of this.fetchControllers.values()) ac.abort();
      this.fetchControllers.clear();
      const err = new Error(event?.message || 'Worker runtime error');
      for (const entry of this.pending.values()) entry.reject(err);
      this.pending.clear();
      try {
        this.worker.terminate();
      } catch {
        // Ignore terminate errors on already-crashed workers
      }
      if (this._onCrash) this._onCrash(this, err);
    };
  }

  async _handleProxyFetch(msg) {
    const { fetchId, url, method, headers, cache, credentials, mode } = msg;
    const safeCache = sanitizeCacheMode(cache);
    const ac = new AbortController();
    this.fetchControllers.set(fetchId, ac);
    try {
      const resp = await this.fetchPool.fetch(url, {
        method,
        headers,
        ...(safeCache && safeCache !== 'default' ? { cache: safeCache } : {}),
        ...(credentials ? { credentials } : {}),
        ...(mode ? { mode } : {}),
        signal: ac.signal,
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

  callWithId(payload, transfer = [], onProgress = null) {
    if (this._terminated) {
      return { id: 0, promise: Promise.reject(new Error('Worker terminated')) };
    }
    const id = this.nextId;
    this.nextId += payload.op === 'stream-tile' ? payload.tiles.length : 1;
    const promise = new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, onProgress });
      try {
        this.worker.postMessage({ ...payload, id }, transfer);
      } catch (err) {
        this.pending.delete(id);
        reject(err);
      }
    });
    return { id, promise };
  }

  cancelStream(targetId) {
    if (!this._terminated) this.worker.postMessage({ op: 'stream-cancel', targetId });
  }

  cancelRender(targetId) {
    if (this._terminated) return;
    this.worker.postMessage({ op: 'cancel_render', targetId });
  }

  terminate() {
    this._terminated = true;
    this.ready = false;
    this.draining = false;
    for (const ac of this.fetchControllers.values()) ac.abort();
    this.fetchControllers.clear();
    this.worker.terminate();
    const err = new Error('Worker terminated');
    for (const entry of this.pending.values()) entry.reject(err);
    this.pending.clear();
  }
}

export { WorkerClient };

export const DEFAULT_ADAPTIVE_IO = Object.freeze({
  initialMs: 3,
  extendMs: 2,
  maxDeadlineMs: 12,
  maxGapBytes: 32 * 1024,
  maxSpanBytes: 4 * 1024 * 1024,
  flushItems: 64,
  flushBytes: 64 * 1024 * 1024,
  extendOnSameUrl: true,
  streaming: true,
  targetParallelSpans: 4,
  minParallelSpanBytes: 256 * 1024,
  balanceSpans: true,
  minSplitSpanBytes: 3500 * 1024,
  headerFastPath: true,
  hedgeMs: 1000,
  bodyStallMs: 700,
  bodyMinBytesPerSec: 150 * 1024,
  bodyRelativeRatio: 0.35,
  motionInitialMs: 0,
  motionExtendMs: 0,
  motionMaxDeadlineMs: 0,
});

const FETCH_POOL_COUNTER_KEYS = [
  'cacheHitsExact',
  'cacheHitsSubrange',
  'inFlightDedupHits',
  'inFlightSubrangeHits',
  'originDispatches',
  'prunedBeforeDispatch',
  'abortedOriginFetches',
  'sharedFetchesPreserved',
  'preflightGateWaits',
  'evictions',
  'versionInvalidations',
  'bytesServedFromCache',
  'bytesSavedByDedup',
  'hedgesFired',
  'hedgeWins',
  'streamedEarlyWakeups',
  'abortedPrefixesSalvaged',
];

export class CogzillaWorkerPool {
  constructor({
    clients,
    workerUrl,
    jsUrl,
    compiled,
    blockCacheBytes,
    compressedRangeCacheBytes,
    fetchPool,
    zarrLatestTtlMs = null,
    createClient = null,
  }) {
    this.clients = clients;
    this._streamSlots = 6;
    this._streamWaiters = new Set();
    this._workerUrl = workerUrl;
    this._jsUrl = jsUrl;
    this._compiled = compiled;
    this._blockCacheBytes = blockCacheBytes;
    this._compressedRangeCacheBytes = compressedRangeCacheBytes;
    this._fetchPool = fetchPool;
    this._zarrLatestTtlMs =
      zarrLatestTtlMs != null ? validateZarrLatestTtlMs(zarrLatestTtlMs) : null;
    this._createClient =
      createClient ||
      ((onCrash) =>
        new WorkerClient(
          new Worker(this._workerUrl, { type: 'module' }),
          this._fetchPool,
          onCrash,
        ));
    this._terminated = false;
    this._replacingSlots = new Set();
    this._crashHistory = new Map(); // slotIdx -> { count, windowStart }
    this._stateEpoch = 0;
    this._clearEpoch = 0;
    this._localCogs = new Map(); // vurl -> Uint8Array (non-Blob fallback)
    this._localFiles = new Map(); // vurl -> Blob (zero linear-memory copy)
    this._compiledOptions = new Set(); // active poolHandle objects
    this._readyPromise = Promise.resolve();
    this._compilePending = new WeakMap(); // poolHandle -> Map<client, Promise>
    this._fetchStatsBaseline = this._snapshotFetchPoolCounters();
  }

  get size() {
    return this.clients.length;
  }

  get readyCount() {
    return this.clients.filter((c) => c.ready).length;
  }

  /** Resolves once all background workers have finished initializing. */
  whenAllReady() {
    return this._readyPromise;
  }

  static async create({
    size = defaultPoolSize(),
    pkg = selectWasmPackage({ baseUrl: import.meta.url }),
    wasmUrl = pkg.wasmUrl,
    jsUrl = pkg.jsUrl,
    workerUrl = new URL('./worker.js', import.meta.url),
    aggregateCacheBytes = DEFAULT_AGGREGATE_BLOCK_CACHE_BYTES,
    sharedFetch = true,
    sharedFetchCacheBytes = DEFAULT_SHARED_FETCH_CACHE_BYTES,
    compressedRangeCacheBytes = undefined,
    zarrLatestTtlMs = null,
    startOnFirstReady = true,
    io = 'auto',
  } = {}) {
    const count = Math.max(1, size | 0);
    const blockCacheBytes = Math.max(1024 * 1024, Math.floor(aggregateCacheBytes / count));
    const compiled = await compileWasmOnce(wasmUrl);

    const baseFetch = globalThis.fetch.bind(globalThis);
    const fetchPool = sharedFetch
      ? new SharedFetchPool({ baseFetch, maxCacheBytes: sharedFetchCacheBytes })
      : null;

    if (fetchPool && io !== 'off' && io !== false && io !== null) {
      const adaptiveCfg =
        io === 'auto' || io === true
          ? { ...DEFAULT_ADAPTIVE_IO }
          : { ...DEFAULT_ADAPTIVE_IO, ...io };
      fetchPool.setAdaptiveCoalesce(adaptiveCfg);
    }

    // When SharedFetchPool is active on the main thread, disable the redundant per-worker
    // 16 MiB WASM CompressedRangeCache (saving up to 64 MiB across 4 workers) unless overridden.
    const perWorkerCompressedBytes =
      typeof compressedRangeCacheBytes === 'number'
        ? Math.max(0, compressedRangeCacheBytes)
        : !!fetchPool
          ? 0
          : Math.max(1024 * 1024, Math.floor((16 * 1024 * 1024) / count));

    const clients = [];
    const pool = new CogzillaWorkerPool({
      clients,
      workerUrl,
      jsUrl,
      compiled,
      blockCacheBytes,
      compressedRangeCacheBytes: perWorkerCompressedBytes,
      fetchPool,
      zarrLatestTtlMs,
    });
    if (fetchPool?._adaptiveCoalesce) {
      pool.setRowAffinity(true);
    }

    try {
      for (let i = 0; i < count; i++) {
        clients.push(pool._spawnClient(i));
      }
    } catch (err) {
      pool.terminate();
      throw err;
    }

    const initPromises = clients.map((c, idx) => pool._initAndSyncClient(c, idx));
    pool._readyPromise = Promise.allSettled(initPromises).then(() => undefined);

    if (startOnFirstReady) {
      try {
        // Resolve as soon as ANY worker initializes (no Worker 0 startup SPOF).
        await Promise.any(initPromises);
      } catch (err) {
        pool.terminate();
        throw err instanceof AggregateError ? err.errors[0] : err;
      }
    } else {
      const results = await Promise.allSettled(initPromises);
      if (!pool.clients.some((c) => c.ready && !c._terminated)) {
        pool.terminate();
        const firstErr = results.find((r) => r.status === 'rejected')?.reason;
        throw firstErr || new Error('All workers failed to initialize');
      }
    }
    return pool;
  }

  _initMessage() {
    return {
      op: 'init',
      jsUrl: this._jsUrl,
      module: this._compiled,
      blockCacheBytes: this._blockCacheBytes,
      compressedRangeCacheBytes: this._compressedRangeCacheBytes,
      useSharedFetch: !!this._fetchPool,
      ...(this._zarrLatestTtlMs !== null ? { zarrLatestTtlMs: this._zarrLatestTtlMs } : {}),
    };
  }

  _spawnClient(idx) {
    return this._createClient((deadClient) => {
      void this._handleWorkerCrash(idx, deadClient);
    });
  }

  async _initAndSyncClient(client, idx) {
    try {
      const initMsg = this._initMessage();
      await client.call(initMsg);
      await this._syncWorkerState(client, idx, {
        markReady: true,
        initialZarrLatestTtlMs: initMsg.zarrLatestTtlMs ?? null,
      });
      if (this._fetchPool?._adaptiveCoalesce && !this._terminated && !client._terminated) {
        await client
          .call({
            op: 'set_range_coalescer',
            enabled: false,
            windowMs: 0,
            maxGapBytes: 32 * 1024,
            maxSpanBytes: 2 * 1024 * 1024,
          })
          .catch(() => {});
      }
      if (this._terminated || client._terminated || this.clients[idx] !== client) {
        client.ready = false;
        client.draining = false;
        client.terminate();
        return;
      }
    } catch (err) {
      client.ready = false;
      client.draining = false;
      try {
        client.terminate();
      } catch {
        // Ignore terminate error on failed worker
      }
      throw err;
    }
  }

  async _handleWorkerCrash(idx, deadClient) {
    if (this._terminated || this.clients[idx] !== deadClient) return;
    for (const poolHandle of this._compiledOptions) {
      poolHandle.handles[idx] = null;
    }
    // Only auto-replace workers that have completed initial startup; startup failures are
    // handled directly by `create()` / `whenAllReady()` without spawning untracked workers.
    if (!deadClient._everReady) return;
    if (this._replacingSlots.has(idx)) return;

    // Bound automatic respawns per slot (max 3 crashes per 10 s window) to prevent
    // infinite worker-creation loops on deterministic post-startup crashes.
    const MAX_CRASH_RETRIES = 3;
    const CRASH_WINDOW_MS = 10_000;
    const recordCrash = () => {
      const now = Date.now();
      let hist = this._crashHistory.get(idx);
      if (!hist || now - hist.windowStart > CRASH_WINDOW_MS) {
        hist = { count: 0, windowStart: now };
      }
      hist.count += 1;
      this._crashHistory.set(idx, hist);
      return hist.count;
    };

    const attempt = recordCrash();
    if (attempt > MAX_CRASH_RETRIES) return;

    this._replacingSlots.add(idx);
    try {
      if (attempt > 1) {
        await new Promise((r) => setTimeout(r, 25 * attempt));
        if (this._terminated || this.clients[idx] !== deadClient) return;
      }
      for (const poolHandle of this._compiledOptions) {
        poolHandle.handles[idx] = null;
      }
      const fresh = this._spawnClient(idx);
      this.clients[idx] = fresh;
      await this._initAndSyncClient(fresh, idx);
    } catch {
      // Replacement failed during init/sync: record the replacement failure, clear any partial
      // handles written during replay, and leave the slot cleanly retired.
      recordCrash();
      for (const poolHandle of this._compiledOptions) {
        poolHandle.handles[idx] = null;
      }
    } finally {
      this._replacingSlots.delete(idx);
    }
  }

  _ensureCompiledOnClient(client, idx, poolHandle) {
    if (poolHandle._dropped || !this._compiledOptions.has(poolHandle)) {
      return Promise.resolve(null);
    }
    if (poolHandle.handles[idx] != null) return Promise.resolve(poolHandle.handles[idx]);
    let byClient = this._compilePending.get(poolHandle);
    if (!byClient) {
      byClient = new WeakMap();
      this._compilePending.set(poolHandle, byClient);
    }
    let pending = byClient.get(client);
    if (!pending) {
      pending = client
        .call({
          op: 'compile_options',
          kind: poolHandle.kind,
          optsJson: poolHandle.optsJson,
        })
        .then((h) => {
          if (
            !poolHandle._dropped &&
            this.clients[idx] === client &&
            this._compiledOptions.has(poolHandle)
          ) {
            poolHandle.handles[idx] = h;
          } else if (h != null) {
            // Option was dropped or worker replaced while compile was in flight; dispose leak.
            client.call({ op: 'drop_options', kind: poolHandle.kind, handle: h }).catch(() => {});
          }
          return h;
        })
        .finally(() => {
          byClient.delete(client);
        });
      byClient.set(client, pending);
    }
    return pending;
  }

  async _syncWorkerState(
    client,
    idx,
    { markReady = false, clearDraining = false, initialZarrLatestTtlMs = null } = {},
  ) {
    // Incrementally sync local files/COGs and compiled options until `_stateEpoch` stabilizes.
    // Only send `clear_caches` when `_clearEpoch` advances so concurrent file/option additions
    // converge cleanly without clearing and replaying already-synced state.
    let syncedEpoch = -1;
    let syncedClearEpoch = this._clearEpoch;
    let syncedZarrLatestTtlMs = initialZarrLatestTtlMs;
    const syncedCogs = new Map();
    const syncedFiles = new Map();
    const syncedOptions = new Set();
    while (syncedEpoch !== this._stateEpoch) {
      if (this._terminated || client._terminated || this.clients[idx] !== client) return;
      const targetEpoch = this._stateEpoch;
      if (this._clearEpoch !== syncedClearEpoch) {
        const nextClearEpoch = this._clearEpoch;
        await client.call({ op: 'clear_caches' });
        syncedClearEpoch = nextClearEpoch;
        syncedCogs.clear();
        syncedFiles.clear();
        syncedOptions.clear();
        for (const poolHandle of this._compiledOptions) {
          poolHandle.handles[idx] = null;
        }
      }
      if (
        this._zarrLatestTtlMs !== null &&
        syncedZarrLatestTtlMs !== this._zarrLatestTtlMs
      ) {
        const ttlMs = this._zarrLatestTtlMs;
        await client.call({ op: 'set_zarr_latest_ttl_ms', ms: ttlMs });
        syncedZarrLatestTtlMs = ttlMs;
      }
      for (const [vurl, u8] of Array.from(this._localCogs.entries())) {
        if (syncedCogs.get(vurl) === u8) continue;
        const copy = u8.slice();
        await client.call({ op: 'register_local_cog', vurl, bytes: copy }, [copy.buffer]);
        syncedCogs.set(vurl, u8);
      }
      for (const [vurl, file] of Array.from(this._localFiles.entries())) {
        if (syncedFiles.get(vurl) === file) continue;
        await client.call({ op: 'register_local_file', vurl, file });
        syncedFiles.set(vurl, file);
      }
      for (const poolHandle of Array.from(this._compiledOptions)) {
        if (syncedOptions.has(poolHandle) && poolHandle.handles[idx] != null) continue;
        await this._ensureCompiledOnClient(client, idx, poolHandle);
        syncedOptions.add(poolHandle);
      }
      syncedEpoch = targetEpoch;
    }
    // Transition readiness/draining synchronously after the epoch check with zero intervening
    // microtasks so concurrent state mutations cannot slip into the gap.
    if (this._terminated || client._terminated || this.clients[idx] !== client) return;
    if (markReady) {
      client.draining = false;
      client.ready = true;
      client._everReady = true;
    } else if (clearDraining) {
      client.draining = false;
    }
  }

  probe_streaming_plan(url, optsJson) {
    return this._firstReadyClient().call({ op: 'probe_streaming_plan', args: [url, optsJson] });
  }

  streaming_tile_ranges(url, ifd, tx, ty) {
    return this._firstReadyClient().call({ op: 'streaming_tile_ranges', args: [url, ifd, tx, ty] });
  }

  project_tile_mesh(url, ifd, tx, ty, gridN) {
    return this._firstReadyClient().call({ op: 'project_tile_mesh', args: [url, ifd, tx, ty, gridN] });
  }

  _reserveStreamSlots(count, signal) {
    signal.throwIfAborted();
    return new Promise((resolve, reject) => {
      const acquire = () => {
        if (this._streamSlots < count) return;
        this._streamSlots -= count;
        this._streamWaiters.delete(acquire);
        signal.removeEventListener('abort', abort);
        resolve();
      };
      const abort = () => {
        this._streamWaiters.delete(acquire);
        reject(signal.reason);
      };
      this._streamWaiters.add(acquire);
      signal.addEventListener('abort', abort, { once: true });
      acquire();
    });
  }

  async streamTile(request, signal, onBatch) {
    const slots = request.tiles[0].inputs.length;
    if (slots > 6 || !slots) throw new Error('Tile exceeds streaming connection budget');
    // Reserve all planes together so a partially admitted band group cannot stall the zipper.
    await this._reserveStreamSlots(slots, signal);
    let cancel;
    try {
      signal.throwIfAborted();
      const client = this.clients.filter(c => c.ready && !c.draining)
        .sort((a, b) => a.inFlightCount - b.inFlightCount)[0];
      if (!client) throw new Error('No ready workers available');
      const { id, promise } = client.callWithId({ ...request, op: 'stream-tile' }, [],
        batch => { if (!signal.aborted) onBatch(batch); });
      cancel = () => client.cancelStream(id);
      signal.addEventListener('abort', cancel);
      await promise;
    } finally {
      if (cancel) signal.removeEventListener('abort', cancel);
      this._streamSlots += slots;
      for (const acquire of this._streamWaiters) acquire();
    }
  }

  _firstReadyClient() {
    const ready = this.clients.find((c) => c.ready && !c.draining);
    if (!ready) throw new Error('No ready workers available');
    return ready;
  }

  /**
   * Configure the freshness TTL (in milliseconds) for dynamic Zarr `latest` selectors across all
   * workers in the pool (`0` revalidates against the origin on every open/render).
   */
  async setZarrLatestTtlMs(ms) {
    if (this._terminated) throw new Error('Worker pool terminated');
    const normalized = validateZarrLatestTtlMs(ms);
    this._zarrLatestTtlMs = normalized;
    this._stateEpoch += 1;
    // Broadcast to all ready, non-draining workers (initializing/draining/replaced workers
    // reconcile via `_syncWorkerState`).
    await Promise.all(
      this.clients.map((c) => {
        if (!c.ready || c.draining || c._terminated) return Promise.resolve();
        return c.call({ op: 'set_zarr_latest_ttl_ms', ms: normalized }).catch((err) => {
          if (c.draining || !c.ready || c._terminated) return;
          throw err;
        });
      }),
    );
  }

  async openCog(url) {
    return this._firstReadyClient().call({ op: 'open_cog', url });
  }

  async openZarr(url, variable = '', selJson = '[]') {
    return this._firstReadyClient().call({ op: 'open_zarr', url, variable, selJson });
  }

  /**
   * Ready, non-draining worker with the fewest requests in flight; ties go to the tile's spatial
   * affinity worker (then the next ones round-robin) so neighbouring tiles share block caches.
   */
  _leastLoadedClient(url, z, x, y) {
    const n = this.clients.length;
    const start = pickWorkerIndex(url, z, x, y, n);
    let best = null;
    for (let k = 0; k < n; k++) {
      const c = this.clients[(start + k) % n];
      if (c.ready && !c.draining && (!best || c.inFlightCount < best.inFlightCount)) best = c;
    }
    if (!best) throw new Error('No ready workers available');
    return best;
  }

  async renderTerrainTile(url, z, x, y, opts = {}) {
    return this._leastLoadedClient(url, z, x, y).call({
      op: 'render_terrain_tile',
      url,
      z,
      x,
      y,
      optsJson: typeof opts === 'string' ? opts : JSON.stringify(opts),
    });
  }

  async computeViewshed(url, opts = {}) {
    return this._firstReadyClient().call({
      op: 'compute_viewshed_cog',
      url,
      optsJson: typeof opts === 'string' ? opts : JSON.stringify(opts),
    });
  }

  async registerLocalCog(vurl, bytes) {
    if (this._terminated) throw new Error('Worker pool terminated');
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    // Prefer a single Blob shared across all workers via Blob.slice() so multi-MB local COGs
    // stay out of every worker's WASM linear memory (avoiding N× permanent linear-memory copies).
    if (typeof Blob !== 'undefined') {
      await this.registerLocalFile(vurl, new Blob([u8]));
      return;
    }
    this._localCogs.set(vurl, u8);
    this._stateEpoch += 1;
    // Send to every ready non-draining worker (draining/initializing workers pick it up via `_syncWorkerState`).
    await Promise.all(
      this.clients.map((c) => {
        if (!c.ready || c.draining) return Promise.resolve();
        const copy = u8.slice();
        return c
          .call({ op: 'register_local_cog', vurl, bytes: copy }, [copy.buffer])
          .catch((err) => {
            if (c.draining || !c.ready) return;
            throw err;
          });
      }),
    );
  }

  /**
   * Register a browser `File`/`Blob` across all workers via zero-copy structured clone so each
   * worker reads only the requested COG byte ranges via `Blob.slice()`.
   */
  async registerLocalFile(vurl, file) {
    if (this._terminated) throw new Error('Worker pool terminated');
    this._localFiles.set(vurl, file);
    this._stateEpoch += 1;
    // Send to every ready non-draining worker (draining/initializing/retired workers are skipped;
    // initializing/replacing workers replay `_localFiles` via `_syncWorkerState`).
    await Promise.all(
      this.clients.map((c) => {
        if (!c.ready || c.draining) return Promise.resolve();
        return c.call({ op: 'register_local_file', vurl, file }).catch((err) => {
          if (c.draining || !c.ready) return;
          throw err;
        });
      }),
    );
  }

  async compileOptions(kind, optsJson) {
    const firstIdx = this.clients.findIndex((c) => c.ready && !c.draining);
    if (firstIdx < 0) {
      throw new Error('No ready workers available to compile options');
    }
    const handles = new Array(this.clients.length).fill(null);
    const poolHandle = { kind, optsJson, handles };

    // Validate on the first ready worker BEFORE publishing into `_compiledOptions`, so
    // malformed options JSON can never enter another worker's startup replay and retire it.
    const firstClient = this.clients[firstIdx];
    const clearEpoch = this._clearEpoch;
    const h0 = await firstClient.call({ op: 'compile_options', kind, optsJson });
    if (this._clearEpoch !== clearEpoch) {
      if (h0 != null && !firstClient._terminated) {
        firstClient.call({ op: 'drop_options', kind, handle: h0 }).catch(() => {});
      }
      throw new Error('Render options invalidated by clearCaches during compilation');
    }
    if (this._terminated || firstClient._terminated || this.clients[firstIdx] !== firstClient) {
      if (h0 != null && !firstClient._terminated) {
        firstClient.call({ op: 'drop_options', kind, handle: h0 }).catch(() => {});
      }
      throw new Error('Worker terminated while compiling options');
    }
    poolHandle.handles[firstIdx] = h0;

    // Publish so any late-initializing or recycling worker picks up `poolHandle` during replay.
    this._compiledOptions.add(poolHandle);
    this._stateEpoch += 1;
    try {
      await Promise.all(
        this.clients.map(async (c, idx) => {
          if (idx === firstIdx && poolHandle.handles[idx] != null) return;
          if (!c.ready || c.draining) return;
          try {
            await this._ensureCompiledOnClient(c, idx, poolHandle);
          } catch (err) {
            if (c.draining || !c.ready || c._terminated || this.clients[idx] !== c) return;
            throw err;
          }
        }),
      );
    } catch (err) {
      await this.dropOptions(poolHandle);
      throw err;
    }
    if (poolHandle._dropped) {
      throw new Error('Render options invalidated by clearCaches during compilation');
    }
    if (
      !poolHandle.handles.some(
        (h, i) =>
          h != null &&
          this.clients[i]?.ready &&
          !this.clients[i]?.draining &&
          !this.clients[i]?._terminated,
      )
    ) {
      await this.dropOptions(poolHandle);
      throw new Error('No ready workers remained after compiling options');
    }
    return poolHandle;
  }

  async dropOptions(poolHandle) {
    if (!poolHandle || !poolHandle.handles || poolHandle._dropped) return;
    poolHandle._dropped = true;
    this._compiledOptions.delete(poolHandle);
    this._stateEpoch += 1;
    const snapshot = poolHandle.handles.slice();
    poolHandle.handles.fill(null);
    await Promise.all(
      this.clients.map((c, idx) => {
        const h = snapshot[idx];
        if (c._terminated || h == null) return Promise.resolve();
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
    const targetIdx = this._rowAffinity
      ? ((y % this.clients.length) + this.clients.length) % this.clients.length
      : pickWorkerIndex(url, z, x, y, this.clients.length);
    // Fall back to another ready non-draining worker if target is still initializing or recycling
    let idx = targetIdx;
    if (
      !this.clients[idx]?.ready ||
      this.clients[idx]?.draining ||
      poolHandle.handles[idx] == null
    ) {
      const fallback = this.clients.findIndex(
        (c, i) => c.ready && !c.draining && poolHandle.handles[i] != null,
      );
      if (fallback < 0) {
        throw new Error('No ready workers available with compiled render options');
      }
      idx = fallback;
    }
    const handle = poolHandle.handles[idx];
    const t0 = performance.now();
    const { id: reqId, promise: p } = this.clients[idx].callWithId({
      op,
      kind: poolHandle.kind,
      url,
      z,
      x,
      y,
      handle,
    });
    const emitSingle = () => {
      if (this._onStripEvent) {
        this._onStripEvent({
          kind: 'single',
          z,
          minX: x,
          maxX: x,
          y,
          xs: [x],
          workerIdx: idx,
          startMs: t0,
          durationMs: performance.now() - t0,
        });
      }
    };
    if (!signal) {
      return p.then((res) => {
        emitSingle();
        return res;
      });
    }
    return await new Promise((resolve, reject) => {
      const onAbort = () => {
        this.clients[idx].cancelRender(reqId);
        reject(new DOMException('Aborted', 'AbortError'));
      };
      signal.addEventListener('abort', onAbort, { once: true });
      p.then(
        (res) => {
          signal.removeEventListener('abort', onAbort);
          emitSingle();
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

  /** Enable or disable W4 4×1 horizontal row-strip batching at runtime. */
  setStripBatching(enabled) {
    this._stripBatching = !!enabled;
  }

  /** Register an optional listener for live strip/tile dispatch & completion events. */
  setStripEventListener(fn) {
    this._onStripEvent = typeof fn === 'function' ? fn : null;
  }

  /** Return live SharedFetchPool origin dispatch & dedup counters. */
  fetchStats() {
    return this._fetchPool ? this._fetchPool.stats() : null;
  }

  /** Enable or disable row-affinity routing (`y % poolSize`) instead of 2×2 super-blocks. */
  setRowAffinity(enabled) {
    this._rowAffinity = !!enabled;
  }

  /**
   * Configure W3 global cross-worker bounded adaptive byte-range coalescing on SharedFetchPool.
   * When enabled, automatically disables per-worker coalescing windows (`windowMs = 0`) so
   * workers never double-batch or pre-fragment spans before global coalescing sees them.
   */
  setAdaptiveCoalesce(cfg) {
    if (this._fetchPool && typeof this._fetchPool.setAdaptiveCoalesce === 'function') {
      this._fetchPool.setAdaptiveCoalesce(cfg);
    }
    const workerEnabled = !cfg;
    const workerWindowMs = cfg ? 0 : 1;
    for (const c of this.clients) {
      if (c.ready && !c._terminated) {
        c.call({
          op: 'set_range_coalescer',
          enabled: workerEnabled,
          windowMs: workerWindowMs,
          maxGapBytes: 32 * 1024,
          maxSpanBytes: 2 * 1024 * 1024,
        }).catch(() => {});
      }
    }
  }

  /** Notify SharedFetchPool whether the map camera is actively panning or zooming. */
  setMotionActive(active) {
    if (this._fetchPool && typeof this._fetchPool.setMotionActive === 'function') {
      this._fetchPool.setMotionActive(active);
    }
  }

  /** Return live W4 4×1 row-strip telemetry counters. */
  stripStats() {
    return {
      enabled: !!this._stripBatching,
      stripsDispatched: this._stripsDispatched || 0,
      tilesInStrips: this._tilesInStrips || 0,
      singleTiles: this._stripSingleTiles || 0,
    };
  }

  resetStripStats() {
    this._stripsDispatched = 0;
    this._tilesInStrips = 0;
    this._stripSingleTiles = 0;
  }

  /**
   * Pre-construct and dispatch balanced horizontal `<=4×1` strips for a known browser viewport
   * `[x0..=x1] × [y0..=y1]` at `t = 0` (zero batching wait, immune to MapLibre's spiral tile
   * request order). Subsequent `renderTileBitmap(url, z, x, y, poolHandle)` calls join the
   * already-in-flight strip promises immediately.
   */
  prefetchViewportStrips(url, z, x0, x1, y0, y1, poolHandle) {
    if (!this._stripBatching || poolHandle?.kind === 'zarr' || typeof createImageBitmap !== 'function') {
      return 0;
    }
    if (!this._handleIds) this._handleIds = new WeakMap();
    let hid = this._handleIds.get(poolHandle);
    if (hid == null) {
      hid = (this._nextHandleId = (this._nextHandleId || 0) + 1);
      this._handleIds.set(poolHandle, hid);
    }
    if (!this._prefetchedTiles) this._prefetchedTiles = new Map();

    // Balance row splits so e.g. width=5 becomes 3+2 instead of 4+1, width=6 -> 3+3, width=8 -> 4+4
    const rowWidth = x1 - x0 + 1;
    const numChunks = Math.ceil(rowWidth / 4);
    const xRanges = [];
    let cur = x0;
    for (let c = 0; c < numChunks; c++) {
      const remTiles = x1 - cur + 1;
      const remChunks = numChunks - c;
      const w = Math.ceil(remTiles / remChunks);
      xRanges.push([cur, cur + w - 1]);
      cur += w;
    }

    let dispatched = 0;
    let stripSeq = 0;
    for (let y = y0; y <= y1; y++) {
      for (const [minX, maxX] of xRanges) {
        const xs = [];
        for (let x = minX; x <= maxX; x++) {
          const tkey = `${url}|${z}|${x}|${y}|${hid}`;
          if (!this._prefetchedTiles.has(tkey)) xs.push(x);
        }
        if (xs.length === 0) continue;

        let idx = stripSeq % this.clients.length;
        stripSeq += 1;
        if (
          !this.clients[idx]?.ready ||
          this.clients[idx]?.draining ||
          poolHandle.handles[idx] == null
        ) {
          const fallback = this.clients.findIndex(
            (c, i) => c.ready && !c.draining && poolHandle.handles[i] != null,
          );
          if (fallback < 0) continue;
          idx = fallback;
        }

        const handle = poolHandle.handles[idx];
        const stripStartMs = performance.now();
        this._stripsDispatched = (this._stripsDispatched || 0) + 1;
        this._tilesInStrips = (this._tilesInStrips || 0) + xs.length;
        dispatched += 1;

        const { promise: p } = this.clients[idx].callWithId({
          op: 'render_tile_strip_bitmap',
          url,
          z,
          minX: xs[0],
          maxX: xs[xs.length - 1],
          y,
          xs,
          handle,
        });

        const stripDone = p.then((res) => {
          if (this._onStripEvent) {
            this._onStripEvent({
              kind: xs.length >= 2 ? 'strip' : 'single',
              z,
              minX: xs[0],
              maxX: xs[xs.length - 1],
              y,
              xs: res.xs,
              workerIdx: idx,
              startMs: stripStartMs,
              durationMs: performance.now() - stripStartMs,
            });
          }
          const mapByX = new Map();
          for (let i = 0; i < res.xs.length; i++) mapByX.set(res.xs[i], res.bitmaps[i]);
          return mapByX;
        });

        for (const x of xs) {
          const tkey = `${url}|${z}|${x}|${y}|${hid}`;
          const tilePromise = stripDone.then((mapByX) => mapByX.get(x));
          // Prevent unhandled rejection if MapLibre never asks for an edge tile
          tilePromise.catch(() => {});
          this._prefetchedTiles.set(tkey, tilePromise);
        }
      }
    }
    return dispatched;
  }

  /** Clear any pending pre-constructed viewport strip promises. */
  clearPrefetchedStrips() {
    if (this._prefetchedTiles) this._prefetchedTiles.clear();
  }

  /**
   * Render a tile directly to a transferable `ImageBitmap` via raw RGBA8 in the worker,
   * bypassing both WASM PNG encoding (zlib/CRC32/Adler32) and browser PNG decoding.
   * When W4 4×1 strip batching is enabled (`setStripBatching(true)`), checks pre-constructed
   * viewport strips first (`0 ms` wait), falling back to bounded adaptive row batching.
   */
  async renderTileBitmap(url, z, x, y, poolHandle, signal) {
    if (
      this._stripBatching &&
      poolHandle?.kind !== 'zarr' &&
      typeof createImageBitmap === 'function'
    ) {
      if (this._prefetchedTiles && this._handleIds) {
        const hid = this._handleIds.get(poolHandle);
        if (hid != null) {
          const tkey = `${url}|${z}|${x}|${y}|${hid}`;
          const pre = this._prefetchedTiles.get(tkey);
          if (pre) {
            this._prefetchedTiles.delete(tkey);
            if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
            return await pre;
          }
        }
      }
      return this._enqueueStripBitmap(url, z, x, y, poolHandle, signal);
    }
    return this._dispatchRender('render_tile_bitmap', url, z, x, y, poolHandle, signal);
  }

  _enqueueStripBitmap(url, z, x, y, poolHandle, signal) {
    if (signal && signal.aborted) {
      return Promise.reject(new DOMException('Aborted', 'AbortError'));
    }
    if (!this._stripGroups) this._stripGroups = new Map();
    if (!this._handleIds) this._handleIds = new WeakMap();
    let hid = this._handleIds.get(poolHandle);
    if (hid == null) {
      hid = (this._nextHandleId = (this._nextHandleId || 0) + 1);
      this._handleIds.set(poolHandle, hid);
    }
    const key = `${url}|${z}|${y}|${hid}`;
    const INITIAL_MS = 3;
    const EXTEND_MS = 2;
    const MAX_DEADLINE_MS = 10;
    const MAX_WIDTH = 4;

    return new Promise((resolve, reject) => {
      const waiter = { x, signal, resolve, reject, aborted: false };
      if (signal) {
        const onAbort = () => {
          waiter.aborted = true;
          reject(new DOMException('Aborted', 'AbortError'));
        };
        signal.addEventListener('abort', onAbort, { once: true });
        waiter._cleanup = () => signal.removeEventListener('abort', onAbort);
      }

      const now = performance.now();
      let group = this._stripGroups.get(key);
      if (!group) {
        group = {
          key,
          url,
          z,
          y,
          poolHandle,
          waiters: [],
          xsSet: new Set(),
          hardDeadline: now + MAX_DEADLINE_MS,
          timer: null,
        };
        this._stripGroups.set(key, group);
      }
      group.waiters.push(waiter);
      group.xsSet.add(x);

      const flush = () => {
        if (group.timer != null) {
          clearTimeout(group.timer);
          group.timer = null;
        }
        if (this._stripGroups.get(key) === group) {
          this._stripGroups.delete(key);
        }
        this._flushStripGroup(group);
      };

      if (group.xsSet.size >= MAX_WIDTH) {
        flush();
        return;
      }

      const remaining = Math.max(0, group.hardDeadline - now);
      const delay = Math.min(group.waiters.length === 1 ? INITIAL_MS : EXTEND_MS, remaining);
      if (group.timer != null) clearTimeout(group.timer);
      if (delay <= 0) {
        flush();
      } else {
        group.timer = setTimeout(flush, delay);
      }
    });
  }

  _flushStripGroup(group) {
    const live = group.waiters.filter((w) => !w.aborted && !(w.signal && w.signal.aborted));
    if (live.length === 0) return;

    const byX = new Map();
    for (const w of live) {
      let arr = byX.get(w.x);
      if (!arr) {
        arr = [];
        byX.set(w.x, arr);
      }
      arr.push(w);
    }
    const sortedXs = Array.from(byX.keys()).sort((a, b) => a - b);

    // Pack into contiguous/gap-bounded 4×1 horizontal strips (min_fill_ratio = 0.5)
    const runs = [];
    for (const x of sortedXs) {
      const last = runs[runs.length - 1];
      if (last && x - last.minX + 1 <= 4 && x - last.maxX <= 2) {
        last.maxX = x;
        last.xs.push(x);
      } else {
        runs.push({ minX: x, maxX: x, xs: [x] });
      }
    }

    for (const run of runs) {
      const width = run.maxX - run.minX + 1;
      const fill = run.xs.length / width;
      if (run.xs.length < 2 || fill < 0.5) {
        for (const x of run.xs) {
          this._stripSingleTiles = (this._stripSingleTiles || 0) + 1;
          const ws = byX.get(x);
          const ac = new AbortController();
          let rem = ws.length;
          for (const w of ws) {
            if (w.signal) {
              const onSingleAbort = () => {
                rem -= 1;
                if (rem <= 0) ac.abort();
              };
              w.signal.addEventListener('abort', onSingleAbort, { once: true });
              const prevClean = w._cleanup;
              w._cleanup = () => {
                prevClean?.();
                w.signal.removeEventListener('abort', onSingleAbort);
              };
            }
          }
          this._dispatchRender('render_tile_bitmap', group.url, group.z, x, group.y, group.poolHandle, ac.signal)
            .then((bm) => {
              for (let i = 0; i < ws.length; i++) {
                ws[i]._cleanup?.();
                if (!ws[i].aborted) ws[i].resolve(bm);
              }
            })
            .catch((err) => {
              for (const w of ws) {
                w._cleanup?.();
                if (!w.aborted) w.reject(err);
              }
            });
        }
        continue;
      }

      this._stripsDispatched = (this._stripsDispatched || 0) + 1;
      this._tilesInStrips = (this._tilesInStrips || 0) + run.xs.length;

      // Route row `y` to worker `y % poolSize` so 4 viewport rows render in parallel across 4 workers
      let idx = ((group.y % this.clients.length) + this.clients.length) % this.clients.length;
      if (
        !this.clients[idx]?.ready ||
        this.clients[idx]?.draining ||
        group.poolHandle.handles[idx] == null
      ) {
        const fallback = this.clients.findIndex(
          (c, i) => c.ready && !c.draining && group.poolHandle.handles[i] != null,
        );
        if (fallback < 0) {
          const err = new Error('No ready workers available with compiled render options');
          for (const x of run.xs) {
            for (const w of byX.get(x)) {
              w._cleanup?.();
              if (!w.aborted) w.reject(err);
            }
          }
          continue;
        }
        idx = fallback;
      }

      const handle = group.poolHandle.handles[idx];
      const stripStartMs = performance.now();
      const { id: reqId, promise: p } = this.clients[idx].callWithId({
        op: 'render_tile_strip_bitmap',
        url: group.url,
        z: group.z,
        minX: run.minX,
        maxX: run.maxX,
        y: group.y,
        xs: run.xs,
        handle,
      });

      // Cancel strip in worker only if EVERY waiter in the strip aborts
      const allWaiters = run.xs.flatMap((x) => byX.get(x));
      let remaining = allWaiters.length;
      for (const w of allWaiters) {
        if (w.signal) {
          const onAbortStrip = () => {
            remaining -= 1;
            if (remaining <= 0) {
              this.clients[idx].cancelRender(reqId);
            }
          };
          w.signal.addEventListener('abort', onAbortStrip, { once: true });
          const prevClean = w._cleanup;
          w._cleanup = () => {
            prevClean?.();
            w.signal.removeEventListener('abort', onAbortStrip);
          };
        }
      }

      p.then(({ xs, bitmaps }) => {
        if (this._onStripEvent) {
          this._onStripEvent({
            kind: 'strip',
            z: group.z,
            minX: run.minX,
            maxX: run.maxX,
            y: group.y,
            xs,
            workerIdx: idx,
            startMs: stripStartMs,
            durationMs: performance.now() - stripStartMs,
          });
        }
        for (let i = 0; i < xs.length; i++) {
          const ws = byX.get(xs[i]) || [];
          const bm = bitmaps[i];
          for (const w of ws) {
            w._cleanup?.();
            if (!w.aborted) w.resolve(bm);
          }
        }
      }).catch((err) => {
        for (const w of allWaiters) {
          w._cleanup?.();
          if (!w.aborted) w.reject(err);
        }
      });
    }
  }

  /**
   * Render a tile directly to raw premultiplied-free RGBA8 `{ buffer, width, height }`
   * (transferred zero-copy), bypassing PNG encoding.
   */
  /**
   * Render a horizontal `K×1` strip (`minX..=maxX`, `y`) directly to a raw RGBA8
   * `{ buffer, width, height }` `ArrayBuffer` (transferred zero-copy) for direct WebGL2
   * `gl.texImage2D` upload inside a MapLibre `CustomLayerInterface`.
   */
  async renderTileStripRgba(url, z, minX, maxX, y, poolHandle, signal, preferredWorkerIdx = null) {
    if (signal && signal.aborted) {
      throw new DOMException('Aborted', 'AbortError');
    }
    const targetIdx = preferredWorkerIdx != null
      ? ((preferredWorkerIdx % this.clients.length) + this.clients.length) % this.clients.length
      : ((y % this.clients.length) + this.clients.length) % this.clients.length;
    let idx = targetIdx;
    if (
      !this.clients[idx]?.ready ||
      this.clients[idx]?.draining ||
      poolHandle.handles[idx] == null
    ) {
      const fallback = this.clients.findIndex(
        (c, i) => c.ready && !c.draining && poolHandle.handles[i] != null,
      );
      if (fallback < 0) {
        throw new Error('No ready workers available with compiled render options');
      }
      idx = fallback;
    }
    const handle = poolHandle.handles[idx];
    const t0 = performance.now();
    const { id: reqId, promise: p } = this.clients[idx].callWithId({
      op: 'render_tile_strip_rgba',
      url,
      z,
      minX,
      maxX,
      y,
      handle,
    });
    const wrap = (res) => ({
      ...res,
      workerIdx: idx,
      durationMs: performance.now() - t0,
    });
    if (!signal) return p.then(wrap);
    return await new Promise((resolve, reject) => {
      const onAbort = () => {
        this.clients[idx].cancelRender(reqId);
        reject(new DOMException('Aborted', 'AbortError'));
      };
      signal.addEventListener('abort', onAbort, { once: true });
      p.then(
        (res) => {
          signal.removeEventListener('abort', onAbort);
          resolve(wrap(res));
        },
        (err) => {
          signal.removeEventListener('abort', onAbort);
          reject(err);
        },
      );
    });
  }

  async renderTileRgba(url, z, x, y, poolHandle, signal) {
    return this._dispatchRender('render_tile_rgba', url, z, x, y, poolHandle, signal);
  }

  /**
   * Render a 256×256 raw little-endian `f32` tile plane (`ArrayBuffer`, transferred zero-copy)
   * for direct WebGL2 `R32F` texture upload and 60fps shader restyling.
   */
  async renderTileF32(url, z, x, y, poolHandle, signal) {
    return this._dispatchRender('render_tile_f32', url, z, x, y, poolHandle, signal);
  }

  /**
   * Export a selected area of a local or remote COG (plain crop preserving native dtype,
   * derived expression/DEM/SAR product, or multi-scene mosaic) as a Cloud Optimized GeoTIFF
   * in a Web Worker, with progress and AbortSignal cancellation (`#1872`).
   *
   * @param {string} url
   * @param {object} [request]
   * @param {{ signal?: AbortSignal, onProgress?: (p: { stage: string, fraction: number }) => void }} [opts]
   * @returns {Promise<{ bytes: Uint8Array, blob: Blob }>}
   */
  async exportCog(url, request = {}, { signal, onProgress } = {}) {
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
    const client = this._firstReadyClient();
    const requestJson = typeof request === 'string' ? request : JSON.stringify(request || {});
    const { id: reqId, promise: p } = client.callWithId(
      { op: 'export_cog', url, requestJson },
      [],
      onProgress || null,
    );
    const buf = !signal
      ? await p
      : await new Promise((resolve, reject) => {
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
    const bytes = new Uint8Array(buf);
    const blob = typeof Blob !== 'undefined'
      ? new Blob([bytes], { type: 'image/tiff; application=geotiff; profile=cloud-optimized' })
      : null;
    return { bytes, blob };
  }

  /**
   * Encode an already-computed in-browser raster (`TypedArray` / `ArrayBuffer` in CHW band order)
   * into a lossless, tiled Cloud Optimized GeoTIFF in a Web Worker (`#1872`).
   *
   * @param {ArrayBufferView | ArrayBuffer} data
   * @param {object} spec
   * @param {{ mask?: Uint8Array | ArrayBuffer | null }} [opts]
   * @returns {Promise<{ bytes: Uint8Array, blob: Blob }>}
   */
  async encodeCog(data, spec, { mask = null } = {}) {
    const client = this._firstReadyClient();
    // Always copy into an ordinary ArrayBuffer so SharedArrayBuffer-backed TypedArrays
    // can be transferred safely via postMessage.
    const rawBuf = ArrayBuffer.isView(data)
      ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice().buffer
      : new Uint8Array(data).slice().buffer;
    const maskBuf = mask == null
      ? null
      : ArrayBuffer.isView(mask)
        ? new Uint8Array(mask.buffer, mask.byteOffset, mask.byteLength).slice().buffer
        : new Uint8Array(mask).slice().buffer;
    const transfer = maskBuf ? [rawBuf, maskBuf] : [rawBuf];
    const specJson = typeof spec === 'string' ? spec : JSON.stringify(spec);
    const outBuf = await client.call(
      { op: 'encode_cog', data: rawBuf, mask: maskBuf, specJson },
      transfer,
    );
    const bytes = new Uint8Array(outBuf);
    const blob = typeof Blob !== 'undefined'
      ? new Blob([bytes], { type: 'image/tiff; application=geotiff; profile=cloud-optimized' })
      : null;
    return { bytes, blob };
  }

  /**
   * Recycle any idle worker (including worker 0 when `size > 1`) whose WASM linear memory
   * exceeds `maxWorkerBytes` (`#1409`), reclaiming linear memory that WASM32 cannot shrink
   * in-place. Marks each candidate `draining` before probing `cache_stats` so concurrent renders
   * route cleanly to another ready worker without racing termination.
   */
  async recycleIdleHighWaterWorkers(maxWorkerBytes = 48 * 1024 * 1024) {
    // Never recycle the sole worker in a size-1 pool (it has no peer to absorb concurrent renders).
    if (this.clients.length <= 1) return 0;
    let recycled = 0;
    const minReadyToKeep = 1;
    for (let i = 0; i < this.clients.length; i++) {
      const c = this.clients[i];
      if (!c.ready || c.draining || c.inFlightCount > 0) continue;
      if (this.clients.filter((w) => w.ready && !w.draining).length <= minReadyToKeep) continue;
      // Exclude from new dispatch BEFORE awaiting `cache_stats` to prevent termination races
      c.draining = true;
      const epochBeforeProbe = this._stateEpoch;
      let replaced = false;
      try {
        const st = await c.call({ op: 'cache_stats' }).catch(() => null);
        // Recheck peer availability AFTER awaiting `cache_stats` so we never terminate
        // the last healthy worker if a peer crashed while we were probing.
        const healthyPeers = this.clients.filter((w) => w.ready && !w.draining).length;
        if (
          !st ||
          (st.memory_bytes || 0) <= maxWorkerBytes ||
          c.inFlightCount > 0 ||
          healthyPeers < minReadyToKeep
        ) {
          if (this._stateEpoch !== epochBeforeProbe && this.clients[i] === c && c.ready) {
            try {
              await this._syncWorkerState(c, i, { clearDraining: true });
            } catch {
              // Replay failed after probe: worker state is stale, so retire it rather than
              // returning it to the routable pool.
              if (this.clients[i] === c) {
                c.ready = false;
                c.draining = false;
                c.terminate();
                for (const poolHandle of this._compiledOptions) {
                  poolHandle.handles[i] = null;
                }
              }
            }
          } else {
            c.draining = false;
          }
          continue;
        }
        c.ready = false;
        c.draining = false;
        c.terminate();
        for (const poolHandle of this._compiledOptions) {
          poolHandle.handles[i] = null;
        }
        const fresh = this._spawnClient(i);
        this.clients[i] = fresh;
        replaced = true;
        await this._initAndSyncClient(fresh, i);
        recycled += 1;
      } catch {
        if (!replaced && this.clients[i] === c) {
          c.draining = false;
        }
      }
    }
    return recycled;
  }

  _snapshotFetchPoolCounters() {
    if (!this._fetchPool || typeof this._fetchPool.stats !== 'function') return null;
    const raw = this._fetchPool.stats();
    const snap = {};
    for (const key of FETCH_POOL_COUNTER_KEYS) {
      snap[key] = raw[key] || 0;
    }
    return snap;
  }

  _readFetchPoolStats() {
    if (!this._fetchPool || typeof this._fetchPool.stats !== 'function') return null;
    const raw = this._fetchPool.stats();
    const base = this._fetchStatsBaseline;
    const delta = {};
    for (const key of FETCH_POOL_COUNTER_KEYS) {
      delta[key] = Math.max(0, (raw[key] || 0) - (base?.[key] || 0));
    }
    const cacheHits = delta.cacheHitsExact + delta.cacheHitsSubrange + delta.inFlightDedupHits;
    const bytesSaved = delta.bytesServedFromCache + delta.bytesSavedByDedup;
    return {
      ...delta,
      cacheHits,
      bytesSaved,
      cachedSpans: raw.cachedSpans || 0,
      usedBytes: raw.usedBytes || 0,
      inFlight: raw.inFlight || 0,
    };
  }

  /**
   * Aggregate telemetry across ready workers and (when enabled) the main-thread `SharedFetchPool`.
   *
   * When `sharedFetch` is active, each worker's Rust store counts every response delivered through
   * its `fetch()` bridge as a worker-level miss and adds the payload to `remote_bytes_fetched`,
   * even when the main-thread broker satisfied the request from its compressed-span cache or via
   * in-flight deduplication (`#1890`). Top-level `remote_bytes_fetched`, `cache_hits`, and
   * `cache_misses` reconcile both layers so they reflect true origin wire bytes and combined
   * cache hits, while `worker_*` and `shared_fetch` expose each layer independently.
   */
  async cacheStats() {
    const readyClients = this.clients.filter((c) => c.ready);
    const all = await Promise.all(readyClients.map((c) => c.call({ op: 'cache_stats' })));
    const workers = all.reduce(
      (acc, s) => {
        acc.tiles_rendered += s.tiles_rendered || 0;
        acc.cache_hits += s.cache_hits || 0;
        acc.cache_misses += s.cache_misses || 0;
        acc.remote_bytes_fetched += s.remote_bytes_fetched || 0;
        acc.compressed_cache_bytes += s.compressed_cache_bytes || 0;
        acc.compressed_cache_cap += s.compressed_cache_cap || 0;
        acc.compressed_cache_hits += s.compressed_cache_hits || 0;
        acc.memory_bytes += s.memory_bytes || 0;
        return acc;
      },
      {
        tiles_rendered: 0,
        cache_hits: 0,
        cache_misses: 0,
        remote_bytes_fetched: 0,
        compressed_cache_bytes: 0,
        compressed_cache_cap: 0,
        compressed_cache_hits: 0,
        memory_bytes: 0,
      },
    );

    const sharedFetch = this._readFetchPoolStats();
    if (!sharedFetch) {
      return {
        tiles_rendered: workers.tiles_rendered,
        cache_hits: workers.cache_hits,
        cache_misses: workers.cache_misses,
        remote_bytes_fetched: workers.remote_bytes_fetched,
        compressed_cache_bytes: workers.compressed_cache_bytes,
        compressed_cache_cap: workers.compressed_cache_cap,
        compressed_cache_hits: workers.compressed_cache_hits,
        memory_bytes: workers.memory_bytes,
        worker_cache_hits: workers.cache_hits,
        worker_cache_misses: workers.cache_misses,
        worker_bytes_received: workers.remote_bytes_fetched,
        shared_fetch: null,
      };
    }

    const brokerHits = sharedFetch.cacheHits;
    const brokerBytesSaved = sharedFetch.bytesSaved;
    return {
      tiles_rendered: workers.tiles_rendered,
      cache_hits: workers.cache_hits + brokerHits,
      cache_misses: Math.max(0, workers.cache_misses - brokerHits),
      remote_bytes_fetched: Math.max(0, workers.remote_bytes_fetched - brokerBytesSaved),
      compressed_cache_bytes: workers.compressed_cache_bytes,
      compressed_cache_cap: workers.compressed_cache_cap,
      compressed_cache_hits: workers.compressed_cache_hits,
      memory_bytes: workers.memory_bytes,
      worker_cache_hits: workers.cache_hits,
      worker_cache_misses: workers.cache_misses,
      worker_bytes_received: workers.remote_bytes_fetched,
      shared_fetch: sharedFetch,
    };
  }

  async clearCaches() {
    this._localFiles.clear();
    this._localCogs.clear();
    this.clearPrefetchedStrips();
    for (const poolHandle of this._compiledOptions) {
      poolHandle._dropped = true;
      poolHandle.handles.fill(null);
    }
    this._compiledOptions.clear();
    this._stateEpoch += 1;
    this._clearEpoch += 1;
    this._fetchPool?.clearCache();
    this._fetchStatsBaseline = this._snapshotFetchPoolCounters();
    // Dispatch worker `clear_caches` messages synchronously BEFORE any `await` so
    // subsequent `compileOptions`/`registerLocalFile` calls cannot race ahead of the clear.
    const workerClears = this.clients
      .filter((c) => c.ready && !c._terminated)
      .map((c) =>
        c.call({ op: 'clear_caches' }).catch((err) => {
          if (!c.ready || c._terminated) return;
          throw err;
        }),
      );
    await Promise.all(workerClears);
  }

  terminate() {
    this._terminated = true;
    for (const c of this.clients) c.terminate();
  }
}

/**
 * Create a persistent Web Worker pool when module Workers are supported, falling back
 * transparently to main-thread WASM execution in restricted environments.
 */
export async function createCogzillaEngine(opts = {}) {
  const initialZarrLatestTtlMs =
    opts.zarrLatestTtlMs != null ? validateZarrLatestTtlMs(opts.zarrLatestTtlMs) : null;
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
  if (initialZarrLatestTtlMs !== null && typeof mod.set_zarr_latest_ttl_ms === 'function') {
    mod.set_zarr_latest_ttl_ms(initialZarrLatestTtlMs);
  }
  return {
    size: 1,
    openCog: (url) => mod.open_cog(url),
    async renderTileStripRgba(url, z, minX, maxX, y, poolHandle, signal) {
      signal?.throwIfAborted();
      const id = nextMainThreadRenderId++;
      const cancel = () => mod.cancel_render(id);
      signal?.addEventListener('abort', cancel);
      try {
        const rgba = await mod.render_tile_strip_rgba_with_handle_cancelable(
          id, url, z, minX, maxX, y, poolHandle.handles[0]);
        signal?.throwIfAborted();
        return { buffer: rgba.buffer, width: 256 * (maxX - minX + 1), height: 256, workerIdx: 0 };
      } finally {
        signal?.removeEventListener('abort', cancel);
      }
    },
    async renderTerrainTile(url, z, x, y, opts = {}) {
      const bytes = await mod.render_terrain_tile(url, z, x, y, typeof opts === 'string' ? opts : JSON.stringify(opts));
      return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    },
    async computeViewshed(url, opts = {}) {
      const bytes = await mod.compute_viewshed_cog(url, typeof opts === 'string' ? opts : JSON.stringify(opts));
      return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    },
    openZarr: (url, variable = '', selJson = '[]') => mod.open_zarr(url, variable, selJson),
    setZarrLatestTtlMs: async (ms) => {
      const normalized = validateZarrLatestTtlMs(ms);
      if (typeof mod.set_zarr_latest_ttl_ms === 'function') {
        mod.set_zarr_latest_ttl_ms(normalized);
      }
    },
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
    exportCog: async (url, request = {}, { signal, onProgress } = {}) => {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
      const requestJson = typeof request === 'string' ? request : JSON.stringify(request || {});
      let u8;
      if (typeof mod.export_cog_cancelable === 'function') {
        const reqId = nextMainThreadRenderId++;
        const p = mod.export_cog_cancelable(
          reqId,
          url,
          requestJson,
          onProgress ? (stage, fraction) => onProgress({ stage, fraction }) : undefined,
        );
        if (!signal) {
          u8 = await p;
        } else {
          u8 = await new Promise((resolve, reject) => {
            const onAbort = () => {
              if (typeof mod.cancel_render === 'function') mod.cancel_render(reqId);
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
      } else {
        u8 = await mod.export_cog(url, requestJson);
      }
      const bytes = new Uint8Array(u8.buffer, u8.byteOffset, u8.byteLength).slice();
      const blob = typeof Blob !== 'undefined'
        ? new Blob([bytes], { type: 'image/tiff; application=geotiff; profile=cloud-optimized' })
        : null;
      return { bytes, blob };
    },
    encodeCog: async (data, spec, { mask = null } = {}) => {
      const dataU8 = ArrayBuffer.isView(data)
        ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
        : new Uint8Array(data);
      const maskU8 = mask == null
        ? undefined
        : ArrayBuffer.isView(mask)
          ? new Uint8Array(mask.buffer, mask.byteOffset, mask.byteLength)
          : new Uint8Array(mask);
      const specJson = typeof spec === 'string' ? spec : JSON.stringify(spec);
      const u8 = await mod.encode_cog(dataU8, maskU8, specJson);
      const bytes = new Uint8Array(u8.buffer, u8.byteOffset, u8.byteLength).slice();
      const blob = typeof Blob !== 'undefined'
        ? new Blob([bytes], { type: 'image/tiff; application=geotiff; profile=cloud-optimized' })
        : null;
      return { bytes, blob };
    },
    cacheStats: async () => {
      const s = mod.cache_stats();
      try {
        return {
          tiles_rendered: s.tiles_rendered,
          cache_hits: s.cache_hits,
          cache_misses: s.cache_misses,
          remote_bytes_fetched: s.remote_bytes_fetched,
          compressed_cache_bytes: s.compressed_cache_bytes ?? 0,
          compressed_cache_cap: s.compressed_cache_cap ?? 0,
          compressed_cache_hits: s.compressed_cache_hits ?? 0,
          memory_bytes: 0,
          worker_cache_hits: s.cache_hits,
          worker_cache_misses: s.cache_misses,
          worker_bytes_received: s.remote_bytes_fetched,
          shared_fetch: null,
        };
      } finally {
        if (typeof s.free === 'function') s.free();
      }
    },
    clearCaches: async () => { mod.clear_caches(); },
    terminate: () => {},
  };
}
