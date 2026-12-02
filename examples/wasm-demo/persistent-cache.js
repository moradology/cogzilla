/**
 * Byte-bounded persistent browser cache for compressed COG blocks, Zarr chunks,
 * and byte ranges backed by IndexedDB (`#1403`).
 *
 * Design goals:
 * - Keys are `(datasetId, version, rangeKey)` where `version` comes from `ETag`
 *   or `Last-Modified`, keeping lookups compatible with `#1392` range/block keys.
 * - Tracks the active version per `datasetId` and invalidates stale entries
 *   whenever the origin returns a newer `ETag` / `Last-Modified`.
 * - Enforces `maxBytes` and `maxEntries` with LRU eviction.
 * - Degrades cleanly to pass-through when IndexedDB is unavailable, blocked
 *   (`SecurityError` in private browsing), or over quota (`QuotaExceededError`).
 * - Respects `Cache-Control: no-store` and ignores `local://` virtual URLs.
 */

export const DEFAULT_DB_NAME = 'cogzilla-wasm-range-cache';
export const DEFAULT_STORE_NAME = 'ranges';
export const DEFAULT_MAX_BYTES = 128 * 1024 * 1024; // 128 MiB
export const DEFAULT_MAX_ENTRIES = 4096;
export const DEFAULT_MAX_ENTRY_BYTES = 8 * 1024 * 1024; // 8 MiB per entry cap

/**
 * Build a deterministic composite cache key compatible with `#1392` range/block keys.
 * @param {string} datasetId
 * @param {string} version
 * @param {string} rangeKey
 */
export function makePersistentKey(datasetId, version, rangeKey) {
  return `${datasetId}\0${version}\0${rangeKey}`;
}

/**
 * Normalize an HTTP `Range` header (or absence thereof) into a stable range key.
 * @param {string | null | undefined} rangeHeader
 */
export function normalizeRangeKey(rangeHeader) {
  if (!rangeHeader) return 'full';
  return String(rangeHeader).trim().toLowerCase();
}

/**
 * Extract a cache validator (`ETag` preferred, else `Last-Modified`) from a Headers-like object.
 * @param {Headers | Record<string, string>} headers
 * @returns {string | null}
 */
export function extractValidator(headers) {
  if (!headers) return null;
  const get =
    typeof headers.get === 'function'
      ? (k) => headers.get(k)
      : (k) => headers[k] ?? headers[k.toLowerCase()] ?? null;
  const etag = get('etag');
  if (etag && String(etag).trim().length > 0) return `etag:${String(etag).trim()}`;
  const lm = get('last-modified');
  if (lm && String(lm).trim().length > 0) return `lm:${String(lm).trim()}`;
  return null;
}

/**
 * Return true if response headers explicitly forbid persistent storage.
 * @param {Headers | Record<string, string>} headers
 */
export function isNoStore(headers) {
  if (!headers) return false;
  const get =
    typeof headers.get === 'function'
      ? (k) => headers.get(k)
      : (k) => headers[k] ?? headers[k.toLowerCase()] ?? null;
  const cc = get('cache-control');
  return typeof cc === 'string' && /\bno-store\b/i.test(cc);
}

/**
 * IndexedDB storage backend for browser environments.
 */
export class IndexedDbBackend {
  constructor({ dbName = DEFAULT_DB_NAME, storeName = DEFAULT_STORE_NAME } = {}) {
    this.dbName = dbName;
    this.storeName = storeName;
    this._dbPromise = null;
    this._disabled = false;
  }

  async _open() {
    if (this._disabled) return null;
    if (typeof globalThis.indexedDB === 'undefined' || !globalThis.indexedDB) {
      this._disabled = true;
      return null;
    }
    if (!this._dbPromise) {
      this._dbPromise = new Promise((resolve) => {
        try {
          const req = globalThis.indexedDB.open(this.dbName, 1);
          req.onupgradeneeded = () => {
            const db = req.result;
            if (!db.objectStoreNames.contains(this.storeName)) {
              const store = db.createObjectStore(this.storeName, { keyPath: 'key' });
              store.createIndex('by_dataset', 'datasetId', { unique: false });
              store.createIndex('by_lru', 'lastAccess', { unique: false });
            }
          };
          req.onsuccess = () => resolve(req.result);
          req.onerror = () => {
            this._disabled = true;
            resolve(null);
          };
          req.onblocked = () => {
            this._disabled = true;
            resolve(null);
          };
        } catch {
          this._disabled = true;
          resolve(null);
        }
      });
    }
    return this._dbPromise;
  }

  async get(key) {
    const db = await this._open();
    if (!db) return null;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(this.storeName, 'readonly');
        const req = tx.objectStore(this.storeName).get(key);
        req.onsuccess = () => resolve(req.result ?? null);
        req.onerror = () => resolve(null);
      } catch {
        resolve(null);
      }
    });
  }

  async put(record) {
    const db = await this._open();
    if (!db) return false;
    return new Promise((resolve, reject) => {
      try {
        const tx = db.transaction(this.storeName, 'readwrite');
        tx.objectStore(this.storeName).put(record);
        tx.oncomplete = () => resolve(true);
        tx.onerror = () => reject(tx.error || new Error('IndexedDB put failed'));
        tx.onabort = () => reject(tx.error || new Error('IndexedDB transaction aborted'));
      } catch (err) {
        reject(err);
      }
    });
  }

  async delete(key) {
    const db = await this._open();
    if (!db) return false;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(this.storeName, 'readwrite');
        tx.objectStore(this.storeName).delete(key);
        tx.oncomplete = () => resolve(true);
        tx.onerror = () => resolve(false);
      } catch {
        resolve(false);
      }
    });
  }

  async deleteByDataset(datasetId, keepVersion = null) {
    const db = await this._open();
    if (!db) return { removedCount: 0, removedBytes: 0 };
    return new Promise((resolve) => {
      let removedCount = 0;
      let removedBytes = 0;
      try {
        const tx = db.transaction(this.storeName, 'readwrite');
        const idx = tx.objectStore(this.storeName).index('by_dataset');
        const req = idx.openCursor(globalThis.IDBKeyRange.only(datasetId));
        req.onsuccess = () => {
          const cursor = req.result;
          if (!cursor) return;
          const val = cursor.value;
          if (keepVersion === null || val.version !== keepVersion) {
            removedCount += 1;
            removedBytes += val.byteLength || 0;
            cursor.delete();
          }
          cursor.continue();
        };
        tx.oncomplete = () => resolve({ removedCount, removedBytes });
        tx.onerror = () => resolve({ removedCount, removedBytes });
      } catch {
        resolve({ removedCount: 0, removedBytes: 0 });
      }
    });
  }

  async listMeta() {
    const db = await this._open();
    if (!db) return [];
    return new Promise((resolve) => {
      const out = [];
      try {
        const tx = db.transaction(this.storeName, 'readonly');
        const req = tx.objectStore(this.storeName).openCursor();
        req.onsuccess = () => {
          const cursor = req.result;
          if (!cursor) return;
          const v = cursor.value;
          out.push({
            key: v.key,
            datasetId: v.datasetId,
            version: v.version,
            byteLength: v.byteLength || 0,
            lastAccess: v.lastAccess || 0,
          });
          cursor.continue();
        };
        tx.oncomplete = () => resolve(out);
        tx.onerror = () => resolve(out);
      } catch {
        resolve(out);
      }
    });
  }

  async clear() {
    const db = await this._open();
    if (!db) return;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(this.storeName, 'readwrite');
        tx.objectStore(this.storeName).clear();
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      } catch {
        resolve();
      }
    });
  }
}

/**
 * In-memory async backend with optional latency and quota simulation for Node/unit tests
 * and deterministic benchmarks (`#1403`).
 */
export class SimulatedIdbBackend {
  constructor({ latencyMs = 0, quotaBytes = Infinity, failOpen = false } = {}) {
    this.latencyMs = latencyMs;
    this.quotaBytes = quotaBytes;
    this.failOpen = failOpen;
    this._map = new Map();
    this._usedBytes = 0;
  }

  async _delay() {
    if (this.latencyMs > 0) {
      await new Promise((r) => setTimeout(r, this.latencyMs));
    }
  }

  async get(key) {
    if (this.failOpen) return null;
    await this._delay();
    const rec = this._map.get(key);
    if (!rec) return null;
    // Clone payload to faithfully model IndexedDB structured-clone copy cost
    return {
      ...rec,
      bytes: new Uint8Array(rec.bytes),
    };
  }

  async put(record) {
    if (this.failOpen) return false;
    await this._delay();
    const prev = this._map.get(record.key);
    const prevBytes = prev ? prev.byteLength : 0;
    const nextUsed = this._usedBytes - prevBytes + record.byteLength;
    if (nextUsed > this.quotaBytes) {
      const err = new Error('Simulated QuotaExceededError');
      err.name = 'QuotaExceededError';
      throw err;
    }
    this._map.set(record.key, {
      ...record,
      bytes: new Uint8Array(record.bytes),
    });
    this._usedBytes = nextUsed;
    return true;
  }

  async delete(key) {
    if (this.failOpen) return false;
    const prev = this._map.get(key);
    if (!prev) return false;
    this._usedBytes -= prev.byteLength;
    this._map.delete(key);
    return true;
  }

  async deleteByDataset(datasetId, keepVersion = null) {
    if (this.failOpen) return { removedCount: 0, removedBytes: 0 };
    let removedCount = 0;
    let removedBytes = 0;
    for (const [k, v] of this._map.entries()) {
      if (v.datasetId === datasetId && (keepVersion === null || v.version !== keepVersion)) {
        this._map.delete(k);
        this._usedBytes -= v.byteLength;
        removedCount += 1;
        removedBytes += v.byteLength;
      }
    }
    return { removedCount, removedBytes };
  }

  async listMeta() {
    if (this.failOpen) return [];
    const out = [];
    for (const v of this._map.values()) {
      out.push({
        key: v.key,
        datasetId: v.datasetId,
        version: v.version,
        byteLength: v.byteLength,
        lastAccess: v.lastAccess,
      });
    }
    return out;
  }

  async clear() {
    this._map.clear();
    this._usedBytes = 0;
  }
}

/**
 * Byte-bounded persistent cache for compressed COG blocks, Zarr chunks, and HTTP ranges.
 */
export class PersistentRangeCache {
  constructor({
    backend = new IndexedDbBackend(),
    maxBytes = DEFAULT_MAX_BYTES,
    maxEntries = DEFAULT_MAX_ENTRIES,
    maxEntryBytes = DEFAULT_MAX_ENTRY_BYTES,
  } = {}) {
    this.backend = backend;
    this.maxBytes = maxBytes;
    this.maxEntries = maxEntries;
    this.maxEntryBytes = maxEntryBytes;

    // In-memory index for O(1) LRU eviction and active-version tracking without scanning IDB
    this._index = new Map(); // key -> { datasetId, version, byteLength, lastAccess }
    this._datasetVersions = new Map(); // datasetId -> latest known version
    this._usedBytes = 0;
    this._tick = 0;
    this._hydrated = false;

    this._stats = {
      hits: 0,
      misses: 0,
      bytesServedFromCache: 0,
      bytesStored: 0,
      evictions: 0,
      invalidations: 0,
      quotaErrors: 0,
    };
  }

  /**
   * Hydrate the in-memory metadata index from persistent storage (call once after reload).
   */
  async hydrate() {
    if (this._hydrated) return;
    this._hydrated = true;
    const metas = await this.backend.listMeta();
    this._index.clear();
    this._datasetVersions.clear();
    this._usedBytes = 0;
    let maxAccess = 0;
    for (const m of metas) {
      this._index.set(m.key, {
        datasetId: m.datasetId,
        version: m.version,
        byteLength: m.byteLength,
        lastAccess: m.lastAccess,
      });
      this._usedBytes += m.byteLength;
      if (m.lastAccess > maxAccess) maxAccess = m.lastAccess;
      const prev = this._datasetVersions.get(m.datasetId);
      if (!prev || m.lastAccess >= prev.lastAccess) {
        this._datasetVersions.set(m.datasetId, {
          version: m.version,
          lastAccess: m.lastAccess,
        });
      }
    }
    this._tick = maxAccess;
  }

  /**
   * Return the latest known validator for `datasetId`, if any.
   * @param {string} datasetId
   */
  knownVersion(datasetId) {
    return this._datasetVersions.get(datasetId)?.version ?? null;
  }

  /**
   * Record that `datasetId` currently has validator `version`. If a different version was
   * previously cached, invalidate all stale entries for `datasetId`.
   */
  async observeVersion(datasetId, version) {
    await this.hydrate();
    if (!version) return;
    const prev = this._datasetVersions.get(datasetId);
    if (prev && prev.version !== version) {
      const { removedCount } = await this.backend.deleteByDataset(datasetId, version);
      for (const [k, meta] of this._index.entries()) {
        if (meta.datasetId === datasetId && meta.version !== version) {
          this._usedBytes -= meta.byteLength;
          this._index.delete(k);
        }
      }
      this._stats.invalidations += removedCount;
    }
    this._datasetVersions.set(datasetId, { version, lastAccess: ++this._tick });
  }

  /**
   * Look up a cached entry by `(datasetId, version, rangeKey)`.
   * If `version` is omitted, uses the latest known version for `datasetId`.
   */
  async get(datasetId, rangeKey, version = null) {
    await this.hydrate();
    const resolvedVersion = version ?? this.knownVersion(datasetId);
    if (!resolvedVersion) {
      this._stats.misses += 1;
      return null;
    }
    const key = makePersistentKey(datasetId, resolvedVersion, rangeKey);
    const meta = this._index.get(key);
    if (!meta) {
      this._stats.misses += 1;
      return null;
    }
    const rec = await this.backend.get(key);
    if (!rec || !rec.bytes) {
      // Entry was evicted externally by the browser
      this._usedBytes -= meta.byteLength;
      this._index.delete(key);
      this._stats.misses += 1;
      return null;
    }
    meta.lastAccess = ++this._tick;
    this._stats.hits += 1;
    this._stats.bytesServedFromCache += rec.byteLength;
    return rec;
  }

  /**
   * Store a compressed block / chunk / byte range under `(datasetId, version, rangeKey)`.
   */
  async put({
    datasetId,
    version,
    rangeKey,
    bytes,
    status = 206,
    contentRange = null,
    contentType = null,
    etag = null,
    lastModified = null,
  }) {
    await this.hydrate();
    if (!datasetId || !version || !rangeKey || !bytes) return false;
    const payload = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const byteLength = payload.byteLength;
    if (byteLength === 0 || byteLength > this.maxEntryBytes || byteLength > this.maxBytes) {
      return false;
    }

    await this.observeVersion(datasetId, version);
    const key = makePersistentKey(datasetId, version, rangeKey);
    const prev = this._index.get(key);
    const prevBytes = prev ? prev.byteLength : 0;

    await this._evictToFit(byteLength - prevBytes, prev ? 0 : 1);

    const record = {
      key,
      datasetId,
      version,
      rangeKey,
      bytes: payload,
      byteLength,
      status,
      contentRange,
      contentType,
      etag,
      lastModified,
      lastAccess: ++this._tick,
    };

    try {
      const ok = await this.backend.put(record);
      if (!ok) return false;
    } catch (err) {
      if (err && (err.name === 'QuotaExceededError' || /quota/i.test(String(err.message)))) {
        this._stats.quotaErrors += 1;
        // Free half the cache and retry once; if still over quota, degrade gracefully
        await this._evictFraction(0.5);
        try {
          const retryOk = await this.backend.put(record);
          if (!retryOk) return false;
        } catch {
          this._stats.quotaErrors += 1;
          return false;
        }
      } else {
        return false;
      }
    }

    this._usedBytes = this._usedBytes - prevBytes + byteLength;
    this._index.set(key, {
      datasetId,
      version,
      byteLength,
      lastAccess: record.lastAccess,
    });
    this._stats.bytesStored += byteLength;
    return true;
  }

  async _evictToFit(additionalBytes, additionalEntries) {
    if (
      this._usedBytes + additionalBytes <= this.maxBytes &&
      this._index.size + additionalEntries <= this.maxEntries
    ) {
      return;
    }
    const entries = Array.from(this._index.entries()).sort(
      (a, b) => a[1].lastAccess - b[1].lastAccess,
    );
    for (const [key, meta] of entries) {
      if (
        this._usedBytes + additionalBytes <= this.maxBytes &&
        this._index.size + additionalEntries <= this.maxEntries
      ) {
        break;
      }
      await this.backend.delete(key);
      this._usedBytes -= meta.byteLength;
      this._index.delete(key);
      this._stats.evictions += 1;
    }
  }

  async _evictFraction(fraction) {
    const entries = Array.from(this._index.entries()).sort(
      (a, b) => a[1].lastAccess - b[1].lastAccess,
    );
    const target = Math.max(1, Math.ceil(entries.length * fraction));
    for (let i = 0; i < target && i < entries.length; i += 1) {
      const [key, meta] = entries[i];
      await this.backend.delete(key);
      this._usedBytes -= meta.byteLength;
      this._index.delete(key);
      this._stats.evictions += 1;
    }
  }

  async clear() {
    await this.backend.clear();
    this._index.clear();
    this._datasetVersions.clear();
    this._usedBytes = 0;
  }

  stats() {
    return {
      ...this._stats,
      entries: this._index.size,
      usedBytes: this._usedBytes,
    };
  }
}

/**
 * Wrap a `fetch` function with `PersistentRangeCache` for CORS-safe `GET` requests
 * (byte-range `206` responses and small versioned metadata `200` responses).
 *
 * Returns `{ fetch: wrappedFetch, restore() }`.
 */
export function wrapFetchWithPersistentCache(
  cache,
  baseFetch = globalThis.fetch.bind(globalThis),
) {
  const wrappedFetch = async function cachedFetch(input, init) {
    const isRequest = typeof Request !== 'undefined' && input instanceof Request;
    const url = isRequest ? input.url : String(input);
    const method = (init?.method || (isRequest ? input.method : 'GET') || 'GET').toUpperCase();

    // Only cache GET requests for http(s) URLs
    if (method !== 'GET' || !/^https?:\/\//i.test(url)) {
      return baseFetch(input, init);
    }

    const cacheMode = (init?.cache || (isRequest ? input.cache : 'default') || 'default').toLowerCase();
    const bypassLookup =
      cacheMode === 'reload' || cacheMode === 'no-store' || cacheMode === 'no-cache';

    const reqHeaders = new Headers(
      init?.headers ?? (isRequest ? input.headers : undefined),
    );
    const rangeHeader = reqHeaders.get('range');
    const rangeKey = normalizeRangeKey(rangeHeader);
    const ifMatch = reqHeaders.get('if-match');
    const requestedVersion = ifMatch ? `etag:${ifMatch.trim()}` : null;

    // Try persistent cache lookup first unless the caller explicitly requested revalidation
    if (!bypassLookup) {
      const hit = await cache.get(url, rangeKey, requestedVersion);
      if (hit) {
        const respHeaders = new Headers();
        if (hit.contentRange) respHeaders.set('content-range', hit.contentRange);
        if (hit.contentType) respHeaders.set('content-type', hit.contentType);
        if (hit.etag) respHeaders.set('etag', hit.etag);
        if (hit.lastModified) respHeaders.set('last-modified', hit.lastModified);
        respHeaders.set('content-length', String(hit.byteLength));
        return new Response(hit.bytes, {
          status: hit.status || (hit.contentRange ? 206 : 200),
          headers: respHeaders,
        });
      }
    }

    const resp = await baseFetch(input, init);
    const nonReusable = isNoStore(resp.headers);
    if (
      cacheMode !== 'no-store' &&
      (resp.status === 200 || resp.status === 206) &&
      !nonReusable
    ) {
      // Never buffer an unbounded 200 OK fallback to a Range request here; let SharedFetchPool's
      // bounded ReadableStream.cancel cap handle it instead of draining the whole object into RAM.
      if (rangeHeader && resp.status === 200) {
        return resp;
      }
      // Also skip buffering 200 OK metadata responses whose declared Content-Length exceeds maxEntryBytes.
      if (resp.status === 200) {
        const cl = resp.headers.get('content-length');
        const clNum = cl !== null ? Number(cl) : NaN;
        if (Number.isFinite(clNum) && clNum > cache.maxEntryBytes) {
          return resp;
        }
      }
      const version = extractValidator(resp.headers);
      if (version) {
        const buf = new Uint8Array(await resp.arrayBuffer());
        let cacheable = true;
        if (resp.status === 206) {
          const cr = resp.headers.get('content-range');
          const m = cr && /^bytes\s+(\d+)-(\d+)\/(\d+|\*)$/i.exec(cr.trim());
          if (m) {
            const expectedLen = Number(m[2]) - Number(m[1]) + 1;
            if (!Number.isFinite(expectedLen) || expectedLen <= 0 || buf.byteLength !== expectedLen) {
              cacheable = false;
            }
          } else {
            // Content-Range is not CORS-safelisted; validate against requested Range length instead.
            const rm = rangeHeader && /^bytes=(\d+)-(\d+)$/i.exec(rangeHeader.trim());
            if (!rm) {
              cacheable = false;
            } else {
              const expectedLen = Number(rm[2]) - Number(rm[1]) + 1;
              if (!Number.isFinite(expectedLen) || expectedLen <= 0 || buf.byteLength !== expectedLen) {
                cacheable = false;
              }
            }
          }
        }
        if (cacheable) {
          await cache.put({
            datasetId: url,
            version,
            rangeKey,
            bytes: buf,
            status: resp.status,
            contentRange: resp.headers.get('content-range'),
            contentType: resp.headers.get('content-type'),
            etag: resp.headers.get('etag'),
            lastModified: resp.headers.get('last-modified'),
          });
        }
        return new Response(buf, {
          status: resp.status,
          statusText: resp.statusText,
          headers: resp.headers,
        });
      }
    }
    return resp;
  };

  return wrappedFetch;
}
