/**
 * Shared fetch deduplication, ref-counted AbortController cancellation, and byte-bounded
 * compressed-range reuse cache for multi-worker WASM tile rendering (`#1385`, `#1393`).
 *
 * Key properties:
 * - Multiple concurrent tiles/workers requesting the same `(url, range)` share one origin
 *   `fetch()` and one `AbortController`.
 * - Canceling an obsolete tile removes only that consumer; the underlying `fetch()` is
 *   aborted ONLY when its final consumer cancels.
 * - Queued requests (when `queueDelayMs > 0`) that cancel before dispatch are pruned
 *   without ever hitting the origin.
 * - Completed `206` range spans (including coalesced multi-block spans) are stored in a
 *   byte-bounded LRU cache; subsequent sub-range requests covered by a cached span are
 *   sliced directly from memory with 0 origin GETs.
 */

export const DEFAULT_MAX_CACHE_BYTES = 32 * 1024 * 1024; // 32 MiB
export const MAX_RANGE_FALLBACK_200_BYTES = 4 * 1024 * 1024; // Mirror WasmByteStore #1383 cap on 200 OK fallback

/**
 * Read a `200 OK` response body received for a `Range:` request with a hard `maxBytes` cap,
 * canceling the `ReadableStream` immediately if the server ignores `Range` on a large file.
 */
async function readBounded200ForRange(resp, maxBytes) {
  const clHeader = resp.headers.get('content-length');
  const cl = clHeader !== null ? Number(clHeader) : NaN;
  if (Number.isFinite(cl) && cl > maxBytes) {
    try {
      await resp.body?.cancel();
    } catch {
      // ignore cancel errors
    }
    return { bytes: new Uint8Array(0), capped: true, contentLength: cl };
  }
  if (!resp.body || typeof resp.body.getReader !== 'function') {
    const buf = new Uint8Array(await resp.arrayBuffer());
    if (buf.byteLength > maxBytes) {
      return { bytes: new Uint8Array(0), capped: true, contentLength: buf.byteLength };
    }
    return { bytes: buf, capped: false, contentLength: buf.byteLength };
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let total = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel().catch(() => {});
        return {
          bytes: new Uint8Array(0),
          capped: true,
          contentLength: Number.isFinite(cl) ? cl : total,
        };
      }
      chunks.push(value);
    }
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // ignore
    }
  }
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return { bytes: out, capped: false, contentLength: total };
}

function makeAbortError() {
  const err = new Error('The operation was aborted.');
  err.name = 'AbortError';
  return err;
}

/**
 * Parse an explicit HTTP `Range: bytes=start-end` header into `{ start, end }` (inclusive).
 * Returns `null` for suffix ranges (`bytes=-N`) or non-range requests.
 */
export function parseExplicitRange(rangeHeader) {
  if (!rangeHeader) return null;
  const m = /^bytes=(\d+)-(\d+)$/i.exec(String(rangeHeader).trim());
  if (!m) return null;
  const start = Number(m[1]);
  const end = Number(m[2]);
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || end < start) return null;
  return { start, end };
}

/**
 * Parse `Content-Range: bytes start-end/total` into `{ start, end, total }`.
 */
export function parseContentRange(header) {
  if (!header) return null;
  const m = /^bytes\s+(\d+)-(\d+)\/(\d+|\*)$/i.exec(String(header).trim());
  if (!m) return null;
  const start = Number(m[1]);
  const end = Number(m[2]);
  const total = m[3] === '*' ? null : Number(m[3]);
  return { start, end, total };
}

function getValidator(headers) {
  if (!headers) return null;
  const etag = headers.get('etag');
  if (etag) return `etag:${etag.trim()}`;
  const lm = headers.get('last-modified');
  if (lm) return `lm:${lm.trim()}`;
  return null;
}

function isNonReusable(headers) {
  const cc = headers?.get('cache-control');
  return typeof cc === 'string' && /\bno-store\b/i.test(cc);
}

function normalizeRangeKey(rangeHeader) {
  return rangeHeader ? String(rangeHeader).trim().toLowerCase().replace(/\s+/g, '') : 'full';
}

/**
 * Shared fetch + ref-counted cancellation + byte-bounded compressed-span LRU cache
 * with optional L2 `PersistentRangeCache` (IndexedDB) backing tier.
 */
export class SharedFetchPool {
  constructor({
    baseFetch = globalThis.fetch.bind(globalThis),
    maxCacheBytes = DEFAULT_MAX_CACHE_BYTES,
    queueDelayMs = 0,
    persistentCache = null,
  } = {}) {
    this.baseFetch = baseFetch;
    this.maxCacheBytes = maxCacheBytes;
    this.queueDelayMs = queueDelayMs;
    this.persistentCache = persistentCache;

    // LRU map: cacheKey -> { url, start, end, total, bytes, etag, lastModified, validator, status, contentType }
    this._cache = new Map();
    // Per-URL list of cached range keys for sub-range covering lookups
    this._urlSpans = new Map();
    this._urlVersion = new Map();
    this._usedBytes = 0;

    // Active in-flight shared fetches: flightKey -> { consumers, controller }
    this._inFlight = new Map();
    this._pendingPersistentWrites = new Set();

    this._stats = {
      cacheHitsExact: 0,
      cacheHitsSubrange: 0,
      persistentCacheHits: 0,
      inFlightDedupHits: 0,
      originDispatches: 0,
      prunedBeforeDispatch: 0,
      abortedOriginFetches: 0,
      sharedFetchesPreserved: 0,
      evictions: 0,
      versionInvalidations: 0,
      bytesServedFromCache: 0,
      bytesSavedByDedup: 0,
    };
  }

  /**
   * Wait for any in-flight background L2 persistent cache writes to finish.
   */
  async flushPersistentWrites() {
    if (this._pendingPersistentWrites.size === 0) return;
    await Promise.allSettled(Array.from(this._pendingPersistentWrites));
  }

  _touch(key, entry) {
    this._cache.delete(key);
    this._cache.set(key, entry);
  }

  _evictToFit(incomingBytes) {
    if (incomingBytes > this.maxCacheBytes) return false;
    while (this._usedBytes + incomingBytes > this.maxCacheBytes && this._cache.size > 0) {
      const oldestKey = this._cache.keys().next().value;
      const oldest = this._cache.get(oldestKey);
      this._cache.delete(oldestKey);
      this._usedBytes -= oldest.bytes.byteLength;
      const set = this._urlSpans.get(oldest.url);
      if (set) {
        set.delete(oldestKey);
        if (set.size === 0) this._urlSpans.delete(oldest.url);
      }
      this._stats.evictions += 1;
    }
    return true;
  }

  _invalidateUrl(url) {
    const keys = this._urlSpans.get(url);
    if (!keys) return;
    for (const k of keys) {
      const entry = this._cache.get(k);
      if (entry) {
        this._usedBytes -= entry.bytes.byteLength;
        this._cache.delete(k);
        this._stats.versionInvalidations += 1;
      }
    }
    this._urlSpans.delete(url);
  }

  _matchesIfMatch(entry, ifMatch) {
    if (!ifMatch || ifMatch === '*') return true;
    return !!entry.etag && entry.etag.trim() === ifMatch;
  }

  _lookupCache(url, rangeHeader, explicitRange, ifMatch = null) {
    const exactKey = `${url}\0${rangeHeader ? rangeHeader.trim().toLowerCase() : 'full'}`;
    const exact = this._cache.get(exactKey);
    if (exact && this._matchesIfMatch(exact, ifMatch)) {
      this._touch(exactKey, exact);
      this._stats.cacheHitsExact += 1;
      this._stats.bytesServedFromCache += exact.bytes.byteLength;
      return {
        bytes: exact.bytes,
        status: exact.status,
        start: exact.start,
        end: exact.end,
        total: exact.total,
        etag: exact.etag,
        lastModified: exact.lastModified,
        contentType: exact.contentType,
      };
    }

    // Sub-range covering lookup: reuse bytes already downloaded inside a wider coalesced span
    if (explicitRange) {
      const spanKeys = this._urlSpans.get(url);
      if (spanKeys) {
        for (const k of spanKeys) {
          const entry = this._cache.get(k);
          if (
            entry &&
            this._matchesIfMatch(entry, ifMatch) &&
            entry.start !== null &&
            entry.end !== null &&
            explicitRange.start >= entry.start &&
            explicitRange.end <= entry.end
          ) {
            this._touch(k, entry);
            const relStart = explicitRange.start - entry.start;
            const relEnd = explicitRange.end - entry.start + 1;
            const slice = entry.bytes.subarray(relStart, relEnd);
            this._stats.cacheHitsSubrange += 1;
            this._stats.bytesServedFromCache += slice.byteLength;
            return {
              bytes: slice,
              status: 206,
              start: explicitRange.start,
              end: explicitRange.end,
              total: entry.total,
              etag: entry.etag,
              lastModified: entry.lastModified,
              contentType: entry.contentType,
            };
          }
        }
      }
    }
    return null;
  }

  _storeCache(url, rangeHeader, payload) {
    if (this.maxCacheBytes <= 0 || payload.bytes.byteLength === 0) return;
    if (payload.validator) {
      const prevVer = this._urlVersion.get(url);
      if (prevVer && prevVer !== payload.validator) {
        this._invalidateUrl(url);
      }
      this._urlVersion.set(url, payload.validator);
    }
    const key = `${url}\0${rangeHeader ? rangeHeader.trim().toLowerCase() : 'full'}`;
    const prev = this._cache.get(key);
    if (prev) {
      this._usedBytes -= prev.bytes.byteLength;
      this._cache.delete(key);
    }
    if (!this._evictToFit(payload.bytes.byteLength)) return;

    this._cache.set(key, payload);
    this._usedBytes += payload.bytes.byteLength;
    let set = this._urlSpans.get(url);
    if (!set) {
      set = new Set();
      this._urlSpans.set(url, set);
    }
    set.add(key);
  }

  _buildResponse(rec) {
    const headers = new Headers();
    if (rec.status === 206 && rec.start !== null && rec.end !== null) {
      headers.set('content-range', `bytes ${rec.start}-${rec.end}/${rec.total ?? '*'}`);
    }
    if (rec.etag) headers.set('etag', rec.etag);
    if (rec.lastModified) headers.set('last-modified', rec.lastModified);
    if (rec.contentType) headers.set('content-type', rec.contentType);
    headers.set(
      'content-length',
      String(rec.capped200 && rec.total != null ? rec.total : rec.bytes.byteLength),
    );
    // Copy slice into an independent Uint8Array view so callers cannot alias cache storage
    return new Response(new Uint8Array(rec.bytes), {
      status: rec.status,
      headers,
    });
  }

  /**
   * Drop-in `fetch(input, init)` with shared in-flight dedup, ref-counted AbortSignal
   * cancellation, and byte-bounded compressed-range reuse.
   */
  async fetch(input, init = {}) {
    const isRequest = typeof Request !== 'undefined' && input instanceof Request;
    const url = isRequest ? input.url : String(input);
    const method = (init.method || (isRequest ? input.method : 'GET') || 'GET').toUpperCase();
    const signal = init.signal || (isRequest ? input.signal : undefined);

    if (signal?.aborted) {
      this._stats.prunedBeforeDispatch += 1;
      throw makeAbortError();
    }

    if (method !== 'GET' || !/^https?:\/\//i.test(url)) {
      return this.baseFetch(input, init);
    }

    const cacheMode = (init.cache || (isRequest ? input.cache : 'default') || 'default').toLowerCase();
    const bypassLookup =
      cacheMode === 'reload' || cacheMode === 'no-store' || cacheMode === 'no-cache';

    const reqHeaders = new Headers(init.headers ?? (isRequest ? input.headers : undefined));
    const rangeHeader = reqHeaders.get('range');
    const explicitRange = parseExplicitRange(rangeHeader);
    const ifMatch = reqHeaders.get('if-match')?.trim() || null;

    // 1. Check L1 in-memory compressed-range cache (exact or covered sub-range, synchronous)
    if (!bypassLookup) {
      const cached = this._lookupCache(url, rangeHeader, explicitRange, ifMatch);
      if (cached) {
        return this._buildResponse(cached);
      }
    }

    // 2. Optional pre-dispatch batching queue: if caller aborts during queueDelayMs,
    //    prune before ever touching L2/network!
    if (this.queueDelayMs > 0) {
      await new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          signal?.removeEventListener('abort', onAbort);
          resolve();
        }, this.queueDelayMs);
        const onAbort = () => {
          clearTimeout(timer);
          this._stats.prunedBeforeDispatch += 1;
          reject(makeAbortError());
        };
        signal?.addEventListener('abort', onAbort, { once: true });
      });
      // Re-check cache after queue delay in case an earlier flight populated it
      if (!bypassLookup) {
        const cachedAfter = this._lookupCache(url, rangeHeader, explicitRange, ifMatch);
        if (cachedAfter) return this._buildResponse(cachedAfter);
      }
    }

    // 3. Join an existing shared in-flight fetch (deduping BOTH L2 IndexedDB lookups and
    //    origin GETs synchronously across concurrent workers!) or start a new one.
    const flightKey = `${url}\0${rangeHeader ? rangeHeader.trim().toLowerCase() : 'full'}\0${ifMatch || ''}\0${bypassLookup ? 'reload' : ''}`;
    let flight = this._inFlight.get(flightKey);
    let isFollower = false;

    if (!flight) {
      const controller = new AbortController();
      const consumers = new Set();

      const forwardHeaders = new Headers(reqHeaders);
      const flightRef = { consumers, controller, promise: null };
      flightRef.promise = (async () => {
        try {
          // 3a. Check L2 persistent cache (IndexedDB) once per deduped flight
          if (!bypassLookup && this.persistentCache) {
            const rangeKey = normalizeRangeKey(rangeHeader);
            const requestedVersion = ifMatch && ifMatch !== '*' ? `etag:${ifMatch}` : null;
            let hit = null;
            try {
              hit = await this.persistentCache.get(url, rangeKey, requestedVersion);
            } catch {
              // Degrade gracefully to origin fetch if the L2 backend throws
              hit = null;
            }
            if (hit) {
              const cr = parseContentRange(hit.contentRange);
              const status = hit.status || (cr ? 206 : 200);
              const is200 = status === 200;
              const spanStart = is200 ? 0 : cr ? cr.start : explicitRange ? explicitRange.start : null;
              const spanEnd = is200
                ? (hit.bytes.byteLength > 0 ? hit.bytes.byteLength - 1 : 0)
                : cr
                  ? cr.end
                  : explicitRange
                    ? explicitRange.end
                    : null;
              const valid206 =
                status === 206 &&
                spanStart !== null &&
                spanEnd !== null &&
                spanEnd >= spanStart &&
                hit.bytes.byteLength === spanEnd - spanStart + 1;
              if (is200 || valid206) {
                const record = {
                  url,
                  start: spanStart,
                  end: spanEnd,
                  total: cr ? cr.total : is200 ? hit.bytes.byteLength : null,
                  bytes: hit.bytes,
                  status,
                  etag: hit.etag || null,
                  lastModified: hit.lastModified || null,
                  validator: hit.version || null,
                  contentType: hit.contentType || null,
                  capped200: false,
                };
                this._stats.persistentCacheHits += 1;
                this._stats.bytesServedFromCache += record.bytes.byteLength;
                this._storeCache(url, is200 ? null : rangeHeader, record);
                return record;
              }
            }
          }

          this._stats.originDispatches += 1;
          const resp = await this.baseFetch(url, {
            method: 'GET',
            headers: forwardHeaders,
            signal: controller.signal,
            ...(cacheMode !== 'default' ? { cache: cacheMode } : {}),
          });
          let buf;
          let capped200 = false;
          let cappedContentLength = null;
          if (explicitRange && resp.status === 200) {
            const bounded = await readBounded200ForRange(resp, MAX_RANGE_FALLBACK_200_BYTES);
            buf = bounded.bytes;
            capped200 = bounded.capped;
            cappedContentLength = bounded.contentLength;
          } else {
            buf = new Uint8Array(await resp.arrayBuffer());
          }
          if (resp.status === 412 && ifMatch) {
            this._invalidateUrl(url);
            if (typeof this.persistentCache?.invalidateDataset === 'function') {
              await this.persistentCache.invalidateDataset(url).catch(() => {});
            }
          }
          const cr = parseContentRange(resp.headers.get('content-range'));
          const is200 = resp.status === 200;
          const is206 = resp.status === 206;
          // A 200 OK body ALWAYS begins at byte 0, never at explicitRange.start.
          // A 206 Partial Content body is validated against Content-Range when exposed, or
          // against explicitRange length when Content-Range is omitted by CORS.
          const spanStart = is200 ? 0 : cr ? cr.start : explicitRange ? explicitRange.start : null;
          const spanEnd = is200
            ? (buf.byteLength > 0 ? buf.byteLength - 1 : 0)
            : cr
              ? cr.end
              : explicitRange
                ? explicitRange.end
                : null;
          const valid206Span =
            is206 &&
            spanStart !== null &&
            spanEnd !== null &&
            spanEnd >= spanStart &&
            buf.byteLength === spanEnd - spanStart + 1;
          const record = {
            url,
            start: spanStart,
            end: spanEnd,
            total: cr
              ? cr.total
              : is200
                ? (cappedContentLength ?? buf.byteLength)
                : null,
            bytes: buf,
            status: resp.status,
            etag: resp.headers.get('etag'),
            lastModified: resp.headers.get('last-modified'),
            validator: getValidator(resp.headers),
            contentType: resp.headers.get('content-type'),
            capped200,
          };
          const cacheable =
            cacheMode !== 'no-store' &&
            !capped200 &&
            !isNonReusable(resp.headers) &&
            (is200 || valid206Span);
          if (cacheable) {
            this._storeCache(url, is200 ? null : rangeHeader, record);
            // Write validated ranges (and small non-range metadata 200s) to L2 persistent cache
            // asynchronously so tile rendering never stalls on IndexedDB commits.
            if (
              this.persistentCache &&
              record.validator &&
              (valid206Span || (!rangeHeader && is200))
            ) {
              const p = Promise.resolve(
                this.persistentCache.put({
                  datasetId: url,
                  version: record.validator,
                  rangeKey: normalizeRangeKey(is200 ? null : rangeHeader),
                  bytes: record.bytes,
                  status: record.status,
                  contentRange: valid206Span
                    ? `bytes ${record.start}-${record.end}/${record.total ?? '*'}`
                    : null,
                  contentType: record.contentType,
                  etag: record.etag,
                  lastModified: record.lastModified,
                }),
              )
                .catch(() => {})
                .finally(() => {
                  this._pendingPersistentWrites.delete(p);
                });
              this._pendingPersistentWrites.add(p);
            }
          }
          return record;
        } finally {
          if (this._inFlight.get(flightKey) === flightRef) {
            this._inFlight.delete(flightKey);
          }
        }
      })();

      flight = flightRef;
      this._inFlight.set(flightKey, flight);
    } else {
      isFollower = true;
      this._stats.inFlightDedupHits += 1;
    }

    // 4. Register this consumer with ref-counted AbortSignal handling
    return new Promise((resolve, reject) => {
      const consumer = { settled: false };
      flight.consumers.add(consumer);

      const onAbort = () => {
        if (consumer.settled) return;
        consumer.settled = true;
        flight.consumers.delete(consumer);
        if (flight.consumers.size === 0) {
          if (this._inFlight.get(flightKey) === flight) {
            this._inFlight.delete(flightKey);
          }
          this._stats.abortedOriginFetches += 1;
          flight.controller.abort();
        } else {
          this._stats.sharedFetchesPreserved += 1;
        }
        reject(makeAbortError());
      };

      signal?.addEventListener('abort', onAbort, { once: true });

      flight.promise.then(
        (record) => {
          signal?.removeEventListener('abort', onAbort);
          if (consumer.settled) return;
          consumer.settled = true;
          flight.consumers.delete(consumer);
          if (isFollower) {
            this._stats.bytesSavedByDedup += record.bytes.byteLength;
          }
          resolve(this._buildResponse(record));
        },
        (err) => {
          signal?.removeEventListener('abort', onAbort);
          if (consumer.settled) return;
          consumer.settled = true;
          flight.consumers.delete(consumer);
          reject(err);
        },
      );
    });
  }

  clearCache() {
    this._cache.clear();
    this._urlSpans.clear();
    this._urlVersion.clear();
    this._usedBytes = 0;
  }

  stats() {
    return {
      ...this._stats,
      cachedSpans: this._cache.size,
      usedBytes: this._usedBytes,
      inFlight: this._inFlight.size,
    };
  }
}
