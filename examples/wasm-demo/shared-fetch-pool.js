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
export const DEFAULT_PREFLIGHT_WARM_TTL_MS = 5_000; // Matches Chromium's default 5 s CORS preflight cache TTL
export const DEFAULT_MAX_PREFLIGHT_WARM_ENTRIES = 256;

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

const ALLOWED_CACHE_MODES = new Set([
  'default',
  'no-store',
  'reload',
  'no-cache',
  'force-cache',
]);

/**
 * Whitelist browser `RequestInit.cache` modes safe for cross-origin CORS fetches
 * (specifically excluding `'only-if-cached'`, which throws on cross-origin requests).
 */
export function sanitizeCacheMode(mode) {
  return typeof mode === 'string' && ALLOWED_CACHE_MODES.has(mode) ? mode : undefined;
}

/**
 * Parse a `Cache-Control` `max-age=<seconds>` directive into milliseconds, or `null` when absent
 * or malformed. Negative values are clamped to `0`. When multiple `max-age` directives appear,
 * the minimum (most conservative) value wins.
 */
export function parseMaxAgeMs(headers) {
  const cc = headers?.get('cache-control');
  if (typeof cc !== 'string' || !cc) return null;
  let minSecs = null;
  const re = /(?:^|[,\s])max-age\s*=\s*"?(-?\d+)"?(?=$|[\s,;])/gi;
  let m;
  while ((m = re.exec(cc)) !== null) {
    const secs = Number(m[1]);
    if (!Number.isFinite(secs)) continue;
    const clamped = Math.max(0, secs);
    if (minSecs === null || clamped < minSecs) minSecs = clamped;
  }
  return minSecs !== null ? minSecs * 1000 : null;
}

/**
 * Parse an HTTP `Age` header (non-negative delta-seconds per RFC 9111 §5.1) into milliseconds,
 * returning `0` when absent or malformed.
 */
export function parseAgeMs(headers) {
  const age = headers?.get('age');
  if (typeof age !== 'string' || !age) return 0;
  const trimmed = age.trim();
  if (!/^\d+$/.test(trimmed)) return 0;
  const secs = Number(trimmed);
  return Number.isFinite(secs) && secs >= 0 ? secs * 1000 : 0;
}

/**
 * Returns `true` when `Cache-Control` forbids caching or requires origin revalidation on every
 * request (`no-store`, `no-cache`, `max-age<=0`, `s-maxage<=0`, or `must-revalidate` without a
 * positive `max-age`). Treating `s-maxage=0` as non-reusable is intentionally conservative
 * because `SharedFetchPool` acts as a cross-worker shared cache.
 */
export function isNonReusable(headers) {
  const cc = headers?.get('cache-control');
  if (typeof cc !== 'string' || !cc) return false;
  if (/(?:^|[,\s])(?:no-store|no-cache)(?=$|[\s,;])/i.test(cc)) return true;
  const ageRe = /(?:^|[,\s])(?:max-age|s-maxage)\s*=\s*"?(-?\d+)"?(?=$|[\s,;])/gi;
  let m;
  while ((m = ageRe.exec(cc)) !== null) {
    if (Number(m[1]) <= 0) return true;
  }
  if (/(?:^|[,\s])must-revalidate(?=$|[\s,;])/i.test(cc)) {
    const maxAgeMs = parseMaxAgeMs(headers);
    if (maxAgeMs === null || maxAgeMs <= 0) return true;
  }
  return false;
}

function matchesUrlPrefix(url, prefix) {
  if (url === prefix) return true;
  if (!url.startsWith(prefix)) return false;
  if (prefix.endsWith('/') || prefix.endsWith('?') || prefix.endsWith('#')) return true;
  const next = url[prefix.length];
  return next === '/' || next === '?' || next === '#';
}

const CORS_SAFELISTED_GET_HEADERS = new Set([
  'accept',
  'accept-language',
  'content-language',
]);

/**
 * Return `true` when `value` is a CORS-safelisted simple range header value per the
 * Fetch Standard (`https://fetch.spec.whatwg.org/#cors-safelisted-request-header`):
 * `"bytes=" 1*DIGIT "-" *DIGIT` (case-sensitive, no whitespace, length <= 128, and
 * `end >= start` when `end` is present). Suffix ranges (`bytes=-N`) and multi-range
 * values (`bytes=0-3,5-8`) are not safelisted and still trigger a CORS preflight.
 */
export function isSimpleRangeHeaderValue(value) {
  if (typeof value !== 'string' || value.length > 128) return false;
  const m = /^bytes=(\d+)-(\d*)$/.exec(value);
  if (!m) return false;
  if (m[2].length > 0 && BigInt(m[2]) < BigInt(m[1])) return false;
  return true;
}

/**
 * Compute a CORS preflight cache key `(url, sorted-non-safelisted-header-names)` for a GET
 * request, or `null` when the request is same-origin or requires no CORS preflight.
 */
export function computePreflightKey(url, headers) {
  if (typeof globalThis.location?.origin === 'string') {
    try {
      if (new URL(url).origin === globalThis.location.origin) {
        return null;
      }
    } catch {
      // Fall through for non-standard URLs
    }
  }
  const names = [];
  if (headers) {
    for (const [rawName, rawValue] of headers.entries()) {
      const name = rawName.toLowerCase();
      if (CORS_SAFELISTED_GET_HEADERS.has(name)) continue;
      if (name === 'range' && isSimpleRangeHeaderValue(rawValue)) continue;
      names.push(name);
    }
  }
  if (names.length === 0) return null;
  names.sort();
  return `${url}\0${names.join(',')}`;
}

function awaitWithAbort(promise, signal) {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(makeAbortError());
  return new Promise((resolve, reject) => {
    const onAbort = () => reject(makeAbortError());
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (v) => {
        signal.removeEventListener('abort', onAbort);
        resolve(v);
      },
      (e) => {
        signal.removeEventListener('abort', onAbort);
        reject(e);
      },
    );
  });
}

/**
 * Shared fetch + ref-counted cancellation + byte-bounded compressed-span LRU cache.
 */
export class SharedFetchPool {
  constructor({
    baseFetch = globalThis.fetch.bind(globalThis),
    maxCacheBytes = DEFAULT_MAX_CACHE_BYTES,
    queueDelayMs = 0,
    preflightGate = true,
    preflightWarmTtlMs = DEFAULT_PREFLIGHT_WARM_TTL_MS,
    maxPreflightWarmEntries = DEFAULT_MAX_PREFLIGHT_WARM_ENTRIES,
    now = () => Date.now(),
  } = {}) {
    this.baseFetch = baseFetch;
    this.maxCacheBytes = maxCacheBytes;
    this.queueDelayMs = queueDelayMs;
    this.preflightGate = preflightGate;
    this.preflightWarmTtlMs = preflightWarmTtlMs;
    this.maxPreflightWarmEntries = maxPreflightWarmEntries;
    this._now = now;

    // LRU map: cacheKey -> { url, start, end, total, bytes, etag, lastModified, validator, status, contentType }
    this._cache = new Map();
    // Per-URL list of cached range keys for sub-range covering lookups
    this._urlSpans = new Map();
    this._urlVersion = new Map();
    // Per-URL generation counters (+ global epoch on clearCache) to prevent pre-invalidation
    // or pre-reload in-flight requests from coalescing with newer requests or writing stale
    // bytes back into `_cache` after a fresher reload completes.
    this._globalGeneration = 0;
    this._urlGeneration = new Map();
    this._urlInvalidationGen = new Map();
    this._usedBytes = 0;

    // Active in-flight shared fetches: flightKey -> { consumers, controller }
    this._inFlight = new Map();
    // CORS preflight warm-up gate: serializes the first request per `(url, header-set)`
    // until response headers arrive so Chromium caches the OPTIONS preflight instead of
    // firing redundant parallel preflights across a cold tile burst.
    // Bounded LRU + TTL map: preflightKey -> expiresAtMs.
    this._preflightWarm = new Map();
    this._preflightGate = new Map();

    this._stats = {
      cacheHitsExact: 0,
      cacheHitsSubrange: 0,
      inFlightDedupHits: 0,
      originDispatches: 0,
      prunedBeforeDispatch: 0,
      abortedOriginFetches: 0,
      sharedFetchesPreserved: 0,
      preflightGateWaits: 0,
      evictions: 0,
      versionInvalidations: 0,
      bytesServedFromCache: 0,
      bytesSavedByDedup: 0,
    };
  }

  _isPreflightWarm(key) {
    if (this.preflightWarmTtlMs <= 0 || this.maxPreflightWarmEntries <= 0) return false;
    const expiresAt = this._preflightWarm.get(key);
    if (expiresAt === undefined) return false;
    if (this._now() >= expiresAt) {
      this._preflightWarm.delete(key);
      return false;
    }
    return true;
  }

  _markPreflightWarm(key) {
    if (this.preflightWarmTtlMs <= 0 || this.maxPreflightWarmEntries <= 0) return;
    this._preflightWarm.delete(key);
    this._preflightWarm.set(key, this._now() + this.preflightWarmTtlMs);
    while (this._preflightWarm.size > this.maxPreflightWarmEntries) {
      const oldestKey = this._preflightWarm.keys().next().value;
      this._preflightWarm.delete(oldestKey);
    }
  }

  _touch(key, entry) {
    this._cache.delete(key);
    this._cache.set(key, entry);
  }

  _getUrlGeneration(url) {
    return `${this._globalGeneration}:${this._urlGeneration.get(url) || 0}`;
  }

  _getExplicitInvalidationGen(url) {
    return `${this._globalGeneration}:${this._urlInvalidationGen.get(url) || 0}`;
  }

  _bumpUrlGeneration(url, { explicit = false } = {}) {
    const next = (this._urlGeneration.get(url) || 0) + 1;
    this._urlGeneration.set(url, next);
    if (explicit) {
      const nextExplicit = (this._urlInvalidationGen.get(url) || 0) + 1;
      this._urlInvalidationGen.set(url, nextExplicit);
    }
    if (this._urlGeneration.size > 4096 && this._inFlight.size === 0) {
      this._globalGeneration += 1;
      this._urlGeneration.clear();
      this._urlInvalidationGen.clear();
    }
    return this._getUrlGeneration(url);
  }

  _deleteCacheKey(key, entry) {
    this._cache.delete(key);
    this._usedBytes -= entry.bytes.byteLength;
    const set = this._urlSpans.get(entry.url);
    if (set) {
      set.delete(key);
      if (set.size === 0) {
        this._urlSpans.delete(entry.url);
        this._urlVersion.delete(entry.url);
      }
    }
  }

  _evictToFit(incomingBytes) {
    if (incomingBytes > this.maxCacheBytes) return false;
    while (this._usedBytes + incomingBytes > this.maxCacheBytes && this._cache.size > 0) {
      const oldestKey = this._cache.keys().next().value;
      const oldest = this._cache.get(oldestKey);
      this._deleteCacheKey(oldestKey, oldest);
      this._stats.evictions += 1;
    }
    return true;
  }

  _invalidateUrl(url, { countAsVersion = true } = {}) {
    const keys = this._urlSpans.get(url);
    if (!keys) return 0;
    let removed = 0;
    for (const k of keys) {
      const entry = this._cache.get(k);
      if (entry) {
        this._usedBytes -= entry.bytes.byteLength;
        this._cache.delete(k);
        if (countAsVersion) {
          this._stats.versionInvalidations += 1;
        }
        removed += 1;
      }
    }
    this._urlSpans.delete(url);
    return removed;
  }

  /**
   * Evict all cached spans and version metadata for an exact URL, and advance its generation
   * so in-flight pre-invalidation requests cannot write stale bytes back or coalesce with
   * subsequent requests. Returns the number of cached entries removed.
   */
  invalidateUrl(url) {
    this._bumpUrlGeneration(url, { explicit: true });
    const removed = this._invalidateUrl(url, { countAsVersion: false });
    this._urlVersion.delete(url);
    return removed;
  }

  /**
   * Evict all cached spans and version metadata for URLs matching `prefix` on a path/query
   * boundary, and advance generations for matching cached and in-flight URLs.
   * Returns the total number of cached entries removed.
   */
  invalidatePrefix(prefix) {
    if (!prefix) return 0;
    let removed = 0;
    const bumped = new Set();
    for (const url of Array.from(this._urlSpans.keys())) {
      if (matchesUrlPrefix(url, prefix)) {
        removed += this.invalidateUrl(url);
        bumped.add(url);
      }
    }
    for (const url of Array.from(this._urlVersion.keys())) {
      if (matchesUrlPrefix(url, prefix)) {
        this._urlVersion.delete(url);
        if (!bumped.has(url)) {
          this._bumpUrlGeneration(url, { explicit: true });
          bumped.add(url);
        }
      }
    }
    for (const flight of this._inFlight.values()) {
      if (flight.url && !bumped.has(flight.url) && matchesUrlPrefix(flight.url, prefix)) {
        this._bumpUrlGeneration(flight.url, { explicit: true });
        bumped.add(flight.url);
      }
    }
    return removed;
  }

  _isExpired(entry, nowMs) {
    return entry.expiresAt != null && nowMs >= entry.expiresAt;
  }

  _lookupCache(url, rangeHeader, explicitRange, ifMatch = null, ifUnmodifiedSince = null) {
    // Conditional requests with `If-Unmodified-Since` must validate at the origin.
    if (ifUnmodifiedSince) return null;
    // RFC 9110 §13.1.1: `If-Match` requires strong ETag comparison (weak `W/` ETags never match).
    const matchesIfMatch = (entry) =>
      !ifMatch ||
      (entry.etag &&
        !ifMatch.startsWith('W/') &&
        !entry.etag.startsWith('W/') &&
        entry.etag === ifMatch);

    const nowMs = this._now();
    const exactKey = `${url}\0${rangeHeader ? rangeHeader.trim().toLowerCase() : 'full'}`;
    const exact = this._cache.get(exactKey);
    if (exact) {
      if (this._isExpired(exact, nowMs)) {
        this._deleteCacheKey(exactKey, exact);
      } else if (matchesIfMatch(exact)) {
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
    }

    // Sub-range covering lookup: reuse bytes already downloaded inside a wider coalesced span
    if (explicitRange) {
      const spanKeys = this._urlSpans.get(url);
      if (spanKeys) {
        for (const k of Array.from(spanKeys)) {
          const entry = this._cache.get(k);
          if (!entry) continue;
          if (this._isExpired(entry, nowMs)) {
            this._deleteCacheKey(k, entry);
            continue;
          }
          if (
            matchesIfMatch(entry) &&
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
    if (payload.validator) {
      const prevVer = this._urlVersion.get(url);
      if (prevVer !== payload.validator) {
        if (prevVer) {
          this._invalidateUrl(url);
          this._urlVersion.delete(url);
        }
        this._bumpUrlGeneration(url);
      }
    }
    if (this.maxCacheBytes <= 0 || payload.bytes.byteLength === 0) return;
    const key = `${url}\0${rangeHeader ? rangeHeader.trim().toLowerCase() : 'full'}`;
    const prev = this._cache.get(key);
    if (prev) {
      this._usedBytes -= prev.bytes.byteLength;
      this._cache.delete(key);
      const prevSet = this._urlSpans.get(url);
      if (prevSet) {
        prevSet.delete(key);
        if (prevSet.size === 0) {
          this._urlSpans.delete(url);
        }
      }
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
    if (payload.validator) {
      this._urlVersion.set(url, payload.validator);
    }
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

    const reqHeaders = new Headers(init.headers ?? (isRequest ? input.headers : undefined));
    const rangeHeader = reqHeaders.get('range');
    const explicitRange = parseExplicitRange(rangeHeader);
    const ifMatch = reqHeaders.get('if-match')?.trim() || null;
    const ifUnmodifiedSince = reqHeaders.get('if-unmodified-since')?.trim() || null;
    const rawCacheMode =
      init.cache !== undefined ? init.cache : isRequest ? input.cache : undefined;
    const cacheMode = sanitizeCacheMode(rawCacheMode);
    const bypassCache =
      cacheMode === 'reload' ||
      cacheMode === 'no-cache' ||
      cacheMode === 'no-store' ||
      isNonReusable(reqHeaders);

    // 1. Check compressed-range cache (exact or covered sub-range)
    if (!bypassCache) {
      const cached = this._lookupCache(url, rangeHeader, explicitRange, ifMatch, ifUnmodifiedSince);
      if (cached) {
        return this._buildResponse(cached);
      }
    }

    // 2. Optional pre-dispatch batching queue: if caller aborts during queueDelayMs,
    //    prune before ever touching the network!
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
      if (signal?.aborted) {
        this._stats.prunedBeforeDispatch += 1;
        throw makeAbortError();
      }
      // Re-check cache after queue delay in case an earlier flight populated it
      if (!bypassCache) {
        const cachedAfter = this._lookupCache(
          url,
          rangeHeader,
          explicitRange,
          ifMatch,
          ifUnmodifiedSince
        );
        if (cachedAfter) return this._buildResponse(cachedAfter);
      }
    }

    // 3. Join an existing shared in-flight fetch or start a new one
    const baseFlightKey = `${url}\0${rangeHeader ? rangeHeader.trim().toLowerCase() : 'full'}\0${ifMatch || ''}\0${ifUnmodifiedSince || ''}\0${bypassCache ? cacheMode || 'revalidate' : ''}`;
    const makeFlightKey = (gen) => `${baseFlightKey}\0g${gen}`;
    const preflightKey = this.preflightGate ? computePreflightKey(url, reqHeaders) : null;
    let bypassPreflightGate = false;

    // 3a. CORS preflight warm-up gate: if a different range/request for the same
    //     `(url, non-safelisted-headers)` is currently warming the browser's OPTIONS
    //     preflight cache, wait for its headers to arrive before fanning out.
    while (
      preflightKey &&
      !bypassPreflightGate &&
      !this._inFlight.has(makeFlightKey(this._getUrlGeneration(url))) &&
      !this._isPreflightWarm(preflightKey)
    ) {
      const gate = this._preflightGate.get(preflightKey);
      if (!gate) break;
      this._stats.preflightGateWaits += 1;
      let gateOutcome;
      try {
        gateOutcome = await awaitWithAbort(gate, signal);
      } catch (err) {
        if (err?.name === 'AbortError') {
          this._stats.prunedBeforeDispatch += 1;
        }
        throw err;
      }
      if (signal?.aborted) {
        this._stats.prunedBeforeDispatch += 1;
        throw makeAbortError();
      }
      if (!bypassCache) {
        const cachedAfterGate = this._lookupCache(
          url,
          rangeHeader,
          explicitRange,
          ifMatch,
          ifUnmodifiedSince,
        );
        if (cachedAfterGate) return this._buildResponse(cachedAfterGate);
      }
      // If the leader failed with a real network/CORS error (not abort), let the woken
      // waiters dispatch concurrently instead of serializing timeouts one by one.
      if (gateOutcome === 'failed') {
        bypassPreflightGate = true;
        break;
      }
    }

    if (bypassCache) {
      this._invalidateUrl(url, { countAsVersion: false });
    }
    const dispatchGen = bypassCache
      ? this._bumpUrlGeneration(url, { explicit: true })
      : this._getUrlGeneration(url);
    const dispatchExplicitGen = this._getExplicitInvalidationGen(url);
    const flightKey = makeFlightKey(dispatchGen);
    let flight = this._inFlight.get(flightKey);
    if (flight?.aborted) {
      flight = undefined;
    }
    let isFollower = false;

    if (!flight) {
      const controller = new AbortController();
      const consumers = new Set();
      this._stats.originDispatches += 1;

      const isPreflightLeader = Boolean(
        preflightKey &&
          !bypassPreflightGate &&
          !this._isPreflightWarm(preflightKey) &&
          !this._preflightGate.has(preflightKey),
      );
      let resolveGate = null;
      let gatePromise = null;
      if (isPreflightLeader) {
        gatePromise = new Promise((resolve) => {
          resolveGate = resolve;
        });
        this._preflightGate.set(preflightKey, gatePromise);
      }
      let gateReleased = false;
      const releaseGate = (outcome) => {
        if (!isPreflightLeader || gateReleased) return;
        gateReleased = true;
        if (outcome === 'warmed') {
          this._markPreflightWarm(preflightKey);
        }
        if (this._preflightGate.get(preflightKey) === gatePromise) {
          this._preflightGate.delete(preflightKey);
        }
        resolveGate?.(outcome);
      };

      const forwardHeaders = new Headers(reqHeaders);
      const forwardInit = {
        method: 'GET',
        headers: forwardHeaders,
        signal: controller.signal,
      };
      if (cacheMode && cacheMode !== 'default') {
        forwardInit.cache = cacheMode;
      }
      const entry = { url, consumers, controller, promise: null, aborted: false, releaseGate };
      const promise = (async () => {
        try {
          const resp = await this.baseFetch(url, forwardInit);
          if (entry.aborted) {
            releaseGate('aborted');
            throw makeAbortError();
          }
          // Headers received -> browser has completed & cached the OPTIONS preflight.
          releaseGate('warmed');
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
          const cr = resp.status === 200 ? null : parseContentRange(resp.headers.get('content-range'));
          const maxAgeMs = parseMaxAgeMs(resp.headers);
          const ageMs = maxAgeMs !== null ? parseAgeMs(resp.headers) : 0;
          const nowAtStore = this._now();
          const remainingFreshMs = maxAgeMs !== null ? Math.max(0, maxAgeMs - ageMs) : null;
          const expiresAt = remainingFreshMs !== null ? nowAtStore + remainingFreshMs : null;
          const record = {
            url,
            start:
              resp.status === 200
                ? 0
                : cr
                  ? cr.start
                  : explicitRange && buf.byteLength > 0
                    ? explicitRange.start
                    : null,
            end:
              resp.status === 200
                ? buf.byteLength > 0
                  ? buf.byteLength - 1
                  : 0
                : cr
                  ? cr.end
                  : explicitRange && buf.byteLength > 0
                    ? explicitRange.start + buf.byteLength - 1
                    : null,
            total:
              resp.status === 200
                ? (cappedContentLength ?? buf.byteLength)
                : cr
                  ? cr.total
                  : null,
            bytes: buf,
            status: resp.status,
            etag: resp.headers.get('etag'),
            lastModified: resp.headers.get('last-modified'),
            validator: getValidator(resp.headers),
            contentType: resp.headers.get('content-type'),
            expiresAt,
            capped200,
          };
          if (!entry.aborted) {
            const sameGen = this._getUrlGeneration(url) === dispatchGen;
            const sameValidatorNoExplicitInvalidation =
              !sameGen &&
              this._getExplicitInvalidationGen(url) === dispatchExplicitGen &&
              Boolean(record.validator && this._urlVersion.get(url) === record.validator);
            if (sameGen || sameValidatorNoExplicitInvalidation) {
              if (isNonReusable(resp.headers) || (expiresAt !== null && expiresAt <= nowAtStore)) {
                this.invalidateUrl(url);
              } else if (
                !capped200 &&
                (resp.status === 200 || resp.status === 206) &&
                cacheMode !== 'no-store'
              ) {
                if (bypassCache) {
                  this._bumpUrlGeneration(url, { explicit: true });
                }
                this._storeCache(url, rangeHeader, record);
              } else if (
                resp.status === 412 ||
                (record.validator &&
                  this._urlVersion.has(url) &&
                  this._urlVersion.get(url) !== record.validator)
              ) {
                this.invalidateUrl(url);
              }
            }
          }
          return record;
        } catch (err) {
          releaseGate(controller.signal.aborted || err?.name === 'AbortError' ? 'aborted' : 'failed');
          throw err;
        } finally {
          releaseGate('failed');
          if (this._inFlight.get(flightKey) === entry) {
            this._inFlight.delete(flightKey);
          }
        }
      })();

      entry.promise = promise;
      flight = entry;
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
          flight.aborted = true;
          if (this._inFlight.get(flightKey) === flight) {
            this._inFlight.delete(flightKey);
          }
          flight.releaseGate?.('aborted');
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
    this._globalGeneration += 1;
    this._urlGeneration.clear();
    this._urlInvalidationGen.clear();
    this._cache.clear();
    this._urlSpans.clear();
    this._urlVersion.clear();
    this._preflightWarm.clear();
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
