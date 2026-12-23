/**
 * Shared fetch deduplication, ref-counted AbortController cancellation, and byte-bounded
 * compressed-range reuse cache for multi-worker WASM tile rendering (`#1385`, `#1393`).
 *
 * Key properties:
 * - Tiles/workers requesting the same URL and range with matching credentials, mode, and authorization share one origin
 *   `fetch()` and one `AbortController`.
 * - Canceling an obsolete tile removes only that consumer; the underlying `fetch()` is
 *   aborted ONLY when its final consumer cancels.
 * - Queued requests (when `queueDelayMs > 0`) that cancel before dispatch are pruned
 *   without ever hitting the origin.
 * - Completed `206` range spans (including coalesced multi-block spans) are stored in a
 *   byte-bounded LRU cache; subsequent sub-range requests covered by a cached span are
 *   sliced directly from memory with 0 origin GETs.
 */

const MAX_META_ENTRIES = 1024;
export const DEFAULT_MAX_CACHE_BYTES = 32 * 1024 * 1024; // 32 MiB
export const MAX_RANGE_FALLBACK_200_BYTES = 4 * 1024 * 1024; // Mirror WasmByteStore #1383 cap on 200 OK fallback
export const DEFAULT_PREFLIGHT_WARM_TTL_MS = 5_000; // Matches Chromium's default 5 s CORS preflight cache TTL
export const DEFAULT_MAX_PREFLIGHT_WARM_ENTRIES = 256;
export const MAX_ORIGIN_CONNECTIONS = 6; // Browser HTTP/1.1 per-origin socket limit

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

function isNullBodyStatus(status) {
  return status === 101 || status === 204 || status === 205 || status === 304;
}

// Once a consumer is detached, only its own reject callback can report build failures.
function resolveResponse(resolve, reject, build) {
  try {
    resolve(build());
  } catch (err) {
    reject(err);
  }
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

export function parseSuffixRange(rangeHeader) {
  const match = /^bytes=-(\d+)$/i.exec(String(rangeHeader).trim());
  const length = match && Number(match[1]);
  return Number.isSafeInteger(length) && length > 0 ? length : null;
}

// HTTP URLs always begin with a scheme. Keep the common default bucket URL-keyed.
function requestBucket(url, credentials, mode, headers) {
  const auth = headers.get('authorization');
  const proxyAuth = headers.get('proxy-authorization');
  return credentials === 'same-origin' && mode === 'cors' && auth === null && proxyAuth === null
    ? url
    : JSON.stringify([url, credentials, mode, auth, proxyAuth]);
}

function setMetadata(map, bucket, value) {
  map.set(bucket, value);
  if (map.size > MAX_META_ENTRIES) map.delete(map.keys().next().value);
}

function upperBoundStart(spans, start) {
  let lo = 0;
  let hi = spans.length;
  while (lo < hi) {
    const mid = lo + Math.floor((hi - lo) / 2);
    if (spans[mid].start <= start) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// Rebuild only the suffix affected by insertion or removal.
function updatePrefixEnds(spans, from) {
  let maxEnd = spans[from - 1]?.maxEnd ?? -1;
  let strongMaxEnd = spans[from - 1]?.strongMaxEnd ?? -1;
  for (let i = from; i < spans.length; i++) {
    const span = spans[i];
    maxEnd = Math.max(maxEnd, span.end ?? -1);
    span.maxEnd = maxEnd;
    if (getStrongEtag(span.etag)) strongMaxEnd = Math.max(strongMaxEnd, span.end ?? -1);
    span.strongMaxEnd = strongMaxEnd;
  }
}

function insertSpan(index, key, entry) {
  const spans = index.get(key) ?? [];
  const position = upperBoundStart(spans, entry.start);
  spans.splice(position, 0, entry);
  updatePrefixEnds(spans, position);
  index.set(key, spans);
}

function removeSpan(index, key, entry) {
  const spans = index.get(key);
  const position = spans.indexOf(entry);
  spans.splice(position, 1);
  if (spans.length) updatePrefixEnds(spans, position);
  else index.delete(key);
}

// Among starts <= range.start, the first prefix reaching range.end ends at a covering span.
function coveringSpan(spans, range, strongOnly = false) {
  const limit = upperBoundStart(spans, range.start);
  let lo = 0;
  let hi = limit;
  while (lo < hi) {
    const mid = lo + Math.floor((hi - lo) / 2);
    const maxEnd = strongOnly ? spans[mid].strongMaxEnd : spans[mid].maxEnd;
    if (maxEnd < range.end) lo = mid + 1;
    else hi = mid;
  }
  return lo < limit ? spans[lo] : null;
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

class TruncatedRangeError extends Error {}

function captureFreshness(headers, nowMs) {
  const cacheControl = headers?.get('cache-control') || null;
  const nonReusable = isNonReusable(headers);
  const maxAgeMs = parseMaxAgeMs(headers);
  const ageMs = maxAgeMs !== null ? parseAgeMs(headers) : 0;
  const remainingFreshMs = maxAgeMs !== null ? Math.max(0, maxAgeMs - ageMs) : null;
  const expiresAt = remainingFreshMs !== null ? nowMs + remainingFreshMs : null;
  return { cacheControl, nonReusable, expiresAt };
}

function mergeFreshness(dst, src) {
  if (!src) return dst;
  if (src.nonReusable) {
    dst.nonReusable = true;
    dst.cacheControl = src.cacheControl || 'no-store';
    dst.expiresAt = null;
  } else if (!dst.nonReusable) {
    if (src.expiresAt != null && (dst.expiresAt == null || src.expiresAt < dst.expiresAt)) {
      dst.expiresAt = src.expiresAt;
      dst.cacheControl = src.cacheControl;
    } else if (!dst.cacheControl && src.cacheControl) {
      dst.cacheControl = src.cacheControl;
    }
  }
  return dst;
}

function formatRemainingCacheControl(src, nowMs) {
  if (!src) return null;
  if (src.nonReusable) {
    return src.cacheControl || 'no-store';
  }
  if (src.expiresAt != null) {
    const remSecs = Math.max(0, Math.floor((src.expiresAt - nowMs) / 1000));
    if (src.cacheControl) {
      let replaced = false;
      const updated = src.cacheControl.replace(
        /(^|[,\s])max-age\s*=\s*"?-?\d+"?(?=$|[\s,;])/gi,
        (_, prefix) => {
          replaced = true;
          return `${prefix}max-age=${remSecs}`;
        },
      );
      return replaced ? updated : `${src.cacheControl}, max-age=${remSecs}`;
    }
    return `max-age=${remSecs}`;
  }
  return src.cacheControl || null;
}

function applyFreshnessHeaders(headers, src, nowMs) {
  const cc = formatRemainingCacheControl(src, nowMs);
  if (cc) headers.set('cache-control', cc);
}

// A bounded request can only be shortened by a confirmed EOF. CORS may hide
// Content-Range, in which case require the entire requested length before reuse.
function responseRange(resp, requested, nowMs = Date.now()) {
  const raw = resp.headers.get('content-range');
  const range = raw === null
    ? { start: requested.start, end: requested.end, total: null }
    : parseContentRange(raw);
  const length = resp.headers.get('content-length');
  const expectedEnd = range?.total == null ? requested.end : Math.min(requested.end, range.total - 1);
  if (!range || !Number.isSafeInteger(range.start) || !Number.isSafeInteger(range.end) ||
      range.start !== requested.start || range.end < range.start ||
      (range.total !== null && (!Number.isSafeInteger(range.total) || range.end >= range.total)) ||
      range.end !== expectedEnd ||
      (length !== null && (!/^\d+$/.test(length) || Number(length) !== range.end - range.start + 1))) {
    resp.body?.cancel?.().catch(() => {});
    if (range && range.start === requested.start && range.end < expectedEnd) {
      throw new TruncatedRangeError('Truncated Content-Range');
    }
    throw new Error('Invalid Content-Range or Content-Length for requested range');
  }
  return {
    ...range,
    hasContentRange: raw !== null,
    etag: resp.headers.get('etag'),
    lastModified: resp.headers.get('last-modified'),
    ...captureFreshness(resp.headers, nowMs),
  };
}

function subrangeResponse(buf, range, item, nowMs = Date.now()) {
  const headers = new Headers();
  if (range.etag) headers.set('etag', range.etag);
  if (range.lastModified) headers.set('last-modified', range.lastModified);
  applyFreshnessHeaders(headers, range, nowMs);
  if (range.total !== null && item.start >= range.total) {
    headers.set('content-range', `bytes */${range.total}`);
    return new Response(null, { status: 416, headers });
  }
  const end = Math.min(item.end, range.end);
  const slice = buf.subarray(item.start - range.start, end - range.start + 1);
  headers.set('content-length', String(slice.byteLength));
  headers.set('content-range', `bytes ${item.start}-${end}/${range.total ?? '*'}`);
  return new Response(slice, { status: 206, headers });
}

function getValidator(headers) {
  if (!headers) return null;
  const etag = headers.get('etag');
  if (etag) return `etag:${etag.trim()}`;
  const lm = headers.get('last-modified');
  if (lm) return `lm:${lm.trim()}`;
  return null;
}

function getStrongEtag(etag) {
  if (!etag) return null;
  const trimmed = String(etag).trim();
  return !trimmed || /^W\//i.test(trimmed) ? null : trimmed;
}

function urlOrigin(url) {
  try {
    return new URL(url).origin;
  } catch {
    return '__unknown__';
  }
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

// Buckets hold `Request.url` (normalized) or the caller's raw string, so match both spellings.
function urlSpellings(url) {
  try {
    return [...new Set([url, new URL(url, globalThis.location?.href).href])];
  } catch {
    return [url];
  }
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
/**
 * One shared origin GET. Lifecycle: 'dispatched' -> ('aborting' ->) 'settled'.
 * Registered with the pool once at dispatch; released exactly once, either when its last
 * consumer aborts or when the underlying fetch settles, whichever comes first.
 */
class Flight {
  constructor(pool, fields) {
    this._pool = pool;
    Object.assign(this, fields);
    this.state = 'dispatched';
    this.promise = null;
    this._consumers = new Set();
    this._released = false;
  }

  /** Only a still-dispatched flight may take new consumers or write to the cache. */
  get joinable() {
    return this.state === 'dispatched';
  }

  addConsumer(consumer) {
    this._consumers.add(consumer);
  }

  /**
   * Drop a consumer. `aborted` marks a caller cancellation: if it was the last consumer of
   * a still-running flight the origin fetch is aborted, otherwise the fetch is preserved.
   */
  removeConsumer(consumer, { aborted = false } = {}) {
    if (!this._consumers.delete(consumer) || !aborted || this.state !== 'dispatched') return;
    if (this._consumers.size === 0) {
      this.abort();
    } else {
      this._pool._stats.sharedFetchesPreserved += 1;
    }
  }

  abort() {
    if (this.state !== 'dispatched') return;
    this.state = 'aborting';
    this.releaseGate?.('aborted');
    this._pool._stats.abortedOriginFetches += 1;
    // Abort first so this flight's own hedge, if it is waiting on a slot, sees the abort
    // instead of being woken by the slot this release frees.
    this.controller.abort();
    this.release();
  }

  settle() {
    this.state = 'settled';
    this.release();
  }

  release() {
    if (this._released) return;
    this._released = true;
    this._pool._unregisterFlight(this);
  }
}

export class SharedFetchPool {
  constructor({
    baseFetch = globalThis.fetch.bind(globalThis),
    maxCacheBytes = DEFAULT_MAX_CACHE_BYTES,
    queueDelayMs = 0,
    preflightGate = true,
    preflightWarmTtlMs = DEFAULT_PREFLIGHT_WARM_TTL_MS,
    maxPreflightWarmEntries = DEFAULT_MAX_PREFLIGHT_WARM_ENTRIES,
    hedgeMs = 0,
    bodyStallMs = 0,
    bodyMinBytesPerSec = 150 * 1024,
    bodyRelativeRatio = 0.35,
    now = () => Date.now(),
  } = {}) {
    this.baseFetch = baseFetch;
    this.maxCacheBytes = maxCacheBytes;
    this.queueDelayMs = queueDelayMs;
    this.preflightGate = preflightGate;
    this.preflightWarmTtlMs = preflightWarmTtlMs;
    this.maxPreflightWarmEntries = maxPreflightWarmEntries;
    this.hedgeMs = hedgeMs;
    this.bodyStallMs = bodyStallMs;
    this.bodyMinBytesPerSec = bodyMinBytesPerSec;
    this.bodyRelativeRatio = bodyRelativeRatio;
    this._peerFastBps = 0;
    this._motionActive = false;
    this._now = now;

    // LRU map: cacheKey -> { bucket, start, end, total, bytes, etag, lastModified, validator, status, contentType }
    this._cache = new Map();
    // Per-bucket entries sorted by start with prefix maximum ends for covering lookups.
    this._urlSpans = new Map();
    this._totalSize = new Map();
    this._urlVersion = new Map();
    // Per-bucket generation counters (+ global epoch on clearCache) to prevent pre-invalidation
    // or pre-reload in-flight requests from coalescing with newer requests or writing stale
    // bytes back into `_cache` after a fresher reload completes.
    this._globalGeneration = 0;
    this._urlGeneration = new Map();
    this._urlInvalidationGen = new Map();
    this._usedBytes = 0;

    // Active in-flight shared fetches: flightKey -> Flight (only flights in state 'dispatched')
    this._inFlight = new Map();
    // Active in-flight `cache: 'reload'` flights keyed by baseFlightKey so concurrent Web Workers
    // revalidating the exact same URL/range coalesce onto one reload GET instead of stampeding.
    this._inFlightReloads = new Map();
    // Active in-flight explicit-range spans per bucket for overlapping sub-range joining
    this._inFlightSpans = new Map();
    // Per-origin active flights, active hedges, and free-socket wakeup callbacks
    this._originFlights = new Map();
    this._originHedges = new Map();
    this._slotWaiters = new Map();
    // Unsettled `fetch()` calls as `{ url, retired }`. Invalidation retires matching ones, so a
    // call that has not dispatched yet (queue delay, pending batch, preflight gate) later runs
    // isolated: no cache reads or writes, no joining or being joined, no metadata updates.
    this._pendingRequests = new Set();
    // URLs observed without a strong ETag (do not split across wire spans)
    this._noStrongEtagUrls = new Set();
    this._adaptiveSeq = 0;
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
      inFlightSubrangeHits: 0,
      originDispatches: 0,
      prunedBeforeDispatch: 0,
      abortedOriginFetches: 0,
      sharedFetchesPreserved: 0,
      preflightGateWaits: 0,
      evictions: 0,
      versionInvalidations: 0,
      bytesServedFromCache: 0,
      hedgesFired: 0,
      hedgeWins: 0,
      streamedEarlyWakeups: 0,
      abortedPrefixesSalvaged: 0,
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

  _getUrlGeneration(bucket) {
    return `${this._globalGeneration}:${this._urlGeneration.get(bucket) || 0}`;
  }

  _getExplicitInvalidationGen(bucket) {
    return `${this._globalGeneration}:${this._urlInvalidationGen.get(bucket) || 0}`;
  }

  _bumpUrlGeneration(bucket, { explicit = false } = {}) {
    const next = (this._urlGeneration.get(bucket) || 0) + 1;
    this._urlGeneration.set(bucket, next);
    if (explicit) {
      const nextExplicit = (this._urlInvalidationGen.get(bucket) || 0) + 1;
      this._urlInvalidationGen.set(bucket, nextExplicit);
    }
    if (this._urlGeneration.size > 4096 && this._inFlight.size === 0) {
      this._globalGeneration += 1;
      this._urlGeneration.clear();
      this._urlInvalidationGen.clear();
    }
    return this._getUrlGeneration(bucket);
  }

  _deleteCacheKey(key, entry) {
    this._cache.delete(key);
    this._usedBytes -= entry.bytes.byteLength;
    removeSpan(this._urlSpans, entry.bucket, entry);
    if (!this._urlSpans.has(entry.bucket)) {
      this._urlVersion.delete(entry.bucket);
      this._totalSize.delete(entry.bucket);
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

  _invalidateBucket(bucket, { countAsVersion = true } = {}) {
    const spans = this._urlSpans.get(bucket) ?? [];
    for (const entry of spans) {
      this._cache.delete(entry.key);
      this._usedBytes -= entry.bytes.byteLength;
    }
    if (countAsVersion) this._stats.versionInvalidations += spans.length;
    this._urlSpans.delete(bucket);
    this._urlVersion.delete(bucket);
    this._totalSize.delete(bucket);
    this._noStrongEtagUrls.delete(bucket);
    return spans.length;
  }

  _explicitlyInvalidateBucket(bucket) {
    this._bumpUrlGeneration(bucket, { explicit: true });
    return this._invalidateBucket(bucket, { countAsVersion: false });
  }

  _invalidateMatching(matches) {
    const buckets = new Set([
      ...this._urlSpans.keys(),
      ...this._urlVersion.keys(),
      ...this._totalSize.keys(),
      ...this._noStrongEtagUrls,
    ]);
    for (const flight of this._inFlight.values()) buckets.add(flight.bucket);
    let removed = 0;
    for (const bucket of buckets) {
      const url = bucket.startsWith('[') ? JSON.parse(bucket)[0] : bucket;
      if (matches(url)) {
        removed += this._explicitlyInvalidateBucket(bucket);
      }
    }
    this._retirePending(matches);
    return removed;
  }

  // Batches flush in a microtask, not inline, because invalidation can run inside a WASM call.
  _retirePending(matches) {
    for (const request of this._pendingRequests) {
      if (matches(request.url)) request.retired = true;
    }
    for (const [gkey, group] of this._adaptiveGroups ?? []) {
      if (!matches(group.url)) continue;
      this._adaptiveGroups.delete(gkey);
      group.retired = true;
      queueMicrotask(group.flush);
    }
  }

  /**
   * Drop cached bytes for `url` and detach its in-flight and pending fetches: they still settle
   * for their current callers, but no later request joins them and their bytes are not cached.
   */
  invalidateUrl(url) {
    const spellings = urlSpellings(url);
    return this._invalidateMatching(candidate => spellings.includes(candidate));
  }

  /** `invalidateUrl` for every URL at or below `prefix`. */
  invalidatePrefix(prefix) {
    if (!prefix) return 0;
    const spellings = urlSpellings(prefix);
    return this._invalidateMatching(url => spellings.some(p => matchesUrlPrefix(url, p)));
  }

  /** `invalidateUrl` for every URL. */
  invalidateAll() {
    // The global generation bump makes every live flight (including reloads) unjoinable
    // and stops it writing back into the cache; registered flights release themselves.
    this._globalGeneration += 1;
    this._urlGeneration.clear();
    this._urlInvalidationGen.clear();
    this._cache.clear();
    this._urlSpans.clear();
    this._totalSize.clear();
    this._urlVersion.clear();
    this._noStrongEtagUrls.clear();
    this._usedBytes = 0;
    this._retirePending(() => true);
  }

  /**
   * Handler for the WASM `set_fetch_invalidation` hook, which reports
   * `('url', url)`, `('prefix', baseUrl)`, or `('all')`.
   */
  handleInvalidation(scope, url) {
    if (scope === 'url') this.invalidateUrl(url);
    else if (scope === 'prefix') this.invalidatePrefix(url);
    else this.invalidateAll();
  }

  _isExpired(entry, nowMs) {
    return entry.expiresAt != null && nowMs >= entry.expiresAt;
  }

  _lookupCache(bucket, rangeHeader, explicitRange, ifMatch = null, ifUnmodifiedSince = null) {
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
    const exactKey = `${bucket}\0${rangeHeader ? rangeHeader.trim().toLowerCase() : 'full'}`;
    // A previously opaque suffix response has no proven offset. Once resolved, use
    // the span index so only entries covering the known tail can satisfy the request.
    const exact = explicitRange && parseSuffixRange(rangeHeader) ? null : this._cache.get(exactKey);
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
          cacheControl: exact.cacheControl,
          nonReusable: exact.nonReusable,
          expiresAt: exact.expiresAt,
        };
      }
    }

    // Sub-range covering lookup: reuse bytes already downloaded inside a wider coalesced span
    if (explicitRange) {
      const spans = this._urlSpans.get(bucket);
      // Validator changes evict the bucket, so all strong spans share its current ETag.
      if (ifMatch && this._urlVersion.get(bucket) !== `etag:${ifMatch}`) return null;
      while (spans?.length) {
        const entry = coveringSpan(spans, explicitRange, Boolean(ifMatch));
        if (!entry) break;
        if (this._isExpired(entry, nowMs)) {
          this._deleteCacheKey(entry.key, entry);
          continue;
        }
        this._touch(entry.key, entry);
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
          cacheControl: entry.cacheControl,
          nonReusable: entry.nonReusable,
          expiresAt: entry.expiresAt,
        };
      }
    }
    return null;
  }

  _storeCache(bucket, rangeHeader, payload) {
    if (this.maxCacheBytes === 0) return;
    const previous = this._urlVersion.get(bucket) ?? null;
    const previousSize = this._totalSize.get(bucket);
    const sizeChanged = previousSize != null && payload.total != null && previousSize !== payload.total;
    if (previous !== payload.validator || sizeChanged) {
      if (previous || previousSize != null || this._urlSpans.has(bucket)) {
        this._invalidateBucket(bucket);
      }
      // A size conflict also disqualifies older flights carrying the same validator.
      this._bumpUrlGeneration(bucket, { explicit: sizeChanged });
    }
    const total = payload.total ?? this._totalSize.get(bucket);
    const key = `${bucket}\0${rangeHeader ? rangeHeader.trim().toLowerCase() : 'full'}`;
    const prev = this._cache.get(key);
    if (prev) this._deleteCacheKey(key, prev);
    if (payload.bytes.byteLength && this._evictToFit(payload.bytes.byteLength)) {
      payload.key = key;
      this._cache.set(key, payload);
      this._usedBytes += payload.bytes.byteLength;
      insertSpan(this._urlSpans, bucket, payload);
    }
    if (Number.isSafeInteger(total) && total >= 0) setMetadata(this._totalSize, bucket, total);
    if (payload.validator && payload.bytes.byteLength) {
      setMetadata(this._urlVersion, bucket, payload.validator);
    }
  }

  _buildResponse(rec) {
    if (isNullBodyStatus(rec.status)) {
      return new Response(null, { status: rec.status, headers: rec.headers });
    }
    const headers = new Headers();
    if (rec.status === 206 && rec.start !== null && rec.end !== null) {
      headers.set('content-range', `bytes ${rec.start}-${rec.end}/${rec.total ?? '*'}`);
    } else if (rec.status === 416 && rec.total != null) {
      headers.set('content-range', `bytes */${rec.total}`);
    }
    if (rec.etag) headers.set('etag', rec.etag);
    if (rec.lastModified) headers.set('last-modified', rec.lastModified);
    if (rec.contentType) headers.set('content-type', rec.contentType);
    applyFreshnessHeaders(headers, rec, this._now());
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
    const url = typeof Request !== 'undefined' && input instanceof Request ? input.url : String(input);
    const request = { url, retired: init._retired === true };
    this._pendingRequests.add(request);
    try {
      return await this._fetch(input, init, request);
    } finally {
      this._pendingRequests.delete(request);
    }
  }

  async _fetch(input, init, request) {
    const isRequest = typeof Request !== 'undefined' && input instanceof Request;
    const { url } = request;
    const method = (init.method || (isRequest ? input.method : 'GET') || 'GET').toUpperCase();
    const signal = init.signal !== undefined ? init.signal : isRequest ? input.signal : undefined;

    if (signal?.aborted) {
      this._stats.prunedBeforeDispatch += 1;
      throw makeAbortError();
    }

    const mode = init.mode ?? (isRequest ? input.mode : 'cors');
    if (method !== 'GET' || mode === 'no-cors' || !/^https?:\/\//i.test(url)) {
      return this.baseFetch(input, init);
    }

    const reqHeaders = new Headers(init.headers ?? (isRequest ? input.headers : undefined));
    const rangeHeader = reqHeaders.get('range');
    const explicitRange = parseExplicitRange(rangeHeader);
    const credentials = init.credentials ?? (isRequest ? input.credentials : 'same-origin');
    const bucket = requestBucket(url, credentials, mode, reqHeaders);
    const suffix = parseSuffixRange(rangeHeader);
    const lookupRange = () => {
      const total = suffix && this._totalSize.get(bucket);
      return total > 0 ? { start: Math.max(0, total - suffix), end: total - 1 } : explicitRange;
    };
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
    if (!bypassCache && !request.retired) {
      const cached = this._lookupCache(bucket, rangeHeader, lookupRange(), ifMatch, ifUnmodifiedSince);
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
      if (!bypassCache && !request.retired) {
        const cachedAfter = this._lookupCache(
          bucket,
          rangeHeader,
          lookupRange(),
          ifMatch,
          ifUnmodifiedSince
        );
        if (cachedAfter) return this._buildResponse(cachedAfter);
      }
    }

    // 3. Join an existing shared in-flight fetch or start a new one
    const baseFlightKey = `${bucket}\0${rangeHeader ? rangeHeader.trim().toLowerCase() : 'full'}\0${ifMatch || ''}\0${ifUnmodifiedSince || ''}\0${bypassCache ? cacheMode || 'revalidate' : ''}`;
    const makeFlightKey = (gen) => `${baseFlightKey}\0g${gen}`;

    // 2a. Join an active in-flight range span that already covers this sub-range
    //     (0 extra origin GETs, 0 ms coalescer wait, early wakeup via streaming chunks).
    //     Exact in-flight matches route to step 3 so exact dedup telemetry stays accurate.
    const spanKey = gen => JSON.stringify([bucket, gen, ifMatch, ifUnmodifiedSince]);
    const coveringRange = lookupRange();
    if (
      !request.retired &&
      !bypassCache &&
      coveringRange &&
      !init._bypassInFlightSpan &&
      !this._inFlight.has(makeFlightKey(this._getUrlGeneration(bucket)))
    ) {
      const spans = this._inFlightSpans.get(spanKey(this._getUrlGeneration(bucket)));
      const covering = spans && coveringSpan(spans, coveringRange);
      if (covering?.flight.joinable) {
        if (!suffix) this._stats.inFlightSubrangeHits += 1;
        const joined = await this._joinInFlightSpan(covering, coveringRange, signal);
        if (!suffix) return joined;
        const cr = parseContentRange(joined.headers.get('content-range'));
        if (cr && cr.end === coveringRange.end && cr.total === coveringRange.end + 1) {
          this._stats.inFlightSubrangeHits += 1;
          return joined;
        }
        // The covering response could not confirm the tail. Ask the origin for it.
        if (signal?.aborted) throw makeAbortError();
      }
    }

    // 2b. Optional W3 cross-worker bounded adaptive byte-range coalescing:
    //     Never delays cache hits (step 1) or joining an identical in-flight fetch.
    if (
      this._adaptiveCoalesce &&
      !request.retired &&
      !init._bypassAdaptive &&
      !bypassCache &&
      explicitRange &&
      !this._inFlight.has(makeFlightKey(this._getUrlGeneration(bucket)))
    ) {
      return this._fetchViaAdaptiveCoalescer(
        { url, bucket, credentials, mode },
        request,
        explicitRange,
        reqHeaders,
        ifMatch,
        ifUnmodifiedSince,
        cacheMode,
        signal,
      );
    }
    const headerKey = this.preflightGate ? computePreflightKey(url, reqHeaders) : null;
    const preflightKey = headerKey && JSON.stringify([bucket, headerKey]);
    let bypassPreflightGate = false;

    // 3a. CORS preflight warm-up gate: if a different range/request for the same
    //     `(url, non-safelisted-headers)` is currently warming the browser's OPTIONS
    //     preflight cache, wait for its headers to arrive before fanning out.
    while (
      preflightKey &&
      !bypassPreflightGate &&
      (request.retired || !this._inFlight.has(makeFlightKey(this._getUrlGeneration(bucket)))) &&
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
      if (!bypassCache && !request.retired) {
        const cachedAfterGate = this._lookupCache(
          bucket,
          rangeHeader,
          lookupRange(),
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

    // From here to registration nothing awaits. Later invalidations reach a registered flight
    // through its generation; an isolated one is never registered for joining.
    const isolated = request.retired;
    let flight = bypassCache && !isolated ? this._inFlightReloads.get(baseFlightKey) : undefined;
    let flightKey;
    let dispatchGen;
    let dispatchExplicitGen;
    const flightOrigin = urlOrigin(url);
    if (flight?.joinable && flight.dispatchGen === this._getUrlGeneration(bucket)) {
      flightKey = flight.flightKey;
      dispatchGen = flight.dispatchGen;
      dispatchExplicitGen = flight.dispatchExplicitGen;
    } else {
      if (bypassCache && !isolated) {
        this._invalidateBucket(bucket, { countAsVersion: false });
      }
      dispatchGen = bypassCache && !isolated
        ? this._bumpUrlGeneration(bucket, { explicit: true })
        : this._getUrlGeneration(bucket);
      dispatchExplicitGen = this._getExplicitInvalidationGen(bucket);
      flightKey = makeFlightKey(dispatchGen);
      flight = isolated ? undefined : this._inFlight.get(flightKey);
    }
    if (flight && !flight.joinable) {
      flight = undefined;
    }
    let isFollower = false;

    if (!flight) {
      const controller = new AbortController();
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
        credentials,
        mode,
        signal: controller.signal,
      };
      if (cacheMode && cacheMode !== 'default') {
        forwardInit.cache = cacheMode;
      }
      const spanRec =
        !bypassCache && explicitRange
          ? {
              key: spanKey(dispatchGen),
              start: explicitRange.start,
              end: explicitRange.end,
              flight: null,
              buf: null,
              received: 0,
              streamMeta: null,
              waiters: [],
            }
          : null;
      const entry = new Flight(this, {
        url,
        bucket,
        origin: flightOrigin,
        flightKey,
        reloadKey: bypassCache ? baseFlightKey : null,
        dispatchGen,
        dispatchExplicitGen,
        controller,
        releaseGate,
        spanRec,
        isolated,
      });
      if (spanRec) spanRec.flight = entry;

      const notifySpanWaiters = (buf, received, meta) => {
        if (!spanRec) return;
        spanRec.buf = buf;
        spanRec.received = received;
        spanRec.streamMeta = meta;
        let i = 0;
        while (i < spanRec.waiters.length) {
          const w = spanRec.waiters[i];
          if (w.settled) {
            spanRec.waiters.splice(i, 1);
            continue;
          }
          const relEnd = w.end - meta.start + 1;
          // Only strictly interior slices of a verified Content-Range span may wake before EOF;
          // terminal or unverifiable slices must wait for EOF framing validation (#3399).
          if (
            meta.hasContentRange &&
            Number.isSafeInteger(meta.end) &&
            w.end < meta.end &&
            relEnd <= received
          ) {
            spanRec.waiters.splice(i, 1);
            if (received < spanRec.end - spanRec.start + 1) {
              this._stats.streamedEarlyWakeups += 1;
            }
            w.deliver(buf, meta);
          } else {
            i += 1;
          }
        }
      };

      const effectiveHedgeMs =
        explicitRange && (this._adaptiveCoalesce?.hedgeMs > 0 || this.hedgeMs > 0)
          ? (this._adaptiveCoalesce?.hedgeMs ?? this.hedgeMs)
          : 0;

      // Register before starting the fetch: a synchronous `baseFetch` throw runs the
      // `finally` below (and so `settle()`) before the IIFE returns.
      this._registerFlight(entry);
      const promise = (async () => {
        try {
          const resp =
            effectiveHedgeMs > 0
              ? await this._fetchWithHedge(url, forwardInit, effectiveHedgeMs)
              : await this.baseFetch(url, forwardInit);
          if (!entry.joinable) {
            releaseGate('aborted');
            throw makeAbortError();
          }
          // Headers received -> browser has completed & cached the OPTIONS preflight.
          releaseGate('warmed');
          const nowAtHeaders = this._now();
          const range =
            resp.status === 206 && explicitRange
              ? responseRange(resp, explicitRange, nowAtHeaders)
              : null;
          const headerFreshness = range ?? captureFreshness(resp.headers, nowAtHeaders);
          const expected = range && range.end - range.start + 1;
          const canStream = range && resp.headers.has('content-range');
          const onProgress = (out, received) => {
            init._onStreamChunk?.(out, received, range);
            notifySpanWaiters(out, received, range);
          };
          let buf;
          let capped200 = false;
          let cappedContentLength = null;
          if ((explicitRange || suffix) && resp.status === 200) {
            const bounded = await readBounded200ForRange(resp, MAX_RANGE_FALLBACK_200_BYTES);
            buf = bounded.bytes;
            capped200 = bounded.capped;
            cappedContentLength = bounded.contentLength;
          } else if (
            (typeof init._onStreamChunk === 'function' || spanRec) &&
            canStream &&
            resp.body &&
            typeof resp.body.getReader === 'function'
          ) {
            const clHeader = resp.headers.get('content-length');
            const cl = clHeader !== null ? Number(clHeader) : NaN;
            const knownLen = Number.isFinite(cl) && cl > 0 && cl <= 64 * 1024 * 1024 ? cl : 0;
            const effectiveBodyStallMs =
              explicitRange && knownLen > 0
                ? (this._adaptiveCoalesce?.bodyStallMs ?? this.bodyStallMs ?? 0)
                : 0;
            const effectiveMinBps =
              this._adaptiveCoalesce?.bodyMinBytesPerSec ?? this.bodyMinBytesPerSec ?? 150 * 1024;

            if (effectiveBodyStallMs > 0) {
              buf = await this._stream206WithResumeHedge(
                url,
                range,
                forwardInit,
                resp,
                knownLen,
                effectiveBodyStallMs,
                effectiveMinBps,
                onProgress,
              );
            } else {
              const reader = resp.body.getReader();
              let out = new Uint8Array(knownLen);
              let received = 0;
              try {
                for (;;) {
                  const { done, value } = await reader.read();
                  if (done) break;
                  if (!value || value.byteLength === 0) continue;
                  const next = received + value.byteLength;
                  if (next > expected) {
                    reader.cancel().catch(() => {});
                    throw new Error('Body exceeds Content-Range');
                  }
                  if (next > out.byteLength) {
                    const grown = new Uint8Array(Math.min(expected, Math.max(next, out.byteLength * 2)));
                    grown.set(out);
                    out = grown;
                  }
                  out.set(value, received);
                  received = next;
                  onProgress(out, received);
                }
              } finally {
                reader.releaseLock();
              }
              buf = out.subarray(0, received);
            }
          } else {
            buf = new Uint8Array(await resp.arrayBuffer());
          }
          if (range && buf.byteLength !== expected) throw new Error('Body length contradicts Content-Range');
          const validator = getValidator(resp.headers);
          // CORS may hide Content-Range. A known size of the same version still locates
          // a complete suffix body; a changed validator must establish its own extent.
          const knownSize = suffix && !isolated && this._totalSize.get(bucket);
          const inferredTail = resp.status === 206 && knownSize > 0 &&
            buf.byteLength === Math.min(suffix, knownSize) &&
            validator !== null && validator === this._urlVersion.get(bucket)
            ? { start: knownSize - buf.byteLength, end: knownSize - 1, total: knownSize }
            : null;
          const rawCr = resp.headers.get('content-range');
          const cr = resp.status === 200 ? null : (range ?? parseContentRange(rawCr) ?? inferredTail);
          const unsatisfiableTotal =
            resp.status === 416 && rawCr
              ? (() => {
                  const m = /^bytes\s+\*\/(\d+)$/i.exec(rawCr.trim());
                  return m ? Number(m[1]) : null;
                })()
              : null;
          const nowAtStore = this._now();
          const { cacheControl, nonReusable, expiresAt } = headerFreshness;
          const record = {
            bucket,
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
                  : unsatisfiableTotal,
            bytes: buf,
            status: resp.status,
            headers: isNullBodyStatus(resp.status) ? resp.headers : undefined,
            etag: resp.headers.get('etag'),
            lastModified: resp.headers.get('last-modified'),
            validator,
            contentType: resp.headers.get('content-type'),
            cacheControl,
            nonReusable,
            expiresAt,
            capped200,
          };
          if (entry.joinable && !isolated) {
            const sameGen = this._getUrlGeneration(bucket) === dispatchGen;
            const sameValidatorNoExplicitInvalidation =
              !sameGen &&
              this._getExplicitInvalidationGen(bucket) === dispatchExplicitGen &&
              Boolean(record.validator && this._urlVersion.get(bucket) === record.validator);
            if (sameGen || sameValidatorNoExplicitInvalidation) {
              if (nonReusable || (expiresAt !== null && expiresAt <= nowAtStore)) {
                this._explicitlyInvalidateBucket(bucket);
              } else if (
                !capped200 &&
                (resp.status === 200 || resp.status === 206) &&
                cacheMode !== 'no-store'
              ) {
                if (bypassCache) {
                  this._bumpUrlGeneration(bucket, { explicit: true });
                }
                let storedRange = rangeHeader;
                if (suffix && resp.status === 200) storedRange = null;
                if (suffix && cr) storedRange = `bytes=${cr.start}-${cr.end}`;
                this._storeCache(bucket, storedRange, record);
              } else if (
                resp.status === 412 ||
                (record.validator &&
                  this._urlVersion.has(bucket) &&
                  this._urlVersion.get(bucket) !== record.validator)
              ) {
                this._explicitlyInvalidateBucket(bucket);
              }
            }
          }
          return record;
        } catch (err) {
          releaseGate(controller.signal.aborted || err?.name === 'AbortError' ? 'aborted' : 'failed');
          throw err;
        } finally {
          releaseGate('failed');
          entry.settle();
        }
      })();

      entry.promise = promise;
      flight = entry;
    } else {
      isFollower = true;
      this._stats.inFlightDedupHits += 1;
    }

    // 4. Register this consumer with ref-counted AbortSignal handling
    return new Promise((resolve, reject) => {
      const consumer = { settled: false };
      flight.addConsumer(consumer);

      const onAbort = () => {
        if (consumer.settled) return;
        consumer.settled = true;
        flight.removeConsumer(consumer, { aborted: true });
        reject(makeAbortError());
      };

      signal?.addEventListener('abort', onAbort, { once: true });

      // baseFetch may synchronously abort its caller. Still observe the flight's rejection.
      if (signal?.aborted) {
        signal.removeEventListener('abort', onAbort);
        onAbort();
      }
      flight.promise.then(
        (record) => {
          signal?.removeEventListener('abort', onAbort);
          if (consumer.settled) return;
          consumer.settled = true;
          flight.removeConsumer(consumer);
          if (isFollower) {
            this._stats.bytesSavedByDedup += record.bytes.byteLength;
          }
          resolveResponse(resolve, reject, () => {
            if (typeof init._isStreamingComplete === 'function' && init._isStreamingComplete()) {
              return new Response(null, { status: record.status });
            } else {
              return this._buildResponse(record);
            }
          });
        },
        (err) => {
          signal?.removeEventListener('abort', onAbort);
          if (consumer.settled) return;
          consumer.settled = true;
          flight.removeConsumer(consumer);
          reject(err);
        },
      );
    });
  }

  _joinInFlightSpan(spanRec, explicitRange, signal) {
    if (signal?.aborted) return Promise.reject(makeAbortError());
    const meta = spanRec.streamMeta;
    // Only strictly interior slices of a verified Content-Range span may resolve before EOF (#3399).
    if (
      meta &&
      meta.hasContentRange &&
      Number.isSafeInteger(meta.end) &&
      explicitRange.end < meta.end &&
      explicitRange.end - meta.start + 1 <= spanRec.received
    ) {
      return subrangeResponse(spanRec.buf, meta, explicitRange, this._now());
    }

    const flight = spanRec.flight;
    return new Promise((resolve, reject) => {
      const consumer = { settled: false };
      flight.addConsumer(consumer);

      const waiter = {
        start: explicitRange.start,
        end: explicitRange.end,
        settled: false,
        deliver: (buf, meta) => {
          if (waiter.settled) return;
          waiter.settled = true;
          consumer.settled = true;
          signal?.removeEventListener('abort', onAbort);
          flight.removeConsumer(consumer);
          resolveResponse(resolve, reject, () => subrangeResponse(buf, meta, explicitRange, this._now()));
        },
      };

      const onAbort = () => {
        if (waiter.settled) return;
        waiter.settled = true;
        consumer.settled = true;
        flight.removeConsumer(consumer, { aborted: true });
        reject(makeAbortError());
      };

      signal?.addEventListener('abort', onAbort, { once: true });
      spanRec.waiters.push(waiter);

      flight.promise.then(
        (record) => {
          if (waiter.settled) return;
          waiter.settled = true;
          consumer.settled = true;
          signal?.removeEventListener('abort', onAbort);
          flight.removeConsumer(consumer);
          resolveResponse(resolve, reject, () => record.status === 206
            ? subrangeResponse(record.bytes, record, explicitRange, this._now())
            : this._buildResponse(record));
        },
        (err) => {
          if (waiter.settled) return;
          waiter.settled = true;
          consumer.settled = true;
          signal?.removeEventListener('abort', onAbort);
          flight.removeConsumer(consumer);
          reject(err);
        },
      );
    });
  }

  /**
   * Sole registration path for a dispatched flight: the only place origin slots are taken
   * and `_inFlight` / `_inFlightReloads` / `_inFlightSpans` entries are added. An isolated
   * flight takes its slot but stays out of the join maps.
   */
  _registerFlight(flight) {
    this._incOrigin(this._originFlights, flight.origin);
    if (flight.isolated) return;
    this._inFlight.set(flight.flightKey, flight);
    if (flight.reloadKey !== null) this._inFlightReloads.set(flight.reloadKey, flight);
    if (flight.spanRec) {
      insertSpan(this._inFlightSpans, flight.spanRec.key, flight.spanRec);
    }
  }

  /**
   * Called exactly once per flight (via `Flight#release`). Map entries are removed only if
   * they still point at this flight, but the origin slot is always given back: a newer
   * flight that took over the key owns its own slot.
   */
  _unregisterFlight(flight) {
    if (this._inFlight.get(flight.flightKey) === flight) this._inFlight.delete(flight.flightKey);
    if (flight.reloadKey !== null && this._inFlightReloads.get(flight.reloadKey) === flight) {
      this._inFlightReloads.delete(flight.reloadKey);
    }
    if (flight.spanRec && !flight.isolated) {
      removeSpan(this._inFlightSpans, flight.spanRec.key, flight.spanRec);
    }
    this._decOrigin(this._originFlights, flight.origin);
    this._notifySlotFreed(flight.origin);
  }

  /** `invalidateAll` that also forgets warmed CORS preflights. */
  clearCache() {
    this.invalidateAll();
    this._preflightWarm.clear();
  }

  _originBusyCount(origin) {
    return (this._originFlights.get(origin) || 0) + (this._originHedges.get(origin) || 0);
  }

  _incOrigin(map, origin) {
    map.set(origin, (map.get(origin) || 0) + 1);
  }

  _decOrigin(map, origin) {
    const next = (map.get(origin) || 0) - 1;
    if (next <= 0) map.delete(origin);
    else map.set(origin, next);
  }

  _addSlotWaiter(origin, cb) {
    let set = this._slotWaiters.get(origin);
    if (!set) {
      set = new Set();
      this._slotWaiters.set(origin, set);
    }
    set.add(cb);
  }

  _deleteSlotWaiter(origin, cb) {
    const set = this._slotWaiters.get(origin);
    if (!set) return;
    set.delete(cb);
    if (set.size === 0) this._slotWaiters.delete(origin);
  }

  _notifySlotFreed(origin) {
    const set = this._slotWaiters.get(origin);
    if (!set || set.size === 0) return;
    const cbs = Array.from(set);
    this._slotWaiters.delete(origin);
    for (const cb of cbs) cb();
  }

  _fetchWithHedge(url, forwardInit, hedgeMs) {
    const parentSignal = forwardInit.signal;
    if (parentSignal?.aborted) return Promise.reject(makeAbortError());
    const origin = urlOrigin(url);

    const primaryAc = new AbortController();
    const hedgeAc = new AbortController();
    let winnerAc = null;
    const onParentAbort = () => {
      if (winnerAc) {
        winnerAc.abort();
      } else {
        primaryAc.abort();
        hedgeAc.abort();
      }
    };
    parentSignal?.addEventListener('abort', onParentAbort, { once: true });

    return new Promise((resolve, reject) => {
      let settled = false;
      let hedgeStarted = false;
      let primaryFailed = false;
      let hedgeFailed = false;
      let firstErr = null;
      let timer = null;

      const clearPending = (keepParentAbort = false) => {
        if (timer !== null) {
          clearTimeout(timer);
          timer = null;
        }
        this._deleteSlotWaiter(origin, tryHedge);
        if (!keepParentAbort) {
          parentSignal?.removeEventListener('abort', onParentAbort);
        }
      };

      const isRetryableHttpError = (resp) => resp.status === 429 || resp.status >= 500;

      const win = (resp, isHedge) => {
        if (settled) {
          resp.body?.cancel?.().catch(() => {});
          return;
        }
        if (isHedge && isRetryableHttpError(resp) && !primaryFailed) {
          resp.body?.cancel?.().catch(() => {});
          hedgeFailed = true;
          return;
        }
        settled = true;
        winnerAc = isHedge ? hedgeAc : primaryAc;
        clearPending(true);
        if (isHedge) {
          if (!isRetryableHttpError(resp)) this._stats.hedgeWins += 1;
          primaryAc.abort();
        } else {
          hedgeAc.abort();
        }
        resolve(resp);
      };

      const fail = (err, isHedge) => {
        if (settled) return;
        if (parentSignal?.aborted) {
          settled = true;
          clearPending(false);
          reject(makeAbortError());
          return;
        }
        if (isHedge) hedgeFailed = true;
        else primaryFailed = true;
        if (!firstErr) firstErr = err;
        // Only reject once both primary and hedge (if started) have failed, or if primary failed before hedge and we abort
        if (primaryFailed && (!hedgeStarted || hedgeFailed)) {
          settled = true;
          clearPending(false);
          reject(firstErr);
        }
      };

      this.baseFetch(url, { ...forwardInit, signal: primaryAc.signal }).then(
        (resp) => win(resp, false),
        (err) => fail(err, false),
      );

      const tryHedge = () => {
        if (timer !== null) {
          clearTimeout(timer);
          timer = null;
        }
        this._deleteSlotWaiter(origin, tryHedge);
        if (settled || parentSignal?.aborted) return;
        if (this._originBusyCount(origin) >= MAX_ORIGIN_CONNECTIONS) {
          this._addSlotWaiter(origin, tryHedge);
          timer = setTimeout(tryHedge, 100);
          return;
        }
        hedgeStarted = true;
        this._stats.hedgesFired += 1;
        this._incOrigin(this._originHedges, origin);
        let hedgeReleased = false;
        const releaseHedge = () => {
          if (hedgeReleased) return;
          hedgeReleased = true;
          this._decOrigin(this._originHedges, origin);
          this._notifySlotFreed(origin);
        };
        this.baseFetch(url, { ...forwardInit, signal: hedgeAc.signal }).then(
          (resp) => {
            win(resp, true);
            releaseHedge();
          },
          (err) => {
            releaseHedge();
            fail(err, true);
          },
        );
      };

      timer = setTimeout(tryHedge, hedgeMs);
    });
  }

  _stream206WithResumeHedge(url, explicitRange, forwardInit, resp, knownLen, bodyStallMs, minBps, onProgress) {
    const parentSignal = forwardInit.signal;
    const origin = urlOrigin(url);
    const out = new Uint8Array(knownLen);
    const primaryReader = resp.body.getReader();
    const hedgeAc = new AbortController();
    const onParentAbort = () => {
      hedgeAc.abort();
      primaryReader.cancel().catch(() => {});
    };
    parentSignal?.addEventListener('abort', onParentAbort, { once: true });

    let received = 0;
    let settled = false;
    let stallTimer = null;
    let hedgeReader = null;
    const tStart = performance.now();

    return new Promise((resolve, reject) => {
      const cleanup = () => {
        if (stallTimer !== null) {
          clearTimeout(stallTimer);
          stallTimer = null;
        }
        this._deleteSlotWaiter(origin, checkStall);
        parentSignal?.removeEventListener('abort', onParentAbort);
      };

      const finish = (isHedge) => {
        if (settled) return;
        settled = true;
        cleanup();
        const elapsedSec = Math.max(0.05, (performance.now() - tStart) / 1000);
        const finalBps = received / elapsedSec;
        if (received >= 64 * 1024) {
          this._peerFastBps = Math.max(this._peerFastBps * 0.85, finalBps);
        }
        if (isHedge) {
          this._stats.hedgeWins += 1;
          primaryReader.cancel().catch(() => {});
        } else {
          hedgeAc.abort();
          hedgeReader?.cancel?.().catch(() => {});
        }
        resolve(received === out.byteLength ? out : out.subarray(0, received));
      };

      const fail = (err) => {
        if (settled) return;
        settled = true;
        cleanup();
        hedgeAc.abort();
        primaryReader.cancel().catch(() => {});
        hedgeReader?.cancel?.().catch(() => {});
        reject(err);
      };

      // Primary reader loop
      (async () => {
        let pos = 0;
        try {
          for (;;) {
            const { done, value } = await primaryReader.read();
            if (settled) return;
            if (done) {
              if (pos > received) received = pos;
              finish(false);
              return;
            }
            if (!value || value.byteLength === 0) continue;
            if (pos + value.byteLength > knownLen) throw new Error('Body exceeds Content-Range');
            out.set(value, pos);
            pos += value.byteLength;
            if (pos > received) {
              received = pos;
              onProgress(out, received);
            }
          }
        } catch (err) {
          if (!settled) fail(err);
        } finally {
          try {
            primaryReader.releaseLock();
          } catch {
            // ignore
          }
        }
      })();

      // Mid-body throughput-stall watchdog -> fires resume-hedge for remaining suffix!
      // Rechecks every 250 ms when sockets are saturated or the stream stalls later.
      const primaryValidator = getValidator(resp.headers);
      const recheckMs = Math.min(250, bodyStallMs);

      const checkStall = () => {
        if (stallTimer !== null) {
          clearTimeout(stallTimer);
          stallTimer = null;
        }
        this._deleteSlotWaiter(origin, checkStall);
        if (settled || parentSignal?.aborted) return;
        // Require a validator (ETag or Last-Modified) so a resumed suffix can never
        // splice bytes from a newer file version into the primary response's prefix.
        if (!primaryValidator) return;
        if (received >= knownLen * 0.65) return;
        // Wait for a free per-origin socket (counting both primary flights AND active hedges!)
        // so multiple stalled streams never stampede and saturate the per-origin socket pool.
        if (this._originBusyCount(origin) >= MAX_ORIGIN_CONNECTIONS) {
          this._addSlotWaiter(origin, checkStall);
          stallTimer = setTimeout(checkStall, recheckMs);
          return;
        }
        const elapsedSec = Math.max(0.05, (performance.now() - tStart) / 1000);
        const bps = received / elapsedSec;
        if (received >= 128 * 1024 && bps > this._peerFastBps) {
          this._peerFastBps = bps;
        }
        const relRatio = this._adaptiveCoalesce?.bodyRelativeRatio ?? this.bodyRelativeRatio ?? 0.35;
        const effectiveMinBps = Math.max(minBps, this._peerFastBps * relRatio);
        if (bps >= effectiveMinBps) {
          stallTimer = setTimeout(checkStall, recheckMs);
          return;
        }

        const resumeOffset = received;
        const resumeStart = explicitRange.start + resumeOffset;
        if (resumeStart > explicitRange.end) return;

        this._stats.hedgesFired += 1;
        this._incOrigin(this._originHedges, origin);
        const hedgeHeaders = new Headers(forwardInit.headers);
        hedgeHeaders.set('Range', `bytes=${resumeStart}-${explicitRange.end}`);

        (async () => {
          try {
            const hResp = await this.baseFetch(url, {
              ...forwardInit,
              headers: hedgeHeaders,
              signal: hedgeAc.signal,
            });
            const hedgeValidator = getValidator(hResp.headers);
            if (
              settled ||
              hResp.status !== 206 ||
              !hResp.body ||
              hedgeValidator !== primaryValidator ||
              !hResp.headers.has('content-range')
            ) {
              hResp.body?.cancel?.().catch(() => {});
              return;
            }
            const hedgeCr = responseRange(
              hResp,
              { start: resumeStart, end: explicitRange.end },
              this._now(),
            );
            if (hedgeCr.end !== explicitRange.end ||
                (explicitRange.total != null && hedgeCr.total != null && hedgeCr.total !== explicitRange.total)) {
              hResp.body.cancel().catch(() => {});
              return;
            }
            hedgeReader = hResp.body.getReader();
            let hPos = resumeOffset;
            for (;;) {
              const { done, value } = await hedgeReader.read();
              if (settled) return;
              if (done) {
                if (hPos >= knownLen) {
                  mergeFreshness(explicitRange, hedgeCr);
                  received = knownLen;
                  onProgress(out, received);
                  finish(true);
                }
                return;
              }
              if (!value || value.byteLength === 0) continue;
              if (hPos + value.byteLength > knownLen) {
                hedgeReader.cancel().catch(() => {});
                return;
              }
              out.set(value, hPos);
              hPos += value.byteLength;
              if (hPos > received) {
                received = hPos;
                onProgress(out, received);
              }
            }
          } catch {
            // Ignore hedge errors; primary is still running!
          } finally {
            this._decOrigin(this._originHedges, origin);
            this._notifySlotFreed(origin);
            try {
              hedgeReader?.releaseLock?.();
            } catch {
              // ignore
            }
          }
        })();
      };

      stallTimer = setTimeout(checkStall, bodyStallMs);
    });
  }

  /**
   * Enable or disable W3 cross-worker bounded adaptive byte-range coalescing.
   * Pass `null` / `false` to disable, or `{ initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 4*1024*1024 }`.
   */
  setAdaptiveCoalesce(cfg) {
    this._adaptiveCoalesce = cfg ? {
      initialMs: cfg.initialMs ?? 3,
      extendMs: cfg.extendMs ?? 2,
      maxDeadlineMs: cfg.maxDeadlineMs ?? 12,
      maxGapBytes: cfg.maxGapBytes ?? 32 * 1024,
      maxSpanBytes: cfg.maxSpanBytes ?? 4 * 1024 * 1024,
      flushItems: cfg.flushItems ?? 64,
      flushBytes: cfg.flushBytes ?? 64 * 1024 * 1024,
      extendOnSameUrl: cfg.extendOnSameUrl ?? true,
      streaming: cfg.streaming ?? true,
      targetParallelSpans: cfg.targetParallelSpans ?? 4,
      minParallelSpanBytes: cfg.minParallelSpanBytes ?? 256 * 1024,
      balanceSpans: cfg.balanceSpans ?? true,
      minSplitSpanBytes: cfg.minSplitSpanBytes ?? 3500 * 1024,
      headerFastPath: cfg.headerFastPath ?? true,
      hedgeMs: cfg.hedgeMs ?? 0,
      bodyStallMs: cfg.bodyStallMs ?? 0,
      bodyMinBytesPerSec: cfg.bodyMinBytesPerSec ?? 150 * 1024,
      bodyRelativeRatio: cfg.bodyRelativeRatio ?? 0.35,
      motionInitialMs: cfg.motionInitialMs ?? 0,
      motionExtendMs: cfg.motionExtendMs ?? 15,
      motionMaxDeadlineMs: cfg.motionMaxDeadlineMs ?? 0,
    } : null;
  }

  /**
   * Notify the pool whether the map camera is actively panning or zooming.
   * While active (and `motionMaxDeadlineMs > 0`), the adaptive coalescer widens its
   * batching window so intermediate tiles aborted mid-gesture are pruned before hitting
   * the network. When motion ends (`false`), any pending groups flush immediately.
   */
  setMotionActive(active) {
    const next = Boolean(active);
    const wasActive = this._motionActive;
    this._motionActive = next;
    if (wasActive && !next && this._adaptiveGroups && this._adaptiveGroups.size > 0 && this._adaptiveCoalesce) {
      const cfg = this._adaptiveCoalesce;
      const pending = Array.from(this._adaptiveGroups.values());
      this._adaptiveGroups.clear();
      for (const group of pending) {
        if (group.flushed) continue;
        group.flushed = true;
        if (group.timer != null) {
          clearTimeout(group.timer);
          group.timer = null;
        }
        this._flushAdaptiveGroup(group, cfg);
      }
    }
  }

  _fetchViaAdaptiveCoalescer(source, request, range, reqHeaders, ifMatch, ifUnmodifiedSince, cacheMode, signal) {
    if (signal?.aborted) return Promise.reject(makeAbortError());
    const cfg = this._adaptiveCoalesce;
    if (!this._adaptiveGroups) this._adaptiveGroups = new Map();
    const gkey = `${source.bucket}\0${ifMatch || ''}\0${ifUnmodifiedSince || ''}`;

    return new Promise((resolve, reject) => {
      const len = range.end - range.start + 1;
      const item = {
        start: range.start,
        end: range.end,
        len,
        seq: ++this._adaptiveSeq,
        signal,
        request,
        resolve,
        reject,
        aborted: false,
      };
      if (signal) {
        const onAbort = () => {
          item.aborted = true;
          this._stats.prunedBeforeDispatch += 1;
          reject(makeAbortError());
        };
        signal.addEventListener('abort', onAbort, { once: true });
        item._cleanup = () => signal.removeEventListener('abort', onAbort);
      }

      const inMotion = this._motionActive && cfg.motionMaxDeadlineMs > 0;
      const effInitialMs = inMotion && cfg.motionInitialMs > 0 ? cfg.motionInitialMs : cfg.initialMs;
      const effExtendMs = inMotion && cfg.motionExtendMs > 0 ? cfg.motionExtendMs : cfg.extendMs;
      const effMaxDeadlineMs = inMotion ? cfg.motionMaxDeadlineMs : cfg.maxDeadlineMs;

      const now = performance.now();
      let group = this._adaptiveGroups.get(gkey);
      let compatible = false;
      let alreadyCovered = false;
      if (!group) {
        group = {
          gkey,
          ...source,
          retired: false,
          reqHeaders,
          ifMatch,
          ifUnmodifiedSince,
          cacheMode,
          items: [],
          totalBytes: 0,
          hardDeadline: now + effMaxDeadlineMs,
          timer: null,
        };
        this._adaptiveGroups.set(gkey, group);
      } else {
        for (const ex of group.items) {
          if (!ex.aborted && !ex.signal?.aborted && item.start >= ex.start && item.end <= ex.end) {
            alreadyCovered = true;
            break;
          }
          if (compatible) continue;
          const spanStart = Math.min(ex.start, item.start);
          const spanEnd = Math.max(ex.end, item.end);
          if (
            spanEnd - spanStart + 1 <= cfg.maxSpanBytes &&
            item.start <= ex.end + 1 + cfg.maxGapBytes &&
            ex.start <= item.end + 1 + cfg.maxGapBytes
          ) {
            compatible = true;
          }
        }
      }

      group.items.push(item);
      group.totalBytes += len;

      const flush = () => {
        if (group.flushed) return;
        group.flushed = true;
        if (group.timer != null) {
          clearTimeout(group.timer);
          group.timer = null;
        }
        if (this._adaptiveGroups.get(gkey) === group) {
          this._adaptiveGroups.delete(gkey);
        }
        this._flushAdaptiveGroup(group, cfg);
      };
      group.flush = flush;

      if (group.items.length >= cfg.flushItems || group.totalBytes >= cfg.flushBytes) {
        flush();
        return;
      }

      const remaining = Math.max(0, group.hardDeadline - now);
      if (group.items.length === 1) {
        if (cfg.headerFastPath !== false && !inMotion && range.start === 0) {
          group.microtask = true;
          queueMicrotask(flush);
        } else {
          const delay = Math.min(effInitialMs, remaining);
          if (delay <= 0) flush();
          else group.timer = setTimeout(flush, delay);
        }
      } else if (!group.microtask && !alreadyCovered && effExtendMs > 0 && (compatible || cfg.extendOnSameUrl !== false)) {
        // Under center-out spiral tile order (MapLibre), consecutive arrivals alternate rows
        // (y, y+1, y-1, y...) before circling back to adjacent columns on row y. Extending on
        // same-URL arrivals (bounded by hardDeadline) prevents premature flush before row
        // neighbors arrive from the other workers.
        const delay = Math.min(effExtendMs, remaining);
        if (group.timer != null) clearTimeout(group.timer);
        if (delay <= 0) flush();
        else group.timer = setTimeout(flush, delay);
      }
    });
  }

  _flushAdaptiveGroup(group, cfg) {
    const plan = this._planAdaptiveGroup(group, cfg);
    if (!plan) return;
    for (const ws of plan.activeSpans) {
      this._dispatchPlannedSpan(plan.group, ws, plan.assemblers, cfg);
    }
  }

  _planAdaptiveGroup(group, cfg) {
    const live = group.items.filter((it) => !it.aborted && !it.signal?.aborted);
    if (live.length === 0) return null;

    live.sort((a, b) => a.start - b.start);
    const baseParallel = cfg.targetParallelSpans ?? 4;
    let targetParallel = baseParallel;
    if (baseParallel > 2) {
      let groupOrigin = null;
      try { groupOrigin = new URL(group.url).origin; } catch { /* ignore */ }
      if (groupOrigin) {
        const activeUrls = new Set([group.url]);
        if (this._adaptiveGroups) {
          for (const other of this._adaptiveGroups.values()) {
            try {
              if (new URL(other.url).origin === groupOrigin) activeUrls.add(other.url);
            } catch { /* ignore */ }
          }
        }
        for (const fk of this._inFlight.keys()) {
          const u = fk.slice(0, fk.indexOf('\0'));
          if (u && u !== group.url) {
            try {
              if (new URL(u).origin === groupOrigin) activeUrls.add(u);
            } catch { /* ignore */ }
          }
        }
        if (activeUrls.size > 1) {
          targetParallel = Math.max(2, Math.min(baseParallel, Math.floor(MAX_ORIGIN_CONNECTIONS / activeUrls.size)));
        }
      }
    }
    const minParallelBytes = cfg.minParallelSpanBytes ?? 256 * 1024;
    const balanceSpans = cfg.balanceSpans !== false && !this._noStrongEtagUrls.has(group.bucket);
    const spans = [];

    // Pass 1: Always deduplicate strictly overlapping/contained ranges, and coalesce
    // tiny adjacent spans (< minParallelBytes) within maxGapBytes.
    // When `balanceSpans` is enabled, unconditionally union overlapping ranges so staircase
    // overlaps never duplicate bytes over the wire; Pass 3 partitions any oversized union
    // cleanly into strictly disjoint wire spans. Keep oversized individual items (> maxSpanBytes)
    // isolated so they stay on the single-fetch path.
    for (const it of live) {
      const last = spans[spans.length - 1];
      const itOversized = it.len > cfg.maxSpanBytes;
      if (last && !itOversized && !last.oversized) {
        const newEnd = Math.max(last.end, it.end);
        const mergedLen = newEnd - last.start + 1;
        const overlaps = it.start <= last.end;
        const contained = it.start >= last.start && it.end <= last.end;
        const bothSmall = last.end - last.start + 1 < minParallelBytes && it.len < minParallelBytes;
        const withinGap = it.start <= last.end + 1 + cfg.maxGapBytes;
        if (
          contained ||
          (overlaps && (balanceSpans || mergedLen <= cfg.maxSpanBytes)) ||
          (targetParallel <= 0 && withinGap && mergedLen <= cfg.maxSpanBytes) ||
          (bothSmall && withinGap && mergedLen <= cfg.maxSpanBytes)
        ) {
          last.end = newEnd;
          last.items.push(it);
          continue;
        }
      }
      spans.push({ start: it.start, end: it.end, items: [it], oversized: itOversized });
    }

    // Pass 2 (Stage 7 Socket-Budget-Aware Coalescing): If spans still exceed
    // `targetParallel`, greedily merge the smallest adjacent mergeable pair until
    // we fit within the parallel socket budget (never collapsing <= targetParallel
    // large disjoint blocks onto 1-2 idle-socket blobs).
    if (targetParallel > 0) {
      while (spans.length > targetParallel) {
        let bestIdx = -1;
        let bestLen = Infinity;
        for (let i = 0; i < spans.length - 1; i++) {
          const a = spans[i];
          const b = spans[i + 1];
          if (b.start <= a.end + 1 + cfg.maxGapBytes) {
            const mergedLen = Math.max(a.end, b.end) - a.start + 1;
            if (mergedLen <= cfg.maxSpanBytes && mergedLen < bestLen) {
              bestLen = mergedLen;
              bestIdx = i;
            }
          }
        }
        if (bestIdx < 0) break;
        const a = spans[bestIdx];
        const b = spans[bestIdx + 1];
        a.end = Math.max(a.end, b.end);
        a.items.push(...b.items);
        spans.splice(bestIdx + 1, 1);
      }
    }

    // Filter out cached/aborted items and tighten span extents before Pass 3 splitting.
    const activeSpans = [];
    for (const span of spans) {
      const uncached = [];
      for (const it of span.items) {
        if (it.aborted || it.signal?.aborted) continue;
        const cached = !group.retired && this._lookupCache(
          group.bucket,
          `bytes=${it.start}-${it.end}`,
          { start: it.start, end: it.end },
          group.ifMatch,
          group.ifUnmodifiedSince,
        );
        if (cached) {
          it._cleanup?.();
          it.resolved = true;
          resolveResponse(it.resolve, it.reject, () => this._buildResponse(cached));
        } else {
          uncached.push(it);
        }
      }
      if (uncached.length === 0) continue;
      let spanStart = uncached[0].start;
      let spanEnd = uncached[0].end;
      for (let i = 1; i < uncached.length; i++) {
        if (uncached[i].start < spanStart) spanStart = uncached[i].start;
        if (uncached[i].end > spanEnd) spanEnd = uncached[i].end;
      }
      activeSpans.push({ start: spanStart, end: spanEnd, items: uncached });
    }
    if (activeSpans.length === 0) return null;

    // Pass 3 (Wave-Packer Load-Balanced Disjoint Span Splitting):
    // 1. Partition any overlap-unioned span exceeding `maxSpanBytes` into strictly disjoint
    //    wire sub-spans (0 duplicate bytes over the wire).
    // 2. While idle HTTP/1.1 connection slots remain (`activeSpans.length < splitTarget`),
    //    split the largest span >= `minSplitSpanBytes` at an internal item boundary near its
    //    midpoint so all available sockets finish in parallel without stragglers.
    if (balanceSpans) {
      const splitTarget = targetParallel > 0 ? targetParallel : 4;
      const minSplitBytes = cfg.minSplitSpanBytes ?? 3500 * 1024;
      const splitSpanAt = (span) => {
        // Never split a lone oversized individual request; route it through the single-fetch path
        // so bounded 200-fallback memory caps apply before headers arrive.
        if (span.items.length === 1 && span.items[0].len > cfg.maxSpanBytes) return [span];
        const spanLen = span.end - span.start + 1;
        const mid = span.start + Math.floor(spanLen / 2) - 1;
        const lo = span.start + Math.floor(spanLen * 0.35);
        const hi = span.start + Math.floor(spanLen * 0.65);
        let splitByte = mid;
        let bestDist = Infinity;
        for (const it of span.items) {
          if (it.end >= lo && it.end <= hi && it.end < span.end) {
            const d = Math.abs(it.end - mid);
            if (d < bestDist) {
              bestDist = d;
              splitByte = it.end;
            }
          }
        }
        const leftItems = [];
        const rightItems = [];
        let leftEnd = span.start;
        let rightStart = span.end;
        for (const it of span.items) {
          if (it.start <= splitByte) {
            leftItems.push(it);
            const clippedEnd = Math.min(it.end, splitByte);
            if (clippedEnd > leftEnd) leftEnd = clippedEnd;
          }
          if (it.end > splitByte) {
            rightItems.push(it);
            const clippedStart = Math.max(it.start, splitByte + 1);
            if (clippedStart < rightStart) rightStart = clippedStart;
          }
        }
        const out = [];
        if (leftItems.length > 0) out.push({ start: span.start, end: leftEnd, items: leftItems });
        if (rightItems.length > 0) out.push({ start: rightStart, end: span.end, items: rightItems });
        return out;
      };

      // 3a. Enforce maxSpanBytes hard cap on any oversized union span.
      for (let i = 0; i < activeSpans.length; ) {
        const s = activeSpans[i];
        if (s.end - s.start + 1 > cfg.maxSpanBytes && s.end > s.start) {
          const parts = splitSpanAt(s);
          if (parts.length < 2) {
            i += 1;
            continue;
          }
          activeSpans.splice(i, 1, ...parts);
        } else {
          i += 1;
        }
      }

      // 3b. Fill idle connection slots by splitting the largest spans >= minSplitBytes.
      while (activeSpans.length < splitTarget) {
        let maxIdx = -1;
        let maxLen = minSplitBytes - 1;
        for (let i = 0; i < activeSpans.length; i++) {
          const s = activeSpans[i];
          if (s.items.length === 1 && s.items[0].len > cfg.maxSpanBytes) continue;
          const len = s.end - s.start + 1;
          if (len > maxLen && s.end > s.start) {
            maxLen = len;
            maxIdx = i;
          }
        }
        if (maxIdx < 0) break;
        const parts = splitSpanAt(activeSpans[maxIdx]);
        if (parts.length < 2) break;
        activeSpans.splice(maxIdx, 1, ...parts);
      }
    }

    // Build straddling-item streaming reassemblers for items split across >=2 wire spans.
    const itemSpanCounts = new Map();
    for (const ws of activeSpans) {
      for (const it of ws.items) {
        itemSpanCounts.set(it, (itemSpanCounts.get(it) || 0) + 1);
      }
    }
    const assemblers = new Map();
    for (const [it, count] of itemSpanCounts.entries()) {
      if (count > 1) {
        assemblers.set(it, {
          remaining: count,
          buf: null,
          parts: [],
          releaseSiblings: [],
          validator: undefined,
          etag: null,
          lm: null,
          totalStr: '*',
          settled: false,
        });
      }
    }

    // Strict center-first warm-socket dispatch: earliest-arriving (center-viewport) span
    // claims the warm keep-alive TCP+TLS socket from the header GET, with largest-span tie-break.
    if (balanceSpans && activeSpans.length > 1) {
      for (const ws of activeSpans) {
        let sMin = Infinity;
        for (const it of ws.items) {
          if (it.seq < sMin) sMin = it.seq;
        }
        ws._minSeq = sMin;
      }
      activeSpans.sort((a, b) => (a._minSeq - b._minSeq) || ((b.end - b.start) - (a.end - a.start)));
    }

    return { group, activeSpans, assemblers };
  }

  _dispatchPlannedSpan(group, ws, assemblers, cfg) {
    const enableStreaming = cfg.streaming !== false;
    const spanStart = ws.start;
    const spanEnd = ws.end;
    const pending = [];
    const hdrs = new Headers(group.reqHeaders);
    hdrs.set('Range', `bytes=${spanStart}-${spanEnd}`);
    const ac = new AbortController();

    // Deferred release helper wired after `livePending` is initialized.
    let livePending = 0;
    const releaseSpanFor = (part) => {
      if (part.resolved || part._spanAborted) return;
      part._spanAborted = true;
      livePending -= 1;
      part._cleanup?.();
      if (livePending <= 0) ac.abort();
    };

    for (const it of ws.items) {
      const acc = assemblers.get(it);
      if (!acc) {
        pending.push(it);
        continue;
      }
      const pStart = Math.max(it.start, spanStart);
      const pEnd = Math.min(it.end, spanEnd);
      const pLen = pEnd - pStart + 1;
      const partRec = { start: pStart, end: pEnd, len: pLen, received: -1 };
      acc.parts.push(partRec);

      const abortOtherParts = () => {
        for (const fn of acc.releaseSiblings) fn();
        acc.releaseSiblings.length = 0;
      };

      const fallbackSingleFetch = (mismatch) => {
        if (acc.settled) return;
        // An invalidated split must not disable splitting for, or reload over, its successor.
        const isMismatch = mismatch && !it.request.retired;
        acc.settled = true;
        abortOtherParts();
        if (isMismatch) this._invalidateBucket(group.bucket);
        const fbHdrs = new Headers(group.reqHeaders);
        fbHdrs.set('Range', `bytes=${it.start}-${it.end}`);
        this.fetch(group.url, {
          credentials: group.credentials,
          mode: group.mode,
          method: 'GET',
          headers: fbHdrs,
          cache: isMismatch ? 'reload' : group.cacheMode,
          signal: it.signal,
          _bypassAdaptive: true,
          _bypassInFlightSpan: true,
          _retired: it.request.retired,
        }).then(
          (resp) => {
            if (it.resolved || it.aborted) return;
            it.resolved = true;
            it._cleanup?.();
            it.resolve(resp);
          },
          (err) => {
            if (it.resolved || it.aborted) return;
            it.resolved = true;
            it._cleanup?.();
            it.reject(err);
          },
        );
      };

      const finalizeAssembler = () => {
        acc.settled = true;
        if (it.resolved || it.aborted) return;
        it.resolved = true;
        it._cleanup?.();
        const total = acc.totalStr !== '*' ? Number(acc.totalStr) : null;
        acc.parts.sort((a, b) => a.start - b.start);
        if (
          total !== null &&
          Number.isFinite(total) &&
          it.start >= total &&
          acc.parts.every((pr) => pr.received === 0)
        ) {
          resolveResponse(it.resolve, it.reject, () => {
            const outHdrs = new Headers({ 'content-range': `bytes */${total}` });
            return new Response(null, { status: 416, headers: outHdrs });
          });
          return;
        }
        let validLen = 0;
        let eofReached = false;
        for (const pr of acc.parts) {
          if (pr.received < 0) {
            it.reject(new Error('Incomplete split range response'));
            return;
          }
          if (eofReached) {
            if (pr.received !== 0) {
              it.reject(new Error('Inconsistent split range response after EOF'));
              return;
            }
            continue;
          }
          if (pr.received < pr.len) {
            if (total !== null && Number.isFinite(total) && pr.start + pr.received === total) {
              validLen += pr.received;
              eofReached = true;
            } else {
              it.reject(new Error('Truncated split range response'));
              return;
            }
          } else {
            validLen += pr.received;
          }
        }
        const raw = acc.buf || new Uint8Array(0);
        const out = validLen < raw.byteLength ? raw.subarray(0, validLen) : raw;
        resolveResponse(it.resolve, it.reject, () => {
          const outHdrs = new Headers();
          outHdrs.set('content-length', String(out.byteLength));
          outHdrs.set('content-range', `bytes ${it.start}-${it.start + out.byteLength - 1}/${acc.totalStr}`);
          if (acc.etag) outHdrs.set('etag', acc.etag);
          if (acc.lm) outHdrs.set('last-modified', acc.lm);
          applyFreshnessHeaders(outHdrs, acc, this._now());
          return new Response(out, { status: 206, headers: outHdrs });
        });
      };

      const part = {
        start: pStart,
        end: pEnd,
        len: pLen,
        signal: it.signal,
        aborted: false,
        resolved: false,
        _onSlice: (slice, etag, lm, totalStr, freshness) => {
          if (acc.settled || it.aborted || it.signal?.aborted) return;
          const strongEtag = getStrongEtag(etag);
          // Only a matching strong ETag proves split responses are byte-identical;
          // without one, remember the URL and fall back to a plain single GET.
          if (!strongEtag) {
            if (!it.request.retired) this._noStrongEtagUrls.add(group.bucket);
            fallbackSingleFetch(false);
            return;
          }
          if (totalStr !== '*' && acc.totalStr !== '*' && totalStr !== acc.totalStr) {
            part.reject(new Error('Inconsistent split range totals'));
            return;
          }
          mergeFreshness(acc, freshness);
          if (acc.validator === undefined) {
            acc.validator = strongEtag;
            acc.etag = etag;
            acc.lm = lm;
            if (totalStr !== '*') acc.totalStr = totalStr;
          } else if (acc.validator !== strongEtag) {
            // Strong ETag rotated mid-flight across split sub-spans: invalidate and reload.
            fallbackSingleFetch(true);
            return;
          } else if (acc.totalStr === '*' && totalStr !== '*') {
            acc.totalStr = totalStr;
          }
          const dstOff = pStart - it.start;
          const copyLen = Math.min(slice.byteLength, it.len - dstOff);
          if (copyLen > 0) {
            if (!acc.buf) acc.buf = new Uint8Array(it.len);
            acc.buf.set(copyLen === slice.byteLength ? slice : slice.subarray(0, copyLen), dstOff);
          }
          partRec.received = copyLen;
          acc.remaining -= 1;
          if (acc.remaining === 0) finalizeAssembler();
        },
        resolve: (resp) => {
          if (acc.settled || it.aborted || it.resolved) return;
          // A trailing split part past EOF returns 416 `bytes */total`: record it as 0 bytes
          // so earlier parts covering `[it.start..total-1]` still assemble into a valid 206.
          if (resp.status === 416) {
            const cr = resp.headers.get('content-range');
            const m = cr && /^bytes\s+\*\/(\d+)$/i.exec(cr.trim());
            const total = m ? Number(m[1]) : acc.totalStr !== '*' ? Number(acc.totalStr) : null;
            if (total !== null && Number.isFinite(total) && pStart >= total) {
              if (acc.totalStr !== '*' && Number(acc.totalStr) !== total) {
                part.reject(new Error('Inconsistent split range totals'));
                return;
              }
              acc.totalStr = String(total);
              partRec.received = 0;
              acc.remaining -= 1;
              if (acc.remaining === 0) finalizeAssembler();
              return;
            }
          }
          // Non-206 fallback (e.g., 200 OK or 4xx/5xx) on a split part: settle and abort siblings.
          acc.settled = true;
          abortOtherParts();
          it.resolved = true;
          it._cleanup?.();
          it.resolve(resp);
        },
        reject: (err) => {
          if (acc.settled || it.aborted || it.resolved) return;
          acc.settled = true;
          abortOtherParts();
          it.resolved = true;
          it._cleanup?.();
          it.reject(err instanceof TruncatedRangeError
            ? new Error('Truncated split range response', { cause: err })
            : err);
        },
      };
      acc.releaseSiblings.push(() => releaseSpanFor(part));
      pending.push(part);
    }

    // Sort pending items by end byte ascending for O(1) streaming wakeup checks.
    pending.sort((a, b) => a.end - b.end);
    let pendingHead = 0;
    livePending = pending.length;

    for (const it of pending) {
      if (it.signal) {
        const onSpanAbort = () => releaseSpanFor(it);
        it.signal.addEventListener('abort', onSpanAbort, { once: true });
        const prevClean = it._cleanup;
        it._cleanup = () => {
          prevClean?.();
          it.signal.removeEventListener('abort', onSpanAbort);
        };
      }
    }

    const deliverSubrange = (it, buf, range) => {
      if (it.resolved || it.aborted || it._spanAborted) return;
      it.resolved = true;
      livePending -= 1;
      it._cleanup?.();
      if (it._onSlice && (range.total === null || it.start < range.total)) {
        const offset = it.start - range.start;
        it._onSlice(
          buf.subarray(offset, offset + it.len),
          range.etag,
          range.lastModified,
          String(range.total ?? '*'),
          range,
        );
        return;
      }
      resolveResponse(it.resolve, it.reject, () => subrangeResponse(buf, range, it, this._now()));
    };

    const onStreamChunk = enableStreaming
      ? (buf, received, range) => {
          while (pendingHead < pending.length) {
            const it = pending[pendingHead];
            if (it.resolved || it.aborted || it._spanAborted) {
              pendingHead += 1;
              continue;
            }
            const relEnd = it.end - range.start + 1;
            // Only strictly interior items of a verified Content-Range span wake before EOF (#3399).
            if (
              !range.hasContentRange ||
              !Number.isSafeInteger(range.end) ||
              it.end >= range.end ||
              relEnd > received
            ) {
              break;
            }
            pendingHead += 1;
            if (received < spanEnd - spanStart + 1) {
              this._stats.streamedEarlyWakeups += 1;
            }
            deliverSubrange(it, buf, range);
          }
        }
      : undefined;

    const isStreamingComplete = () => {
      for (let i = pendingHead; i < pending.length; i++) {
        const it = pending[i];
        if (!it.resolved && !it.aborted && !it._spanAborted) return false;
      }
      return true;
    };

    this.fetch(group.url, {
      credentials: group.credentials,
      mode: group.mode,
      method: 'GET',
      headers: hdrs,
      cache: group.cacheMode,
      signal: ac.signal,
      _bypassAdaptive: true,
      _retired: group.retired,
      _onStreamChunk: onStreamChunk,
      _isStreamingComplete: enableStreaming ? isStreamingComplete : undefined,
    })
      .then(async (resp) => {
        // If all items were already delivered via streaming, we are done!
        if (isStreamingComplete()) return;

        const status = resp.status;
        const range = status === 206 ? responseRange(resp, ws, this._now()) : null;
        const buf = new Uint8Array(await resp.arrayBuffer());
        for (let i = pendingHead; i < pending.length; i++) {
          const it = pending[i];
          if (it.resolved || it.aborted || it._spanAborted) continue;
          if (status === 206) {
            deliverSubrange(it, buf, range);
          } else {
            it.resolved = true;
            livePending -= 1;
            it._cleanup?.();
            resolveResponse(it.resolve, it.reject, () =>
              new Response(isNullBodyStatus(status) ? null : buf.slice(), { status, headers: resp.headers }),
            );
          }
        }
      })
      .catch((err) => {
        for (let i = pendingHead; i < pending.length; i++) {
          const it = pending[i];
          if (it.resolved || it.aborted || it._spanAborted) continue;
          it.resolved = true;
          livePending -= 1;
          it._cleanup?.();
          it.reject(err);
        }
      });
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
