export const DEFAULT_MAX_CACHE_BYTES: number;
export const MAX_RANGE_FALLBACK_200_BYTES: number;
export const DEFAULT_PREFLIGHT_WARM_TTL_MS: number;
export const DEFAULT_MAX_PREFLIGHT_WARM_ENTRIES: number;
export const MAX_ORIGIN_CONNECTIONS: number;
export function parseExplicitRange(value: string | null): { start: number; end: number } | null;
export function parseSuffixRange(value: string | null): number | null;
export function parseContentRange(value: string | null): { start: number; end: number; total: number | null } | null;
export function sanitizeCacheMode(mode: unknown): RequestCache | undefined;
export function parseMaxAgeMs(headers: Headers): number | null;
export function parseAgeMs(headers: Headers): number;
export function isNonReusable(headers: Headers): boolean;
export function isSimpleRangeHeaderValue(value: string): boolean;
export function computePreflightKey(url: string, headers?: Headers): string | null;

interface TransferOptions {
  hedgeMs?: number; bodyStallMs?: number; bodyMinBytesPerSec?: number; bodyRelativeRatio?: number;
}
export interface SharedFetchPoolOptions extends TransferOptions {
  baseFetch?: typeof fetch; maxCacheBytes?: number; queueDelayMs?: number; preflightGate?: boolean;
  preflightWarmTtlMs?: number; maxPreflightWarmEntries?: number; now?: () => number;
}
export interface AdaptiveCoalesceOptions extends TransferOptions {
  initialMs?: number; extendMs?: number; maxDeadlineMs?: number; maxGapBytes?: number; maxSpanBytes?: number;
  flushItems?: number; flushBytes?: number; extendOnSameUrl?: boolean; streaming?: boolean;
  targetParallelSpans?: number; minParallelSpanBytes?: number; balanceSpans?: boolean;
  minSplitSpanBytes?: number; headerFastPath?: boolean; motionInitialMs?: number;
  motionExtendMs?: number; motionMaxDeadlineMs?: number;
}
export interface SharedFetchPoolStats {
  cacheHitsExact: number; cacheHitsSubrange: number; inFlightDedupHits: number; inFlightSubrangeHits: number;
  originDispatches: number; prunedBeforeDispatch: number; abortedOriginFetches: number; sharedFetchesPreserved: number;
  preflightGateWaits: number; evictions: number; versionInvalidations: number; bytesServedFromCache: number;
  hedgesFired: number; hedgeWins: number; streamedEarlyWakeups: number; abortedPrefixesSalvaged: number;
  bytesSavedByDedup: number; cachedSpans: number; usedBytes: number; inFlight: number;
}
export class SharedFetchPool {
  constructor(options?: SharedFetchPoolOptions);
  fetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response>;
  invalidateUrl(url: string): void;
  invalidatePrefix(prefix: string): void;
  invalidateAll(): void;
  /** Handler for the WASM `set_fetch_invalidation` hook. */
  handleInvalidation(scope: 'url' | 'prefix' | 'all', url?: string): void;
  clearCache(): void;
  setAdaptiveCoalesce(config: AdaptiveCoalesceOptions | null | false): void;
  setMotionActive(active: boolean): void;
  stats(): SharedFetchPoolStats;
}
