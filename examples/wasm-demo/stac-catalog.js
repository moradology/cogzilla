/**
 * STAC API catalog discovery + WASM mosaic specification helpers for the
 * Cogzilla WASM demo (`examples/wasm-demo/index.html`).
 *
 * Defaults to standard STAC API (`POST /search`) so the demo points directly
 * at public STAC catalogs (e.g. Element 84 Earth Search) with zero backend
 * setup. Also supports Cogzilla's pgSTAC routes (`POST /searches/register` +
 * `GET /searches/{id}/bbox/{w},{s},{e},{n}/assets`) when `mode === 'pgstac'`.
 *
 * Pure ES module with zero DOM dependencies so it is unit-testable in Node.
 */

export const COMPOSITING_MODES = Object.freeze([
  { id: 'first', label: 'first (newest scene)', needsAllOverlaps: false },
  { id: 'p25', label: 'p25 (25th percentile)', needsAllOverlaps: true },
  { id: 'median', label: 'median (50th percentile)', needsAllOverlaps: true },
  { id: 'lowest', label: 'lowest (min pixel)', needsAllOverlaps: true },
  { id: 'highest', label: 'highest (max pixel)', needsAllOverlaps: true },
  { id: 'mean', label: 'mean (average)', needsAllOverlaps: true },
  { id: 'medoid', label: 'medoid (spectral)', needsAllOverlaps: true },
]);

export const STAC_PRESETS = Object.freeze([
  {
    id: 'earth-search-puget',
    label: 'Earth Search · Sentinel-2 (Puget Sound)',
    catalogUrl: 'https://earth-search.aws.element84.com/v1',
    mode: 'stac',
    collection: 'sentinel-2-l2a',
    assetKey: 'visual',
    startDate: '2025-07-01',
    endDate: '2025-08-31',
    bbox: [-122.55, 47.45, -122.15, 47.75],
    maxScenes: 8,
    maxCloudCover: null,
  },
  {
    id: 'earth-search-sf',
    label: 'Earth Search · Sentinel-2 (SF Bay)',
    catalogUrl: 'https://earth-search.aws.element84.com/v1',
    mode: 'stac',
    collection: 'sentinel-2-l2a',
    assetKey: 'visual',
    startDate: '2025-07-01',
    endDate: '2025-08-31',
    bbox: [-122.55, 37.65, -122.15, 37.90],
    maxScenes: 8,
    maxCloudCover: null,
  },
  {
    id: 'local-seeded',
    label: 'Local Seeded Overlap (reproducible)',
    catalogUrl: '/stac',
    mode: 'stac',
    collection: 'demo-puget-overlap',
    assetKey: 'visual',
    startDate: '2026-06-01',
    endDate: '2026-06-30',
    bbox: [-122.6, 47.4, -122.0, 47.8],
    maxScenes: 8,
    maxCloudCover: null,
  },
]);

/**
 * Returns true when the compositing mode requires all overlapping scenes
 * rather than stopping once pixels are covered by the first/newest scene.
 */
export function needsAllOverlaps(compositing) {
  const mode = String(compositing || 'first').trim().toLowerCase();
  return mode !== 'first' && mode !== 'last';
}

/**
 * Normalizes and validates a WGS84 [west, south, east, north] bounding box.
 */
export function normalizeBbox(input) {
  let parts;
  if (Array.isArray(input)) {
    parts = input.map((v) => (v === '' || v === null || v === undefined ? NaN : Number(v)));
  } else {
    const tokens = String(input || '')
      .split(',')
      .map((s) => s.trim());
    if (tokens.length !== 4 || tokens.some((t) => t === '')) {
      throw new Error('Area bbox must be 4 finite numbers: west,south,east,north');
    }
    parts = tokens.map(Number);
  }
  if (parts.length !== 4 || parts.some((n) => !Number.isFinite(n))) {
    throw new Error('Area bbox must be 4 finite numbers: west,south,east,north');
  }
  const [w, s, e, n] = parts;
  if (w < -180 || e > 180 || s < -90 || n > 90 || w >= e || s >= n) {
    throw new Error(`Invalid WGS84 bbox [${parts.join(', ')}]`);
  }
  return [
    Number(w.toFixed(5)),
    Number(s.toFixed(5)),
    Number(e.toFixed(5)),
    Number(n.toFixed(5)),
  ];
}

/**
 * Formats an ISO-8601 STAC datetime interval from YYYY-MM-DD start/end inputs.
 */
export function buildDatetimeRange(startDate, endDate) {
  const s = String(startDate || '').trim();
  const e = String(endDate || '').trim();
  if (!s && !e) return undefined;
  const isoStart = s ? (s.includes('T') ? s : `${s}T00:00:00Z`) : '..';
  const isoEnd = e ? (e.includes('T') ? e : `${e}T23:59:59.999Z`) : '..';
  if (s && e && isoStart > isoEnd) {
    throw new Error(`Start date (${s}) must be on or before end date (${e})`);
  }
  return `${isoStart}/${isoEnd}`;
}

/**
 * Extracts a 2D WGS84 [w, s, e, n] bbox from a 4-element 2D or 6-element 3D STAC bbox.
 */
function extract2dBbox(bbox) {
  if (!Array.isArray(bbox)) return null;
  if (bbox.length === 4 && bbox.every((n) => Number.isFinite(Number(n)))) {
    return bbox.map(Number);
  }
  if (bbox.length === 6 && bbox.every((n) => Number.isFinite(Number(n)))) {
    return [Number(bbox[0]), Number(bbox[1]), Number(bbox[3]), Number(bbox[4])];
  }
  return null;
}

/**
 * Resolves a single asset href from a STAC item or pgSTAC asset record,
 * preferring the item's `rel=self` link as the base URL for relative hrefs.
 */
export function resolveAssetHref(item, assetKey, baseUrl) {
  const assets = item?.assets;
  if (!assets || typeof assets !== 'object') return null;
  const key = String(assetKey || 'visual').trim();
  const entry = assets[key];
  let href = typeof entry === 'string' ? entry : entry?.href;
  if (!href || typeof href !== 'string') return null;
  href = href.trim();
  if (!href) return null;
  if (href.startsWith('http://') || href.startsWith('https://')) {
    return href;
  }
  // Prefer item's rel=self link for relative asset paths (e.g. ./TCI.tif).
  let effectiveBase = baseUrl;
  if (Array.isArray(item?.links)) {
    const selfLink = item.links.find((l) => l && l.rel === 'self' && typeof l.href === 'string' && l.href.trim());
    if (selfLink) {
      try {
        effectiveBase = baseUrl ? new URL(selfLink.href.trim(), baseUrl).toString() : selfLink.href.trim();
      } catch {
        // fall back to baseUrl
      }
    }
  }
  if (effectiveBase) {
    try {
      return new URL(href, effectiveBase).toString();
    } catch {
      return href;
    }
  }
  return href;
}

/**
 * Extracts ordered `{ id, datetime, cloudCover, href, bbox }` scene records from
 * either a STAC API FeatureCollection (`{ features: [...] }`) or a Cogzilla
 * pgSTAC `/assets` JSON array.
 *
 * When `sortNewestFirst` is true (default for STAC API `/search`), items are
 * deterministically ordered by `datetime` descending (then `id` descending) so
 * `first` compositing always picks the newest scene regardless of server sort
 * support.
 */
export function extractScenesFromPayload(
  payload,
  { assetKey = 'visual', baseUrl, maxScenes = 12, sortNewestFirst = false } = {},
) {
  let rawItems;
  if (Array.isArray(payload)) {
    rawItems = payload;
  } else if (payload && Array.isArray(payload.features)) {
    rawItems = payload.features;
  } else {
    throw new Error('Unexpected STAC catalog payload (expected FeatureCollection or item array)');
  }

  const parsed = [];
  let missingAssetCount = 0;
  for (const item of rawItems) {
    const href = resolveAssetHref(item, assetKey, baseUrl);
    if (!href) {
      missingAssetCount += 1;
      continue;
    }
    const cloud = item?.properties?.['eo:cloud_cover'];
    parsed.push({
      id: String(item.id ?? item.item_id ?? href),
      datetime: item.datetime ?? item.properties?.datetime ?? null,
      cloudCover: Number.isFinite(Number(cloud)) ? Number(cloud) : null,
      href,
      bbox: extract2dBbox(item.bbox),
      geometry: item.geometry && typeof item.geometry === 'object' ? item.geometry : null,
    });
  }

  if (sortNewestFirst) {
    parsed.sort((a, b) => {
      const da = a.datetime ? Date.parse(a.datetime) : -Infinity;
      const db = b.datetime ? Date.parse(b.datetime) : -Infinity;
      if (db !== da) return db - da;
      return b.id.localeCompare(a.id);
    });
  }

  const cap = Math.max(1, Math.min(64, Number(maxScenes) || 12));
  const seenHrefs = new Set();
  const scenes = [];
  for (const scene of parsed) {
    if (seenHrefs.has(scene.href)) continue;
    seenHrefs.add(scene.href);
    scenes.push(scene);
    if (scenes.length >= cap) break;
  }
  scenes.missingAssetCount = missingAssetCount;
  return scenes;
}

/**
 * Discovers matching scenes for a collection, bbox, date range, and compositing mode.
 *
 * Modes:
 * - `'stac'` (default): standard STAC API `POST {catalogUrl}/search`
 * - `'pgstac'`: Cogzilla pgSTAC `POST {catalogUrl}/searches/register` +
 *   `GET {catalogUrl}/searches/{id}/bbox/{w},{s},{e},{n}/assets`
 */
export async function discoverStacScenes({
  catalogUrl,
  mode = 'stac',
  collection,
  bbox,
  startDate,
  endDate,
  assetKey = 'visual',
  compositing = 'first',
  maxScenes = 8,
  maxCloudCover = null,
  signal,
  fetchImpl = globalThis.fetch,
}) {
  if (typeof fetchImpl !== 'function') {
    throw new Error('fetch implementation is required');
  }
  const base = String(catalogUrl || '').trim().replace(/\/+$/, '');
  if (!base) throw new Error('Catalog URL is required');
  const col = String(collection || '').trim();
  if (!col) throw new Error('Collection ID is required');

  const normBbox = normalizeBbox(bbox);
  const datetime = buildDatetimeRange(startDate, endDate);
  const cap = Math.max(1, Math.min(64, Number(maxScenes) || 8));
  const allOverlaps = needsAllOverlaps(compositing);
  const cloudCap =
    maxCloudCover !== null && maxCloudCover !== '' && Number.isFinite(Number(maxCloudCover))
      ? Math.max(0, Math.min(100, Number(maxCloudCover)))
      : null;

  if (mode === 'pgstac') {
    const registerBody = {
      collections: [col],
      bbox: normBbox,
      sortby: [{ field: 'datetime', direction: 'desc' }],
    };
    if (datetime) registerBody.datetime = datetime;
    if (cloudCap !== null) {
      registerBody.query = { 'eo:cloud_cover': { lte: cloudCap } };
    }

    const regResp = await fetchImpl(`${base}/searches/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(registerBody),
      signal,
    });
    if (!regResp.ok) {
      const detail = await safeReadText(regResp);
      throw new Error(`Catalog register failed (HTTP ${regResp.status})${detail ? `: ${detail}` : ''}`);
    }
    const regJson = await regResp.json();
    const searchId = regJson?.id;
    if (!searchId) {
      throw new Error('Catalog register response missing search `id`');
    }

    // Always pass exitwhenfull=false&skipcovered=false so overlapping candidates up to
    // items_limit survive footprint-only filtering (preserving both multi-scene compositing
    // and first-valid-pixel fallback when a newer item lacks the asset or has nodata holes).
    const params = new URLSearchParams({
      items_limit: String(cap),
      exitwhenfull: 'false',
      skipcovered: 'false',
    });
    const assetsUrl = `${base}/searches/${encodeURIComponent(searchId)}/bbox/${normBbox.join(',')}/assets?${params}`;
    const assetsResp = await fetchImpl(assetsUrl, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal,
    });
    if (!assetsResp.ok) {
      const detail = await safeReadText(assetsResp);
      throw new Error(`Catalog assets lookup failed (HTTP ${assetsResp.status})${detail ? `: ${detail}` : ''}`);
    }
    const payload = await assetsResp.json();
    const scenes = extractScenesFromPayload(payload, {
      assetKey,
      baseUrl: resolveAbsoluteBaseUrl(base, assetsResp.url),
      maxScenes: cap,
      sortNewestFirst: false,
    });
    return {
      mode: 'pgstac',
      searchId,
      bbox: normBbox,
      datetime: datetime || null,
      compositing,
      needsAllOverlaps: allOverlaps,
      scenes,
      missingAssetCount: scenes.missingAssetCount || 0,
      requests: {
        registerUrl: `${base}/searches/register`,
        assetsUrl,
      },
    };
  }

  // Standard STAC API POST /search: request descending datetime order when supported,
  // and fetch a bounded page margin so missing-asset items don't starve the capped result.
  const pageLimit = Math.min(100, Math.max(cap * 2, 16));
  const searchBody = {
    collections: [col],
    bbox: normBbox,
    limit: pageLimit,
    sortby: [{ field: 'properties.datetime', direction: 'desc' }],
  };
  if (datetime) searchBody.datetime = datetime;
  if (cloudCap !== null) {
    searchBody.query = { 'eo:cloud_cover': { lte: cloudCap } };
  }

  const searchUrl = `${base}/search`;
  let resp = await fetchImpl(searchUrl, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/geo+json, application/json' },
    body: JSON.stringify(searchBody),
    signal,
  });
  // Some minimal STAC APIs return HTTP 400 when `sortby` is unsupported; retry once without it.
  if (resp.status === 400) {
    const fallbackBody = { ...searchBody };
    delete fallbackBody.sortby;
    resp = await fetchImpl(searchUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/geo+json, application/json' },
      body: JSON.stringify(fallbackBody),
      signal,
    });
  }
  if (!resp.ok) {
    const detail = await safeReadText(resp);
    throw new Error(`STAC /search failed (HTTP ${resp.status})${detail ? `: ${detail}` : ''}`);
  }
  const payload = await resp.json();
  const scenes = extractScenesFromPayload(payload, {
    assetKey,
    baseUrl: resolveAbsoluteBaseUrl(base, resp.url),
    maxScenes: cap,
    sortNewestFirst: true,
  });
  return {
    mode: 'stac',
    searchId: null,
    bbox: normBbox,
    datetime: datetime || null,
    compositing,
    needsAllOverlaps: allOverlaps,
    scenes,
    missingAssetCount: scenes.missingAssetCount || 0,
    requests: {
      searchUrl,
    },
  };
}

/**
 * Builds the `cogzilla-wasm` mosaic URL + TileRenderOptions for discovered scenes.
 * Uses `url` + `opts.extra_urls` + `opts.pixel_selection`, matching `cogzilla-wasm`.
 */
export function buildStacMosaicSpec(scenes, { compositing = 'first', reproject = 'bilinear' } = {}) {
  if (!Array.isArray(scenes) || scenes.length === 0) return null;
  const urls = scenes.map((s) => s.href);
  const pixelSelection = String(compositing || 'first').trim().toLowerCase();
  const opts = { reproject };
  if (urls.length > 1) {
    opts.extra_urls = urls.slice(1);
    opts.pixel_selection = pixelSelection;
  }
  let bounds = null;
  for (const s of scenes) {
    if (!Array.isArray(s.bbox) || s.bbox.length !== 4) continue;
    if (!bounds) {
      bounds = [...s.bbox];
    } else {
      bounds[0] = Math.min(bounds[0], s.bbox[0]);
      bounds[1] = Math.min(bounds[1], s.bbox[1]);
      bounds[2] = Math.max(bounds[2], s.bbox[2]);
      bounds[3] = Math.max(bounds[3], s.bbox[3]);
    }
  }
  return {
    url: urls[0],
    urls,
    bounds,
    opts,
  };
}

/**
 * Builds a GeoJSON FeatureCollection of STAC item footprints for MapLibre overlay,
 * falling back to a bbox polygon when an item omits `geometry`.
 */
export function buildFootprintsGeoJson(scenes) {
  const features = [];
  if (Array.isArray(scenes)) {
    scenes.forEach((sc, idx) => {
      let geometry = sc.geometry;
      if (!geometry && Array.isArray(sc.bbox) && sc.bbox.length === 4) {
        const [w, s, e, n] = sc.bbox;
        geometry = {
          type: 'Polygon',
          coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]],
        };
      }
      if (!geometry) return;
      features.push({
        type: 'Feature',
        properties: {
          id: sc.id,
          rank: idx + 1,
          datetime: sc.datetime || '',
          cloudCover: sc.cloudCover,
        },
        geometry,
      });
    });
  }
  return { type: 'FeatureCollection', features };
}

/**
 * Guards async catalog lookups so rapid filter edits abort superseded fetches
 * and ignore stale completions.
 */
export function createCatalogRequestGuard() {
  let gen = 0;
  let controller = null;
  return {
    begin() {
      if (controller) controller.abort();
      gen += 1;
      controller = new AbortController();
      const myGen = gen;
      return {
        generation: myGen,
        signal: controller.signal,
        isCurrent: () => myGen === gen && !controller.signal.aborted,
      };
    },
    cancel() {
      gen += 1;
      if (controller) {
        controller.abort();
        controller = null;
      }
    },
    currentGeneration() {
      return gen;
    },
  };
}

function resolveAbsoluteBaseUrl(base, respUrl) {
  const candidate = respUrl || `${base}/`;
  if (/^https?:\/\//i.test(candidate)) return candidate;
  const docHref = globalThis.location?.href;
  if (docHref) {
    try {
      return new URL(candidate, docHref).toString();
    } catch {
      return candidate;
    }
  }
  return candidate;
}

async function safeReadText(resp) {
  try {
    const txt = await resp.text();
    return txt.trim().slice(0, 200);
  } catch {
    return '';
  }
}
