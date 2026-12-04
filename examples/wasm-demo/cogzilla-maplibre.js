/**
 * Ergonomic MapLibre GL JS adapter for `cogzilla-wasm` (#1961).
 *
 * Zero-config Stage 9 browser I/O (4 workers, SharedFetchPool, socket-budget-aware
 * 206 streaming coalescing, live in-flight sub-range joining, and relative peer-speed
 * resume-hedging) via two clean APIs:
 *
 *   1. Stateless Style-JSON URLs (zero handle management, works in style.json / React-Map-GL):
 *        const cogzilla = await registerCogzillaProtocol(maplibregl);
 *        map.addSource('dem', {
 *          type: 'raster',
 *          tiles: [cogzilla.buildTileUrl('https://.../dem.tif', { algorithm: 'hillshade' })],
 *          tileSize: 256,
 *        });
 *
 *   2. Reactive Layer Helper (live sliders, fitBounds, automatic handle cleanup):
 *        const layer = await cogzilla.addCogLayer(map, 'rainier', {
 *          url: 'https://.../USGS_13_n47w122.tif',
 *          algorithm: 'hillshade',
 *          reproject: 'cubic',
 *        });
 *        await layer.fitBounds();
 *        await layer.setOptions({ algorithm: 'shaded_relief', rescale: [0, 4400] });
 */

import { createCogzillaEngine } from './worker-pool.js';

const NUMERIC_ARRAY_KEYS = new Set(['rescale', 'bands', 'bidx']);
const NUMERIC_SCALAR_KEYS = new Set([
  'nodata',
  'azimuth',
  'altitude',
  'z_factor',
  'blend_intensity',
  'ambient_svf',
  'shadow_radius',
  'penumbra_deg',
  'radius',
  'radius_m',
  'tpi_radius_m',
  'interval',
  'contour_increment',
  'contour_thickness',
  'contour_minz',
  'contour_maxz',
  'nodata_height',
  'window',
  'speckle_window',
  'looks',
  'speckle_looks',
]);
const BOOLEAN_KEYS = new Set([
  'unscale',
  'multidirectional',
  'cast_shadows',
  'normalize',
  'dem_normalize',
  'to_db',
  'speckle_to_db',
]);

/**
 * Build a stateless `cogzilla://cog?...&z={z}&x={x}&y={y}` tile URL template
 * compatible with MapLibre `raster` sources and static `style.json` files.
 */
export function buildCogzillaTileUrl(url, options = {}, { protocol = 'cogzilla' } = {}) {
  if (!url || typeof url !== 'string') {
    throw new Error('buildCogzillaTileUrl requires a non-empty COG url');
  }
  const params = new URLSearchParams();
  params.set('url', url);
  for (const [k, v] of Object.entries(options || {})) {
    if (v === undefined || v === null) continue;
    if (k === 'extra_urls' && Array.isArray(v)) {
      for (const u of v) {
        if (u) params.append('extra_url', String(u));
      }
    } else if (Array.isArray(v)) {
      if (v.some((el) => el !== null && typeof el === 'object')) {
        params.set(k, JSON.stringify(v));
      } else {
        params.set(k, v.join(','));
      }
    } else if (typeof v === 'object') {
      params.set(k, JSON.stringify(v));
    } else {
      params.set(k, String(v));
    }
  }
  return `${protocol}://cog?${params.toString()}&z={z}&x={x}&y={y}`;
}

/**
 * Parse either a registered layer URL (`cogzilla://layer/{cfgId}/{z}/{x}/{y}`)
 * or a stateless style-JSON URL (`cogzilla://cog?url=...&z=11&x=332&y=720`).
 */
export function parseCogzillaTileUrl(rawUrl, protocol = 'cogzilla') {
  const prefix = `${protocol}://`;
  if (typeof rawUrl !== 'string' || !rawUrl.startsWith(prefix)) {
    throw new Error(`Invalid ${protocol} URL: ${rawUrl}`);
  }
  const rest = rawUrl.slice(prefix.length);

  if (rest.startsWith('layer/')) {
    const parts = rest.slice('layer/'.length).split('/');
    if (parts.length < 4) {
      throw new Error(`Invalid ${protocol} layer URL: ${rawUrl}`);
    }
    const cfgId = decodeURIComponent(parts[0]);
    const z = Number(parts[1]);
    const x = Number(parts[2]);
    const y = Number(parts[3]);
    if (!Number.isFinite(z) || !Number.isFinite(x) || !Number.isFinite(y)) {
      throw new Error(`Invalid tile coordinates in ${rawUrl}`);
    }
    return { mode: 'layer', cfgId, z, x, y };
  }

  const qIdx = rest.indexOf('?');
  if (qIdx < 0) {
    throw new Error(`Missing query string in stateless ${protocol} URL: ${rawUrl}`);
  }
  const params = new URLSearchParams(rest.slice(qIdx + 1));
  const url = params.get('url');
  const z = Number(params.get('z'));
  const x = Number(params.get('x'));
  const y = Number(params.get('y'));
  if (!url || !Number.isFinite(z) || !Number.isFinite(x) || !Number.isFinite(y)) {
    throw new Error(`Missing url/z/x/y in ${rawUrl}`);
  }

  const opts = {};
  const extraUrls = params.getAll('extra_url').filter(Boolean);
  if (extraUrls.length > 0) {
    opts.extra_urls = extraUrls;
  }

  for (const [k, rawVal] of params.entries()) {
    if (k === 'url' || k === 'z' || k === 'x' || k === 'y' || k === 'extra_url') continue;
    if (NUMERIC_ARRAY_KEYS.has(k)) {
      const nums = rawVal.split(',').map(Number);
      if (nums.every(Number.isFinite)) opts[k] = nums;
    } else if (NUMERIC_SCALAR_KEYS.has(k)) {
      const n = Number(rawVal);
      if (Number.isFinite(n)) opts[k] = n;
      else if (k === 'nodata') opts[k] = rawVal;
    } else if (BOOLEAN_KEYS.has(k)) {
      opts[k] = rawVal === 'true' || rawVal === '1';
    } else if (rawVal.startsWith('{') || rawVal.startsWith('[')) {
      try {
        opts[k] = JSON.parse(rawVal);
      } catch {
        opts[k] = rawVal;
      }
    } else {
      opts[k] = rawVal;
    }
  }

  return { mode: 'stateless', url, z, x, y, opts };
}

/**
 * Register the `cogzilla://` protocol on a MapLibre GL JS instance with Stage 9
 * browser I/O defaults enabled out of the box.
 */
export async function registerCogzillaProtocol(
  maplibregl,
  {
    protocol = 'cogzilla',
    engine = null,
    engineOptions = {},
    maxCompiledHandles = 64,
    preferBitmap = true,
  } = {},
) {
  if (!maplibregl || typeof maplibregl.addProtocol !== 'function') {
    throw new Error('registerCogzillaProtocol requires a MapLibre GL JS object with addProtocol()');
  }

  const ownsEngine = !engine;
  const activeEngine = engine || (await createCogzillaEngine(engineOptions));

  // Registered reactive layers: cfgId -> { url, handle }
  const layerConfigs = new Map();
  // Bounded LRU cache for stateless style-JSON option handles: optsJson -> Promise<handle>
  const statelessHandles = new Map();
  // Maps that already have movestart/moveend motion-window listeners bound
  const boundMaps = new WeakSet();
  const mapCleanupFns = [];
  let cfgSeq = 1;
  let disposed = false;

  function bindMapMotion(map) {
    if (!map || typeof map.on !== 'function' || boundMaps.has(map)) return;
    boundMaps.add(map);
    const onStart = () => activeEngine.setMotionActive?.(true);
    const onEnd = () => activeEngine.setMotionActive?.(false);
    map.on('movestart', onStart);
    map.on('moveend', onEnd);
    mapCleanupFns.push(() => {
      try {
        map.off?.('movestart', onStart);
        map.off?.('moveend', onEnd);
      } catch {
        // ignore
      }
    });
  }

  async function getStatelessHandle(opts) {
    const key = JSON.stringify(opts || {});
    const existing = statelessHandles.get(key);
    if (existing) {
      // Touch LRU
      statelessHandles.delete(key);
      statelessHandles.set(key, existing);
      return existing;
    }
    const promise = activeEngine.compileOptions('cog', key);
    statelessHandles.set(key, promise);

    while (statelessHandles.size > maxCompiledHandles) {
      const oldestKey = statelessHandles.keys().next().value;
      const oldestPromise = statelessHandles.get(oldestKey);
      statelessHandles.delete(oldestKey);
      Promise.resolve(oldestPromise)
        .then((h) => activeEngine.dropOptions(h))
        .catch(() => {});
    }
    return promise;
  }

  const canUseBitmap =
    preferBitmap &&
    typeof createImageBitmap === 'function' &&
    typeof activeEngine.renderTileBitmap === 'function';

  async function protocolHandler(params, abortController) {
    if (disposed) {
      const err = new Error('Cogzilla protocol has been disposed');
      err.name = 'AbortError';
      throw err;
    }
    const parsed = parseCogzillaTileUrl(params.url, protocol);
    const signal = abortController?.signal;

    let url;
    let handle;
    if (parsed.mode === 'layer') {
      const cfg = layerConfigs.get(parsed.cfgId);
      if (!cfg) {
        const err = new Error(`Unknown cogzilla layer config: ${parsed.cfgId}`);
        err.name = 'AbortError';
        throw err;
      }
      url = cfg.url;
      handle = cfg.handle;
    } else {
      url = parsed.url;
      handle = await getStatelessHandle(parsed.opts);
    }

    const data = canUseBitmap
      ? await activeEngine.renderTileBitmap(url, parsed.z, parsed.x, parsed.y, handle, signal)
      : await activeEngine.renderTile(url, parsed.z, parsed.x, parsed.y, handle, signal);
    return { data };
  }

  maplibregl.addProtocol(protocol, protocolHandler);

  /**
   * Add a reactive COG raster layer to a MapLibre `Map` instance.
   * Returns a controller with `setOptions()`, `fitBounds()`, `setOpacity()`, `setVisible()`, and `remove()`.
   */
  async function addCogLayer(map, id, config) {
    if (!map || !id || !config?.url) {
      throw new Error('addCogLayer(map, id, { url, ...options }) requires map, id, and config.url');
    }
    bindMapMotion(map);
    const {
      url,
      beforeId,
      opacity = 1,
      tileSize = 256,
      minzoom,
      maxzoom,
      attribution,
      sourceOptions = {},
      layerOptions = {},
      ...renderOpts
    } = config;

    let currentUrl = url;
    let currentOpts = { ...renderOpts };
    let currentCfgId = `${id}-${cfgSeq++}`;
    let currentHandle = await activeEngine.compileOptions('cog', JSON.stringify(currentOpts));
    let cachedMeta = null;
    let optionsGen = 0;
    let removed = false;

    layerConfigs.set(currentCfgId, { url: currentUrl, handle: currentHandle });

    const sourceId = `${id}-source`;
    const layerId = id;
    const makeTiles = (cid) => [`${protocol}://layer/${encodeURIComponent(cid)}/{z}/{x}/{y}`];

    const srcDef = {
      type: 'raster',
      tiles: makeTiles(currentCfgId),
      tileSize,
      ...(minzoom !== undefined ? { minzoom } : {}),
      ...(maxzoom !== undefined ? { maxzoom } : {}),
      ...(attribution ? { attribution } : {}),
      ...sourceOptions,
    };
    map.addSource(sourceId, srcDef);
    map.addLayer(
      {
        id: layerId,
        type: 'raster',
        source: sourceId,
        paint: {
          'raster-opacity': opacity,
          ...(layerOptions.paint || {}),
        },
        ...(layerOptions.layout ? { layout: layerOptions.layout } : {}),
      },
      beforeId,
    );

    return {
      id,
      sourceId,
      layerId,

      /** Lazily read and return COG metadata (`bounds`, `minzoom`, `maxzoom`, `dtype`, `bands`). */
      async getMeta() {
        if (!cachedMeta) {
          cachedMeta = await activeEngine.openCog(currentUrl);
        }
        return cachedMeta;
      },

      /** Fit the MapLibre camera to this COG's geographic bounds. */
      async fitBounds(fitOpts = { padding: 32, duration: 500 }) {
        const meta = await this.getMeta();
        if (meta?.bounds && meta.bounds.length === 4) {
          map.fitBounds(
            [
              [meta.bounds[0], meta.bounds[1]],
              [meta.bounds[2], meta.bounds[3]],
            ],
            fitOpts,
          );
        }
        return meta;
      },

      /**
       * Update render options (e.g. `algorithm`, `colormap_name`, `rescale`, `expression`, `url`).
       * Compiles the new handle, updates MapLibre tiles seamlessly, and drops the old handle.
       */
      async setOptions(nextOpts = {}, { replace = false } = {}) {
        if (removed) return;
        const myGen = ++optionsGen;
        const { url: nextUrl, ...rest } = nextOpts;
        if (nextUrl && nextUrl !== currentUrl) {
          currentUrl = nextUrl;
          cachedMeta = null;
        }
        const targetUrl = currentUrl;
        currentOpts = replace ? { ...rest } : { ...currentOpts, ...rest };
        const nextHandle = await activeEngine.compileOptions('cog', JSON.stringify(currentOpts));
        if (removed || myGen !== optionsGen) {
          activeEngine.dropOptions(nextHandle).catch(() => {});
          return;
        }
        const nextCfgId = `${id}-${cfgSeq++}`;
        const prevCfgId = currentCfgId;
        const prevHandle = currentHandle;

        currentCfgId = nextCfgId;
        currentHandle = nextHandle;
        layerConfigs.set(nextCfgId, { url: targetUrl, handle: nextHandle });

        const src = map.getSource(sourceId);
        if (src && typeof src.setTiles === 'function') {
          src.setTiles(makeTiles(nextCfgId));
        } else {
          // Fallback for older MapLibre versions without source.setTiles()
          if (map.getLayer(layerId)) map.removeLayer(layerId);
          if (map.getSource(sourceId)) map.removeSource(sourceId);
          map.addSource(sourceId, { ...srcDef, tiles: makeTiles(nextCfgId) });
          map.addLayer(
            {
              id: layerId,
              type: 'raster',
              source: sourceId,
              paint: { 'raster-opacity': opacity, ...(layerOptions.paint || {}) },
            },
            beforeId,
          );
        }

        layerConfigs.delete(prevCfgId);
        activeEngine.dropOptions(prevHandle).catch(() => {});
      },

      setOpacity(alpha) {
        if (!removed && map.getLayer(layerId)) {
          map.setPaintProperty(layerId, 'raster-opacity', alpha);
        }
      },

      setVisible(visible) {
        if (!removed && map.getLayer(layerId)) {
          map.setLayoutProperty(layerId, 'visibility', visible ? 'visible' : 'none');
        }
      },

      remove() {
        if (removed) return;
        removed = true;
        if (map.getLayer(layerId)) map.removeLayer(layerId);
        if (map.getSource(sourceId)) map.removeSource(sourceId);
        layerConfigs.delete(currentCfgId);
        activeEngine.dropOptions(currentHandle).catch(() => {});
      },
    };
  }

  return {
    protocol,
    engine: activeEngine,
    buildTileUrl: (url, opts = {}) => buildCogzillaTileUrl(url, opts, { protocol }),
    addCogLayer,
    stats: () => (typeof activeEngine.fetchStats === 'function' ? activeEngine.fetchStats() : null),
    clearCaches: () => activeEngine.clearCaches(),
    async dispose() {
      if (disposed) return;
      disposed = true;
      for (const fn of mapCleanupFns) fn();
      mapCleanupFns.length = 0;
      if (typeof maplibregl.removeProtocol === 'function') {
        maplibregl.removeProtocol(protocol);
      }
      for (const { handle } of layerConfigs.values()) {
        await activeEngine.dropOptions(handle).catch(() => {});
      }
      layerConfigs.clear();
      for (const p of statelessHandles.values()) {
        await Promise.resolve(p)
          .then((h) => activeEngine.dropOptions(h))
          .catch(() => {});
      }
      statelessHandles.clear();
      if (ownsEngine && typeof activeEngine.terminate === 'function') {
        activeEngine.terminate();
      }
    },
  };
}
