import { createRenderer } from '@cogzilla/wasm';

// Call after the map's load event. Use a distinct scheme for each layer.
export async function addCogLayer(maplibregl, map, source, { scheme = 'cog', ...rendererOptions } = {}) {
  if (!/^[a-z][a-z0-9+.-]*$/.test(scheme)) throw new Error('Invalid protocol scheme');
  const renderer = await createRenderer(rendererOptions);
  let registered = false;
  let addedSource = false;
  let addedLayer = false;

  function remove() {
    try {
      if (addedLayer && map.getLayer(scheme)) map.removeLayer(scheme);
      if (addedSource && map.getSource(scheme)) map.removeSource(scheme);
      if (registered) maplibregl.removeProtocol(scheme);
      addedLayer = addedSource = registered = false;
    } finally {
      renderer.dispose();
    }
  }
  try {
    const cog = await renderer.openCog(source);
    maplibregl.addProtocol(scheme, async ({ url }, abortController) => {
      const match = /^(\d+)\/(\d+)\/(\d+)\.png$/.exec(url.slice(scheme.length + 3));
      if (!match) throw new Error('Expected z/x/y.png');
      const [z, x, y] = match.slice(1).map(Number);
      return { data: await cog.renderTile({ z, x, y }, { signal: abortController.signal }) };
    });
    registered = true;
    const { boundsWgs84, minzoom, maxzoom } = cog.metadata;
    map.addSource(scheme, { type: 'raster', tileSize: 256, bounds: [...boundsWgs84], minzoom, maxzoom,
      tiles: [scheme + '://{z}/{x}/{y}.png'] });
    addedSource = true;
    map.addLayer({ id: scheme, type: 'raster', source: scheme });
    addedLayer = true;
    return remove;
  } catch (error) {
    remove();
    throw error;
  }
}
