let mod = null;
let initialized = false;

async function ensureInit(jsUrl, module) {
  if (!mod) {
    mod = await import(jsUrl || './pkg/cogzilla_wasm.js');
  }
  if (!initialized) {
    if (module) {
      await mod.default({ module_or_path: module });
    } else {
      await mod.default();
    }
    initialized = true;
  }
}

self.onmessage = async (event) => {
  const msg = event.data;
  const { id, op } = msg;
  try {
    if (op === 'init') {
      await ensureInit(msg.jsUrl, msg.module);
      self.postMessage({ id, ok: true, result: null });
      return;
    }

    await ensureInit(msg.jsUrl, null);

    switch (op) {
      case 'open_cog': {
        const meta = await mod.open_cog(msg.url);
        self.postMessage({ id, ok: true, result: meta });
        return;
      }
      case 'open_zarr': {
        const meta = await mod.open_zarr(msg.url, msg.variable || '', msg.selJson || '[]');
        self.postMessage({ id, ok: true, result: meta });
        return;
      }
      case 'register_local_cog': {
        const bytes = msg.bytes instanceof Uint8Array ? msg.bytes : new Uint8Array(msg.bytes);
        mod.register_local_cog(msg.vurl, bytes);
        self.postMessage({ id, ok: true, result: null });
        return;
      }
      case 'register_local_file': {
        mod.register_local_file(msg.vurl, msg.file);
        self.postMessage({ id, ok: true, result: null });
        return;
      }
      case 'compile_options': {
        const handle = msg.kind === 'zarr'
          ? mod.compile_zarr_options(msg.optsJson)
          : mod.compile_render_options(msg.optsJson);
        self.postMessage({ id, ok: true, result: handle });
        return;
      }
      case 'drop_options': {
        if (msg.kind === 'zarr') mod.drop_zarr_options(msg.handle);
        else mod.drop_render_options(msg.handle);
        self.postMessage({ id, ok: true, result: null });
        return;
      }
      case 'render_tile': {
        const u8 = msg.kind === 'zarr'
          ? await mod.render_zarr_tile_with_handle(msg.url, msg.z, msg.x, msg.y, msg.handle)
          : await mod.render_tile_with_handle(msg.url, msg.z, msg.x, msg.y, msg.handle);
        const buf = u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength
          ? u8.buffer
          : u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
        self.postMessage({ id, ok: true, result: buf }, [buf]);
        return;
      }
      case 'cache_stats': {
        const s = mod.cache_stats();
        try {
          self.postMessage({
            id,
            ok: true,
            result: {
              tiles_rendered: s.tiles_rendered,
              cache_hits: s.cache_hits,
              cache_misses: s.cache_misses,
              remote_bytes_fetched: s.remote_bytes_fetched,
            },
          });
        } finally {
          if (typeof s.free === 'function') s.free();
        }
        return;
      }
      case 'clear_caches': {
        mod.clear_caches();
        self.postMessage({ id, ok: true, result: null });
        return;
      }
      default:
        throw new Error(`Unknown worker op: ${op}`);
    }
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
