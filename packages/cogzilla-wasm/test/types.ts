import { SharedFetchPool, createRenderer, type WasmBindings } from "../src/index.js";

export async function checkPublicTypes() {
  const renderer = await createRenderer();
  await createRenderer({ fetch: new SharedFetchPool() });
  await createRenderer({ fetch });
  const signal = new AbortController().signal;
  const cog = await renderer.openCog(new File([], "scene.tif"), { signal });
  const tile = { z: 0, x: 0, y: 0 };
  const png: ArrayBuffer = await cog.renderTile(tile, {
    style: { kind: "band", band: 1, colormap: "gray" },
  });
  const bounds: readonly [number, number, number, number] = cog.metadata.boundsWgs84;

  // @ts-expect-error A misspelled style property is rejected.
  await cog.renderTile(tile, { style: { kind: "band", band: 1, colormpa: "gray" } });
  // @ts-expect-error Metadata has declared fields.
  void cog.metadata.nonexistentField;
  const exact = await renderer.openZarr("/forecast.zarr", {
    variable: "t", select: { time: { by: "label", label: "9007199254740993" } }, signal,
  });
  await exact.refresh({ signal });
  // @ts-expect-error A refresh needs an AbortSignal.
  await exact.refresh({ signal: true });
  const selectedLabel: string = exact.metadata.selection.time.label;
  // @ts-expect-error Coordinate labels travel as lossless strings.
  await renderer.openZarr("/forecast.zarr", { variable: "t", select: { time: { by: "label", label: 9_007_199_254_740_992 } } });

  return { bounds, png, selectedLabel };
}

export function checkBindings(wasm: WasmBindings) {
  const bytes: number = wasm.set_block_cache_bytes(1);
  const canceled: boolean = wasm.cancel_render(1);
  wasm.set_fetch();
  wasm.set_fetch(null);
  wasm.set_fetch(fetch);
  wasm.set_fetch_invalidation?.((scope, url) => new SharedFetchPool().handleInvalidation(scope, url));
  wasm.open_cog("scene", 1);
  wasm.open_zarr("store", "t", "[]", true, 2);
  const direct = {
    ...wasm,
    compile_render_options: undefined,
    compile_zarr_options: undefined,
    render_tile_cancelable: async () => new Uint8Array(0),
    render_zarr_tile_cancelable: async () => new Uint8Array(0),
  } satisfies WasmBindings;
  // @ts-expect-error A COG renderer is required.
  const noCog: WasmBindings = { ...direct, render_tile_cancelable: undefined };
  // @ts-expect-error A Zarr renderer is required.
  const noZarr: WasmBindings = { ...direct, render_zarr_tile_cancelable: undefined };
  // @ts-expect-error Compiled options need a matching handle renderer.
  const broken: WasmBindings = { ...direct, compile_render_options: () => 1, render_tile_with_handle_cancelable: undefined };
  return { bytes, canceled, noCog, noZarr, broken };
}
