import { createRenderer } from "../src/index.js";

export async function checkPublicTypes() {
  const renderer = await createRenderer();
  const cog = await renderer.openCog(new File([], "scene.tif"));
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
    variable: "t", select: { time: { by: "label", label: "9007199254740993" } },
  });
  const selectedLabel: string = exact.metadata.selection.time.label;
  // @ts-expect-error Coordinate labels travel as lossless strings.
  await renderer.openZarr("/forecast.zarr", { variable: "t", select: { time: { by: "label", label: 9_007_199_254_740_992 } } });

  return { bounds, png, selectedLabel };
}
