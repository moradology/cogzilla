import type { SharedFetchPool } from './shared-fetch-pool.js';
export { SharedFetchPool } from './shared-fetch-pool.js';

export class CogzillaError extends Error {
  readonly code: string;
  constructor(code: string, message: string, options?: ErrorOptions);
}
export type CogSource = string | Blob | File | Uint8Array | ArrayBuffer;
export interface Tile { z: number; x: number; y: number }
export type Bounds = readonly [west: number, south: number, east: number, north: number];
export type Rescale = readonly [min: number, max: number];
export type Color = readonly [number, number, number] | readonly [number, number, number, number] | string;
export type CustomColormap = string | Readonly<Record<string, Color>> | readonly (readonly [Rescale, Color])[];
export interface BandStyle {
  kind: 'band'; band: number; colormap?: string; customColormap?: CustomColormap; rescale?: Rescale;
}
export interface RgbStyle {
  kind: 'rgb'; bands: readonly [number, number, number]; rescale?: Rescale | readonly [Rescale, Rescale, Rescale];
}
export interface ExpressionStyle { kind: 'expression'; expression: string; colormap?: string; rescale?: Rescale }
export interface DemStyle {
  kind: 'dem'; algorithm: string; colormap?: string; rescale?: Rescale;
  azimuth?: number; altitude?: number; zFactor?: number; blendIntensity?: number;
  multidirectional?: boolean; castShadows?: boolean; ambientSvf?: number; shadowRadius?: number;
  penumbraDeg?: number; curvatureKind?: string; normalize?: boolean; radius?: number;
  radiusM?: number; interval?: number; contourThickness?: number; contourMinz?: number;
  contourMaxz?: number; nodataHeight?: number;
}
export type Style = BandStyle | RgbStyle | ExpressionStyle | DemStyle;
export interface OpenOptions { signal?: AbortSignal }
export interface CogOptions extends OpenOptions {
  style?: Style; tms?: string; reproject?: string; nodata?: number | string; unscale?: boolean; colorFormula?: string;
}
export type RenderOptions = CogOptions;
export interface MosaicOptions extends CogOptions { pixelSelection?: string }
export interface RasterMetadata {
  readonly boundsWgs84: Bounds; readonly bounds: Bounds; readonly minzoom: number; readonly maxzoom: number;
  readonly width: number; readonly height: number; readonly dtype: string;
}
export interface CogMetadata extends RasterMetadata { readonly bands: number; readonly epsg: number }
export interface CogHandle {
  readonly metadata: CogMetadata;
  renderTile(tile: Tile, options?: RenderOptions): Promise<ArrayBuffer>;
}
export type BandStackHandle = CogHandle;
export type MosaicHandle = CogHandle;
export type ZarrSelector = { by: 'index'; index: number } | { by: 'label'; label: string } |
  { by: 'nearest'; label: string } | { by: 'latest' } | { by: 'first' };
export interface ZarrOptions extends OpenOptions { variable: string; select?: Readonly<Record<string, ZarrSelector>> }
export interface ZarrMetadata extends RasterMetadata {
  readonly variable: string; readonly time_steps: number; readonly selected_time_idx: number;
  readonly selection: Readonly<Record<string, { readonly index: number; readonly label: string }>>;
}
export interface ZarrHandle {
  readonly metadata: ZarrMetadata;
  renderTile(tile: Tile, options?: Omit<RenderOptions, 'style' | 'colorFormula'> & { style?: BandStyle & { band: 1 } }): Promise<ArrayBuffer>;
  refresh(options?: OpenOptions): Promise<ZarrHandle>;
}

type RenderBinding<T> = (id: number, url: string, z: number, x: number, y: number, options: T) => Promise<Uint8Array>;
interface SessionBindings {
  default?(options?: { module_or_path: WebAssembly.Module | BufferSource | string | URL }): Promise<unknown>;
  createSessionBindings?(): WasmBindings;
  set_fetch(fetchFn?: typeof fetch | null): void;
  set_fetch_invalidation?(hook?: ((scope: 'url' | 'prefix' | 'all', url?: string) => void) | null): void;
  set_block_cache_bytes(bytes: number): number;
  set_compressed_range_cache_bytes(bytes: number): void;
  set_zarr_latest_ttl_ms(ms: number): void;
  register_local_cog(uri: string, bytes: Uint8Array): void;
  register_local_file(uri: string, blob: Blob): void;
  unregister_local(uri: string): void;
  open_cog(url: string, requestId?: number): Promise<Omit<CogMetadata, 'boundsWgs84'>>;
  open_zarr(url: string, variable: string, selectors: string, reload?: boolean, requestId?: number): Promise<Omit<ZarrMetadata, 'boundsWgs84'>>;
  current_request_id?(): number | undefined;
  cancel_render(id: number): boolean;
}
// Each format needs either the compiled-handle API or a direct JSON renderer.
type CogBindings = {
  compile_render_options(json: string): number;
  drop_render_options(handle: number): void;
  render_tile_with_handle_cancelable: RenderBinding<number>;
} | {
  compile_render_options?: never;
  render_tile_cancelable: RenderBinding<string>;
};
type ZarrBindings = {
  compile_zarr_options(json: string): number;
  drop_zarr_options(handle: number): void;
  render_zarr_tile_with_handle_cancelable: RenderBinding<number>;
} | {
  compile_zarr_options?: never;
  render_zarr_tile_cancelable: RenderBinding<string>;
};
export type WasmBindings = SessionBindings & CogBindings & ZarrBindings;
export interface RendererOptions {
  wasmUrl?: string | URL; module?: WebAssembly.Module | BufferSource; wasmModule?: WasmBindings;
  /** Pass a pool itself, not its bound `fetch`, so source invalidations reach it. */
  fetch?: typeof fetch | Pick<SharedFetchPool, 'fetch' | 'handleInvalidation'>;
  blockCacheBytes?: number; compressedRangeCacheBytes?: number; zarrLatestTtlMs?: number;
}
export interface Renderer {
  openCog(source: CogSource, options?: CogOptions): Promise<CogHandle>;
  openBandStack(urls: readonly string[], options?: CogOptions): Promise<BandStackHandle>;
  openMosaic(urls: readonly string[], options?: MosaicOptions): Promise<MosaicHandle>;
  openZarr(url: string, options: ZarrOptions): Promise<ZarrHandle>;
  dispose(): void;
}
export function createRenderer(options?: RendererOptions): Promise<Renderer>;
