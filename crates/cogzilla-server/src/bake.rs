//! In-process streaming static PMTiles v3 & pyramid archive generator (`cogzilla-server bake`).

use std::collections::{BTreeMap, VecDeque};
use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use clap::Args;
use cogzilla_kernel::OutputFormat;
use cogzilla_pmtiles::{
    Compression, PmTilesHeader, StreamingPmTilesWriter, StreamingWriterStats, TileType,
    parse_terrain_encoding_str, terrain_encoding_name, xyz_wgs84_bounds, zxy_to_tile_id,
};
use tokio::task::JoinSet;

use crate::catalog::{SceneCatalog, load_catalog_json_file};
use crate::engine::{EngineBootConfig, EngineError, TileEngine};
use crate::geoparquet_catalog::{GeoparquetCatalog, GeoparquetOptions, is_geoparquet_path};
use crate::http::cog::{
    CogBakeContext, cog_tile_intersects, prepare_cog_bake, render_cog_batch_for_bake,
    render_cog_tile_for_bake,
};
use crate::http::mosaicjson::{
    MosaicBakeContext, prepare_mosaic_bake, render_mosaic_tile_for_bake,
};
use crate::http::stac::{
    StacBakeContext, prepare_stac_bake, render_stac_tile_for_bake, stac_tile_intersects,
};
use crate::http::zarr::{ZarrBakeContext, prepare_zarr_bake, render_zarr_tile_for_bake};

/// CLI arguments for `cogzilla-server bake`.
#[derive(Args, Clone, Debug)]
pub struct BakeArgs {
    /// Source COG URL or local GeoTIFF path (repeatable for multi-COG expressions)
    #[arg(long = "url")]
    pub urls: Vec<String>,

    /// Source STAC Item JSON URL or local path
    #[arg(long)]
    pub stac: Option<String>,

    /// Source spatial mosaic catalog (`name=/path/to/catalog.{json,parquet}` or `/path/to/catalog.{json,parquet}`)
    #[arg(long)]
    pub mosaic: Option<String>,

    /// Inline MosaicJSON or STAC-GeoParquet catalog URL or path
    #[arg(long)]
    pub mosaic_url: Option<String>,

    /// Source Zarr / Virtual Zarr / Icechunk store URL or local path
    #[arg(long)]
    pub zarr: Option<String>,

    /// Zarr variable name
    #[arg(long)]
    pub variable: Option<String>,

    /// Zarr group path
    #[arg(long)]
    pub group: Option<String>,

    /// Zarr dimension selector (`dim=value`, repeatable)
    #[arg(long = "sel")]
    pub sel: Vec<String>,

    /// Decode CF time coordinates for Zarr selectors (`true`/`false`)
    #[arg(long)]
    pub decode_times: Option<bool>,

    /// STAC asset names (repeatable or comma-separated)
    #[arg(long = "assets")]
    pub assets: Vec<String>,

    /// Per-asset band indices (`asset|1,2,3`, repeatable)
    #[arg(long = "asset-bidx")]
    pub asset_bidx: Vec<String>,

    /// Treat selected STAC assets as virtual bands
    #[arg(long)]
    pub asset_as_band: bool,

    /// Output `.pmtiles` file path (required unless `--dry-run`)
    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,

    /// Zoom range `<min>..<max>`, `<min>..=<max>`, `<min>-<max>`, or single `<z>`
    #[arg(long)]
    pub zooms: Option<String>,

    /// Optional WGS84 bounding box filter `west,south,east,north`
    #[arg(long, allow_hyphen_values = true)]
    pub bbox: Option<String>,

    /// Output tile pixel dimension (`256` or `512`)
    #[arg(long, default_value_t = 256)]
    pub tile_size: u32,

    /// Encoded tile image format (`png`, `webp`, or `jpeg`)
    #[arg(long, default_value = "png")]
    pub format: String,

    /// Lossy encoding quality (`1..=100` for JPEG, `0..=100` for WebP)
    #[arg(long)]
    pub quality: Option<u8>,

    /// 1-based band indices (repeatable or comma-separated, e.g. `--bidx 1,2,3`)
    #[arg(long = "bidx")]
    pub bidx: Vec<String>,

    /// Band math expression (e.g. `(b4-b3)/(b4+b3)`)
    #[arg(long, allow_hyphen_values = true)]
    pub expression: Option<String>,

    /// Rendering/DEM algorithm (`shaded_relief`, `hillshade`, `slope`, `terrarium`, `terrainrgb`, ...)
    #[arg(long)]
    pub algorithm: Option<String>,

    /// JSON object of algorithm parameters (e.g. `{"azimuth":315,"altitude":45}`)
    #[arg(long)]
    pub algorithm_params: Option<String>,

    /// Colormap name (e.g. `viridis`, `terrain`, `coolwarm`)
    #[arg(long, visible_alias = "colormap-name")]
    pub colormap: Option<String>,

    /// Rescale range (`min,max`, `auto`, or `p2,p98`; repeatable per band)
    #[arg(long = "rescale", allow_hyphen_values = true)]
    pub rescale: Vec<String>,

    /// Resampling kernel (`nearest`, `bilinear`, `cubic`, `lanczos`, ...)
    #[arg(long)]
    pub resample: Option<String>,

    /// Override source nodata value (`nan`, `inf`, `-inf`, or finite float)
    #[arg(long, allow_hyphen_values = true)]
    pub nodata: Option<String>,

    /// Apply GDAL scale/offset metadata to raw samples
    #[arg(long)]
    pub unscale: bool,

    /// Include alpha mask for nodata pixels (`true`/`false`, default `true`)
    #[arg(long)]
    pub return_mask: Option<bool>,

    /// Tile pixel buffer (`0.0` default)
    #[arg(long)]
    pub buffer: Option<f32>,

    /// Mosaic pixel selection method (`first`, `highest`, `lowest`, `mean`, `median`, `min`, `max`)
    #[arg(long)]
    pub pixel_selection: Option<String>,

    /// Rio-color formula (`gamma rgb 1.2 saturation 1.1`)
    #[arg(long)]
    pub color_formula: Option<String>,

    /// Per-tile PMTiles compression (`none`, `gzip`, `brotli`, `zstd`)
    #[arg(long, default_value = "none")]
    pub tile_compression: String,

    /// PMTiles directory & metadata compression (`none`, `gzip`, `brotli`, `zstd`)
    #[arg(long, default_value = "gzip")]
    pub internal_compression: String,

    /// Disable content-hash tile deduplication
    #[arg(long)]
    pub no_deduplicate: bool,

    /// TileJSON `name` metadata override
    #[arg(long)]
    pub name: Option<String>,

    /// TileJSON `description` metadata field
    #[arg(long)]
    pub description: Option<String>,

    /// TileJSON `attribution` metadata field
    #[arg(long)]
    pub attribution: Option<String>,

    /// Maximum concurrent tile render window (`32..=128` recommended)
    #[arg(long)]
    pub concurrency: Option<usize>,

    /// Decoded block cache size in MiB (tier 1, RAM)
    #[arg(long, default_value_t = 512)]
    pub cache_mb: usize,

    /// Encoded-tile micro-cache size in MiB (default `0` during bake to avoid cache churn)
    #[arg(long, default_value_t = 0)]
    pub tile_cache_mb: usize,

    /// Optional directory for persistent compressed-block cache (tier 2, local disk/NVMe)
    #[arg(long)]
    pub disk_cache_dir: Option<PathBuf>,

    /// Maximum disk cache size in MiB (`0` disables tier 2)
    #[arg(long, default_value_t = 0)]
    pub disk_cache_mb: u64,

    /// Directory for temporary streaming payload file (defaults to `--output` parent directory)
    #[arg(long)]
    pub temp_dir: Option<PathBuf>,

    /// Estimate surviving tiles and pruned subtrees without rendering or writing output
    #[arg(long)]
    pub dry_run: bool,

    /// Suppress progress telemetry
    #[arg(short = 'q', long)]
    pub quiet: bool,
}

impl Default for BakeArgs {
    fn default() -> Self {
        Self {
            urls: Vec::new(),
            stac: None,
            mosaic: None,
            mosaic_url: None,
            zarr: None,
            variable: None,
            group: None,
            sel: Vec::new(),
            decode_times: None,
            assets: Vec::new(),
            asset_bidx: Vec::new(),
            asset_as_band: false,
            output: None,
            zooms: None,
            bbox: None,
            tile_size: 256,
            format: "png".to_string(),
            quality: None,
            bidx: Vec::new(),
            expression: None,
            algorithm: None,
            algorithm_params: None,
            colormap: None,
            rescale: Vec::new(),
            resample: None,
            nodata: None,
            unscale: false,
            return_mask: None,
            buffer: None,
            pixel_selection: None,
            color_formula: None,
            tile_compression: "none".to_string(),
            internal_compression: "gzip".to_string(),
            no_deduplicate: false,
            name: None,
            description: None,
            attribution: None,
            concurrency: None,
            cache_mb: 512,
            tile_cache_mb: 0,
            disk_cache_dir: None,
            disk_cache_mb: 0,
            temp_dir: None,
            dry_run: false,
            quiet: false,
        }
    }
}

/// Summary returned by [`run_bake`].
#[derive(Clone, Debug)]
pub struct BakeReport {
    pub dry_run: bool,
    pub output_path: Option<PathBuf>,
    pub min_zoom: u8,
    pub max_zoom: u8,
    pub bounds_wgs84: [f64; 4],
    pub total_possible_tiles: u128,
    pub pruned_tiles: u128,
    pub pruned_subtrees: u64,
    pub candidate_tiles: u64,
    pub rendered_tiles: u64,
    pub skipped_empty_tiles: u64,
    pub writer_stats: StreamingWriterStats,
    pub header: Option<PmTilesHeader>,
    pub elapsed: Duration,
}

#[inline]
pub(crate) fn is_rgba_all_transparent(rgba: &[u8]) -> bool {
    rgba.chunks_exact(4).all(|p| p[3] == 0)
}

pub(crate) fn encode_rgba_for_bake(
    dim: usize,
    rgba: &[u8],
    target_format: OutputFormat,
    return_mask: bool,
    preserve_colour: bool,
) -> Option<Bytes> {
    if rgba.len() < dim * dim * 4 || is_rgba_all_transparent(&rgba[..dim * dim * 4]) {
        return None;
    }
    let bytes = if preserve_colour {
        crate::stats::encode_rgba_output_colour(dim, dim, rgba, target_format, return_mask)
    } else {
        crate::stats::encode_rgba_output(dim, dim, rgba, target_format, return_mask)
    };
    Some(bytes)
}

/// Parse `--zooms <min>..<max>`, `<min>..=<max>`, `<min>-<max>`, or single `<z>`.
pub fn parse_zoom_range(spec: &str) -> Result<(u8, u8), String> {
    let s = spec.trim();
    if s.is_empty() {
        return Err("empty --zooms specification".into());
    }
    let (a, b) = if let Some((l, r)) = s.split_once("..=") {
        (l, r)
    } else if let Some((l, r)) = s.split_once("..") {
        (l, r)
    } else if let Some((l, r)) = s.split_once('-') {
        (l, r)
    } else {
        (s, s)
    };
    let min_z: u8 = a
        .trim()
        .parse()
        .map_err(|_| format!("invalid min zoom in --zooms '{spec}'"))?;
    let max_z: u8 = b
        .trim()
        .parse()
        .map_err(|_| format!("invalid max zoom in --zooms '{spec}'"))?;
    if min_z > max_z {
        return Err(format!("min zoom ({min_z}) > max zoom ({max_z}) in --zooms '{spec}'"));
    }
    if max_z > 30 {
        return Err(format!("max zoom ({max_z}) exceeds WebMercator limit 30"));
    }
    Ok((min_z, max_z))
}

/// Parse `--bbox west,south,east,north` in WGS84 degrees.
pub fn parse_bbox_wgs84(spec: &str) -> Result<[f64; 4], String> {
    let parts: Vec<&str> = spec.split(',').map(str::trim).collect();
    if parts.len() != 4 {
        return Err(format!(
            "invalid --bbox '{spec}', expected 4 comma-separated floats w,s,e,n"
        ));
    }
    let mut vals = [0.0f64; 4];
    for (i, p) in parts.iter().enumerate() {
        vals[i] = p
            .parse::<f64>()
            .map_err(|_| format!("invalid coordinate '{p}' in --bbox '{spec}'"))?;
        if !vals[i].is_finite() {
            return Err(format!("non-finite coordinate in --bbox '{spec}'"));
        }
    }
    if vals[1] >= vals[3] {
        return Err(format!("invalid --bbox '{spec}': south >= north"));
    }
    if vals[0] == vals[2] {
        return Err(format!("invalid --bbox '{spec}': west == east"));
    }
    Ok(vals)
}

pub fn parse_compression(spec: &str) -> Result<Compression, String> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "none" => Ok(Compression::None),
        "gzip" | "gz" => Ok(Compression::Gzip),
        "brotli" | "br" => Ok(Compression::Brotli),
        "zstd" | "zst" => Ok(Compression::Zstd),
        other => Err(format!(
            "unsupported PMTiles compression '{other}' (expected none, gzip, brotli, or zstd)"
        )),
    }
}

fn parse_format_and_tile_type(spec: &str) -> Result<(&'static str, TileType), String> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "png" => Ok(("png", TileType::Png)),
        "webp" => Ok(("webp", TileType::Webp)),
        "jpg" | "jpeg" => Ok(("jpg", TileType::Jpeg)),
        other => Err(format!(
            "unsupported bake --format '{other}' (expected png, webp, or jpeg)"
        )),
    }
}

fn pct_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => {
                out.push('%');
                let hi = (b >> 4) & 0xF;
                let lo = b & 0xF;
                out.push(char::from(if hi < 10 { b'0' + hi } else { b'A' + hi - 10 }));
                out.push(char::from(if lo < 10 { b'0' + lo } else { b'A' + lo - 10 }));
            }
        }
    }
    out
}

fn build_bake_query_string(args: &BakeArgs, ext: &str) -> String {
    let mut pairs: Vec<String> = Vec::new();
    let mut push = |k: &str, v: &str| {
        pairs.push(format!("{}={}", pct_encode(k), pct_encode(v)));
    };
    for u in &args.urls {
        push("url", u);
    }
    if let Some(ref stac_u) = args.stac {
        push("url", stac_u);
    }
    if let Some(ref zarr_u) = args.zarr {
        push("url", zarr_u);
    }
    if let Some(ref var) = args.variable {
        push("variable", var);
    }
    if let Some(ref grp) = args.group {
        push("group", grp);
    }
    for s in &args.sel {
        push("sel", s);
    }
    if let Some(dt) = args.decode_times {
        push("decode_times", if dt { "true" } else { "false" });
    }
    for a in &args.assets {
        push("assets", a);
    }
    for ab in &args.asset_bidx {
        push("asset_bidx", ab);
    }
    if args.asset_as_band {
        push("asset_as_band", "true");
    }
    push("tilesize", &args.tile_size.to_string());
    push("format", ext);
    if let Some(q) = args.quality {
        if ext == "webp" {
            push("webp_quality", &q.to_string());
        } else if ext == "jpg" {
            push("jpeg_quality", &q.to_string());
        }
    }
    for b in &args.bidx {
        push("bidx", b);
    }
    if let Some(ref expr) = args.expression {
        push("expression", expr);
    }
    if let Some(ref alg) = args.algorithm {
        push("algorithm", alg);
    }
    if let Some(ref ap) = args.algorithm_params {
        push("algorithm_params", ap);
    }
    if let Some(ref cm) = args.colormap {
        push("colormap_name", cm);
    }
    for r in &args.rescale {
        push("rescale", r);
    }
    if let Some(ref rs) = args.resample {
        push("resampling", rs);
    }
    if let Some(ref nd) = args.nodata {
        push("nodata", nd);
    }
    if args.unscale {
        push("unscale", "true");
    }
    if let Some(rm) = args.return_mask {
        push("return_mask", if rm { "true" } else { "false" });
    }
    if let Some(buf) = args.buffer {
        push("buffer", &buf.to_string());
    }
    if let Some(ref ps) = args.pixel_selection {
        push("pixel_selection", ps);
    }
    if let Some(ref cf) = args.color_formula {
        push("color_formula", cf);
    }
    pairs.join("&")
}

#[inline]
fn bboxes_intersect_wgs84(a: [f64; 4], b: [f64; 4]) -> bool {
    const EPS: f64 = 1e-9;
    a[2] > b[0] + EPS && a[0] < b[2] - EPS && a[3] > b[1] + EPS && a[1] < b[3] - EPS
}

fn intersect_wgs84(a: [f64; 4], b: [f64; 4]) -> Option<[f64; 4]> {
    let w = a[0].max(b[0]);
    let s = a[1].max(b[1]);
    let e = a[2].min(b[2]);
    let n = a[3].min(b[3]);
    (w < e && s < n).then_some([w, s, e, n])
}

fn clamp_wgs84_mercator(b: [f64; 4]) -> [f64; 4] {
    [
        b[0].clamp(-180.0, 180.0),
        b[1].clamp(-85.051_128_78, 85.051_128_78),
        b[2].clamp(-180.0, 180.0),
        b[3].clamp(-85.051_128_78, 85.051_128_78),
    ]
}

fn split_antimeridian(b: [f64; 4]) -> Vec<[f64; 4]> {
    if b[0] <= b[2] {
        vec![clamp_wgs84_mercator(b)]
    } else {
        vec![
            clamp_wgs84_mercator([b[0], b[1], 180.0, b[3]]),
            clamp_wgs84_mercator([-180.0, b[1], b[2], b[3]]),
        ]
    }
}

fn combine_bounds(source: [f64; 4], user_bbox: Option<[f64; 4]>) -> Result<[f64; 4], EngineError> {
    let Some(ub) = user_bbox else {
        return Ok(clamp_wgs84_mercator(source));
    };
    let s_parts = split_antimeridian(source);
    let u_parts = split_antimeridian(ub);
    let mut out = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut any = false;
    for sp in &s_parts {
        for up in &u_parts {
            if let Some(inter) = intersect_wgs84(*sp, *up) {
                any = true;
                out[0] = out[0].min(inter[0]);
                out[1] = out[1].min(inter[1]);
                out[2] = out[2].max(inter[2]);
                out[3] = out[3].max(inter[3]);
            }
        }
    }
    if !any {
        return Err(EngineError::BadRequest(format!(
            "--bbox {:?} does not intersect source bounds {:?}",
            ub, source
        )));
    }
    Ok(out)
}

/// Coarse-to-fine quadtree iterator yielding `(tile_id, z, x, y)` in strictly ascending Hilbert
/// `tile_id` order for `z in min_zoom..=max_zoom`, pruning non-intersecting subtrees top-down.
pub struct HilbertQuadtreePlanner {
    min_zoom: u8,
    max_zoom: u8,
    current_zoom: u8,
    bounds: Vec<[f64; 4]>,
    // Stack of (depth, x, y, hilbert_orientation)
    stack: Vec<(u8, u32, u32, u8)>,
    pub total_possible_tiles: u128,
    pub pruned_tiles: u128,
    pub pruned_subtrees: u64,
    pub yielded_tiles: u64,
}

impl HilbertQuadtreePlanner {
    pub fn new(min_zoom: u8, max_zoom: u8, bounds_wgs84: [f64; 4]) -> Self {
        let mut total_possible = 0u128;
        for z in min_zoom..=max_zoom {
            total_possible = total_possible.saturating_add(1u128 << (2 * z as u32));
        }
        let mut planner = Self {
            min_zoom,
            max_zoom,
            current_zoom: min_zoom,
            bounds: split_antimeridian(bounds_wgs84),
            stack: Vec::with_capacity((max_zoom as usize + 1) * 4),
            total_possible_tiles: total_possible,
            pruned_tiles: 0,
            pruned_subtrees: 0,
            yielded_tiles: 0,
        };
        if min_zoom <= max_zoom {
            planner.stack.push((0, 0, 0, 0));
        }
        planner
    }

    #[inline]
    fn tile_intersects_bounds(&self, d: u8, x: u32, y: u32) -> bool {
        if d == 0 {
            return !self.bounds.is_empty();
        }
        let tb = xyz_wgs84_bounds(d, x, y);
        self.bounds.iter().any(|&b| bboxes_intersect_wgs84(tb, b))
    }

    #[inline]
    fn hilbert_children(x: u32, y: u32, orient: u8) -> [(u32, u32, u8); 4] {
        let bx = x << 1;
        let by = y << 1;
        match orient {
            0 => [
                (bx, by, 1),
                (bx, by + 1, 0),
                (bx + 1, by + 1, 0),
                (bx + 1, by, 3),
            ],
            1 => [
                (bx, by, 0),
                (bx + 1, by, 1),
                (bx + 1, by + 1, 1),
                (bx, by + 1, 2),
            ],
            2 => [
                (bx + 1, by + 1, 3),
                (bx + 1, by, 2),
                (bx, by, 2),
                (bx, by + 1, 1),
            ],
            _ => [
                (bx + 1, by + 1, 2),
                (bx, by + 1, 3),
                (bx, by, 3),
                (bx + 1, by, 0),
            ],
        }
    }
}

impl Iterator for HilbertQuadtreePlanner {
    type Item = (u64, u8, u32, u32);

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            while let Some((d, x, y, orient)) = self.stack.pop() {
                if !self.tile_intersects_bounds(d, x, y) {
                    let pruned_leaves = 1u128 << (2 * (self.current_zoom - d) as u32);
                    self.pruned_tiles = self.pruned_tiles.saturating_add(pruned_leaves);
                    self.pruned_subtrees += 1;
                    continue;
                }
                if d == self.current_zoom {
                    let tid = zxy_to_tile_id(d, x, y).ok()?;
                    self.yielded_tiles += 1;
                    return Some((tid, d, x, y));
                }
                let children = Self::hilbert_children(x, y, orient);
                // Push in reverse so child 0 is popped first (ascending Hilbert order).
                for &(cx, cy, co) in children.iter().rev() {
                    self.stack.push((d + 1, cx, cy, co));
                }
            }
            if self.current_zoom >= self.max_zoom {
                return None;
            }
            self.current_zoom += 1;
            if self.current_zoom >= self.min_zoom {
                self.stack.push((0, 0, 0, 0));
            }
        }
    }
}

enum BakeSource {
    Cog(Arc<CogBakeContext>),
    Mosaic(Arc<MosaicBakeContext>),
    Stac(Arc<StacBakeContext>),
    Zarr(Arc<ZarrBakeContext>),
}

impl BakeSource {
    fn bounds_wgs84(&self) -> [f64; 4] {
        match self {
            Self::Cog(c) => c.bounds_wgs84,
            Self::Mosaic(m) => m.bounds_wgs84,
            Self::Stac(s) => s.bounds_wgs84,
            Self::Zarr(z) => z.bounds_wgs84,
        }
    }

    fn auto_zoom_range(&self) -> (u8, u8) {
        match self {
            Self::Cog(c) => c.auto_zoom_range,
            Self::Mosaic(m) => m.auto_zoom_range,
            Self::Stac(s) => s.auto_zoom_range,
            Self::Zarr(z) => z.auto_zoom_range,
        }
    }

    fn default_name(&self, args: &BakeArgs) -> String {
        match self {
            Self::Cog(_) => args
                .urls
                .first()
                .and_then(|u| std::path::Path::new(u).file_name())
                .and_then(|s| s.to_str())
                .unwrap_or("cogzilla-cog")
                .to_string(),
            Self::Mosaic(_) => "cogzilla-mosaic".to_string(),
            Self::Stac(s) => s
                .item_id
                .clone()
                .or_else(|| {
                    args.stac
                        .as_deref()
                        .and_then(|u| std::path::Path::new(u).file_name())
                        .and_then(|n| n.to_str())
                        .map(str::to_string)
                })
                .unwrap_or_else(|| "cogzilla-stac".to_string()),
            Self::Zarr(_) => args
                .variable
                .clone()
                .or_else(|| {
                    args.zarr
                        .as_deref()
                        .and_then(|u| std::path::Path::new(u).file_name())
                        .and_then(|n| n.to_str())
                        .map(str::to_string)
                })
                .unwrap_or_else(|| "cogzilla-zarr".to_string()),
        }
    }
}

fn validate_single_source(args: &BakeArgs) -> Result<(), EngineError> {
    let mut count = 0usize;
    if !args.urls.is_empty() {
        count += 1;
    }
    if args.stac.is_some() {
        count += 1;
    }
    if args.mosaic.is_some() || args.mosaic_url.is_some() {
        count += 1;
    }
    if args.zarr.is_some() {
        count += 1;
    }
    if count == 0 {
        return Err(EngineError::BadRequest(
            "bake requires one source: --url, --stac, --mosaic / --mosaic-url, or --zarr".into(),
        ));
    }
    if count > 1 {
        return Err(EngineError::BadRequest(
            "bake accepts only one source type at a time (--url, --stac, --mosaic, or --zarr)"
                .into(),
        ));
    }
    if !args.dry_run && args.output.is_none() {
        return Err(EngineError::BadRequest(
            "bake requires --output <out.pmtiles> (unless --dry-run is set)".into(),
        ));
    }
    if args.tile_size != 256 && args.tile_size != 512 {
        return Err(EngineError::BadRequest(format!(
            "bake --tile-size {} unsupported (expected 256 or 512)",
            args.tile_size
        )));
    }
    Ok(())
}

async fn open_mosaic_catalog(
    engine: &TileEngine,
    spec: &str,
) -> Result<(Option<String>, Arc<dyn SceneCatalog>), EngineError> {
    let (name_opt, path) = if let Some((n, p)) = spec.split_once('=') {
        (Some(n.to_string()), p)
    } else {
        (None, spec)
    };
    let catalog: Arc<dyn SceneCatalog> = if is_geoparquet_path(path) {
        GeoparquetCatalog::open(Arc::clone(&engine.store), path, GeoparquetOptions::default())
            .await?
    } else {
        load_catalog_json_file(path).map_err(EngineError::BadRequest)?
    };
    Ok((name_opt, catalog))
}

fn build_pmtiles_metadata(
    args: &BakeArgs,
    default_name: &str,
    format_str: &str,
    min_zoom: u8,
    max_zoom: u8,
    bounds: [f64; 4],
    center: [f64; 3],
) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    map.insert("tilejson".into(), serde_json::json!("3.0.0"));
    map.insert(
        "name".into(),
        serde_json::json!(args.name.as_deref().unwrap_or(default_name)),
    );
    map.insert("version".into(), serde_json::json!("1.0.0"));
    map.insert("scheme".into(), serde_json::json!("xyz"));
    map.insert("format".into(), serde_json::json!(format_str));
    map.insert("minzoom".into(), serde_json::json!(min_zoom));
    map.insert("maxzoom".into(), serde_json::json!(max_zoom));
    map.insert("bounds".into(), serde_json::json!(bounds));
    map.insert("center".into(), serde_json::json!(center));
    if let Some(ref desc) = args.description {
        map.insert("description".into(), serde_json::json!(desc));
    }
    if let Some(ref attr) = args.attribution {
        map.insert("attribution".into(), serde_json::json!(attr));
    }
    if let Some(ref alg) = args.algorithm
        && let Some(enc) = parse_terrain_encoding_str(alg)
    {
        map.insert(
            "encoding".into(),
            serde_json::json!(terrain_encoding_name(enc)),
        );
    }
    serde_json::Value::Object(map)
}

fn format_eta(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "--:--".to_string();
    }
    let total = secs.round() as u64;
    let mins = total / 60;
    let rem = total % 60;
    if mins >= 60 {
        format!("{}h{:02}m", mins / 60, mins % 60)
    } else {
        format!("{mins:02}:{rem:02}")
    }
}

struct ProgressPrinter {
    quiet: bool,
    is_tty: bool,
    started: Instant,
    last_print: Instant,
    total_candidates: u64,
}

impl ProgressPrinter {
    fn new(quiet: bool, total_candidates: u64) -> Self {
        let now = Instant::now();
        Self {
            quiet,
            is_tty: std::io::stderr().is_terminal(),
            started: now,
            last_print: now,
            total_candidates,
        }
    }

    fn maybe_print(&mut self, processed: u64, skipped: u64, stats: StreamingWriterStats, force: bool) {
        if self.quiet {
            return;
        }
        let now = Instant::now();
        if !force && now.duration_since(self.last_print) < Duration::from_millis(250) {
            return;
        }
        self.last_print = now;
        let elapsed = now.duration_since(self.started).as_secs_f64().max(1e-6);
        let rate = processed as f64 / elapsed;
        let mb_s = (stats.tile_data_bytes as f64 / (1024.0 * 1024.0)) / elapsed;
        let remaining = self.total_candidates.saturating_sub(processed);
        let eta = if rate > 0.0 {
            format_eta(remaining as f64 / rate)
        } else {
            "--:--".to_string()
        };
        let dedup_pct = if stats.addressed_tiles_count > 0 {
            100.0 * (stats.deduplicated_tiles as f64) / (stats.addressed_tiles_count as f64)
        } else {
            0.0
        };
        let line = format!(
            "bake: {}/{} tiles ({:.0} tiles/s, {:.2} MiB/s, ETA {}, written {}, skipped {}, dedup {:.1}%)",
            processed,
            self.total_candidates,
            rate,
            mb_s,
            eta,
            stats.addressed_tiles_count,
            skipped,
            dedup_pct
        );
        if self.is_tty {
            let mut err = std::io::stderr().lock();
            let _ = write!(err, "\r{line}\x1b[K");
            if force {
                let _ = writeln!(err);
            }
            let _ = err.flush();
        } else if force {
            eprintln!("{line}");
        }
    }
}

/// Run the full `cogzilla-server bake` pipeline in-process using the provided [`BakeArgs`].
pub async fn run_bake(args: BakeArgs) -> Result<BakeReport, EngineError> {
    let started = Instant::now();
    validate_single_source(&args)?;

    let (ext, tile_type) = parse_format_and_tile_type(&args.format).map_err(EngineError::BadRequest)?;
    let tile_compression =
        parse_compression(&args.tile_compression).map_err(EngineError::BadRequest)?;
    let internal_compression =
        parse_compression(&args.internal_compression).map_err(EngineError::BadRequest)?;
    let user_bbox = args
        .bbox
        .as_deref()
        .map(parse_bbox_wgs84)
        .transpose()
        .map_err(EngineError::BadRequest)?;
    let explicit_zooms = args
        .zooms
        .as_deref()
        .map(parse_zoom_range)
        .transpose()
        .map_err(EngineError::BadRequest)?;

    let _ = crate::config::Config::global();
    let engine = TileEngine::boot(EngineBootConfig {
        cache_mb: args.cache_mb,
        tile_cache_mb: args.tile_cache_mb,
        disk_cache_mb: args.disk_cache_mb,
        disk_cache_dir: args.disk_cache_dir.clone(),
    });

    let raw_query = build_bake_query_string(&args, ext);
    let mut mosaic_name: Option<String> = None;

    let source = if !args.urls.is_empty() {
        let pq = crate::http::query::parse_query(Some(&raw_query));
        let ctx = prepare_cog_bake(&engine, pq, ext).await?;
        BakeSource::Cog(Arc::new(ctx))
    } else if let Some(mosaic_spec) = args.mosaic.as_ref().or(args.mosaic_url.as_ref()) {
        let (mname, catalog) = open_mosaic_catalog(&engine, mosaic_spec).await?;
        mosaic_name = mname;
        let pq = crate::http::query::parse_query(Some(&raw_query));
        let ctx = prepare_mosaic_bake(&engine, catalog, pq, ext).await?;
        BakeSource::Mosaic(Arc::new(ctx))
    } else if args.stac.is_some() {
        let pq = crate::http::query::parse_query(Some(&raw_query));
        let ctx = prepare_stac_bake(&engine, pq, ext).await?;
        BakeSource::Stac(Arc::new(ctx))
    } else if args.zarr.is_some() {
        let ctx = prepare_zarr_bake(&engine, &raw_query, ext).await?;
        BakeSource::Zarr(Arc::new(ctx))
    } else {
        unreachable!("validated single source")
    };

    let (min_zoom, max_zoom) = explicit_zooms.unwrap_or_else(|| source.auto_zoom_range());
    let effective_bounds = combine_bounds(source.bounds_wgs84(), user_bbox)?;

    // Count surviving candidates & pruned subtrees cleanly in a quick coarse-to-fine scan.
    let mut count_planner = HilbertQuadtreePlanner::new(min_zoom, max_zoom, effective_bounds);
    let mut candidate_tiles = 0u64;
    for (_, z, x, y) in &mut count_planner {
        let keep = match &source {
            BakeSource::Cog(c) => cog_tile_intersects(&engine, c, z, x, y)?,
            BakeSource::Stac(s) => stac_tile_intersects(&engine, s, z, x, y).await?,
            BakeSource::Mosaic(_) | BakeSource::Zarr(_) => true,
        };
        if keep {
            candidate_tiles += 1;
        }
    }

    if args.dry_run {
        if !args.quiet {
            eprintln!(
                "dry-run: zooms={}..={}, bounds={:?}, candidates={}, pruned_tiles={}, pruned_subtrees={}",
                min_zoom,
                max_zoom,
                effective_bounds,
                candidate_tiles,
                count_planner.pruned_tiles,
                count_planner.pruned_subtrees
            );
        }
        return Ok(BakeReport {
            dry_run: true,
            output_path: args.output.clone(),
            min_zoom,
            max_zoom,
            bounds_wgs84: effective_bounds,
            total_possible_tiles: count_planner.total_possible_tiles,
            pruned_tiles: count_planner.pruned_tiles,
            pruned_subtrees: count_planner.pruned_subtrees,
            candidate_tiles,
            rendered_tiles: 0,
            skipped_empty_tiles: 0,
            writer_stats: StreamingWriterStats::default(),
            header: None,
            elapsed: started.elapsed(),
        });
    }

    let output_path = args.output.clone().expect("validated --output");
    let center = [
        0.5 * (effective_bounds[0] + effective_bounds[2]),
        0.5 * (effective_bounds[1] + effective_bounds[3]),
        ((min_zoom as u16 + max_zoom as u16) / 2) as f64,
    ];
    let default_name = mosaic_name.unwrap_or_else(|| source.default_name(&args));
    let format_meta = match tile_type {
        TileType::Jpeg => "jpeg",
        TileType::Webp => "webp",
        _ => "png",
    };
    let metadata = build_pmtiles_metadata(
        &args,
        &default_name,
        format_meta,
        min_zoom,
        max_zoom,
        effective_bounds,
        center,
    );

    let mut writer = StreamingPmTilesWriter::create_with_temp_dir(
        &output_path,
        args.temp_dir.as_deref(),
        tile_type,
    )
    .map_err(|e| EngineError::BadGateway(e.to_string()))?
    .with_internal_compression(internal_compression)
    .with_tile_compression(tile_compression)
    .with_metadata(metadata)
    .with_deduplicate(!args.no_deduplicate)
    .with_bounds(effective_bounds)
    .with_center(center);

    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let window_size = args
        .concurrency
        .unwrap_or_else(|| (cores * 4).clamp(32, 64))
        .clamp(1, 256);

    let mut planner = HilbertQuadtreePlanner::new(min_zoom, max_zoom, effective_bounds);
    let mut progress = ProgressPrinter::new(args.quiet, candidate_tiles);
    let mut processed = 0u64;
    let mut skipped_empty_tiles = 0u64;

    if let BakeSource::Cog(ref ctx) = source
        && ctx.can_use_batch
    {
        let mut batch: Vec<(u64, u8, u32, u32)> = Vec::with_capacity(window_size);
        loop {
            batch.clear();
            while batch.len() < window_size {
                let Some((tid, z, x, y)) = planner.next() else {
                    break;
                };
                batch.push((tid, z, x, y));
            }
            if batch.is_empty() {
                break;
            }
            let out = render_cog_batch_for_bake(&engine, ctx, &batch).await?;
            for (tid, z, x, y, opt_bytes) in out {
                processed += 1;
                match opt_bytes {
                    Some(bytes) => writer
                        .add_tile_with_id(tid, z, x, y, &bytes)
                        .map_err(|e| EngineError::BadGateway(e.to_string()))?,
                    None => skipped_empty_tiles += 1,
                }
            }
            progress.maybe_print(processed, skipped_empty_tiles, writer.stats(), false);
        }
    } else {
        // Bounded lookahead reordering window across concurrent async tile renders.
        let mut join_set: JoinSet<(u64, u8, u32, u32, Result<Option<Bytes>, EngineError>)> =
            JoinSet::new();
        let mut expected: VecDeque<u64> = VecDeque::with_capacity(window_size);
        let mut reorder: BTreeMap<u64, (u8, u32, u32, Option<Bytes>)> = BTreeMap::new();
        let mut planner_done = false;

        loop {
            while !planner_done && expected.len() < window_size {
                let Some((tid, z, x, y)) = planner.next() else {
                    planner_done = true;
                    break;
                };
                expected.push_back(tid);
                let eng = Arc::clone(&engine);
                match &source {
                    BakeSource::Cog(ctx) => {
                        let ctx = Arc::clone(ctx);
                        join_set.spawn(async move {
                            let res = render_cog_tile_for_bake(&eng, &ctx, z, x, y).await;
                            (tid, z, x, y, res)
                        });
                    }
                    BakeSource::Mosaic(ctx) => {
                        let ctx = Arc::clone(ctx);
                        join_set.spawn(async move {
                            let res = render_mosaic_tile_for_bake(&eng, &ctx, z, x, y).await;
                            (tid, z, x, y, res)
                        });
                    }
                    BakeSource::Stac(ctx) => {
                        let ctx = Arc::clone(ctx);
                        join_set.spawn(async move {
                            let res = render_stac_tile_for_bake(&eng, &ctx, z, x, y).await;
                            (tid, z, x, y, res)
                        });
                    }
                    BakeSource::Zarr(ctx) => {
                        let ctx = Arc::clone(ctx);
                        join_set.spawn(async move {
                            let res = render_zarr_tile_for_bake(&ctx, z, x, y).await;
                            (tid, z, x, y, res)
                        });
                    }
                }
            }

            let Some(joined) = join_set.join_next().await else {
                break;
            };
            let (tid, z, x, y, res) = joined.map_err(|e| {
                EngineError::BadGateway(format!("bake worker panicked: {e}"))
            })?;
            let opt_bytes = match res {
                Ok(b) => b,
                Err(e) => {
                    join_set.abort_all();
                    return Err(e);
                }
            };
            reorder.insert(tid, (z, x, y, opt_bytes));

            while let Some(&front_tid) = expected.front() {
                let Some((z, x, y, opt_bytes)) = reorder.remove(&front_tid) else {
                    break;
                };
                expected.pop_front();
                processed += 1;
                match opt_bytes {
                    Some(bytes) => writer
                        .add_tile_with_id(front_tid, z, x, y, &bytes)
                        .map_err(|e| EngineError::BadGateway(e.to_string()))?,
                    None => skipped_empty_tiles += 1,
                }
            }
            progress.maybe_print(processed, skipped_empty_tiles, writer.stats(), false);
        }
    }

    let writer_stats = writer.stats();
    progress.maybe_print(processed, skipped_empty_tiles, writer_stats, true);

    if writer_stats.addressed_tiles_count == 0 {
        return Err(EngineError::BadRequest(
            "bake produced 0 non-empty tiles (all tiles were out-of-bounds or transparent/nodata)"
                .into(),
        ));
    }

    let header = writer
        .finish()
        .map_err(|e| EngineError::BadGateway(e.to_string()))?;

    Ok(BakeReport {
        dry_run: false,
        output_path: Some(output_path),
        min_zoom,
        max_zoom,
        bounds_wgs84: effective_bounds,
        total_possible_tiles: count_planner.total_possible_tiles,
        pruned_tiles: count_planner.pruned_tiles,
        pruned_subtrees: count_planner.pruned_subtrees,
        candidate_tiles,
        rendered_tiles: writer_stats.addressed_tiles_count,
        skipped_empty_tiles,
        writer_stats,
        header: Some(header),
        elapsed: started.elapsed(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_pmtiles::{tile_id_to_zxy, zoom_base_tile_id};

    #[test]
    fn hilbert_quadtree_planner_matches_pmtiles_tile_id_order_exactly() {
        let world = [-180.0, -85.051_128_78, 180.0, 85.051_128_78];
        let planner = HilbertQuadtreePlanner::new(0, 5, world);
        let collected: Vec<(u64, u8, u32, u32)> = planner.collect();

        let mut expected = Vec::new();
        for z in 0u8..=5 {
            let base = zoom_base_tile_id(z).unwrap();
            let count = 1u64 << (2 * z as u32);
            for d in 0..count {
                let tid = base + d;
                let (ez, ex, ey) = tile_id_to_zxy(tid).unwrap();
                expected.push((tid, ez, ex, ey));
            }
        }
        assert_eq!(collected, expected);
    }

    #[test]
    fn hilbert_quadtree_planner_prunes_subtrees_and_preserves_ascending_ids() {
        let regional = [-122.6, 37.6, -122.2, 37.9];
        let mut planner = HilbertQuadtreePlanner::new(0, 12, regional);
        let items: Vec<(u64, u8, u32, u32)> = (&mut planner).collect();

        assert!(!items.is_empty());
        assert!(planner.pruned_subtrees > 0);
        assert!(planner.pruned_tiles > 1_000_000);
        assert!((items.len() as u128) < planner.total_possible_tiles / 100);
        for w in items.windows(2) {
            assert!(w[0].0 < w[1].0, "tile_id not strictly ascending");
        }
    }

    #[test]
    fn zoom_and_bbox_parsers_handle_variants() {
        assert_eq!(parse_zoom_range("0..14").unwrap(), (0, 14));
        assert_eq!(parse_zoom_range("2..=8").unwrap(), (2, 8));
        assert_eq!(parse_zoom_range("4-10").unwrap(), (4, 10));
        assert_eq!(parse_zoom_range("7").unwrap(), (7, 7));
        assert!(parse_zoom_range("8..4").is_err());
        assert!(parse_zoom_range("0..31").is_err());

        assert_eq!(
            parse_bbox_wgs84("-122.5, 37.7, -122.3, 37.9").unwrap(),
            [-122.5, 37.7, -122.3, 37.9]
        );
        assert!(parse_bbox_wgs84("1,2,3").is_err());
        assert!(parse_bbox_wgs84("0,10,5,10").is_err());
    }
}
