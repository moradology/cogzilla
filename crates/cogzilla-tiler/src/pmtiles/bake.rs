//! Streaming PMTiles v3 bake: render a WebMercatorQuad pyramid into a `.pmtiles` archive.
//!
//! Tiles are enumerated per zoom in ascending Hilbert `tile_id` order (pruned to the dataset's
//! WGS84 bounds), rendered as raw RGBA with bounded concurrency, dropped when fully transparent and preserving masks,
//! encoded, and streamed in order into a [`PmTilesStreamWriter`]. The archive is written to a
//! hidden sibling temp file and atomically renamed onto the output path.

use std::fs::{self, File, OpenOptions};
use std::future::Future;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use cogzilla_io::IoError;
use cogzilla_kernel::OutputFormat;
use cogzilla_pmtiles::{PmTilesStreamWriter, zxy_to_tile_id};
use cogzilla_proj::{TileCoord, WEB_MERCATOR_MAX_LAT};
use futures_util::{StreamExt, TryStreamExt, stream};
use serde_json::{Value, json};

use super::{PmTilesError, TileType, map_pmtiles_err};
use crate::error::TilerError;

/// Highest zoom a bake may request (4^24 tiles at the deepest level is already ~2.8e14).
pub const MAX_BAKE_ZOOM: u8 = 24;

/// Pyramid extent, output format, and concurrency for [`bake_pmtiles`].
#[derive(Debug, Clone)]
pub struct BakeOptions {
    /// Dataset WGS84 bounds `[min_lon, min_lat, max_lon, max_lat]`; tiles outside are skipped.
    pub bounds: [f64; 4],
    pub min_zoom: u8,
    pub max_zoom: u8,
    /// `Png`, `Webp { .. }`, or `Jpeg { .. }`.
    pub format: OutputFormat,
    /// Preserve alpha and omit fully transparent tiles.
    pub return_mask: bool,
    /// Keep colour channels even when every pixel in a styled tile is neutral.
    pub force_colour: bool,
    /// Maximum tiles rendered concurrently (`0` is treated as `1`).
    pub concurrency: usize,
    /// Extra JSON metadata (e.g. `"encoding": "terrarium"`); `format`, `minzoom`, `maxzoom`,
    /// and `bounds` are filled in when absent.
    pub metadata: Value,
}

/// Counters reported by a finished bake.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BakeSummary {
    /// Tiles inside the bounds that were rendered.
    pub tiles_rendered: u64,
    /// Non-empty tiles written to the archive.
    pub tiles_written: u64,
    /// Final archive size in bytes.
    pub archive_bytes: u64,
}

/// Split WGS84 bounds into 1 or 2 longitude intervals inside `[-180, 180]` (wrapping across
/// the antimeridian), plus the latitude range clamped to `[-90, 90]`.
fn lon_intervals(bounds: [f64; 4]) -> (Vec<(f64, f64)>, (f64, f64)) {
    let [w, s, e, n] = bounds;
    let lat = (s.clamp(-90.0, 90.0), n.clamp(-90.0, 90.0));
    if e - w >= 360.0 {
        return (vec![(-180.0, 180.0)], lat);
    }
    let w0 = (w + 180.0).rem_euclid(360.0) - 180.0;
    let e0 = w0 + (e - w);
    let lons = if e0 <= 180.0 {
        vec![(w0, e0)]
    } else {
        vec![(w0, 180.0), (-180.0, e0 - 360.0)]
    };
    (lons, lat)
}

/// Header bounds: `bounds` normalized into valid WGS84, spanning every longitude when it wraps.
pub fn normalized_bounds(bounds: [f64; 4]) -> [f64; 4] {
    let (lons, (s, n)) = lon_intervals(bounds);
    match lons[..] {
        [(w, e)] => [w, s, e, n],
        _ => [-180.0, s, 180.0, n],
    }
}

/// Lazy depth-first walk of one zoom's Hilbert quadrants, pruned to inclusive tile-index boxes.
///
/// Children of each quadrant are pushed in descending `tile_id` order (the curve visits every
/// quadrant contiguously, so any cell orders it), giving ascending output with an O(z) stack.
struct HilbertTiles {
    z: u8,
    xs: Vec<(u32, u32)>,
    ys: (u32, u32),
    /// `(x, y, size)` quadrants still to visit.
    stack: Vec<(u32, u32, u32)>,
}

impl HilbertTiles {
    fn new(z: u8, xs: Vec<(u32, u32)>, ys: (u32, u32)) -> Self {
        Self {
            z,
            xs,
            ys,
            stack: vec![(0, 0, 1u32 << z)],
        }
    }

    fn intersects(&self, x: u32, y: u32, size: u32) -> bool {
        let (x1, y1) = (x + size - 1, y + size - 1);
        y <= self.ys.1 && y1 >= self.ys.0 && self.xs.iter().any(|&(a, b)| x <= b && x1 >= a)
    }
}

impl Iterator for HilbertTiles {
    type Item = (u64, TileCoord);

    fn next(&mut self) -> Option<Self::Item> {
        while let Some((x, y, size)) = self.stack.pop() {
            if !self.intersects(x, y, size) {
                continue;
            }
            let z = self.z;
            if size == 1 {
                return Some((zxy_to_tile_id(z, x, y).ok()?, TileCoord::new(z, x, y)));
            }
            let h = size / 2;
            let mut kids = [(x, y), (x + h, y), (x, y + h), (x + h, y + h)]
                .map(|(cx, cy)| (zxy_to_tile_id(z, cx, cy).unwrap_or(u64::MAX), cx, cy));
            kids.sort_unstable_by_key(|k| std::cmp::Reverse(k.0));
            self.stack
                .extend(kids.iter().map(|&(_, cx, cy)| (cx, cy, h)));
        }
        None
    }
}

/// XYZ tiles intersecting `bounds` for zooms `min_zoom..=max_zoom`, in ascending `tile_id` order.
///
/// Lazy, O(z) memory; longitudes outside `[-180, 180]` wrap across the antimeridian.
pub fn bake_tiles(
    bounds: [f64; 4],
    min_zoom: u8,
    max_zoom: u8,
) -> impl Iterator<Item = (u64, TileCoord)> {
    let (lons, (s, nn)) = lon_intervals(bounds);
    (min_zoom..=max_zoom).flat_map(move |z| {
        let n = 1u64 << z;
        let last = (n - 1) as f64;
        let col = |lon: f64| ((lon + 180.0) / 360.0 * n as f64).clamp(0.0, last) as u32;
        let row = |lat: f64| {
            let lat = lat
                .clamp(-WEB_MERCATOR_MAX_LAT, WEB_MERCATOR_MAX_LAT)
                .to_radians();
            ((1.0 - lat.tan().asinh() / std::f64::consts::PI) / 2.0 * n as f64).clamp(0.0, last)
                as u32
        };
        let xs = lons.iter().map(|&(w, e)| (col(w), col(e))).collect();
        HilbertTiles::new(z, xs, (row(nn), row(s)))
    })
}

fn pm_err(e: PmTilesError) -> TilerError {
    match e {
        PmTilesError::Io(io) => IoError::Fs(io).into(),
        other => map_pmtiles_err(other),
    }
}

fn fs_err(e: std::io::Error) -> TilerError {
    IoError::Fs(e).into()
}

/// Removes the listed temp files on drop unless disarmed.
struct TempFiles(Vec<PathBuf>);

impl Drop for TempFiles {
    fn drop(&mut self) {
        for p in &self.0 {
            let _ = fs::remove_file(p);
        }
    }
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Exclusively create a fresh hidden sibling of `output` (never opening an existing path or
/// symlink) and register it for cleanup only once it is ours.
fn create_unique_temp(
    output: &Path,
    name: &str,
    kind: &str,
    cleanup: &mut TempFiles,
) -> Result<(File, PathBuf), TilerError> {
    let pid = std::process::id();
    let mut last_err = None;
    for _ in 0..64 {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        let path = output.with_file_name(format!(".{name}.{pid}.{seq}.{nanos:08x}.{kind}.tmp"));
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(f) => {
                cleanup.0.push(path.clone());
                return Ok((f, path));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => last_err = Some(e),
            Err(e) => return Err(fs_err(e)),
        }
    }
    Err(fs_err(last_err.unwrap_or_else(|| {
        std::io::Error::other("no unique temp path")
    })))
}

/// Bake a WebMercatorQuad pyramid into `output`.
///
/// `render` returns an interleaved RGBA8 square tile, or `None` when the tile has no coverage.
/// Fully transparent tiles are omitted only when `opts.return_mask` is set.
pub async fn bake_pmtiles<F, Fut>(
    output: &Path,
    opts: &BakeOptions,
    render: F,
) -> Result<BakeSummary, TilerError>
where
    F: Fn(TileCoord) -> Fut,
    Fut: Future<Output = Result<Option<Vec<u8>>, TilerError>>,
{
    let tile_type = match opts.format {
        OutputFormat::Png => TileType::Png,
        OutputFormat::Webp { .. } => TileType::Webp,
        OutputFormat::Jpeg { .. } => TileType::Jpeg,
        other => {
            return Err(TilerError::BadRequest(format!(
                "cannot bake {} tiles; use png, webp, or jpeg",
                other.as_str()
            )));
        }
    };
    if opts.min_zoom > opts.max_zoom || opts.max_zoom > MAX_BAKE_ZOOM {
        return Err(TilerError::BadRequest(format!(
            "invalid zoom range {}..={} (max {MAX_BAKE_ZOOM})",
            opts.min_zoom, opts.max_zoom
        )));
    }
    let [w, s, e, n] = opts.bounds;
    if !(w < e && s < n) || opts.bounds.iter().any(|v| !v.is_finite()) {
        return Err(TilerError::BadRequest(format!(
            "invalid bake bounds {:?}",
            opts.bounds
        )));
    }

    let header_bounds = normalized_bounds(opts.bounds);
    let mut metadata = match &opts.metadata {
        Value::Object(m) => m.clone(),
        _ => serde_json::Map::new(),
    };
    for (k, v) in [
        ("format", json!(opts.format.as_str())),
        ("minzoom", json!(opts.min_zoom)),
        ("maxzoom", json!(opts.max_zoom)),
        ("bounds", json!(header_bounds)),
    ] {
        metadata.entry(k).or_insert(v);
    }

    let name = output
        .file_name()
        .ok_or_else(|| TilerError::BadRequest(format!("invalid output path {}", output.display())))?
        .to_string_lossy()
        .into_owned();
    let mut cleanup = TempFiles(Vec::new());
    let (spill, _) = create_unique_temp(output, &name, "tiles", &mut cleanup)?;
    let (out, tmp_out) = create_unique_temp(output, &name, "out", &mut cleanup)?;
    let out = BufWriter::new(out);
    let mut writer = PmTilesStreamWriter::new(out, spill, tile_type)
        .with_bounds(header_bounds)
        .with_metadata(Value::Object(metadata));

    let format = opts.format;
    let return_mask = opts.return_mask;
    let force_colour = opts.force_colour;
    let mut tiles_rendered = 0u64;
    let mut encoded = stream::iter(bake_tiles(opts.bounds, opts.min_zoom, opts.max_zoom))
        .map(|(id, tile)| {
            let rendered = render(tile);
            async move {
                let Some(rgba) = rendered.await? else {
                    return Ok((id, None));
                };
                tokio::task::spawn_blocking(move || {
                    encode_non_empty(&rgba, format, return_mask, force_colour)
                })
                .await
                .map_err(|e| TilerError::Upstream(format!("tile encode task failed: {e}")))?
                .map(|bytes| (id, bytes))
            }
        })
        .buffered(opts.concurrency.max(1));
    while let Some((id, bytes)) = encoded.try_next().await? {
        tiles_rendered += 1;
        if let Some(bytes) = bytes {
            writer.add_tile(id, &bytes).map_err(pm_err)?;
        }
    }
    let tiles_written = writer.addressed_tiles();
    if tiles_written == 0 {
        return Err(TilerError::BadRequest(
            "every tile in the requested zoom range is empty; nothing to bake".into(),
        ));
    }

    let (out, _) = writer.finish().map_err(pm_err)?;
    let file = out.into_inner().map_err(|e| fs_err(e.into_error()))?;
    file.sync_all().map_err(fs_err)?;
    let archive_bytes = file.metadata().map_err(fs_err)?.len();
    drop(file);
    fs::rename(&tmp_out, output).map_err(fs_err)?;
    Ok(BakeSummary {
        tiles_rendered,
        tiles_written,
        archive_bytes,
    })
}

/// Encode a square RGBA8 tile, or `None` when preserving a fully transparent mask.
fn encode_non_empty(
    rgba: &[u8],
    format: OutputFormat,
    return_mask: bool,
    force_colour: bool,
) -> Result<Option<Vec<u8>>, TilerError> {
    let side = ((rgba.len() / 4) as f64).sqrt() as usize;
    if side == 0 || side * side * 4 != rgba.len() {
        return Err(TilerError::Upstream(format!(
            "renderer returned {} bytes, not a square RGBA8 tile",
            rgba.len()
        )));
    }
    if return_mask && rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 0) {
        return Ok(None);
    }
    let encode = if force_colour {
        crate::encode::encode_rgba_output_colour
    } else {
        crate::encode::encode_rgba_output
    };
    let bytes = encode(side, side, rgba, format, return_mask);
    if bytes.is_empty() {
        return Err(TilerError::NotImplemented(format!(
            "{} encoding is not compiled into this build",
            format.as_str()
        )));
    }
    Ok(Some(bytes.to_vec()))
}

#[cfg(test)]
mod tests;
