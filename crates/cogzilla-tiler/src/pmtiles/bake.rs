//! Streaming PMTiles v3 bake: render a WebMercatorQuad pyramid into a `.pmtiles` archive.
//!
//! Tiles are enumerated per zoom in ascending Hilbert `tile_id` order (pruned to the dataset's
//! WGS84 bounds), rendered as raw RGBA with bounded concurrency, dropped when fully transparent,
//! encoded, and streamed in order into a [`PmTilesStreamWriter`]. The archive is written to a
//! hidden sibling temp file and atomically renamed onto the output path.

use std::fs::{self, File};
use std::future::Future;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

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

/// XYZ tiles intersecting `bounds` for zooms `min_zoom..=max_zoom`, in ascending `tile_id` order.
pub fn bake_tiles(bounds: [f64; 4], min_zoom: u8, max_zoom: u8) -> impl Iterator<Item = (u64, TileCoord)> {
    (min_zoom..=max_zoom).flat_map(move |z| {
        let n = 1u64 << z;
        let last = (n - 1) as f64;
        let col = |lon: f64| ((lon + 180.0) / 360.0 * n as f64).clamp(0.0, last);
        let row = |lat: f64| {
            let lat = lat.clamp(-WEB_MERCATOR_MAX_LAT, WEB_MERCATOR_MAX_LAT).to_radians();
            ((1.0 - lat.tan().asinh() / std::f64::consts::PI) / 2.0 * n as f64).clamp(0.0, last)
        };
        let [w, s, e, nn] = bounds;
        let (x0, x1) = (col(w) as u32, col(e) as u32);
        let (y0, y1) = (row(nn) as u32, row(s) as u32);
        let mut tiles: Vec<(u64, TileCoord)> = (y0..=y1)
            .flat_map(|y| (x0..=x1).map(move |x| (x, y)))
            .filter_map(|(x, y)| Some((zxy_to_tile_id(z, x, y).ok()?, TileCoord { z, x, y })))
            .collect();
        tiles.sort_unstable_by_key(|t| t.0);
        tiles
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

/// Bake a WebMercatorQuad pyramid into `output`.
///
/// `render` returns an interleaved RGBA8 square tile, or `None` when the tile has no coverage.
/// Tiles whose alpha channel is all zero are omitted from the archive.
pub async fn bake_pmtiles<F, Fut>(output: &Path, opts: &BakeOptions, render: F) -> Result<BakeSummary, TilerError>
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
        return Err(TilerError::BadRequest(format!("invalid bake bounds {:?}", opts.bounds)));
    }

    let mut metadata = match &opts.metadata {
        Value::Object(m) => m.clone(),
        _ => serde_json::Map::new(),
    };
    for (k, v) in [
        ("format", json!(opts.format.as_str())),
        ("minzoom", json!(opts.min_zoom)),
        ("maxzoom", json!(opts.max_zoom)),
        ("bounds", json!(opts.bounds)),
    ] {
        metadata.entry(k).or_insert(v);
    }

    let name = output
        .file_name()
        .ok_or_else(|| TilerError::BadRequest(format!("invalid output path {}", output.display())))?
        .to_string_lossy();
    let pid = std::process::id();
    let tmp_out = output.with_file_name(format!(".{name}.{pid}.tmp"));
    let tmp_spill = output.with_file_name(format!(".{name}.{pid}.tiles.tmp"));
    let _cleanup = TempFiles(vec![tmp_out.clone(), tmp_spill.clone()]);
    let spill = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp_spill)
        .map_err(fs_err)?;
    let out = BufWriter::new(File::create(&tmp_out).map_err(fs_err)?);
    let mut writer = PmTilesStreamWriter::new(out, spill, tile_type)
        .with_bounds(opts.bounds)
        .with_metadata(Value::Object(metadata));

    let format = opts.format;
    let mut tiles_rendered = 0u64;
    let mut encoded = stream::iter(bake_tiles(opts.bounds, opts.min_zoom, opts.max_zoom))
        .map(|(id, tile)| {
            let rendered = render(tile);
            async move {
                let Some(rgba) = rendered.await? else { return Ok((id, None)) };
                tokio::task::spawn_blocking(move || encode_non_empty(&rgba, format))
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
    Ok(BakeSummary { tiles_rendered, tiles_written, archive_bytes })
}

/// Encode a square RGBA8 tile, or `None` when every pixel is fully transparent.
fn encode_non_empty(rgba: &[u8], format: OutputFormat) -> Result<Option<Vec<u8>>, TilerError> {
    let side = ((rgba.len() / 4) as f64).sqrt() as usize;
    if side == 0 || side * side * 4 != rgba.len() {
        return Err(TilerError::Upstream(format!(
            "renderer returned {} bytes, not a square RGBA8 tile",
            rgba.len()
        )));
    }
    if rgba.chunks_exact(4).all(|px| px[3] == 0) {
        return Ok(None);
    }
    let bytes = crate::encode::encode_rgba_output(side, side, rgba, format, true);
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
