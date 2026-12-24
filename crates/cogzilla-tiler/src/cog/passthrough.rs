//! Zero-decode pass-through for WebMercator-aligned JPEG/WebP COGs.

use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{OutputFormat, ResampleMode, empty_tile_bytes};
use cogzilla_proj::{CrsModel, tile_bounds_3857};
use cogzilla_raster::SampleType;
use cogzilla_tiff::{Compression, IfdMeta, PlanarConfig};

use crate::block_store::CogBlockStore;
use crate::error::TilerError;
use crate::plan::RenderStyle;

use super::{TileDispatch, TilerContext};

impl<S: CogBlockStore> TilerContext<S> {
    #[allow(clippy::too_many_arguments)]
    async fn fetch_passthrough_block(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        ifd: &IfdMeta,
        tx: u32,
        ty: u32,
        offset: u64,
        byte_len: u32,
    ) -> Result<Bytes, TilerError> {
        let tile_idx = ifd.tile_index(tx, ty, 0) as u32;
        let raw = self
            .get_raw_block(cog, ifd_idx, tile_idx, offset, byte_len)
            .await?;
        let out = if ifd.compression == Compression::Jpeg
            && let Some(tables) = ifd.jpeg_tables.as_deref()
        {
            splice_jpeg_tables(tables, &raw)
        } else {
            raw
        };
        self.stats.passthrough_hits.fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }

    pub(super) async fn try_zero_decode_passthrough<const N: usize>(
        &self,
        cog: &OpenedCog,
        crs: &CrsModel,
        ifd_idx: usize,
        ifd: &IfdMeta,
        req: TileDispatch<'_>,
    ) -> Result<Option<(Bytes, crate::dispatch::ExecutionReceipt)>, TilerError> {
        let Some((tx, ty)) = aligned_passthrough_tile_coord::<N>(crs, ifd, cog.index.nodata, req)
        else {
            return Ok(None);
        };

        let Some((offset, byte_len)) = ifd.tile_byte_range(tx, ty, 0) else {
            // When sparse tiles are valid fill data (e.g., no nodata / no mask), fall back to
            // standard rendering rather than returning a transparent empty tile.
            if cog.sparse_fill.is_some() {
                return Ok(None);
            }
            // Sparse empty internal tile -> short-circuit without decoding.
            self.stats
                .empty_short_circuits
                .fetch_add(1, Ordering::Relaxed);
            return Ok(Some((
                empty_tile_bytes(N as u32, req.format, 3),
                crate::dispatch::ExecutionReceipt::synthesized_empty(),
            )));
        };

        let out = self
            .fetch_passthrough_block(cog, ifd_idx, ifd, tx, ty, offset, byte_len)
            .await?;
        Ok(Some((
            out,
            crate::dispatch::ExecutionReceipt::passthrough(),
        )))
    }

    /// Try zero-decode JPEG passthrough for `TilerOutputFormat::Auto` on a WebMercator XYZ tile.
    ///
    /// Unlike explicit `OutputFormat::Jpeg` passthrough, `Auto` MUST only passthrough when the
    /// tile is guaranteed 100% opaque (no alpha/nodata/mask/GCP warp, 100% in-bounds of the
    /// raster, and a non-sparse compressed JPEG block exists). Sparse empty internal tiles
    /// return `Ok(None)` so `Auto` falls back to transparent PNG instead of opaque JPEG.
    pub(crate) async fn try_auto_jpeg_passthrough(
        &self,
        cog: &OpenedCog,
        req: TileDispatch<'_>,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<Option<Bytes>, TilerError> {
        if crate::ortho::resolve_cog_rpc(cog, ortho)?.is_some() {
            return Ok(None);
        }
        match req.tile_size {
            256 => self.try_auto_jpeg_passthrough_sized::<256>(cog, req).await,
            #[cfg(not(target_arch = "wasm32"))]
            512 => self.try_auto_jpeg_passthrough_sized::<512>(cog, req).await,
            _ => Ok(None),
        }
    }

    async fn try_auto_jpeg_passthrough_sized<const N: usize>(
        &self,
        cog: &OpenedCog,
        req: TileDispatch<'_>,
    ) -> Result<Option<Bytes>, TilerError> {
        if cog.index.nodata.is_some()
            || cog.index.nodata_f64.is_some()
            || cog.index.color_map.is_some()
        {
            return Ok(None);
        }
        let crs = self.get_or_build_crs_arc(cog)?;
        let (target_rx, target_ry) =
            cogzilla_proj::target_resolution_for_tile(&crs, req.tile, N as u32);
        let ifd_idx =
            cog.index
                .select_ifd(target_rx, target_ry, req.resample == ResampleMode::Nearest);
        let ifd = &cog.index.ifds[ifd_idx];
        if ifd.compression != Compression::Jpeg || ifd.gcp_poly.is_some() {
            return Ok(None);
        }
        let jpeg_req = TileDispatch {
            format: OutputFormat::Jpeg { quality: 85 },
            ..req
        };
        let Some((tx, ty)) =
            aligned_passthrough_tile_coord::<N>(&crs, ifd, cog.index.nodata, jpeg_req)
        else {
            return Ok(None);
        };
        // Only passthrough when a real compressed JPEG block exists (non-sparse).
        // Sparse empty tiles are transparent and must fall through to PNG under `Auto`.
        let Some((offset, byte_len)) = ifd.tile_byte_range(tx, ty, 0) else {
            return Ok(None);
        };
        let out = self
            .fetch_passthrough_block(cog, ifd_idx, ifd, tx, ty, offset, byte_len)
            .await?;
        self.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
        Ok(Some(out))
    }
}

/// Pure eligibility check for zero-decode pass-through of WebMercator-aligned JPEG/WebP COGs.
/// Returns `Some((tx, ty))` when the requested XYZ tile maps 1:1 onto a full, in-bounds
/// internal COG tile with identical codec and identity RGB styling.
pub(super) fn aligned_passthrough_tile_coord<const N: usize>(
    crs: &CrsModel,
    ifd: &IfdMeta,
    nodata: Option<f32>,
    req: TileDispatch<'_>,
) -> Option<(u32, u32)> {
    if *crs != CrsModel::WEB_MERCATOR || req.unscale {
        return None;
    }
    if ifd.is_stripped
        || ifd.planar_config != PlanarConfig::Chunky
        || ifd.sample_type != SampleType::Uint8
        || ifd.samples_per_pixel != 3
        || ifd.mask_ifd.is_some()
        || !ifd.extra_samples.is_empty()
        || ifd.gcp_poly.is_some()
        || nodata.is_some()
        || !ifd.crs_to_pixel.is_axis_aligned()
        || ifd.tile_width != N as u32
        || ifd.tile_height != N as u32
    {
        return None;
    }

    // Only pass through browser-safe encodings: YCbCr JPEG (photometric=6) or WebP (self-describing).
    // TIFF RGB JPEG (photometric=2) may omit Adobe APP14 transform=0, causing browsers to decode
    // raw RGB as YCbCr (magenta/green corruption).
    let codec_matches = matches!(
        (ifd.compression, ifd.photometric, req.format),
        (Compression::Jpeg, 6, OutputFormat::Jpeg { .. })
            | (Compression::Webp, 2 | 6, OutputFormat::Webp { .. })
    );
    if !codec_matches {
        return None;
    }

    match req.style {
        RenderStyle::Rgb {
            require_all_valid: false,
            bands_1based: [1, 2, 3],
            rescale_min,
            rescale_max,
        } if *rescale_min == [0.0, 0.0, 0.0] && *rescale_max == [255.0, 255.0, 255.0] => {}
        _ => return None,
    }

    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(req.tile).to_array();
    let (col0, row0) = ifd.crs_to_pixel.forward(min_x, max_y);
    let (col1, row1) = ifd.crs_to_pixel.forward(max_x, min_y);
    let nf = N as f64;
    const TOL: f64 = 1e-2;

    if (col1 - col0 - nf).abs() > TOL || (row1 - row0 - nf).abs() > TOL {
        return None;
    }
    if col0 < -TOL || row0 < -TOL || col1 > ifd.width as f64 + TOL || row1 > ifd.height as f64 + TOL
    {
        return None;
    }

    let tx_f = col0 / nf;
    let ty_f = row0 / nf;
    let tx_round = tx_f.round();
    let ty_round = ty_f.round();
    if (tx_f - tx_round).abs() * nf > TOL || (ty_f - ty_round).abs() * nf > TOL {
        return None;
    }
    let tx = tx_round as i64;
    let ty = ty_round as i64;
    if tx < 0 || ty < 0 || tx >= ifd.tiles_across as i64 || ty >= ifd.tiles_down as i64 {
        return None;
    }
    Some((tx as u32, ty as u32))
}

/// Merge TIFF tag 347 `JPEGTables` with an abbreviated JPEG tile bitstream into a
/// standalone browser-decodable JPEG stream.
pub(super) fn splice_jpeg_tables(tables: &[u8], raw: &[u8]) -> Bytes {
    if tables.len() >= 4 && raw.len() >= 2 {
        let t_end = if tables.ends_with(&[0xFF, 0xD9]) {
            tables.len() - 2
        } else {
            tables.len()
        };
        let c_start = if raw.starts_with(&[0xFF, 0xD8]) { 2 } else { 0 };
        let mut out = Vec::with_capacity(t_end + (raw.len() - c_start));
        out.extend_from_slice(&tables[..t_end]);
        out.extend_from_slice(&raw[c_start..]);
        Bytes::from(out)
    } else {
        Bytes::copy_from_slice(raw)
    }
}

#[cfg(test)]
mod tests;
