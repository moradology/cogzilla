//! Zero-decode pass-through for WebMercator-aligned JPEG/WebP COGs.

use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{OutputFormat, empty_tile_bytes};
use cogzilla_proj::{CrsModel, tile_bounds_3857};
use cogzilla_tiff::{Compression, IfdMeta, PlanarConfig};
use cogzilla_raster::SampleType;

use crate::block_store::CogBlockStore;
use crate::error::TilerError;
use crate::plan::RenderStyle;

use super::{TileDispatch, TilerContext};

impl<S: CogBlockStore> TilerContext<S> {
    pub(super) async fn try_zero_decode_passthrough<const N: usize>(
        &self,
        cog: &OpenedCog,
        crs: &CrsModel,
        ifd_idx: usize,
        ifd: &IfdMeta,
        req: TileDispatch<'_>,
    ) -> Result<Option<(Bytes, crate::dispatch::ExecutionReceipt)>, TilerError> {
        let Some((tx, ty)) =
            aligned_passthrough_tile_coord::<N>(crs, ifd, cog.index.nodata, req)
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

        let tile_idx = ifd.tile_index(tx, ty, 0) as u32;
        let raw = self
            .get_raw_block(cog, ifd_idx, tile_idx, offset, byte_len)
            .await?;

        let out = if ifd.compression == Compression::Jpeg {
            if let Some(tables) = ifd.jpeg_tables.as_deref() {
                splice_jpeg_tables(tables, &raw)
            } else {
                raw
            }
        } else {
            raw
        };

        self.stats.passthrough_hits.fetch_add(1, Ordering::Relaxed);
        Ok(Some((out, crate::dispatch::ExecutionReceipt::passthrough())))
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
        let (target_rx, target_ry) = crs.target_resolution_for_tile(req.tile, N as u32);
        let ifd_idx = cog.index.select_ifd(target_rx, target_ry);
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
        let tile_idx = ifd.tile_index(tx, ty, 0) as u32;
        let raw = self
            .get_raw_block(cog, ifd_idx, tile_idx, offset, byte_len)
            .await?;
        let out = if let Some(tables) = ifd.jpeg_tables.as_deref() {
            splice_jpeg_tables(tables, &raw)
        } else {
            raw
        };
        self.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
        self.stats.passthrough_hits.fetch_add(1, Ordering::Relaxed);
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
    if !matches!(crs, CrsModel::Epsg3857) || req.unscale {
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
            bands_1based: [1, 2, 3],
            rescale_min,
            rescale_max,
        } if *rescale_min == [0.0, 0.0, 0.0] && *rescale_max == [255.0, 255.0, 255.0] => {}
        _ => return None,
    }

    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(req.tile);
    let (col0, row0) = ifd.crs_to_pixel.forward(min_x, max_y);
    let (col1, row1) = ifd.crs_to_pixel.forward(max_x, min_y);
    let nf = N as f64;
    const TOL: f64 = 1e-2;

    if (col1 - col0 - nf).abs() > TOL || (row1 - row0 - nf).abs() > TOL {
        return None;
    }
    if col0 < -TOL
        || row0 < -TOL
        || col1 > ifd.width as f64 + TOL
        || row1 > ifd.height as f64 + TOL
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
mod tests {
    use super::*;

    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::{ColormapName, ResampleMode};
    use cogzilla_proj::TileCoord;
    use cogzilla_raster::Affine2D;
    use cogzilla_tiff::{BlockLayout, ByteOrder, CogIndex, GeoKeys, Predictor};

    fn make_aligned_ifd(
        tile: TileCoord,
        compression: Compression,
        photometric: u16,
        tile_size: u32,
        tiles_across: u32,
        tiles_down: u32,
    ) -> IfdMeta {
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let res_x = (max_x - min_x) / tile_size as f64;
        let res_y = (max_y - min_y) / tile_size as f64;
        // Anchor COG origin 1 tile west and 1 tile north so `tile` lands at `(tx=1, ty=1)`.
        let origin_x = min_x - (max_x - min_x);
        let origin_y = max_y + (max_y - min_y);
        let pixel_to_crs = Affine2D {
            a: res_x,
            b: 0.0,
            c: origin_x,
            d: 0.0,
            e: -res_y,
            f: origin_y,
        };
        let crs_to_pixel = pixel_to_crs.invert().expect("invertible affine");
        let n_tiles = (tiles_across * tiles_down) as usize;
        IfdMeta {
            width: tile_size * tiles_across,
            height: tile_size * tiles_down,
            tile_width: tile_size,
            tile_height: tile_size,
            tiles_across,
            tiles_down,
            sample_type: SampleType::Uint8,
            samples_per_pixel: 3,
            planar_config: PlanarConfig::Chunky,
            compression,
            predictor: Predictor::None,
            photometric,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: false,
            layout: BlockLayout {
                tile_width: tile_size,
                tile_height: tile_size,
                sample_type: SampleType::Uint8,
                samples_per_pixel: 3,
                planar_config: PlanarConfig::Chunky,
                compression,
                predictor: Predictor::None,
                byte_order: ByteOrder::Little,
                photometric,
                extra_samples: Vec::new(),
                jpeg_tables: None,
                is_stripped: false,
                ycbcr: None,
            },
            pixel_to_crs,
            crs_to_pixel,
            gcp_poly: None,
            tile_offsets: vec![0u64; n_tiles].into_boxed_slice(),
            tile_byte_counts: vec![128u32; n_tiles].into_boxed_slice(),
        }
    }

    fn make_3857_cog_with(uri: &str, ifd: IfdMeta, mutate: impl FnOnce(&mut CogIndex)) -> OpenedCog {
        let mut index = CogIndex {
            byte_order: ByteOrder::Little,
            is_bigtiff: false,
            is_georeferenced: true,
            has_geo_transform: true,
            has_rpc: false,
            rpc: None,
            main_ifd_offset: 8,
            ifd_offsets: vec![8],
            gcp_residual_px: None,
            geo_keys: GeoKeys {
                model_type: Some(1),
                projected_cs_type: Some(3857),
                ..GeoKeys::default()
            },
            nodata: None,
            nodata_f64: None,
            nodata_i64: None,
            nodata_u64: None,
            nodata_raw: None,
            scales: vec![1.0; 3],
            offsets: vec![0.0; 3],
            scales_f64: vec![1.0; 3],
            offsets_f64: vec![0.0; 3],
            band_metadata: vec![Vec::new(); 3],
            band_descriptions: vec![String::new(); 3],
            color_map: None,
            ifds: vec![ifd].into(),
        };
        mutate(&mut index);
        OpenedCog::from_index(42, uri, index)
    }

    fn make_3857_cog(uri: &str, ifd: IfdMeta) -> OpenedCog {
        make_3857_cog_with(uri, ifd, |_| {})
    }

    fn identity_rgb_style() -> RenderStyle {
        RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        }
    }

    #[test]
    fn aligned_passthrough_tile_coord_rejects_every_ineligible_metadata_and_geometry_condition() {
        let tile = TileCoord {
            z: 10,
            x: 200,
            y: 350,
        };
        let style = identity_rgb_style();
        let base_ifd = make_aligned_ifd(tile, Compression::Jpeg, 6, 256, 3, 3);
        let base_req = TileDispatch {
            tile,
            tile_size: 256,
            style: &style,
            resample: ResampleMode::Bilinear,
            format: OutputFormat::Jpeg { quality: 85 },
            unscale: false,
        };

        // Baseline valid match
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &base_ifd, None, base_req),
            Some((1, 1))
        );

        // Non-3857 CRS
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(&CrsModel::Geographic, &base_ifd, None, base_req),
            None
        );

        // unscale = true
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(
                &CrsModel::Epsg3857,
                &base_ifd,
                None,
                TileDispatch {
                    unscale: true,
                    ..base_req
                },
            ),
            None
        );

        // nodata set
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(
                &CrsModel::Epsg3857,
                &base_ifd,
                Some(0.0),
                base_req,
            ),
            None
        );

        // Stripped IFD
        let mut stripped = base_ifd.clone();
        stripped.is_stripped = true;
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &stripped, None, base_req),
            None
        );

        // Planar config
        let mut planar = base_ifd.clone();
        planar.planar_config = PlanarConfig::Planar;
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &planar, None, base_req),
            None
        );

        // Non-Uint8 sample type
        let mut u16_ifd = base_ifd.clone();
        u16_ifd.sample_type = SampleType::Uint16;
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &u16_ifd, None, base_req),
            None
        );

        // samples_per_pixel != 3
        let mut rgba_ifd = base_ifd.clone();
        rgba_ifd.samples_per_pixel = 4;
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &rgba_ifd, None, base_req),
            None
        );

        // Extra samples present
        let mut extra = base_ifd.clone();
        extra.extra_samples = vec![2];
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &extra, None, base_req),
            None
        );

        // Non-axis-aligned (rotated/sheared) affine
        let mut rotated = base_ifd.clone();
        rotated.crs_to_pixel.b = 0.05;
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &rotated, None, base_req),
            None
        );

        // Tile dimension mismatch (512 IFD queried as 256)
        let ifd_512 = make_aligned_ifd(tile, Compression::Jpeg, 6, 512, 3, 3);
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &ifd_512, None, base_req),
            None
        );
        // Same 512 IFD succeeds when queried as 512
        assert_eq!(
            aligned_passthrough_tile_coord::<512>(
                &CrsModel::Epsg3857,
                &ifd_512,
                None,
                TileDispatch {
                    tile_size: 512,
                    ..base_req
                },
            ),
            Some((1, 1))
        );

        // Non-RGB style rejected
        let single_style = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        };
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(
                &CrsModel::Epsg3857,
                &base_ifd,
                None,
                TileDispatch {
                    style: &single_style,
                    ..base_req
                },
            ),
            None
        );
    }

    #[test]
    fn aligned_passthrough_codec_photometric_and_bounds_checks() {
        let tile = TileCoord {
            z: 10,
            x: 200,
            y: 350,
        };
        let style = identity_rgb_style();

        // TIFF RGB JPEG (photometric=2) must be rejected to avoid browser YCbCr corruption
        let rgb_jpeg = make_aligned_ifd(tile, Compression::Jpeg, 2, 256, 3, 3);
        let jpeg_req = TileDispatch {
            tile,
            tile_size: 256,
            style: &style,
            resample: ResampleMode::Nearest,
            format: OutputFormat::Jpeg { quality: 85 },
            unscale: false,
        };
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &rgb_jpeg, None, jpeg_req),
            None
        );

        // WebP accepts both photometric=2 (RGB) and photometric=6 (YCbCr), rejects photometric=1
        let webp_req = TileDispatch {
            format: OutputFormat::Webp { quality: Some(80.0) },
            ..jpeg_req
        };
        let webp_rgb = make_aligned_ifd(tile, Compression::Webp, 2, 256, 3, 3);
        let webp_ycbcr = make_aligned_ifd(tile, Compression::Webp, 6, 256, 3, 3);
        let webp_gray = make_aligned_ifd(tile, Compression::Webp, 1, 256, 3, 3);
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &webp_rgb, None, webp_req),
            Some((1, 1))
        );
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &webp_ycbcr, None, webp_req),
            Some((1, 1))
        );
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &webp_gray, None, webp_req),
            None
        );

        // Uncompressed/Deflate IFD rejected even with JPEG output format
        let deflate_ifd = make_aligned_ifd(tile, Compression::Deflate, 6, 256, 3, 3);
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &deflate_ifd, None, jpeg_req),
            None
        );

        // Resolution mismatch (zoom off by 1)
        let ycbcr_jpeg = make_aligned_ifd(tile, Compression::Jpeg, 6, 256, 3, 3);
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(
                &CrsModel::Epsg3857,
                &ycbcr_jpeg,
                None,
                TileDispatch {
                    tile: TileCoord {
                        z: 11,
                        x: tile.x * 2,
                        y: tile.y * 2,
                    },
                    ..jpeg_req
                },
            ),
            None
        );

        // Out-of-bounds tile (west of origin, tx = -1)
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(
                &CrsModel::Epsg3857,
                &ycbcr_jpeg,
                None,
                TileDispatch {
                    tile: TileCoord {
                        z: tile.z,
                        x: tile.x - 2,
                        y: tile.y,
                    },
                    ..jpeg_req
                },
            ),
            None
        );

        // Partial edge tile (IFD width narrower than tile right edge)
        let mut clipped = ycbcr_jpeg.clone();
        clipped.width = 500; // tile (1,1) covers cols [256, 512] > 500
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &clipped, None, jpeg_req),
            None
        );

        // Sub-tolerance drift (<= 1e-2 px) still passes through
        let mut tiny_drift = ycbcr_jpeg;
        tiny_drift.crs_to_pixel.c += 5e-3;
        assert_eq!(
            aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &tiny_drift, None, jpeg_req),
            Some((1, 1))
        );
    }

    #[test]
    fn splice_jpeg_tables_handles_marker_variants_and_short_inputs() {
        // Both trailing EOI in tables and leading SOI in raw stripped
        assert_eq!(
            splice_jpeg_tables(
                &[0xFF, 0xD8, 0xFF, 0xDB, 0x01, 0xFF, 0xD9],
                &[0xFF, 0xD8, 0xFF, 0xC0, 0x02, 0xFF, 0xD9],
            )
            .as_ref(),
            &[0xFF, 0xD8, 0xFF, 0xDB, 0x01, 0xFF, 0xC0, 0x02, 0xFF, 0xD9]
        );

        // Tables without trailing EOI, raw with leading SOI
        assert_eq!(
            splice_jpeg_tables(
                &[0xFF, 0xD8, 0xFF, 0xDB, 0x01],
                &[0xFF, 0xD8, 0xFF, 0xC0, 0x02],
            )
            .as_ref(),
            &[0xFF, 0xD8, 0xFF, 0xDB, 0x01, 0xFF, 0xC0, 0x02]
        );

        // Tables with trailing EOI, raw without leading SOI
        assert_eq!(
            splice_jpeg_tables(
                &[0xFF, 0xD8, 0xFF, 0xDB, 0xFF, 0xD9],
                &[0xFF, 0xC0, 0x02, 0xFF, 0xD9],
            )
            .as_ref(),
            &[0xFF, 0xD8, 0xFF, 0xDB, 0xFF, 0xC0, 0x02, 0xFF, 0xD9]
        );

        // Short tables (< 4 bytes) or short raw (< 2 bytes) return raw verbatim
        assert_eq!(
            splice_jpeg_tables(&[0xFF, 0xD8, 0xFF], &[0xAA, 0xBB, 0xCC]).as_ref(),
            &[0xAA, 0xBB, 0xCC]
        );
        assert_eq!(
            splice_jpeg_tables(&[0xFF, 0xD8, 0xFF, 0xDB, 0xFF, 0xD9], &[0xAA]).as_ref(),
            &[0xAA]
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn try_zero_decode_passthrough_splices_tables_and_handles_sparse_tiles() {
        let tile = TileCoord {
            z: 10,
            x: 200,
            y: 350,
        };
        let style = identity_rgb_style();
        let req = TileDispatch {
            tile,
            tile_size: 256,
            style: &style,
            resample: ResampleMode::Bilinear,
            format: OutputFormat::Jpeg { quality: 85 },
            unscale: false,
        };

        // 1. Non-sparse tile with JPEGTables splices tables and increments passthrough_hits
        let mut ifd = make_aligned_ifd(tile, Compression::Jpeg, 6, 256, 2, 2);
        let tables = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x11, 0x22, 0xFF, 0xD9];
        let raw_tile = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x33, 0x44, 0xFF, 0xD9];
        ifd.jpeg_tables = Some(tables.into());
        ifd.tile_offsets = vec![0, 0, 0, 0].into_boxed_slice();
        ifd.tile_byte_counts = vec![0, 0, 0, raw_tile.len() as u32].into_boxed_slice();

        let store = MemoryByteStore::new();
        store.insert("mem://spliced.tif", raw_tile);
        let cog = make_3857_cog("mem://spliced.tif", ifd.clone());
        let ctx = TilerContext::new(store, 1024 * 1024);

        let (out, receipt) = ctx
            .try_zero_decode_passthrough::<256>(&cog, &CrsModel::Epsg3857, 0, &cog.index.ifds[0], req)
            .await
            .expect("passthrough ok")
            .expect("expected Some(bytes)");
        assert_eq!(receipt, crate::dispatch::ExecutionReceipt::passthrough());
        assert_eq!(
            out.as_ref(),
            &[0xFF, 0xD8, 0xFF, 0xDB, 0x11, 0x22, 0xFF, 0xC0, 0x33, 0x44, 0xFF, 0xD9]
        );
        assert_eq!(ctx.stats.passthrough_hits.load(Ordering::Relaxed), 1);

        // 2. Sparse empty tile (byte_count == 0) with sparse_fill == None short-circuits
        let mut sparse_ifd = ifd;
        sparse_ifd.tile_byte_counts = vec![0, 0, 0, 0].into_boxed_slice();
        let mut cog_sparse = make_3857_cog("mem://sparse.tif", sparse_ifd.clone());
        cog_sparse.sparse_fill = None;
        let empty = ctx
            .try_zero_decode_passthrough::<256>(
                &cog_sparse,
                &CrsModel::Epsg3857,
                0,
                &cog_sparse.index.ifds[0],
                req,
            )
            .await
            .expect("sparse passthrough ok");
        let (_, empty_receipt) = empty.expect("expected synthesized empty");
        assert_eq!(
            empty_receipt,
            crate::dispatch::ExecutionReceipt::synthesized_empty()
        );
        assert_eq!(ctx.stats.empty_short_circuits.load(Ordering::Relaxed), 1);
        assert_eq!(ctx.stats.passthrough_hits.load(Ordering::Relaxed), 1);

        // 3. Sparse tile with sparse_fill == Some(...) falls back to standard rendering (None)
        let mut cog_fill = make_3857_cog("mem://sparse_fill.tif", sparse_ifd);
        cog_fill.sparse_fill = Some(0.0);
        let fallback = ctx
            .try_zero_decode_passthrough::<256>(
                &cog_fill,
                &CrsModel::Epsg3857,
                0,
                &cog_fill.index.ifds[0],
                req,
            )
            .await
            .expect("sparse_fill ok");
        assert!(fallback.is_none());
        assert_eq!(ctx.stats.empty_short_circuits.load(Ordering::Relaxed), 1);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn try_auto_jpeg_passthrough_enforces_opacity_and_codec_guards() {
        let tile = TileCoord {
            z: 10,
            x: 200,
            y: 350,
        };
        let style = identity_rgb_style();
        let ortho = crate::ortho::OrthoOptions::default();
        let payload = b"\xFF\xD8\xFF\xE0AUTO_JPEG_PAYLOAD\xFF\xD9".to_vec();

        let mut ifd = make_aligned_ifd(tile, Compression::Jpeg, 6, 256, 2, 2);
        ifd.tile_offsets = vec![0, 0, 0, 0].into_boxed_slice();
        ifd.tile_byte_counts = vec![0, 0, 0, payload.len() as u32].into_boxed_slice();

        let store = MemoryByteStore::new();
        store.insert("mem://auto.tif", payload.clone());
        let ctx = TilerContext::new(store, 1024 * 1024);
        let req = TileDispatch {
            tile,
            tile_size: 256,
            style: &style,
            resample: ResampleMode::Bilinear,
            format: OutputFormat::Png, // Auto passes non-JPEG; helper overrides to Jpeg
            unscale: false,
        };

        // Opaque aligned YCbCr JPEG passes through
        let cog = make_3857_cog("mem://auto.tif", ifd.clone());
        let out = ctx
            .try_auto_jpeg_passthrough(&cog, req, &ortho)
            .await
            .expect("auto ok")
            .expect("expected passthrough");
        assert_eq!(out.as_ref(), payload.as_slice());
        assert_eq!(ctx.stats.tiles_served.load(Ordering::Relaxed), 1);
        assert_eq!(ctx.stats.passthrough_hits.load(Ordering::Relaxed), 1);

        // Unsupported tile_size -> Ok(None)
        assert!(
            ctx.try_auto_jpeg_passthrough(
                &cog,
                TileDispatch {
                    tile_size: 128,
                    ..req
                },
                &ortho,
            )
            .await
            .unwrap()
            .is_none()
        );

        // nodata / nodata_f64 / color_map -> Ok(None)
        let cog_nodata = make_3857_cog_with("mem://auto.tif", ifd.clone(), |idx| {
            idx.nodata = Some(0.0);
        });
        assert!(
            ctx.try_auto_jpeg_passthrough(&cog_nodata, req, &ortho)
                .await
                .unwrap()
                .is_none()
        );

        let cog_nodata_f64 = make_3857_cog_with("mem://auto.tif", ifd.clone(), |idx| {
            idx.nodata_f64 = Some(0.0);
        });
        assert!(
            ctx.try_auto_jpeg_passthrough(&cog_nodata_f64, req, &ortho)
                .await
                .unwrap()
                .is_none()
        );

        let cog_cmap = make_3857_cog_with("mem://auto.tif", ifd.clone(), |idx| {
            idx.color_map = Some(vec![[0u8; 4]; 256]);
        });
        assert!(
            ctx.try_auto_jpeg_passthrough(&cog_cmap, req, &ortho)
                .await
                .unwrap()
                .is_none()
        );

        // Non-JPEG (WebP) -> Ok(None) under auto JPEG passthrough
        let mut webp_ifd = ifd.clone();
        webp_ifd.compression = Compression::Webp;
        let cog_webp = make_3857_cog("mem://auto.tif", webp_ifd);
        assert!(
            ctx.try_auto_jpeg_passthrough(&cog_webp, req, &ortho)
                .await
                .unwrap()
                .is_none()
        );

        // Sparse tile -> Ok(None) so Auto falls back to transparent PNG
        let mut sparse_ifd = ifd;
        sparse_ifd.tile_byte_counts = vec![0, 0, 0, 0].into_boxed_slice();
        let cog_sparse = make_3857_cog("mem://auto.tif", sparse_ifd);
        assert!(
            ctx.try_auto_jpeg_passthrough(&cog_sparse, req, &ortho)
                .await
                .unwrap()
                .is_none()
        );
    }
}
