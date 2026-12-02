//! Shared GeoTIFF / COG fixture builders for `cogzilla-server` integration tests.
#![allow(dead_code)]

use std::fs;
use std::path::Path;

/// Declarative classic little-endian TIFF / GeoTIFF builder for synthetic test fixtures.
pub struct GeoTiffBuilder {
    width: u32,
    height: u32,
    bands: u16,
    bps: u16,
    sample_format: Option<u16>,
    photometric: u16,
    compression: u16,
    predictor: Option<u16>,
    planar: u16,
    extra_samples: Option<u16>,
    nodata: Option<String>,
    gdal_metadata: Option<String>,
    colormap: Option<Vec<u16>>,
    tiled: Option<(u32, u32)>,
    scale: Option<[f64; 3]>,
    tiepoints: Vec<f64>,
    geokeys: Vec<u16>,
    rpc: Option<Vec<f64>>,
    ifd_at_tail: Option<usize>,
    blocks: Vec<Vec<u8>>,
    repeat_block_count: Option<usize>,
}

impl GeoTiffBuilder {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            bands: 1,
            bps: 8,
            sample_format: None,
            photometric: 1,
            compression: 1,
            predictor: None,
            planar: 1,
            extra_samples: None,
            nodata: None,
            gdal_metadata: None,
            colormap: None,
            tiled: None,
            scale: None,
            tiepoints: Vec::new(),
            geokeys: Vec::new(),
            rpc: None,
            ifd_at_tail: None,
            blocks: Vec::new(),
            repeat_block_count: None,
        }
    }

    pub fn bands(mut self, n: u16) -> Self { self.bands = n; self }
    pub fn bps(mut self, b: u16) -> Self { self.bps = b; self }
    pub fn sample_format(mut self, sf: u16) -> Self { self.sample_format = Some(sf); self }
    pub fn photometric(mut self, p: u16) -> Self { self.photometric = p; self }
    pub fn compression(mut self, c: u16) -> Self { self.compression = c; self }
    pub fn predictor(mut self, p: u16) -> Self { self.predictor = Some(p); self }
    pub fn planar(mut self, p: u16) -> Self { self.planar = p; self }
    pub fn extra_samples(mut self, e: u16) -> Self { self.extra_samples = Some(e); self }
    pub fn nodata(mut self, s: impl Into<String>) -> Self { self.nodata = Some(s.into()); self }
    pub fn gdal_metadata(mut self, s: impl Into<String>) -> Self { self.gdal_metadata = Some(s.into()); self }
    pub fn colormap(mut self, cm: Vec<u16>) -> Self { self.photometric = 3; self.colormap = Some(cm); self }
    pub fn tiled(mut self, tw: u32, th: u32) -> Self { self.tiled = Some((tw, th)); self }
    pub fn ifd_at_tail(mut self, min_pad: usize) -> Self { self.ifd_at_tail = Some(min_pad); self }
    pub fn rpc(mut self, coeffs: Vec<f64>) -> Self { self.rpc = Some(coeffs); self }

    pub fn geo_4326(self, origin_lon: f64, origin_lat: f64, pixel_deg: f64) -> Self {
        self.geo_4326_xy(origin_lon, origin_lat, pixel_deg, pixel_deg)
    }

    pub fn geo_4326_xy(mut self, origin_lon: f64, origin_lat: f64, sx: f64, sy: f64) -> Self {
        self.scale = Some([sx, sy, 0.0]);
        self.tiepoints = vec![0.0, 0.0, 0.0, origin_lon, origin_lat, 0.0];
        self.geokeys = epsg_geokeys(4326).to_vec();
        self
    }

    pub fn geo_bbox(mut self, epsg: u16, bbox: [f64; 4]) -> Self {
        let sx = (bbox[2] - bbox[0]) / f64::from(self.width);
        let sy = (bbox[3] - bbox[1]) / f64::from(self.height);
        self.scale = Some([sx, sy, 0.0]);
        self.tiepoints = vec![0.0, 0.0, 0.0, bbox[0], bbox[3], 0.0];
        self.geokeys = epsg_geokeys(epsg).to_vec();
        self
    }

    pub fn geo_4326_bbox(self, bbox: [f64; 4]) -> Self {
        self.geo_bbox(4326, bbox)
    }

    pub fn geo_projected(mut self, epsg: u16, origin_x: f64, origin_y: f64, pixel_size: f64) -> Self {
        self.scale = Some([pixel_size, pixel_size, 0.0]);
        self.tiepoints = vec![0.0, 0.0, 0.0, origin_x, origin_y, 0.0];
        self.geokeys = vec![1, 1, 0, 2, 1024, 0, 1, 1, 3072, 0, 1, epsg];
        self
    }

    pub fn gcps_4326(mut self, gcps: &[[f64; 6]]) -> Self {
        self.scale = None;
        self.tiepoints = gcps.iter().flat_map(|g| g.iter().copied()).collect();
        self.geokeys = vec![1, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4326];
        self
    }

    pub fn pixels_bytes(mut self, bytes: Vec<u8>) -> Self { self.blocks = vec![bytes]; self }
    pub fn pixels_u8(self, px: &[u8]) -> Self { self.pixels_bytes(px.to_vec()) }
    pub fn pixels_u16(self, px: &[u16]) -> Self {
        self.bps(16).pixels_bytes(px.iter().flat_map(|v| v.to_le_bytes()).collect())
    }
    pub fn pixels_i32(self, px: &[i32]) -> Self {
        self.bps(32).sample_format(2).pixels_bytes(px.iter().flat_map(|v| v.to_le_bytes()).collect())
    }
    pub fn pixels_f32(self, px: &[f32]) -> Self {
        self.bps(32).sample_format(3).pixels_bytes(px.iter().flat_map(|v| v.to_le_bytes()).collect())
    }
    pub fn pixels_f64(self, px: &[f64]) -> Self {
        self.bps(64).sample_format(3).pixels_bytes(px.iter().flat_map(|v| v.to_le_bytes()).collect())
    }
    pub fn tiles_bytes(mut self, tiles: Vec<Vec<u8>>) -> Self { self.blocks = tiles; self }
    pub fn repeated_tile(mut self, tile: Vec<u8>, count: usize) -> Self {
        self.blocks = vec![tile];
        self.repeat_block_count = Some(count);
        self
    }

    pub fn build(self) -> Vec<u8> {
        // Each tag is (tag_id, tiff_type, count, raw_value_bytes).
        let mut tags: Vec<(u16, u16, u32, Vec<u8>)> = Vec::new();
        let u32_tag = |v: u32| v.to_le_bytes().to_vec();
        let u16_tag = |v: u16| v.to_le_bytes().to_vec();
        let u16_rep = |v: u16, n: u16| (0..n).flat_map(|_| v.to_le_bytes()).collect::<Vec<_>>();
        let f64_vec = |vs: &[f64]| vs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let u16_vec = |vs: &[u16]| vs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();

        tags.push((256, 4, 1, u32_tag(self.width)));
        tags.push((257, 4, 1, u32_tag(self.height)));
        tags.push((258, 3, u32::from(self.bands), u16_rep(self.bps, self.bands)));
        tags.push((259, 3, 1, u16_tag(self.compression)));
        tags.push((262, 3, 1, u16_tag(self.photometric)));
        tags.push((277, 3, 1, u16_tag(self.bands)));
        tags.push((284, 3, 1, u16_tag(self.planar)));
        if let Some(es) = self.extra_samples {
            tags.push((338, 3, 1, u16_tag(es)));
        }
        if let Some(sf) = self.sample_format {
            tags.push((339, 3, u32::from(self.bands), u16_rep(sf, self.bands)));
        }
        if let Some(sc) = self.scale {
            tags.push((33550, 12, 3, f64_vec(&sc)));
        }
        if !self.tiepoints.is_empty() {
            tags.push((33922, 12, self.tiepoints.len() as u32, f64_vec(&self.tiepoints)));
        }
        if !self.geokeys.is_empty() {
            tags.push((34735, 3, self.geokeys.len() as u32, u16_vec(&self.geokeys)));
        }
        if let Some(p) = self.predictor {
            tags.push((317, 3, 1, u16_tag(p)));
        }
        if let Some(cm) = self.colormap {
            tags.push((320, 3, cm.len() as u32, u16_vec(&cm)));
        }
        if let Some(gm) = self.gdal_metadata {
            let mut b = gm.into_bytes();
            b.push(0);
            tags.push((42112, 2, b.len() as u32, b));
        }
        if let Some(nd) = self.nodata {
            let mut b = nd.into_bytes();
            b.push(0);
            tags.push((42113, 2, b.len() as u32, b));
        }
        if let Some(rpc) = self.rpc {
            tags.push((50844, 12, rpc.len() as u32, f64_vec(&rpc)));
        }

        // Placeholder entries for block offsets & byte counts (patched once block offsets are known).
        assert!(!self.blocks.is_empty(), "GeoTiffBuilder requires at least one pixel block");
        let nblocks = self.repeat_block_count.unwrap_or(self.blocks.len()) as u32;
        assert!(nblocks >= 1, "GeoTiffBuilder requires at least one pixel block");
        let (off_tag, cnt_tag) = if let Some((tw, th)) = self.tiled {
            tags.push((322, 4, 1, u32_tag(tw)));
            tags.push((323, 4, 1, u32_tag(th)));
            (324u16, 325u16)
        } else {
            tags.push((278, 4, 1, u32_tag(self.height)));
            (273u16, 279u16)
        };
        let counts_bytes: Vec<u8> = if let Some(n) = self.repeat_block_count {
            let c = (self.blocks[0].len() as u32).to_le_bytes();
            (0..n).flat_map(|_| c).collect()
        } else {
            self.blocks.iter().flat_map(|b| (b.len() as u32).to_le_bytes()).collect()
        };
        tags.push((off_tag, 4, nblocks, vec![0u8; (nblocks as usize) * 4]));
        tags.push((cnt_tag, 4, nblocks, counts_bytes));
        tags.sort_by_key(|t| t.0);

        let ifd_size = 2 + tags.len() * 12 + 4;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());

        let write_ifd_and_ool = |buf: &mut Vec<u8>, ifd_pos: usize, tags: &[(u16, u16, u32, Vec<u8>)]| {
            let mut ifd = Vec::with_capacity(ifd_size);
            ifd.extend_from_slice(&(tags.len() as u16).to_le_bytes());
            for (tag, ty, count, raw) in tags {
                ifd.extend_from_slice(&tag.to_le_bytes());
                ifd.extend_from_slice(&ty.to_le_bytes());
                ifd.extend_from_slice(&count.to_le_bytes());
                if raw.len() <= 4 {
                    let mut val = [0u8; 4];
                    val[..raw.len()].copy_from_slice(raw);
                    ifd.extend_from_slice(&val);
                } else {
                    let off = buf.len() as u32;
                    buf.extend_from_slice(raw);
                    ifd.extend_from_slice(&off.to_le_bytes());
                }
            }
            ifd.extend_from_slice(&0u32.to_le_bytes());
            buf[ifd_pos..ifd_pos + ifd_size].copy_from_slice(&ifd);
        };

        if let Some(min_pad) = self.ifd_at_tail {
            let mut block_offs = Vec::with_capacity(self.blocks.len());
            for blk in &self.blocks {
                block_offs.push(buf.len() as u32);
                buf.extend_from_slice(blk);
            }
            if buf.len() < min_pad {
                buf.resize(min_pad, 0);
            }
            let offs_bytes: Vec<u8> = block_offs.iter().flat_map(|o| o.to_le_bytes()).collect();
            tags.iter_mut().find(|t| t.0 == off_tag).unwrap().3 = offs_bytes;
            let ifd_pos = buf.len();
            buf[4..8].copy_from_slice(&(ifd_pos as u32).to_le_bytes());
            buf.resize(ifd_pos + ifd_size, 0);
            write_ifd_and_ool(&mut buf, ifd_pos, &tags);
        } else {
            let ifd_pos = 8usize;
            buf[4..8].copy_from_slice(&(ifd_pos as u32).to_le_bytes());
            buf.resize(ifd_pos + ifd_size, 0);
            // Reserve OOL space first by computing total OOL size so block offsets are exact.
            let ool_size: usize = tags.iter().map(|(_, _, _, r)| if r.len() > 4 { r.len() } else { 0 }).sum();
            let mut cur_block_off = (ifd_pos + ifd_size + ool_size) as u32;
            let mut offs_bytes = Vec::with_capacity((nblocks as usize) * 4);
            if let Some(n) = self.repeat_block_count {
                for _ in 0..n {
                    offs_bytes.extend_from_slice(&cur_block_off.to_le_bytes());
                }
            } else {
                for blk in &self.blocks {
                    offs_bytes.extend_from_slice(&cur_block_off.to_le_bytes());
                    cur_block_off += blk.len() as u32;
                }
            }
            tags.iter_mut().find(|t| t.0 == off_tag).unwrap().3 = offs_bytes;
            write_ifd_and_ool(&mut buf, ifd_pos, &tags);
            for blk in &self.blocks {
                buf.extend_from_slice(blk);
            }
        }
        buf
    }

    pub fn write(self, path: &Path) {
        fs::write(path, self.build()).unwrap();
    }
}

fn push_tiff_tag(buf: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32) {
    buf.extend_from_slice(&tag.to_le_bytes());
    buf.extend_from_slice(&ty.to_le_bytes());
    buf.extend_from_slice(&count.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn epsg_geokeys(epsg: u16) -> [u16; 16] {
    if epsg == 4326 {
        [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326]
    } else {
        [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg]
    }
}

/// Parameters for [`write_stripped_geotiff`].
#[derive(Debug, Clone, Copy)]
pub struct StrippedGeoTiffSpec {
    pub width: u32,
    pub height: u32,
    pub bbox: [f64; 4],
    pub epsg: u16,
    pub bits_per_sample: u16,
    pub sample_format: u16,
}

/// Write an uncompressed single-strip Classic GeoTIFF (1 band, any EPSG, arbitrary dtype bytes).
pub fn write_stripped_geotiff(path: &Path, spec: &StrippedGeoTiffSpec, pixels: &[u8]) {
    let StrippedGeoTiffSpec {
        width,
        height,
        bbox,
        epsg,
        bits_per_sample,
        sample_format,
    } = *spec;
    GeoTiffBuilder::new(width, height)
        .bps(bits_per_sample)
        .sample_format(sample_format)
        .geo_bbox(epsg, bbox)
        .pixels_bytes(pixels.to_vec())
        .write(path);
}

/// Write an uncompressed single-strip Float32 Classic GeoTIFF covering `bbox` in `epsg`.
pub fn write_stripped_f32_geotiff(
    path: &Path,
    width: u32,
    height: u32,
    bbox: [f64; 4],
    epsg: u16,
    pixels: &[f32],
) {
    assert_eq!(pixels.len(), (width as usize) * (height as usize));
    GeoTiffBuilder::new(width, height)
        .geo_bbox(epsg, bbox)
        .pixels_f32(pixels)
        .write(path);
}

/// Grid geometry for [`write_f32_projected_geotiff`].
#[derive(Debug, Clone, Copy)]
pub struct ProjectedGrid {
    pub width: u32,
    pub height: u32,
    pub epsg: u16,
    pub origin_x: f64,
    pub origin_y: f64,
    pub pixel_size: f64,
}

/// Write an uncompressed single-strip Float32 projected GeoTIFF with origin and square pixel size.
pub fn write_f32_projected_geotiff(path: &Path, grid: &ProjectedGrid, pixels: &[f32]) {
    let ProjectedGrid {
        width,
        height,
        epsg,
        origin_x,
        origin_y,
        pixel_size,
    } = *grid;
    GeoTiffBuilder::new(width, height)
        .geo_projected(epsg, origin_x, origin_y, pixel_size)
        .pixels_f32(pixels)
        .write(path);
}

/// Geographic EPSG:4326 raster grid geometry shared by COG and Zarr test writers.
#[derive(Debug, Clone, Copy)]
pub struct Grid4326 {
    pub width: u32,
    pub height: u32,
    pub origin_lon: f64,
    pub origin_lat: f64,
    pub px_w: f64,
    pub px_h: f64,
}

/// Write an uncompressed tiled Float32 EPSG:4326 GeoTIFF with optional constant-value overview IFD.
pub fn write_tiled_f32_cog(
    path: &Path,
    grid: Grid4326,
    tile_size: (u32, u32),
    val_at: impl Fn(u32, u32) -> f32,
    ovr: Option<(u32, u32, f32)>,
) {
    let Grid4326 {
        width,
        height,
        origin_lon,
        origin_lat,
        px_w,
        px_h,
    } = grid;
    let (tile_w, tile_h) = tile_size;
    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());

    let append_ifd = |out: &mut Vec<u8>,
                      w: u32,
                      h: u32,
                      tw: u32,
                      th: u32,
                      sx: f64,
                      sy: f64,
                      is_ovr: bool,
                      fill_fn: &dyn Fn(u32, u32) -> f32,
                      patch_pos: Option<usize>| {
        if let Some(pos) = patch_pos {
            let cur = out.len() as u32;
            out[pos..pos + 4].copy_from_slice(&cur.to_le_bytes());
        }
        let ntx = w.div_ceil(tw);
        let nty = h.div_ceil(th);
        let num_tiles = (ntx * nty) as usize;
        let tile_bytes = (tw * th * 4) as usize;
        let ifd_start = out.len() as u32;
        let num_tags: u16 = if is_ovr { 13 } else { 15 };
        let extra_start = ifd_start + 2 + u32::from(num_tags) * 12 + 4;
        let offsets_off = extra_start;
        let counts_off = offsets_off + (num_tiles as u32) * 4;
        let (scale_off, tie_off, geokey_off, data_start) = if is_ovr {
            (0u32, 0u32, 0u32, counts_off + (num_tiles as u32) * 4)
        } else {
            let s = counts_off + (num_tiles as u32) * 4;
            let t = s + 24;
            let g = t + 48;
            (s, t, g, g + 32)
        };

        out.extend_from_slice(&num_tags.to_le_bytes());
        if is_ovr {
            push_tiff_tag(out, 254, 4, 1, 1);
        }
        push_tiff_tag(out, 256, 4, 1, w);
        push_tiff_tag(out, 257, 4, 1, h);
        push_tiff_tag(out, 258, 3, 1, 32);
        push_tiff_tag(out, 259, 3, 1, 1);
        push_tiff_tag(out, 262, 3, 1, 1);
        push_tiff_tag(out, 277, 3, 1, 1);
        push_tiff_tag(out, 284, 3, 1, 1);
        push_tiff_tag(out, 322, 4, 1, tw);
        push_tiff_tag(out, 323, 4, 1, th);
        push_tiff_tag(out, 324, 4, num_tiles as u32, if num_tiles == 1 { data_start } else { offsets_off });
        push_tiff_tag(out, 325, 4, num_tiles as u32, if num_tiles == 1 { tile_bytes as u32 } else { counts_off });
        push_tiff_tag(out, 339, 3, 1, 3);
        if !is_ovr {
            push_tiff_tag(out, 33550, 12, 3, scale_off);
            push_tiff_tag(out, 33922, 12, 6, tie_off);
            push_tiff_tag(out, 34735, 3, 16, geokey_off);
        }
        let next_ifd_pos = out.len();
        out.extend_from_slice(&0u32.to_le_bytes());

        let mut cur_off = data_start;
        let mut tile_offsets = Vec::with_capacity(num_tiles);
        let mut tile_counts = Vec::with_capacity(num_tiles);
        let mut payloads = Vec::with_capacity(num_tiles * tile_bytes);
        for ty in 0..nty {
            for tx in 0..ntx {
                tile_offsets.push(cur_off);
                tile_counts.push(tile_bytes as u32);
                cur_off += tile_bytes as u32;
                for py in 0..th {
                    for px in 0..tw {
                        let gx = tx * tw + px;
                        let gy = ty * th + py;
                        let v = if gx < w && gy < h { fill_fn(gx, gy) } else { f32::NAN };
                        payloads.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        for o in tile_offsets {
            out.extend_from_slice(&o.to_le_bytes());
        }
        for c in tile_counts {
            out.extend_from_slice(&c.to_le_bytes());
        }
        if !is_ovr {
            for v in [sx, sy, 0.0_f64] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in [0.0, 0.0, 0.0, origin_lon, origin_lat, 0.0_f64] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for g in epsg_geokeys(4326) {
                out.extend_from_slice(&g.to_le_bytes());
            }
        }
        out.extend_from_slice(&payloads);
        next_ifd_pos
    };

    let next_patch = append_ifd(
        &mut out, width, height, tile_w, tile_h, px_w, px_h, false, &val_at, None,
    );
    if let Some((ow, oh, ovr_val)) = ovr {
        let _ = append_ifd(
            &mut out,
            ow,
            oh,
            (ow / 2).clamp(16, tile_w),
            (oh / 2).clamp(16, tile_h),
            px_w * (width as f64 / ow as f64),
            px_h * (height as f64 / oh as f64),
            true,
            &|_, _| ovr_val,
            Some(next_patch),
        );
    }
    fs::write(path, out).unwrap();
}

/// Write a tiled Float32 EPSG:4326 GeoTIFF sampled at pixel centers `(lon, lat)`.
pub fn write_f32_cog_4326(
    path: &Path,
    grid: Grid4326,
    val_at_center: impl Fn(f64, f64) -> f32,
) {
    write_tiled_f32_cog(
        path,
        grid,
        (64.min(grid.width), 64.min(grid.height)),
        |gx, gy| {
            val_at_center(
                grid.origin_lon + (gx as f64 + 0.5) * grid.px_w,
                grid.origin_lat - (gy as f64 + 0.5) * grid.px_h,
            )
        },
        None,
    );
}
