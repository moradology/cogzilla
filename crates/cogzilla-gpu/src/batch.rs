use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::colormap::{GpuColormapMode, GpuPixelOutput};
use crate::context::{GpuContext, GpuError, GpuHealth};
use crate::resample::GpuSlab;
use crate::wgpu_util::{IdleShrinkTracker, create_buffer_checked};

const MAX_RETAINED_COORD_CAP: usize = 256 * 64;
const MAX_RETAINED_OUT_WORDS: usize = 64 * 256 * 64;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BatchParams {
    src_w: u32,
    src_h: u32,
    src_stride: u32,
    tile_w: u32,
    tile_h: u32,
    batch_size: u32,
    mode: u32,
    scale_x: f32,
    rescale_min: f32,
    inv_range_255: f32,
    _pad0: u32,
    scale_y: f32,
}

/// A single tile's separable 1D `(u_coords, v_coords)` inside a micro-batch.
#[derive(Debug, Clone, Copy)]
pub struct TileCoordSlice<'a> {
    pub u_coords: &'a [f32],
    pub v_coords: &'a [f32],
}

/// Colormap, rescale, LUT, and pixel-format options for [`GpuTileBatcher::render_batch`].
#[derive(Debug, Clone, Copy)]
pub struct BatchRenderOptions<'a> {
    pub mode: GpuColormapMode,
    pub rescale_min: f32,
    pub rescale_max: f32,
    pub lut_rgba_u32: &'a [u32; 256],
    pub output: GpuPixelOutput,
}

/// Micro-batched 3D (`dispatch_workgroups(wg_x, wg_y, K)`) tile renderer.
///
/// Renders `K` tiles in a single command buffer + single readback, amortizing the synchronous
/// Metal (1.5 ms) / Vulkan (50–240 µs) submission floor across the entire batch.
///
/// Note: Intentionally kept at depth 1 (see the deferred PR 2 multi-slot ring-scheduler note
/// on `crate::wgpu_util::GpuCompletionPoller` before adding pipelined batch slots).
pub struct GpuTileBatcher {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    health: Arc<GpuHealth>,
    poller: Arc<crate::wgpu_util::GpuCompletionPoller>,
    bind_group_layout: wgpu::BindGroupLayout,
    rgba8_pipeline: wgpu::ComputePipeline,
    indexed_pipeline: wgpu::ComputePipeline,
    params_buf: wgpu::Buffer,
    lut_buf: wgpu::Buffer,
    u_buf: wgpu::Buffer,
    u_cap: usize,
    v_buf: wgpu::Buffer,
    v_cap: usize,
    out_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    out_words_cap: usize,
    u_scratch: Vec<f32>,
    v_scratch: Vec<f32>,
    shrink_tracker: IdleShrinkTracker,
}

impl std::fmt::Debug for GpuTileBatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuTileBatcher")
            .field("u_cap", &self.u_cap)
            .field("v_cap", &self.v_cap)
            .field("out_words_cap", &self.out_words_cap)
            .finish_non_exhaustive()
    }
}

impl GpuTileBatcher {
    pub fn new(ctx: &GpuContext) -> Self {
        let device = Arc::clone(&ctx.device);
        let queue = Arc::clone(&ctx.queue);
        let health = ctx.health_handle();
        let poller = ctx.poller();

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cogzilla-batch-tile-wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::BATCH_TILE_WGSL.into()),
        });

        use crate::wgpu_util::{bgl_storage_ro, bgl_storage_rw, bgl_uniform};
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cogzilla-batch-bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage_ro(1),
                bgl_storage_ro(2),
                bgl_storage_ro(3),
                bgl_storage_ro(4),
                bgl_storage_rw(5),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cogzilla-batch-pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let rgba8_pipeline = crate::wgpu_util::create_compute_pipeline(
            &device,
            "cogzilla-batch-rgba8",
            &pipeline_layout,
            &shader,
            "batch_colormap_rgba8",
        );
        let indexed_pipeline = crate::wgpu_util::create_compute_pipeline(
            &device,
            "cogzilla-batch-indexed-u8",
            &pipeline_layout,
            &shader,
            "batch_colormap_indexed_u8",
        );

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-batch-params"),
            size: std::mem::size_of::<BatchParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let lut_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-batch-lut"),
            size: (256 * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let init_coord_cap = MAX_RETAINED_COORD_CAP;
        let u_buf = Self::alloc_coord_buf(&device, "cogzilla-batch-u", init_coord_cap);
        let v_buf = Self::alloc_coord_buf(&device, "cogzilla-batch-v", init_coord_cap);

        let init_words = MAX_RETAINED_OUT_WORDS; // 64 tiles of 256x256 IndexedU8 = 4 MiB
        let (out_buf, staging_buf) = Self::alloc_out_pair(&device, init_words);

        Self {
            device,
            queue,
            health,
            poller,
            bind_group_layout,
            rgba8_pipeline,
            indexed_pipeline,
            params_buf,
            lut_buf,
            u_buf,
            u_cap: init_coord_cap,
            v_buf,
            v_cap: init_coord_cap,
            out_buf,
            staging_buf,
            out_words_cap: init_words,
            u_scratch: Vec::with_capacity(init_coord_cap),
            v_scratch: Vec::with_capacity(init_coord_cap),
            shrink_tracker: IdleShrinkTracker::new(),
        }
    }

    fn alloc_coord_buf(device: &wgpu::Device, label: &str, elems: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (elems.max(1) * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn alloc_out_pair(device: &wgpu::Device, words: usize) -> (wgpu::Buffer, wgpu::Buffer) {
        let byte_size = (words.max(1) * std::mem::size_of::<u32>()) as u64;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-batch-out"),
            size: byte_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-batch-staging"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        (out_buf, staging_buf)
    }

    fn ensure_capacities(
        &mut self,
        u_elems: usize,
        v_elems: usize,
        out_words: usize,
    ) -> Result<(), GpuError> {
        if u_elems > self.u_cap {
            let next_cap = u_elems.next_power_of_two();
            self.u_buf = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-batch-u"),
                    size: (next_cap.max(1) * std::mem::size_of::<f32>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )?;
            self.u_cap = next_cap;
        }
        if v_elems > self.v_cap {
            let next_cap = v_elems.next_power_of_two();
            self.v_buf = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-batch-v"),
                    size: (next_cap.max(1) * std::mem::size_of::<f32>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )?;
            self.v_cap = next_cap;
        }
        if out_words > self.out_words_cap {
            let byte_size = (out_words.max(1) * std::mem::size_of::<u32>()) as u64;
            let out_buf = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-batch-out"),
                    size: byte_size,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                },
            )?;
            let staging_buf = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-batch-staging"),
                    size: byte_size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )?;
            self.out_buf = out_buf;
            self.staging_buf = staging_buf;
            self.out_words_cap = out_words;
        }
        Ok(())
    }

    /// Render a micro-batch of `tiles.len()` uniform-sized tiles from a GPU-resident `GpuSlab`
    /// in a single 3D compute dispatch and single readback.
    ///
    /// Returns a contiguous byte buffer containing `tiles.len()` back-to-back tile images:
    /// - `Rgba8`: `tile_w * tile_h * 4` bytes per tile
    /// - `IndexedU8`: `tile_w * tile_h` bytes per tile (requires `tile_w % 4 == 0` for zero-unpack)
    pub fn render_batch(
        &mut self,
        slab: &GpuSlab,
        tiles: &[TileCoordSlice<'_>],
        opts: BatchRenderOptions<'_>,
    ) -> Result<Vec<u8>, GpuError> {
        let BatchRenderOptions {
            mode,
            rescale_min,
            rescale_max,
            lut_rgba_u32,
            output,
        } = opts;
        self.health.check()?;
        let batch_size = tiles.len();
        if batch_size == 0 {
            return Ok(Vec::new());
        }
        let tile_w = tiles[0].u_coords.len();
        let tile_h = tiles[0].v_coords.len();
        if tile_w == 0 || tile_h == 0 {
            return Err(GpuError::InvalidDimensions(
                "tile dimensions must be > 0".into(),
            ));
        }
        for (i, t) in tiles.iter().enumerate() {
            if t.u_coords.len() != tile_w || t.v_coords.len() != tile_h {
                return Err(GpuError::InvalidDimensions(format!(
                    "batch tile {i} has mismatched dims {}x{} (expected {tile_w}x{tile_h})",
                    t.u_coords.len(),
                    t.v_coords.len()
                )));
            }
        }

        let (scale_x, scale_y) = if matches!(mode, GpuColormapMode::Nearest) {
            (1.0, 1.0)
        } else {
            let (mut sx, mut sy) = (1.0f32, 1.0f32);
            for t in tiles {
                let (dx, dy) = crate::coalesce::separable_coord_scale(t.u_coords, t.v_coords);
                let tx = crate::coalesce::snap_widened_scale(dx);
                let ty = crate::coalesce::snap_widened_scale(dy);
                if tx > crate::coalesce::MAX_GPU_WIDENED_SCALE
                    || ty > crate::coalesce::MAX_GPU_WIDENED_SCALE
                {
                    return Err(GpuError::Unsupported(format!(
                        "widened downsampling scale ({tx}x{ty}) exceeds GPU shader limit ({}x)",
                        crate::coalesce::MAX_GPU_WIDENED_SCALE
                    )));
                }
                sx = sx.max(tx);
                sy = sy.max(ty);
            }
            (sx, sy)
        };

        let words_per_row = match output {
            GpuPixelOutput::Rgba8 => tile_w,
            GpuPixelOutput::IndexedU8 => tile_w.div_ceil(4),
        };
        let tile_words = words_per_row * tile_h;
        let total_words = tile_words * batch_size;

        let u_total = tile_w * batch_size;
        let v_total = tile_h * batch_size;
        self.ensure_capacities(u_total, v_total, total_words)?;

        self.u_scratch.clear();
        self.v_scratch.clear();
        for t in tiles {
            self.u_scratch.extend_from_slice(t.u_coords);
            self.v_scratch.extend_from_slice(t.v_coords);
        }

        let inv_range_255 = 255.0 / crate::wgpu_util::safe_range(rescale_min, rescale_max);
        let params = BatchParams {
            src_w: slab.width,
            src_h: slab.height,
            src_stride: slab.stride,
            tile_w: tile_w as u32,
            tile_h: tile_h as u32,
            batch_size: batch_size as u32,
            mode: mode.as_u32(),
            scale_x,
            rescale_min,
            inv_range_255,
            _pad0: 0,
            scale_y,
        };

        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        self.queue
            .write_buffer(&self.u_buf, 0, bytemuck::cast_slice(&self.u_scratch));
        self.queue
            .write_buffer(&self.v_buf, 0, bytemuck::cast_slice(&self.v_scratch));
        if output == GpuPixelOutput::Rgba8 {
            self.queue
                .write_buffer(&self.lut_buf, 0, bytemuck::cast_slice(lut_rgba_u32));
        }

        let bind_group = crate::wgpu_util::create_bind_group_buffers(
            &self.device,
            "cogzilla-batch-bg",
            &self.bind_group_layout,
            [
                &self.params_buf,
                &slab.buffer,
                &self.u_buf,
                &self.v_buf,
                &self.lut_buf,
                &self.out_buf,
            ],
        );

        let (pipeline, wg_x, wg_y) = match output {
            GpuPixelOutput::Rgba8 => (
                &self.rgba8_pipeline,
                (tile_w as u32).div_ceil(16),
                (tile_h as u32).div_ceil(16),
            ),
            GpuPixelOutput::IndexedU8 => (
                &self.indexed_pipeline,
                (words_per_row as u32).div_ceil(16),
                (tile_h as u32).div_ceil(16),
            ),
        };

        let out_bytes = (total_words * std::mem::size_of::<u32>()) as u64;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cogzilla-batch-enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cogzilla-batch-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, batch_size as u32);
        }
        encoder.copy_buffer_to_buffer(&self.out_buf, 0, &self.staging_buf, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));

        let res = crate::wgpu_util::readback_staging_sync(
            &self.poller,
            &mut self.staging_buf,
            out_bytes,
            |mapped| match output {
                GpuPixelOutput::Rgba8 => mapped.to_vec(),
                GpuPixelOutput::IndexedU8 => {
                    if tile_w.is_multiple_of(4) {
                        mapped.to_vec()
                    } else {
                        let row_bytes = words_per_row * 4;
                        let tile_stride = row_bytes * tile_h;
                        let mut out = Vec::with_capacity(batch_size * tile_w * tile_h);
                        for t in 0..batch_size {
                            for py in 0..tile_h {
                                let start = t * tile_stride + py * row_bytes;
                                out.extend_from_slice(&mapped[start..start + tile_w]);
                            }
                        }
                        out
                    }
                }
            },
        );
        if res.is_ok() {
            let used_oversized = u_total > MAX_RETAINED_COORD_CAP
                || v_total > MAX_RETAINED_COORD_CAP
                || total_words > MAX_RETAINED_OUT_WORDS;
            self.maybe_shrink_oversized(used_oversized);
        }
        res
    }

    fn maybe_shrink_oversized(&mut self, used_oversized: bool) {
        let is_oversized = self.u_cap > MAX_RETAINED_COORD_CAP
            || self.v_cap > MAX_RETAINED_COORD_CAP
            || self.out_words_cap > MAX_RETAINED_OUT_WORDS;
        if !self
            .shrink_tracker
            .record_completion(is_oversized, used_oversized)
        {
            return;
        }
        if self.u_cap > MAX_RETAINED_COORD_CAP
            && let Ok(buf) = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-batch-u"),
                    size: (MAX_RETAINED_COORD_CAP * std::mem::size_of::<f32>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        {
            self.u_buf = buf;
            self.u_cap = MAX_RETAINED_COORD_CAP;
        }
        if self.v_cap > MAX_RETAINED_COORD_CAP
            && let Ok(buf) = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-batch-v"),
                    size: (MAX_RETAINED_COORD_CAP * std::mem::size_of::<f32>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        {
            self.v_buf = buf;
            self.v_cap = MAX_RETAINED_COORD_CAP;
        }
        if self.out_words_cap > MAX_RETAINED_OUT_WORDS {
            let bytes = (MAX_RETAINED_OUT_WORDS * std::mem::size_of::<u32>()) as u64;
            if let Ok(o) = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-batch-out"),
                    size: bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                },
            ) && let Ok(s) = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-batch-staging"),
                    size: bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            ) {
                self.out_buf = o;
                self.staging_buf = s;
                self.out_words_cap = MAX_RETAINED_OUT_WORDS;
            }
        }
    }
}

#[cfg(test)]
crate::layout_reflection_tests::private_layout_tests!(batch);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colormap::pack_rgb_lut;
    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
    use cogzilla_kernel::{BandSource, ColormapName, sample_cubic};

    #[test]
    fn batched_16_tiles_match_cpu_exact() {
        let Some(ctx) = crate::context::test_gpu_context("batched_16_tiles_match_cpu_exact") else {
            return;
        };
        let mut batcher = GpuTileBatcher::new(&ctx);

        let src_w = 1024u32;
        let src_h = 1024u32;
        let mut src = vec![0.0f32; (src_w * src_h) as usize];
        for y in 0..src_h {
            for x in 0..src_w {
                let idx = (y * src_w + x) as usize;
                if (300..340).contains(&x) && (250..290).contains(&y) {
                    src[idx] = f32::NAN;
                } else {
                    src[idx] = 1000.0 + 500.0 * (x as f32 * 0.015).sin() * (y as f32 * 0.019).cos();
                }
            }
        }

        let mut slab_cpu = AlignedF32Slab::new_uninit((src_w * src_h) as usize);
        slab_cpu.as_mut_slice().copy_from_slice(&src);
        let band = DecodedBand {
            data: BandData::F32(slab_cpu),
            width: src_w,
            height: src_h,
            stats: BlockStats {
                all_nodata: false,
                no_nodata: false,
                min: 400.0,
                max: 1600.0,
            },
        };
        let blocks = [Some(&band)];
        let bs = BandSource::new(src_w, src_h, src_w, src_h, 0, 0, 1, 1, &blocks);
        let gpu_slab = GpuSlab::upload(&ctx.device, &src, src_w, src_h, src_w).unwrap();

        let tile_n = 256usize;
        let mut u_vecs = Vec::with_capacity(16);
        let mut v_vecs = Vec::with_capacity(16);
        for ty in 0..4 {
            for tx in 0..4 {
                let u0 = tx as f32 * 240.0 + 16.0;
                let v0 = ty as f32 * 240.0 + 16.0;
                u_vecs.push((0..tile_n).map(|i| u0 + i as f32 * 0.93).collect::<Vec<f32>>());
                v_vecs.push((0..tile_n).map(|i| v0 + i as f32 * 0.93).collect::<Vec<f32>>());
            }
        }
        let slices: Vec<TileCoordSlice<'_>> = u_vecs
            .iter()
            .zip(v_vecs.iter())
            .map(|(u, v)| TileCoordSlice {
                u_coords: u,
                v_coords: v,
            })
            .collect();

        let lut = ColormapName::Viridis.lut();
        let lut_u32 = pack_rgb_lut(&lut.rgb);
        let rmin = 500.0f32;
        let rmax = 1500.0f32;
        let inv254 = 254.0 / (rmax - rmin);

        let batch_out = batcher
            .render_batch(
                &gpu_slab,
                &slices,
                BatchRenderOptions {
                    mode: GpuColormapMode::Cubic,
                    rescale_min: rmin,
                    rescale_max: rmax,
                    lut_rgba_u32: &lut_u32,
                    output: GpuPixelOutput::IndexedU8,
                },
            )
            .unwrap();
        assert_eq!(batch_out.len(), 16 * tile_n * tile_n);

        let mut mask_err = 0usize;
        let mut max_diff = 0i32;
        for t in 0..16 {
            let tile_bytes = &batch_out[t * tile_n * tile_n..(t + 1) * tile_n * tile_n];
            for (py, &v) in v_vecs[t].iter().enumerate() {
                for (px, &u) in u_vecs[t].iter().enumerate() {
                    let val = sample_cubic(&bs, u, v);
                    let g = tile_bytes[py * tile_n + px];
                    if !val.is_finite() {
                        if g != 0 {
                            mask_err += 1;
                        }
                    } else if g == 0 {
                        mask_err += 1;
                    } else {
                        let c = 1 + ((val - rmin) * inv254).clamp(0.0, 254.0) as i32;
                        max_diff = max_diff.max((c - g as i32).abs());
                    }
                }
            }
        }
        assert_eq!(mask_err, 0, "batched nodata mask must match 100%");
        assert!(max_diff <= 1, "batched max diff {max_diff} > 1 LSB");
    }

    #[test]
    fn batch_params_pod_layout_is_48_bytes_uniform_aligned() {
        assert_eq!(std::mem::size_of::<BatchParams>(), 48);
        assert_eq!(std::mem::size_of::<BatchParams>() % 16, 0);
        assert_eq!(std::mem::align_of::<BatchParams>(), 4);
    }

    #[test]
    fn batch_params_zeroed_is_all_zero_bytes() {
        let zero = BatchParams::zeroed();
        assert_eq!(bytemuck::bytes_of(&zero), &[0u8; 48]);
    }

    #[test]
    fn batch_params_bytes_of_packs_fields_in_little_endian_wire_order() {
        let params = BatchParams {
            src_w: 1024,
            src_h: 512,
            src_stride: 1088,
            tile_w: 256,
            tile_h: 128,
            batch_size: 16,
            mode: GpuColormapMode::Lanczos3.as_u32(),
            scale_x: 2.5,
            rescale_min: -40.25,
            inv_range_255: 255.0 / 100.0,
            _pad0: 0,
            scale_y: 1.75,
        };
        let bytes = bytemuck::bytes_of(&params);
        assert_eq!(&bytes[0..4], &1024u32.to_le_bytes());
        assert_eq!(&bytes[4..8], &512u32.to_le_bytes());
        assert_eq!(&bytes[8..12], &1088u32.to_le_bytes());
        assert_eq!(&bytes[12..16], &256u32.to_le_bytes());
        assert_eq!(&bytes[16..20], &128u32.to_le_bytes());
        assert_eq!(&bytes[20..24], &16u32.to_le_bytes());
        assert_eq!(&bytes[24..28], &2u32.to_le_bytes());
        assert_eq!(&bytes[28..32], &2.5f32.to_bits().to_le_bytes());
        assert_eq!(&bytes[32..36], &(-40.25f32).to_bits().to_le_bytes());
        assert_eq!(&bytes[36..40], &(255.0f32 / 100.0).to_bits().to_le_bytes());
        assert_eq!(&bytes[40..44], &0u32.to_le_bytes());
        assert_eq!(&bytes[44..48], &1.75f32.to_bits().to_le_bytes());
    }

    #[test]
    fn batch_tile_wgsl_parses_with_expected_compute_entry_points() {
        let module = wgpu::naga::front::wgsl::parse_str(crate::shaders::BATCH_TILE_WGSL)
            .expect("BATCH_TILE_WGSL must parse");
        let entries: Vec<(&str, [u32; 3])> = module
            .entry_points
            .iter()
            .map(|ep| (ep.name.as_str(), ep.workgroup_size))
            .collect();
        assert!(entries.contains(&("batch_colormap_rgba8", [16, 16, 1])));
        assert!(entries.contains(&("batch_colormap_indexed_u8", [16, 16, 1])));
    }

    #[test]
    fn batch_bind_group_layout_entries_match_wgsl_bindings() {
        use crate::wgpu_util::{bgl_storage_ro, bgl_storage_rw, bgl_uniform};
        let entries = [
            bgl_uniform(0),
            bgl_storage_ro(1),
            bgl_storage_ro(2),
            bgl_storage_ro(3),
            bgl_storage_ro(4),
            bgl_storage_rw(5),
        ];
        for (idx, entry) in entries.iter().enumerate() {
            assert_eq!(entry.binding, idx as u32);
            assert_eq!(entry.visibility, wgpu::ShaderStages::COMPUTE);
        }
        assert!(matches!(
            entries[0].ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                ..
            }
        ));
        for entry in &entries[1..=4] {
            assert!(matches!(
                entry.ty,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    ..
                }
            ));
        }
        assert!(matches!(
            entries[5].ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                ..
            }
        ));
    }

    #[test]
    fn batch_colormap_mode_wire_encoding_matches_wgsl() {
        assert_eq!(GpuColormapMode::Bilinear.as_u32(), 0);
        assert_eq!(GpuColormapMode::Cubic.as_u32(), 1);
        assert_eq!(GpuColormapMode::Lanczos3.as_u32(), 2);
        assert_eq!(GpuColormapMode::Nearest.as_u32(), 3);
    }

    #[test]
    fn batch_safe_inv_ranges_computes_reciprocal_scales() {
        let (inv_255, inv_254) = crate::wgpu_util::safe_inv_ranges(500.0, 1500.0);
        assert!((inv_255 - 0.255).abs() < 1e-6);
        assert!((inv_254 - 0.254).abs() < 1e-6);
    }

    #[test]
    fn batch_safe_inv_ranges_guards_degenerate_zero_span() {
        let (inv_255, inv_254) = crate::wgpu_util::safe_inv_ranges(100.0, 100.0);
        assert!(inv_255.is_finite() && inv_255 > 0.0);
        assert!(inv_254.is_finite() && inv_254 > 0.0);
    }

    #[test]
    fn batch_widened_scale_snaps_upsampling_to_unit_scale() {
        let u: Vec<f32> = (0..16).map(|i| i as f32 * 0.5).collect();
        let v: Vec<f32> = (0..16).map(|i| i as f32 * 0.5).collect();
        let (dx, dy) = crate::coalesce::separable_coord_scale(&u, &v);
        assert_eq!(crate::coalesce::snap_widened_scale(dx), 1.0);
        assert_eq!(crate::coalesce::snap_widened_scale(dy), 1.0);
    }

    #[test]
    fn batch_widened_scale_preserves_downsampling_factor() {
        let u: Vec<f32> = (0..16).map(|i| i as f32 * 2.5).collect();
        let v: Vec<f32> = (0..16).map(|i| i as f32 * 3.0).collect();
        let (dx, dy) = crate::coalesce::separable_coord_scale(&u, &v);
        assert!(crate::coalesce::snap_widened_scale(dx) > 1.0);
        assert!(crate::coalesce::snap_widened_scale(dy) > 1.0);
    }

    #[test]
    fn tile_coord_slice_preserves_borrowed_coords_on_copy() {
        let u = [0.5f32, 1.5, 2.5];
        let v = [10.0f32, 20.0];
        let slice = TileCoordSlice {
            u_coords: &u,
            v_coords: &v,
        };
        let copied = slice;
        assert_eq!(copied.u_coords, &[0.5, 1.5, 2.5]);
        assert_eq!(copied.v_coords, &[10.0, 20.0]);
        assert!(format!("{copied:?}").contains("TileCoordSlice"));
    }

    #[test]
    fn batch_render_options_preserves_fields_on_copy() {
        let lut = pack_rgb_lut(&ColormapName::Viridis.lut().rgb);
        let opts = BatchRenderOptions {
            mode: GpuColormapMode::Nearest,
            rescale_min: -10.0,
            rescale_max: 90.0,
            lut_rgba_u32: &lut,
            output: GpuPixelOutput::Rgba8,
        };
        let copied = opts;
        assert_eq!(copied.mode, GpuColormapMode::Nearest);
        assert_eq!(copied.rescale_min, -10.0);
        assert_eq!(copied.rescale_max, 90.0);
        assert_eq!(copied.output, GpuPixelOutput::Rgba8);
        assert_eq!(copied.lut_rgba_u32[0] >> 24, 0xff);
        assert!(format!("{copied:?}").contains("BatchRenderOptions"));
    }

    #[test]
    fn render_batch_empty_tiles_returns_empty_vec() {
        let Some(ctx) = crate::context::test_gpu_context("render_batch_empty_tiles_returns_empty_vec")
        else {
            return;
        };
        let mut batcher = GpuTileBatcher::new(&ctx);
        let slab = GpuSlab::upload(&ctx.device, &[1.0f32; 16], 4, 4, 4).unwrap();
        let lut = [0xff00_00ffu32; 256];
        let out = batcher
            .render_batch(
                &slab,
                &[],
                BatchRenderOptions {
                    mode: GpuColormapMode::Nearest,
                    rescale_min: 0.0,
                    rescale_max: 1.0,
                    lut_rgba_u32: &lut,
                    output: GpuPixelOutput::Rgba8,
                },
            )
            .unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn render_batch_rejects_zero_tile_width() {
        let Some(ctx) = crate::context::test_gpu_context("render_batch_rejects_zero_tile_width")
        else {
            return;
        };
        let mut batcher = GpuTileBatcher::new(&ctx);
        let slab = GpuSlab::upload(&ctx.device, &[1.0f32; 16], 4, 4, 4).unwrap();
        let lut = [0u32; 256];
        let tiles = [TileCoordSlice {
            u_coords: &[],
            v_coords: &[0.5],
        }];
        let err = batcher
            .render_batch(
                &slab,
                &tiles,
                BatchRenderOptions {
                    mode: GpuColormapMode::Nearest,
                    rescale_min: 0.0,
                    rescale_max: 1.0,
                    lut_rgba_u32: &lut,
                    output: GpuPixelOutput::IndexedU8,
                },
            )
            .unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(_)));
    }

    #[test]
    fn render_batch_rejects_zero_tile_height() {
        let Some(ctx) = crate::context::test_gpu_context("render_batch_rejects_zero_tile_height")
        else {
            return;
        };
        let mut batcher = GpuTileBatcher::new(&ctx);
        let slab = GpuSlab::upload(&ctx.device, &[1.0f32; 16], 4, 4, 4).unwrap();
        let lut = [0u32; 256];
        let tiles = [TileCoordSlice {
            u_coords: &[0.5],
            v_coords: &[],
        }];
        let err = batcher
            .render_batch(
                &slab,
                &tiles,
                BatchRenderOptions {
                    mode: GpuColormapMode::Nearest,
                    rescale_min: 0.0,
                    rescale_max: 1.0,
                    lut_rgba_u32: &lut,
                    output: GpuPixelOutput::IndexedU8,
                },
            )
            .unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(_)));
    }

    #[test]
    fn render_batch_rejects_mismatched_tile_dimensions() {
        let Some(ctx) =
            crate::context::test_gpu_context("render_batch_rejects_mismatched_tile_dimensions")
        else {
            return;
        };
        let mut batcher = GpuTileBatcher::new(&ctx);
        let slab = GpuSlab::upload(&ctx.device, &[1.0f32; 16], 4, 4, 4).unwrap();
        let lut = [0u32; 256];
        let tiles = [
            TileCoordSlice {
                u_coords: &[0.5, 1.5],
                v_coords: &[0.5, 1.5],
            },
            TileCoordSlice {
                u_coords: &[0.5, 1.5, 2.5],
                v_coords: &[0.5, 1.5],
            },
        ];
        let err = batcher
            .render_batch(
                &slab,
                &tiles,
                BatchRenderOptions {
                    mode: GpuColormapMode::Nearest,
                    rescale_min: 0.0,
                    rescale_max: 1.0,
                    lut_rgba_u32: &lut,
                    output: GpuPixelOutput::Rgba8,
                },
            )
            .unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(ref m) if m.contains("mismatched dims")));
    }

    #[test]
    fn render_batch_indexed_u8_unpacks_non_multiple_of_4_width() {
        let Some(ctx) =
            crate::context::test_gpu_context("render_batch_indexed_u8_unpacks_non_multiple_of_4_width")
        else {
            return;
        };
        let mut batcher = GpuTileBatcher::new(&ctx);
        let mut src = vec![0.0f32; 8 * 8];
        for (i, v) in src.iter_mut().enumerate() {
            *v = (i as f32) * 4.0;
        }
        src[0] = f32::NAN;
        let slab = GpuSlab::upload(&ctx.device, &src, 8, 8, 8).unwrap();
        let lut = [0u32; 256];
        let u = [0.0f32, 1.0, 2.0, 3.0, 4.0];
        let v = [0.0f32, 1.0, 2.0];
        let tiles = [
            TileCoordSlice {
                u_coords: &u,
                v_coords: &v,
            },
            TileCoordSlice {
                u_coords: &u,
                v_coords: &v,
            },
        ];
        let out = batcher
            .render_batch(
                &slab,
                &tiles,
                BatchRenderOptions {
                    mode: GpuColormapMode::Nearest,
                    rescale_min: 0.0,
                    rescale_max: 255.0,
                    lut_rgba_u32: &lut,
                    output: GpuPixelOutput::IndexedU8,
                },
            )
            .unwrap();
        // 2 tiles * 5 width * 3 height = 30 tightly unpacked bytes (no trailing row padding)
        assert_eq!(out.len(), 2 * 5 * 3);
        assert_eq!(out[0], 0, "NaN pixel must map to palette index 0");
        assert_eq!(out[1], 4, "src[1] = 4.0 must map to index 4");
        assert_eq!(out[15], 0, "second tile pixel (0,0) must also be nodata");
        assert_eq!(out[16], 4, "second tile pixel (1,0) must match first tile");
    }

    #[test]
    fn render_batch_rgba8_maps_lut_colors_with_nan_transparent() {
        let Some(ctx) = crate::context::test_gpu_context(
            "render_batch_rgba8_maps_lut_colors_with_nan_transparent",
        ) else {
            return;
        };
        let mut batcher = GpuTileBatcher::new(&ctx);
        let src = [f32::NAN, 0.0, 128.0, 255.0];
        let slab = GpuSlab::upload(&ctx.device, &src, 2, 2, 2).unwrap();
        let mut rgb = [[0u8; 3]; 256];
        for (i, entry) in rgb.iter_mut().enumerate() {
            *entry = [i as u8, 255 - i as u8, 42];
        }
        let lut = pack_rgb_lut(&rgb);
        let tiles = [TileCoordSlice {
            u_coords: &[0.0, 1.0],
            v_coords: &[0.0, 1.0],
        }];
        let out = batcher
            .render_batch(
                &slab,
                &tiles,
                BatchRenderOptions {
                    mode: GpuColormapMode::Nearest,
                    rescale_min: 0.0,
                    rescale_max: 255.0,
                    lut_rgba_u32: &lut,
                    output: GpuPixelOutput::Rgba8,
                },
            )
            .unwrap();
        assert_eq!(out.len(), 2 * 2 * 4);
        assert_eq!(&out[0..4], &[0, 0, 0, 0], "NaN pixel must be transparent");
        assert_eq!(&out[4..8], &[0, 255, 42, 255]);
        assert_eq!(&out[8..12], &[128, 127, 42, 255]);
        assert_eq!(&out[12..16], &[255, 0, 42, 255]);
    }

    #[test]
    fn render_batch_declines_widened_scale_above_max_limit() {
        let Some(ctx) = crate::context::test_gpu_context(
            "render_batch_declines_widened_scale_above_max_limit",
        ) else {
            return;
        };
        let mut batcher = GpuTileBatcher::new(&ctx);
        let slab = GpuSlab::upload(&ctx.device, &[1.0f32; 64 * 64], 64, 64, 64).unwrap();
        let lut = [0xff00_00ffu32; 256];
        let u_ok = [0.0f32, 2.0, 4.0, 6.0];
        let v_ok = [0.0f32, 2.0, 4.0, 6.0];
        let u_over = [0.0f32, 8.0, 16.0, 24.0];
        let v_over = [0.0f32, 8.0, 16.0, 24.0];
        // Second tile exceeds 4.0x: batch must decline instead of silently clamping on GPU.
        let tiles = [
            TileCoordSlice {
                u_coords: &u_ok,
                v_coords: &v_ok,
            },
            TileCoordSlice {
                u_coords: &u_over,
                v_coords: &v_over,
            },
        ];
        for mode in [
            GpuColormapMode::Bilinear,
            GpuColormapMode::Cubic,
            GpuColormapMode::Lanczos3,
        ] {
            let err = batcher
                .render_batch(
                    &slab,
                    &tiles,
                    BatchRenderOptions {
                        mode,
                        rescale_min: 0.0,
                        rescale_max: 2.0,
                        lut_rgba_u32: &lut,
                        output: GpuPixelOutput::Rgba8,
                    },
                )
                .expect_err("batch with >4x widened scale must decline GPU dispatch");
            assert!(
                matches!(err, GpuError::Unsupported(_)),
                "expected GpuError::Unsupported for {mode:?}, got {err:?}"
            );
        }

        // Nearest at 8x must still succeed.
        let ok = batcher.render_batch(
            &slab,
            &tiles,
            BatchRenderOptions {
                mode: GpuColormapMode::Nearest,
                rescale_min: 0.0,
                rescale_max: 2.0,
                lut_rgba_u32: &lut,
                output: GpuPixelOutput::Rgba8,
            },
        );
        assert!(ok.is_ok(), "Nearest batch at 8x must succeed: {ok:?}");
    }
}
