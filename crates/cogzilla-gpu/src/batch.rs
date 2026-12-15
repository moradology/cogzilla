use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::colormap::{GpuColormapMode, GpuPixelOutput};
use crate::context::{GpuContext, GpuError, GpuHealth};
use crate::resample::GpuSlab;
use crate::wgpu_util::{
    BufSpec, IdleShrinkTracker, OutputPair, ShrinkableBuffer, create_buf, create_uniform_buf,
    encode_compute_pass, unpack_indexed_u8,
};

const MAX_RETAINED_COORD_CAP: usize = (256 + 1) * 64;
const MAX_RETAINED_OUT_WORDS: usize = 64 * 256 * 64;

const U_BUF_SPEC: BufSpec = BufSpec {
    label: "cogzilla-batch-u",
    elem_bytes: std::mem::size_of::<f32>(),
    min_bytes: std::mem::size_of::<f32>(),
    usage: wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST),
    max_retained: MAX_RETAINED_COORD_CAP,
};
const V_BUF_SPEC: BufSpec = BufSpec {
    label: "cogzilla-batch-v",
    ..U_BUF_SPEC
};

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
    nodata_merged: u32,
    rescale_min: f32,
    inv_range_255: f32,
    rescale_max: f32,
    _pad1: u32,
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
    u_buf: ShrinkableBuffer<wgpu::Buffer>,
    v_buf: ShrinkableBuffer<wgpu::Buffer>,
    out: ShrinkableBuffer<OutputPair>,
    u_scratch: Vec<f32>,
    v_scratch: Vec<f32>,
    shrink_tracker: IdleShrinkTracker,
}

impl std::fmt::Debug for GpuTileBatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuTileBatcher")
            .field("u_cap", &self.u_buf.capacity())
            .field("v_cap", &self.v_buf.capacity())
            .field("out_words_cap", &self.out.capacity())
            .finish_non_exhaustive()
    }
}

/// Validated buffer sizes and dispatch geometry for [`GpuTileBatcher::render_batch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BatchLayout {
    tile_w: u32,
    tile_h: u32,
    words_per_row: usize,
    u_total: usize,
    v_total: usize,
    total_words: usize,
    out_bytes: u64,
    workgroups: (u32, u32, u32),
}

/// Compute batch buffer sizes with checked arithmetic and validate the `(wg_x, wg_y, batch)`
/// dispatch against `max_workgroups_per_dim`, so oversize requests surface as a recoverable
/// [`GpuError::InvalidDimensions`] rather than an uncaptured wgpu error that poisons health.
fn batch_layout(
    tile_w: usize,
    tile_h: usize,
    batch_size: usize,
    output: GpuPixelOutput,
    max_workgroups_per_dim: u32,
) -> Result<BatchLayout, GpuError> {
    let overflow = |what: &str| {
        GpuError::InvalidDimensions(format!(
            "batch {what} overflows ({batch_size} tiles of {tile_w}x{tile_h})"
        ))
    };
    let to_u32 = |v: usize, what: &str| u32::try_from(v).map_err(|_| overflow(what));
    let words_per_row = match output {
        GpuPixelOutput::Rgba8 => tile_w,
        GpuPixelOutput::IndexedU8 => tile_w.div_ceil(4),
    };
    let total_words = words_per_row
        .checked_mul(tile_h)
        .and_then(|tw| tw.checked_mul(batch_size))
        .ok_or_else(|| overflow("output size"))?;
    let out_bytes = total_words
        .checked_mul(std::mem::size_of::<u32>())
        .and_then(|b| u64::try_from(b).ok())
        .ok_or_else(|| overflow("output byte size"))?;
    let u_total = tile_w
        .checked_add(1)
        .and_then(|n| n.checked_mul(batch_size))
        .ok_or_else(|| overflow("u coordinate size"))?;
    let v_total = tile_h
        .checked_add(1)
        .and_then(|n| n.checked_mul(batch_size))
        .ok_or_else(|| overflow("v coordinate size"))?;
    let tile_w_u32 = to_u32(tile_w, "tile width")?;
    let tile_h_u32 = to_u32(tile_h, "tile height")?;
    let workgroups = crate::wgpu_util::check_dispatch_workgroups(
        "batch render",
        (
            to_u32(words_per_row, "row words")?.div_ceil(16),
            tile_h_u32.div_ceil(16),
            to_u32(batch_size, "batch size")?,
        ),
        max_workgroups_per_dim,
    )?;
    Ok(BatchLayout {
        tile_w: tile_w_u32,
        tile_h: tile_h_u32,
        words_per_row,
        u_total,
        v_total,
        total_words,
        out_bytes,
        workgroups,
    })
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

        let params_buf = create_uniform_buf::<BatchParams>(&device, "cogzilla-batch-params");
        let lut_buf = create_buf(
            &device,
            "cogzilla-batch-lut",
            (256 * std::mem::size_of::<u32>()) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let init_coord_cap = MAX_RETAINED_COORD_CAP;
        let u_buf = U_BUF_SPEC.new_shrinkable(&device);
        let v_buf = V_BUF_SPEC.new_shrinkable(&device);

        let init_words = MAX_RETAINED_OUT_WORDS; // 64 tiles of 256x256 IndexedU8 = 4 MiB
        let out = ShrinkableBuffer::new(
            OutputPair::new_unchecked(&device, init_words, Self::OUT_LABELS),
            init_words,
        );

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
            v_buf,
            out,
            u_scratch: Vec::with_capacity(init_coord_cap),
            v_scratch: Vec::with_capacity(init_coord_cap),
            shrink_tracker: IdleShrinkTracker::new(),
        }
    }

    const OUT_LABELS: (&'static str, &'static str) =
        ("cogzilla-batch-out", "cogzilla-batch-staging");

    fn ensure_capacities(
        &mut self,
        u_elems: usize,
        v_elems: usize,
        out_words: usize,
    ) -> Result<(), GpuError> {
        U_BUF_SPEC.grow_pow2(&self.device, &mut self.u_buf, u_elems, None)?;
        V_BUF_SPEC.grow_pow2(&self.device, &mut self.v_buf, v_elems, None)?;
        let device = &self.device;
        self.out.grow_to(out_words, |cap| {
            OutputPair::new_checked(device, cap, Self::OUT_LABELS)
        })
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

        let BatchLayout {
            tile_w: tile_w_u32,
            tile_h: tile_h_u32,
            words_per_row,
            u_total,
            v_total,
            total_words,
            out_bytes,
            workgroups,
        } = batch_layout(
            tile_w,
            tile_h,
            batch_size,
            output,
            self.device.limits().max_compute_workgroups_per_dimension,
        )?;

        self.u_scratch.clear();
        self.v_scratch.clear();
        // Prefix each axis with its own kernel scale, alongside that tile's coordinates.
        for t in tiles {
            let (sx, sy) = if mode == GpuColormapMode::Nearest {
                (1.0, 1.0)
            } else {
                let (dx, dy) = crate::coalesce::separable_coord_scale(t.u_coords, t.v_coords);
                (
                    crate::coalesce::gdal_kernel_scale(dx),
                    crate::coalesce::gdal_kernel_scale(dy),
                )
            };
            if sx.max(sy) > crate::coalesce::MAX_GPU_WIDENED_SCALE {
                return Err(GpuError::Unsupported(format!(
                    "unsupported batch kernel scale ({sx}x{sy})"
                )));
            }
            self.u_scratch.push(sx);
            self.v_scratch.push(sy);
            self.u_scratch.extend_from_slice(t.u_coords);
            self.v_scratch.extend_from_slice(t.v_coords);
        }

        self.ensure_capacities(u_total, v_total, total_words)?;

        let inv_range_255 = 255.0 / crate::wgpu_util::safe_range(rescale_min, rescale_max);
        let params = BatchParams {
            src_w: slab.width,
            src_h: slab.height,
            src_stride: slab.stride,
            tile_w: tile_w_u32,
            tile_h: tile_h_u32,
            batch_size: workgroups.2,
            mode: mode.as_u32(),
            nodata_merged: if output == GpuPixelOutput::IndexedU8 {
                crate::colormap::nodata_merged(lut_rgba_u32)
            } else {
                0
            },
            rescale_min,
            inv_range_255,
            rescale_max,
            _pad1: 0,
        };

        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        self.queue
            .write_buffer(self.u_buf.get(), 0, bytemuck::cast_slice(&self.u_scratch));
        self.queue
            .write_buffer(self.v_buf.get(), 0, bytemuck::cast_slice(&self.v_scratch));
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
                self.u_buf.get(),
                self.v_buf.get(),
                &self.lut_buf,
                &self.out.get().output,
            ],
        );

        let pipeline = match output {
            GpuPixelOutput::Rgba8 => &self.rgba8_pipeline,
            GpuPixelOutput::IndexedU8 => &self.indexed_pipeline,
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cogzilla-batch-enc"),
            });
        encode_compute_pass(
            &mut encoder,
            "cogzilla-batch-pass",
            pipeline,
            &bind_group,
            workgroups,
        );
        encoder.copy_buffer_to_buffer(
            &self.out.get().output,
            0,
            &self.out.get().staging,
            0,
            out_bytes,
        );
        self.queue.submit(Some(encoder.finish()));

        let res =
            self.poller
                .readback_staging(
                    &mut self.out.get_mut().staging,
                    out_bytes,
                    |mapped| match output {
                        GpuPixelOutput::Rgba8 => mapped.to_vec(),
                        GpuPixelOutput::IndexedU8 => {
                            unpack_indexed_u8(mapped, tile_w, batch_size * tile_h, words_per_row)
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
        let is_oversized = self.u_buf.capacity() > MAX_RETAINED_COORD_CAP
            || self.v_buf.capacity() > MAX_RETAINED_COORD_CAP
            || self.out.capacity() > MAX_RETAINED_OUT_WORDS;
        if !self
            .shrink_tracker
            .record_completion(is_oversized, used_oversized)
        {
            return;
        }
        U_BUF_SPEC.shrink(&self.device, &mut self.u_buf);
        V_BUF_SPEC.shrink(&self.device, &mut self.v_buf);
        let device = &self.device;
        self.out.shrink_to(MAX_RETAINED_OUT_WORDS, |cap| {
            OutputPair::new_checked(device, cap, Self::OUT_LABELS)
        });
    }
}

#[cfg(test)]
include!("batch/layout_tests.rs");

#[cfg(test)]
mod tests;
