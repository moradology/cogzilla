//! 1-Submit 3D `(T, H, W)` Welford & Streaming Chan-Merge Temporal Cube Reducer (`#729` / `#806`).
//!
//! Computes exact temporal moments, quantiles, and Ordinary Least Squares (`TrendSlope`), `Anomaly`,
//! and `Zscore` over 3D `(T, H, W)` `f32` cubes without `f32` catastrophic cancellation:
//! - Timestamps are centered on CPU (`t - t_anchor`) via `normalize_temporal_slices`
//! - Pixel series use first-valid-sample anchor shifting (`y' = y - y_anchor`) and portable 48-bit
//!   double-float (`hi + lo`) Welford/OLS accumulation in `temporal_welford.wgsl`
//! - Arbitrary `T > 32` cubes stream in bounded VRAM batches via Chan's parallel Welford state merge.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::context::{GpuContext, GpuError, GpuHealth};
use crate::wgpu_util::{
    IdleShrinkTracker, bgl_storage_ro, bgl_storage_rw, bgl_uniform, create_buffer_checked,
    readback_staging_sync,
};
use cogzilla_raster::TemporalOp;

const MAX_RETAINED_CUBE_ELEMS: usize = 512 * 512 * 8;
const MAX_RETAINED_META_ELEMS: usize = 512;
const MAX_RETAINED_STATE_ELEMS: usize = 512 * 512;
const MAX_RETAINED_PARTIALS_ELEMS: usize = 512 * 512;
const MAX_RETAINED_OUT_ELEMS: usize = 512 * 512;
const MAX_RETAINED_STAGING_ELEMS: usize = 512 * 512;

/// Contiguous `(batch_t, height, width)` temporal slice batch targeting a VRAM slot.
#[derive(Debug, Clone, Copy)]
pub struct TemporalSlotBatch<'a> {
    pub state_base: u32,
    pub state_row_stride: u32,
    pub width: u32,
    pub height: u32,
    pub slices_f32: &'a [f32],
    pub t_vals: &'a [f32],
    pub is_last: &'a [bool],
    pub merge: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct TemporalParams {
    width: u32,
    height: u32,
    state_row_stride: u32,
    state_base: u32,
    num_slices: u32,
    merge_mode: u32,
    op: u32,
    num_groups: u32,
    group_state_stride: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SliceMeta {
    t_val: f32,
    is_last: u32,
}

const WELFORD_STATE_BYTES: usize = 64;

/// Isolated per-request persistent VRAM Welford grid state for streaming multi-chunk Zarr cubes.
///
/// Created via [`GpuTemporalReducer::create_grid`] without holding any mutex across async chunk
/// downloads, preventing concurrent HTTP requests from overwriting each other's accumulator state.
pub struct GpuTemporalGrid {
    state_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    pub total_state_elems: usize,
}

impl std::fmt::Debug for GpuTemporalGrid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuTemporalGrid")
            .field("total_state_elems", &self.total_state_elems)
            .finish_non_exhaustive()
    }
}

/// 1-submit GPU temporal Welford reducer with streaming Chan-merge persistent VRAM state.
pub struct GpuTemporalReducer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    health: Arc<GpuHealth>,
    poller: Arc<crate::wgpu_util::GpuCompletionPoller>,
    bgl: wgpu::BindGroupLayout,
    pipe_shift: wgpu::ComputePipeline,
    pipe_accum: wgpu::ComputePipeline,
    pipe_merge: wgpu::ComputePipeline,
    pipe_finalize: wgpu::ComputePipeline,
    params_buf: wgpu::Buffer,
    cube_buf: wgpu::Buffer,
    cube_cap_elems: usize,
    meta_buf: wgpu::Buffer,
    meta_cap_elems: usize,
    state_buf: wgpu::Buffer,
    state_cap_elems: usize,
    partials_buf: wgpu::Buffer,
    partials_cap_elems: usize,
    out_buf: wgpu::Buffer,
    out_cap_elems: usize,
    staging_buf: wgpu::Buffer,
    staging_cap_elems: usize,
    shrink_tracker: IdleShrinkTracker,
    used_oversized_this_job: bool,
    grid_active: bool,
}

impl std::fmt::Debug for GpuTemporalReducer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuTemporalReducer")
            .field("cube_cap_elems", &self.cube_cap_elems)
            .field("state_cap_elems", &self.state_cap_elems)
            .field("out_cap_elems", &self.out_cap_elems)
            .finish_non_exhaustive()
    }
}

impl GpuTemporalReducer {
    pub fn new(ctx: &GpuContext) -> Self {
        let device = Arc::clone(&ctx.device);
        let queue = Arc::clone(&ctx.queue);
        let health = ctx.health_handle();
        let poller = ctx.poller();

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cogzilla-temporal-welford-wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::TEMPORAL_WELFORD_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cogzilla-temporal-bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage_rw(1),
                bgl_storage_ro(2),
                bgl_storage_rw(3),
                bgl_storage_rw(4),
                bgl_storage_rw(5),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cogzilla-temporal-pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let mk_pipe = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipe_shift = mk_pipe("cogzilla-temporal-shift", "temporal_welford_shift");
        let pipe_accum = mk_pipe("cogzilla-temporal-accum", "temporal_welford_accumulate");
        let pipe_merge = mk_pipe("cogzilla-temporal-merge", "temporal_welford_merge");
        let pipe_finalize = mk_pipe("cogzilla-temporal-finalize", "temporal_welford_finalize");

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-temporal-params"),
            size: std::mem::size_of::<TemporalParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cube_cap_elems = MAX_RETAINED_CUBE_ELEMS;
        let cube_buf = Self::alloc_cube(&device, cube_cap_elems);
        let meta_cap_elems = MAX_RETAINED_META_ELEMS;
        let meta_buf = Self::alloc_meta(&device, meta_cap_elems);
        let state_cap_elems = MAX_RETAINED_STATE_ELEMS;
        let state_buf = Self::alloc_states(&device, "cogzilla-temporal-states", state_cap_elems);
        let partials_cap_elems = MAX_RETAINED_PARTIALS_ELEMS;
        let partials_buf =
            Self::alloc_states(&device, "cogzilla-temporal-partials", partials_cap_elems);
        let out_cap_elems = MAX_RETAINED_OUT_ELEMS;
        let out_buf = Self::alloc_out(&device, out_cap_elems);
        let staging_cap_elems = MAX_RETAINED_STAGING_ELEMS;
        let staging_buf = Self::alloc_staging(&device, staging_cap_elems);

        Self {
            device,
            queue,
            health,
            poller,
            bgl,
            pipe_shift,
            pipe_accum,
            pipe_merge,
            pipe_finalize,
            params_buf,
            cube_buf,
            cube_cap_elems,
            meta_buf,
            meta_cap_elems,
            state_buf,
            state_cap_elems,
            partials_buf,
            partials_cap_elems,
            out_buf,
            out_cap_elems,
            staging_buf,
            staging_cap_elems,
            shrink_tracker: IdleShrinkTracker::new(),
            used_oversized_this_job: false,
            grid_active: false,
        }
    }

    fn alloc_cube(device: &wgpu::Device, elems: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-temporal-cube"),
            size: (elems.max(1) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn alloc_meta(device: &wgpu::Device, elems: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-temporal-meta"),
            size: (elems.max(1) * std::mem::size_of::<SliceMeta>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn alloc_states(device: &wgpu::Device, label: &str, elems: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (elems.max(1) * WELFORD_STATE_BYTES) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn alloc_out(device: &wgpu::Device, elems: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-temporal-out"),
            size: (elems.max(1) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn alloc_staging(device: &wgpu::Device, elems: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-temporal-staging"),
            size: (elems.max(1) * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn max_grid_state_elems(&self) -> usize {
        self.max_binding_bytes() / WELFORD_STATE_BYTES
    }

    fn max_binding_bytes(&self) -> usize {
        let lim = self.device.limits();
        (lim.max_storage_buffer_binding_size as u64).min(lim.max_buffer_size) as usize
    }

    fn ensure_state_and_out(&mut self, state_elems: usize, partial_elems: usize) -> Result<(), GpuError> {
        let max_b = self.max_binding_bytes();
        let req_state_bytes = state_elems
            .checked_mul(WELFORD_STATE_BYTES)
            .ok_or_else(|| GpuError::InvalidDimensions("temporal state size overflow".into()))?;
        let req_part_bytes = partial_elems
            .checked_mul(WELFORD_STATE_BYTES)
            .ok_or_else(|| GpuError::InvalidDimensions("temporal partial size overflow".into()))?;
        if req_state_bytes > max_b || req_part_bytes > max_b {
            return Err(GpuError::InvalidDimensions(format!(
                "temporal state buffer ({} B) exceeds device limit ({max_b} B)",
                req_state_bytes.max(req_part_bytes)
            )));
        }
        let max_elems = max_b / WELFORD_STATE_BYTES;
        if state_elems > MAX_RETAINED_STATE_ELEMS || partial_elems > MAX_RETAINED_PARTIALS_ELEMS {
            self.used_oversized_this_job = true;
        }
        if state_elems > self.state_cap_elems {
            let next_cap = state_elems.next_power_of_two().min(max_elems).max(state_elems);
            self.state_buf = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-temporal-states"),
                    size: (next_cap.max(1) * WELFORD_STATE_BYTES) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )?;
            self.state_cap_elems = next_cap;
        }
        if partial_elems > self.partials_cap_elems {
            let next_cap = partial_elems
                .next_power_of_two()
                .min(max_elems)
                .max(partial_elems);
            self.partials_buf = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-temporal-partials"),
                    size: (next_cap.max(1) * WELFORD_STATE_BYTES) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )?;
            self.partials_cap_elems = next_cap;
        }
        if state_elems > self.out_cap_elems {
            let max_f32 = max_b / 4;
            let next_cap = state_elems.next_power_of_two().min(max_f32).max(state_elems);
            self.out_buf = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-temporal-out"),
                    size: (next_cap.max(1) * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                },
            )?;
            self.out_cap_elems = next_cap;
        }
        if state_elems > self.staging_cap_elems {
            let max_f32 = (self.device.limits().max_buffer_size / 4) as usize;
            let next_cap = state_elems.next_power_of_two().min(max_f32).max(state_elems);
            self.staging_buf = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-temporal-staging"),
                    size: (next_cap.max(1) * 4) as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )?;
            self.staging_cap_elems = next_cap;
        }
        Ok(())
    }

    fn ensure_cube_and_meta(&mut self, cube_elems: usize, meta_elems: usize) -> Result<(), GpuError> {
        let max_b = self.max_binding_bytes();
        let req_cube_bytes = cube_elems
            .checked_mul(4)
            .ok_or_else(|| GpuError::InvalidDimensions("temporal cube size overflow".into()))?;
        if req_cube_bytes > max_b {
            return Err(GpuError::InvalidDimensions(format!(
                "temporal cube buffer ({req_cube_bytes} B) exceeds device limit ({max_b} B)"
            )));
        }
        let max_f32 = max_b / 4;
        if cube_elems > MAX_RETAINED_CUBE_ELEMS || meta_elems > MAX_RETAINED_META_ELEMS {
            self.used_oversized_this_job = true;
        }
        if cube_elems > self.cube_cap_elems {
            let next_cap = cube_elems.next_power_of_two().min(max_f32).max(cube_elems);
            self.cube_buf = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-temporal-cube"),
                    size: (next_cap.max(1) * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                },
            )?;
            self.cube_cap_elems = next_cap;
        }
        if meta_elems > self.meta_cap_elems {
            let next_cap = meta_elems.next_power_of_two().max(meta_elems);
            self.meta_buf = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-temporal-meta"),
                    size: (next_cap.max(1) * std::mem::size_of::<SliceMeta>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                },
            )?;
            self.meta_cap_elems = next_cap;
        }
        Ok(())
    }

    fn create_bg_for(
        &self,
        state_buf: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cogzilla-temporal-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.cube_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.partials_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn create_bg(&self) -> wgpu::BindGroup {
        self.create_bg_for(&self.state_buf, &self.out_buf)
    }

    /// Create an isolated per-request VRAM Welford state grid (`state_buf`, `out_buf`, `staging_buf`)
    /// so async Zarr chunk streams never race across requests or hold mutexes across `.await`.
    pub fn create_grid(&self, total_state_elems: usize) -> Result<GpuTemporalGrid, GpuError> {
        self.health.check()?;
        if total_state_elems == 0 {
            return Err(GpuError::InvalidDimensions("zero temporal grid size".into()));
        }
        let req_state_bytes = total_state_elems
            .checked_mul(WELFORD_STATE_BYTES)
            .ok_or_else(|| GpuError::InvalidDimensions("temporal state size overflow".into()))?;
        let max_b = self.max_binding_bytes();
        if req_state_bytes > max_b {
            return Err(GpuError::InvalidDimensions(format!(
                "temporal grid state ({req_state_bytes} B) exceeds device limit ({max_b} B)"
            )));
        }
        let state_buf = create_buffer_checked(
            &self.device,
            &wgpu::BufferDescriptor {
                label: Some("cogzilla-temporal-req-states"),
                size: (total_state_elems.max(1) * WELFORD_STATE_BYTES) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        )?;
        let out_buf = create_buffer_checked(
            &self.device,
            &wgpu::BufferDescriptor {
                label: Some("cogzilla-temporal-out"),
                size: (total_state_elems.max(1) * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            },
        )?;
        let staging_buf = create_buffer_checked(
            &self.device,
            &wgpu::BufferDescriptor {
                label: Some("cogzilla-temporal-staging"),
                size: (total_state_elems.max(1) * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        )?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cogzilla-temporal-req-clear"),
            });
        encoder.clear_buffer(&state_buf, 0, Some(req_state_bytes as u64));
        self.queue.submit(Some(encoder.finish()));
        Ok(GpuTemporalGrid {
            state_buf,
            out_buf,
            staging_buf,
            total_state_elems,
        })
    }

    /// Initialize persistent VRAM Welford state for `total_state_elems` spatial pixels across
    /// one or more streaming Zarr spatial slots (`state_buf` zero-cleared in VRAM).
    pub fn begin_grid(&mut self, total_state_elems: usize) -> Result<(), GpuError> {
        self.health.check()?;
        if total_state_elems == 0 {
            return Err(GpuError::InvalidDimensions("zero temporal grid size".into()));
        }
        self.ensure_state_and_out(total_state_elems, 1)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cogzilla-temporal-clear"),
            });
        encoder.clear_buffer(
            &self.state_buf,
            0,
            Some((total_state_elems * WELFORD_STATE_BYTES) as u64),
        );
        self.queue.submit(Some(encoder.finish()));
        self.grid_active = true;
        Ok(())
    }

    fn push_slot_batch_into(
        &mut self,
        state_buf: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
        batch: TemporalSlotBatch<'_>,
    ) -> Result<(), GpuError> {
        let TemporalSlotBatch {
            state_base,
            state_row_stride,
            width,
            height,
            slices_f32,
            t_vals,
            is_last,
            merge,
        } = batch;
        let w = width as usize;
        let h = height as usize;
        let plane = w
            .checked_mul(h)
            .ok_or_else(|| GpuError::InvalidDimensions("temporal slot dims overflow".into()))?;
        let t_count = t_vals.len();
        if w == 0
            || h == 0
            || t_count == 0
            || t_count != is_last.len()
            || slices_f32.len() != t_count.saturating_mul(plane)
        {
            return Err(GpuError::InvalidDimensions(
                "temporal push_slot_batch slice dimensions mismatch".into(),
            ));
        }

        let max_batch_bytes = self.max_binding_bytes().min(64 * 1024 * 1024);
        let max_t_per_batch = (max_batch_bytes / (plane * 4)).max(1).min(t_count);
        let mut t0 = 0usize;
        let mut cur_merge = merge;
        while t0 < t_count {
            let bt = (t_count - t0).min(max_t_per_batch);
            let sub_slices = &slices_f32[t0 * plane..(t0 + bt) * plane];
            let sub_t = &t_vals[t0..t0 + bt];
            let sub_last = &is_last[t0..t0 + bt];
            let metas: Vec<SliceMeta> = sub_t
                .iter()
                .zip(sub_last.iter())
                .map(|(&t_val, &last)| SliceMeta {
                    t_val,
                    is_last: u32::from(last),
                })
                .collect();

            self.ensure_cube_and_meta(bt * plane, bt)?;
            let params = TemporalParams {
                width,
                height,
                state_row_stride,
                state_base,
                num_slices: bt as u32,
                merge_mode: u32::from(cur_merge),
                op: 0,
                num_groups: 1,
                group_state_stride: plane as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            self.queue
                .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
            self.queue
                .write_buffer(&self.cube_buf, 0, bytemuck::cast_slice(sub_slices));
            self.queue
                .write_buffer(&self.meta_buf, 0, bytemuck::cast_slice(&metas));

            let bg = self.create_bg_for(state_buf, out_buf);
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("cogzilla-temporal-push-enc"),
                });
            let wg_x = width.div_ceil(16);
            let wg_y = height.div_ceil(16);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cogzilla-temporal-push-shift-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipe_shift);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cogzilla-temporal-push-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipe_accum);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            self.queue.submit(Some(encoder.finish()));
            t0 += bt;
            cur_merge = true;
        }
        Ok(())
    }

    /// Fold a contiguous `(batch_t, height, width)` slice batch into a per-request [`GpuTemporalGrid`].
    pub fn push_grid_batch(
        &mut self,
        grid: &GpuTemporalGrid,
        batch: TemporalSlotBatch<'_>,
    ) -> Result<(), GpuError> {
        self.health.check()?;
        let req_end = (batch.state_base as usize)
            + (batch.height.saturating_sub(1) as usize) * (batch.state_row_stride as usize)
            + (batch.width as usize);
        if req_end > grid.total_state_elems {
            return Err(GpuError::InvalidDimensions(
                "temporal push_grid_batch out of grid bounds".into(),
            ));
        }
        self.push_slot_batch_into(&grid.state_buf, &grid.out_buf, batch)
    }

    /// Fold a contiguous `(batch_t, height, width)` slice batch into slot `(state_base, state_row_stride)`
    /// inside persistent VRAM `state_buf` using anchor-shifted double-float Welford + Chan merge.
    pub fn push_slot_batch(&mut self, batch: TemporalSlotBatch<'_>) -> Result<(), GpuError> {
        self.health.check()?;
        let state_buf = self.state_buf.clone();
        let out_buf = self.out_buf.clone();
        self.push_slot_batch_into(&state_buf, &out_buf, batch)
    }

    fn finish_grid_into(
        &mut self,
        state_buf: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
        staging_buf: &mut wgpu::Buffer,
        op: TemporalOp,
        tw: u32,
        total_out_elems: usize,
    ) -> Result<Vec<f32>, GpuError> {
        let op_mode = op.gpu_mode().ok_or_else(|| {
            GpuError::Unsupported(format!("unsupported GPU temporal op '{}'", op.as_str()))
        })?;
        let bg = self.create_bg_for(state_buf, out_buf);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cogzilla-temporal-fin-enc"),
            });
        let fin_w = total_out_elems.min(65_535) as u32;
        let fin_h = (total_out_elems as u32).div_ceil(fin_w);
        let tw = tw.max(1);
        let (disp_w, disp_h) = if total_out_elems.is_multiple_of(tw as usize) {
            (tw, (total_out_elems / (tw as usize)) as u32)
        } else {
            (fin_w, fin_h)
        };
        let params = TemporalParams {
            width: disp_w,
            height: disp_h,
            state_row_stride: disp_w,
            state_base: 0,
            num_slices: 0,
            merge_mode: 0,
            op: op_mode,
            num_groups: 1,
            group_state_stride: 0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cogzilla-temporal-fin-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_finalize);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(disp_w.div_ceil(16), disp_h.div_ceil(16), 1);
        }
        let copy_bytes = (total_out_elems * 4) as u64;
        encoder.copy_buffer_to_buffer(out_buf, 0, staging_buf, 0, copy_bytes);
        self.queue.submit(Some(encoder.finish()));

        readback_staging_sync(&self.poller, staging_buf, copy_bytes, |raw| {
            raw.chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect::<Vec<f32>>()
        })
    }

    /// Finalize a per-request [`GpuTemporalGrid`] inside ONE `queue.submit()` and ONE readback.
    pub fn finish_grid_buf(
        &mut self,
        grid: &GpuTemporalGrid,
        op: TemporalOp,
        tw: u32,
    ) -> Result<Vec<f32>, GpuError> {
        self.health.check()?;
        let mut staging_buf = grid.staging_buf.clone();
        let res = self.finish_grid_into(
            &grid.state_buf,
            &grid.out_buf,
            &mut staging_buf,
            op,
            tw,
            grid.total_state_elems,
        );
        if matches!(res, Err(GpuError::BufferMap(_) | GpuError::DeviceLost(_))) {
            grid.staging_buf.destroy();
        }
        let used_oversized = std::mem::take(&mut self.used_oversized_this_job);
        if res.is_ok() {
            self.maybe_shrink_oversized(used_oversized);
        }
        res
    }

    fn maybe_shrink_oversized(&mut self, used_oversized: bool) {
        // Never replace reducer-owned `state_buf` while a `begin_grid` session is still open;
        // doing so would wipe the live Welford accumulator to NaN.
        let can_shrink_state = !self.grid_active;
        let is_oversized = self.cube_cap_elems > MAX_RETAINED_CUBE_ELEMS
            || self.meta_cap_elems > MAX_RETAINED_META_ELEMS
            || (can_shrink_state && self.state_cap_elems > MAX_RETAINED_STATE_ELEMS)
            || self.partials_cap_elems > MAX_RETAINED_PARTIALS_ELEMS
            || self.out_cap_elems > MAX_RETAINED_OUT_ELEMS
            || self.staging_cap_elems > MAX_RETAINED_STAGING_ELEMS;
        if !self
            .shrink_tracker
            .record_completion(is_oversized, used_oversized)
        {
            return;
        }
        if self.cube_cap_elems > MAX_RETAINED_CUBE_ELEMS
            && let Ok(buf) = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-temporal-cube"),
                    size: (MAX_RETAINED_CUBE_ELEMS * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                },
            )
        {
            self.cube_buf = buf;
            self.cube_cap_elems = MAX_RETAINED_CUBE_ELEMS;
        }
        if self.meta_cap_elems > MAX_RETAINED_META_ELEMS
            && let Ok(buf) = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-temporal-meta"),
                    size: (MAX_RETAINED_META_ELEMS * std::mem::size_of::<SliceMeta>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        {
            self.meta_buf = buf;
            self.meta_cap_elems = MAX_RETAINED_META_ELEMS;
        }
        if can_shrink_state
            && self.state_cap_elems > MAX_RETAINED_STATE_ELEMS
            && let Ok(buf) = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-temporal-states"),
                    size: (MAX_RETAINED_STATE_ELEMS * WELFORD_STATE_BYTES) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        {
            self.state_buf = buf;
            self.state_cap_elems = MAX_RETAINED_STATE_ELEMS;
        }
        if self.partials_cap_elems > MAX_RETAINED_PARTIALS_ELEMS
            && let Ok(buf) = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-temporal-partials"),
                    size: (MAX_RETAINED_PARTIALS_ELEMS * WELFORD_STATE_BYTES) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        {
            self.partials_buf = buf;
            self.partials_cap_elems = MAX_RETAINED_PARTIALS_ELEMS;
        }
        if self.out_cap_elems > MAX_RETAINED_OUT_ELEMS
            && let Ok(buf) = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-temporal-out"),
                    size: (MAX_RETAINED_OUT_ELEMS * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                },
            )
        {
            self.out_buf = buf;
            self.out_cap_elems = MAX_RETAINED_OUT_ELEMS;
        }
        if self.staging_cap_elems > MAX_RETAINED_STAGING_ELEMS
            && let Ok(buf) = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-temporal-staging"),
                    size: (MAX_RETAINED_STAGING_ELEMS * 4) as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        {
            self.staging_buf = buf;
            self.staging_cap_elems = MAX_RETAINED_STAGING_ELEMS;
        }
    }

    /// Finalize all streaming spatial slots `(state_base, state_row_stride, vw, vh)` inside **ONE**
    /// `CommandEncoder` → **ONE** `queue.submit()` → **ONE** packed `map_async()` readback of length
    /// `total_out_elems`.
    pub fn finish_grid(
        &mut self,
        op: TemporalOp,
        slots: &[(u32, u32, u32, u32)],
        total_out_elems: usize,
    ) -> Result<Vec<f32>, GpuError> {
        self.health.check()?;
        if slots.is_empty() || total_out_elems == 0 {
            return Err(GpuError::InvalidDimensions("empty temporal finalize grid".into()));
        }
        self.ensure_state_and_out(total_out_elems, 1)?;
        let state_buf = self.state_buf.clone();
        let out_buf = self.out_buf.clone();
        let mut staging_buf = self.staging_buf.clone();
        let res = self.finish_grid_into(
            &state_buf,
            &out_buf,
            &mut staging_buf,
            op,
            slots[0].1,
            total_out_elems,
        );
        if res.is_err() {
            self.staging_buf = staging_buf;
        }
        self.grid_active = false;
        let used_oversized = std::mem::take(&mut self.used_oversized_this_job);
        if res.is_ok() {
            self.maybe_shrink_oversized(used_oversized);
        }
        res
    }

    /// 1-submit reduction of an in-memory 3D `(T, H, W)` slice stack into `[f32; width * height]`.
    ///
    /// Automatically shards across `T` (with in-encoder Chan parallel merge) when spatial dims are
    /// small relative to `T`, and streams across temporal chunks if the cube exceeds GPU buffer limits.
    pub fn reduce_cube(
        &mut self,
        op: TemporalOp,
        slices: &[&[f32]],
        t_vals: &[f32],
        is_last: &[bool],
        width: u32,
        height: u32,
    ) -> Result<Vec<f32>, GpuError> {
        self.health.check()?;
        let op_mode = op.gpu_mode().ok_or_else(|| {
            GpuError::Unsupported(format!("unsupported GPU temporal op '{}'", op.as_str()))
        })?;
        let w = width as usize;
        let h = height as usize;
        let npix = w
            .checked_mul(h)
            .ok_or_else(|| GpuError::InvalidDimensions("temporal cube dims overflow".into()))?;
        let t_total = slices.len();
        if npix == 0 || t_total == 0 || t_total != t_vals.len() || t_total != is_last.len() {
            return Err(GpuError::InvalidDimensions(
                "temporal reduce_cube slice count mismatch".into(),
            ));
        }
        for (idx, s) in slices.iter().enumerate() {
            if s.len() < npix {
                return Err(GpuError::InvalidDimensions(format!(
                    "temporal slice {idx} len {} < {npix}",
                    s.len()
                )));
            }
        }

        let max_batch_bytes = self.max_binding_bytes().min(64 * 1024 * 1024);
        let max_t_per_batch = (max_batch_bytes / (npix * 4)).max(1).min(t_total);
        if t_total <= max_t_per_batch {
            // Fast 1-submit path: upload contiguous (T, H, W) + run init/accum/(merge)/finalize -> 1 readback.
            let num_groups: u32 = if npix < 65_536 && t_total >= 16 {
                ((t_total / 8).clamp(2, 16)) as u32
            } else {
                1
            };
            self.ensure_state_and_out(npix, npix * (num_groups as usize))?;
            self.ensure_cube_and_meta(t_total * npix, t_total)?;

            let mut flat = Vec::with_capacity(t_total * npix);
            for s in slices {
                flat.extend_from_slice(&s[..npix]);
            }
            let metas: Vec<SliceMeta> = t_vals
                .iter()
                .zip(is_last.iter())
                .map(|(&t_val, &last)| SliceMeta {
                    t_val,
                    is_last: u32::from(last),
                })
                .collect();

            let params = TemporalParams {
                width,
                height,
                state_row_stride: width,
                state_base: 0,
                num_slices: t_total as u32,
                merge_mode: 0,
                op: op_mode,
                num_groups,
                group_state_stride: npix as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            self.queue
                .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
            self.queue
                .write_buffer(&self.cube_buf, 0, bytemuck::cast_slice(&flat));
            self.queue
                .write_buffer(&self.meta_buf, 0, bytemuck::cast_slice(&metas));

            let bg = self.create_bg();
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("cogzilla-temporal-1submit-enc"),
                });
            let wg_x = width.div_ceil(16);
            let wg_y = height.div_ceil(16);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cogzilla-temporal-shift-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipe_shift);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cogzilla-temporal-accum-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipe_accum);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, num_groups);
            }
            if num_groups > 1 {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cogzilla-temporal-merge-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipe_merge);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cogzilla-temporal-finalize-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipe_finalize);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            let copy_bytes = (npix * 4) as u64;
            encoder.copy_buffer_to_buffer(&self.out_buf, 0, &self.staging_buf, 0, copy_bytes);
            self.queue.submit(Some(encoder.finish()));

            let out = readback_staging_sync(&self.poller, &mut self.staging_buf, copy_bytes, |raw| {
                raw.chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect::<Vec<f32>>()
            })?;
            let used_oversized = std::mem::take(&mut self.used_oversized_this_job);
            self.maybe_shrink_oversized(used_oversized);
            return Ok(out);
        }

        // Streaming batch fallback when (T * H * W * 4) exceeds max single-submit chunk buffer.
        self.begin_grid(npix)?;
        let mut flat = Vec::with_capacity(max_t_per_batch * npix);
        let mut t0 = 0usize;
        while t0 < t_total {
            let bt = (t_total - t0).min(max_t_per_batch);
            flat.clear();
            for s in &slices[t0..t0 + bt] {
                flat.extend_from_slice(&s[..npix]);
            }
            self.push_slot_batch(TemporalSlotBatch {
                state_base: 0,
                state_row_stride: width,
                width,
                height,
                slices_f32: &flat,
                t_vals: &t_vals[t0..t0 + bt],
                is_last: &is_last[t0..t0 + bt],
                merge: t0 > 0,
            })?;
            t0 += bt;
        }
        self.finish_grid(op, &[(0, width, width, height)], npix)
    }
}

#[cfg(test)]
crate::layout_reflection_tests::private_layout_tests!(temporal);

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu_welford_f64(
        op: TemporalOp,
        slices: &[Vec<f32>],
        t_vals: &[f32],
        is_last: &[bool],
        npix: usize,
    ) -> Vec<f64> {
        let mut n = vec![0u32; npix];
        let mut mean_y = vec![0.0f64; npix];
        let mut m2_y = vec![0.0f64; npix];
        let mut mean_t = vec![0.0f64; npix];
        let mut m2_t = vec![0.0f64; npix];
        let mut c_ty = vec![0.0f64; npix];
        let mut min_v = vec![f64::INFINITY; npix];
        let mut max_v = vec![f64::NEG_INFINITY; npix];
        let mut last_y = vec![f64::NAN; npix];

        for ((slice, &tv), &last) in slices.iter().zip(t_vals).zip(is_last) {
            let t = f64::from(tv);
            for idx in 0..npix {
                let y = f64::from(slice[idx]);
                if last {
                    last_y[idx] = if y.is_finite() { y } else { f64::NAN };
                }
                if !y.is_finite() {
                    continue;
                }
                if n[idx] == 0 {
                    min_v[idx] = y;
                    max_v[idx] = y;
                } else {
                    min_v[idx] = min_v[idx].min(y);
                    max_v[idx] = max_v[idx].max(y);
                }
                n[idx] += 1;
                let nf = f64::from(n[idx]);
                let dy = y - mean_y[idx];
                let dt = t - mean_t[idx];
                mean_y[idx] += dy / nf;
                mean_t[idx] += dt / nf;
                let dy2 = y - mean_y[idx];
                let dt2 = t - mean_t[idx];
                m2_y[idx] += dy * dy2;
                m2_t[idx] += dt * dt2;
                c_ty[idx] += dt * dy2;
            }
        }

        (0..npix)
            .map(|idx| match op {
                TemporalOp::Mean => {
                    if n[idx] == 0 { f64::NAN } else { mean_y[idx] }
                }
                TemporalOp::Std => {
                    if n[idx] == 0 {
                        f64::NAN
                    } else {
                        (m2_y[idx] / f64::from(n[idx])).max(0.0).sqrt()
                    }
                }
                TemporalOp::Min => {
                    if n[idx] == 0 { f64::NAN } else { min_v[idx] }
                }
                TemporalOp::Max => {
                    if n[idx] == 0 { f64::NAN } else { max_v[idx] }
                }
                TemporalOp::TrendSlope => {
                    if n[idx] < 2 || m2_t[idx] <= 0.0 {
                        f64::NAN
                    } else {
                        c_ty[idx] / m2_t[idx]
                    }
                }
                TemporalOp::Anomaly => {
                    if n[idx] == 0 || !last_y[idx].is_finite() {
                        f64::NAN
                    } else {
                        last_y[idx] - mean_y[idx]
                    }
                }
                TemporalOp::Zscore => {
                    if n[idx] < 2 || !last_y[idx].is_finite() {
                        f64::NAN
                    } else {
                        let std = (m2_y[idx] / f64::from(n[idx])).max(0.0).sqrt();
                        if std == 0.0 || !std.is_finite() {
                            f64::NAN
                        } else {
                            (last_y[idx] - mean_y[idx]) / std
                        }
                    }
                }
                _ => unreachable!("GPU temporal reducer test only covers Welford ops"),
            })
            .collect()
    }

    #[test]
    fn gpu_temporal_reducer_matches_f64_across_all_ops_with_300k_offset_and_t120() {
        let Some(ctx) = crate::context::test_gpu_context("gpu_temporal_reducer_matches_f64_across_all_ops_with_300k_offset_and_t120") else {
            return;
        };
        let mut reducer = GpuTemporalReducer::new(&ctx);

        // T = 120 descending timestamps, large ~300 K DC offset, winter gaps, NaN tails,
        // constant pixel, single-valid pixel, all-NaN pixel.
        let t_len = 120usize;
        let w = 16u32;
        let h = 16u32;
        let npix = (w * h) as usize;

        // Descending physical slice order (slice 0 = newest, slice t_len-1 = oldest)
        let t_vals: Vec<f32> = (0..t_len)
            .map(|k| ((t_len - 1 - k) as f32) / 12.0)
            .collect();
        let is_last: Vec<bool> = (0..t_len).map(|k| k == 0).collect();

        let mut slices: Vec<Vec<f32>> = vec![vec![0.0f32; npix]; t_len];
        for (k, slice) in slices.iter_mut().enumerate() {
            let t = t_vals[k];
            for (px, dst) in slice.iter_mut().enumerate() {
                *dst = match px % 6 {
                    // Case 0: clean 300 K DC offset + small linear trend + seasonal harmonic
                    0 => 300.0 + 0.18 * t + 1.5 * (t * std::f32::consts::TAU).sin(),
                    // Case 1: winter NaN gaps + 1000 hPa DC offset + trend
                    1 => {
                        if k % 4 == 1 {
                            f32::NAN
                        } else {
                            1013.25 - 0.25 * t + 0.4 * ((px as f32) * 0.1).cos()
                        }
                    }
                    // Case 2: chronological last (k == 0) is NaN (NaN tail)
                    2 => {
                        if k == 0 {
                            f32::NAN
                        } else {
                            290.5 + 0.12 * t
                        }
                    }
                    // Case 3: constant 285.0 K (std=0, zscore=NaN, trend_slope=0, anomaly=0)
                    3 => 285.0,
                    // Case 4: single valid point at k == 47
                    4 => {
                        if k == 47 { 312.5 } else { f32::NAN }
                    }
                    // Case 5: all NaN
                    _ => f32::NAN,
                };
            }
        }
        let slice_refs: Vec<&[f32]> = slices.iter().map(Vec::as_slice).collect();

        for op in [
            TemporalOp::Mean,
            TemporalOp::Std,
            TemporalOp::Min,
            TemporalOp::Max,
            TemporalOp::TrendSlope,
            TemporalOp::Anomaly,
            TemporalOp::Zscore,
        ] {
            let expected = cpu_welford_f64(op, &slices, &t_vals, &is_last, npix);

            // 1. Test 1-submit reduce_cube (with shard merging since npix < 65k && T >= 16)
            let got = reducer
                .reduce_cube(op, &slice_refs, &t_vals, &is_last, w, h)
                .expect("1-submit temporal reduce_cube");
            assert_eq!(got.len(), npix);

            // 2. Test multi-batch streaming (simulating Zarr tz_groups split at awkward boundaries)
            reducer.begin_grid(npix).unwrap();
            let splits = [(0, 17), (17, 65), (65, 120)];
            for &(s, e) in &splits {
                let mut flat = Vec::with_capacity((e - s) * npix);
                for sl in &slices[s..e] {
                    flat.extend_from_slice(sl);
                }
                reducer
                    .push_slot_batch(TemporalSlotBatch {
                        state_base: 0,
                        state_row_stride: w,
                        width: w,
                        height: h,
                        slices_f32: &flat,
                        t_vals: &t_vals[s..e],
                        is_last: &is_last[s..e],
                        merge: s > 0,
                    })
                    .unwrap();
            }
            let got_stream = reducer.finish_grid(op, &[(0, w, w, h)], npix).unwrap();

            for (label, vals) in [("1submit", &got), ("stream", &got_stream)] {
                let mut max_rel = 0.0f64;
                let mut worst = (0usize, 0.0f64, 0.0f64);
                for i in 0..npix {
                    let gv = f64::from(vals[i]);
                    let cv = expected[i];
                    assert_eq!(
                        gv.is_finite(),
                        cv.is_finite(),
                        "{op:?} ({label}) px {i}: finite mismatch (gpu={gv}, cpu={cv})"
                    );
                    if cv.is_finite() {
                        let rel = (gv - cv).abs() / cv.abs().max(1.0);
                        if rel > max_rel {
                            max_rel = rel;
                            worst = (i, gv, cv);
                        }
                    }
                }
                assert!(
                    max_rel <= 1e-5,
                    "{op:?} ({label}) max rel err {max_rel} > 1e-5 at px {} (case {}): gpu={} cpu={}",
                    worst.0,
                    worst.0 % 6,
                    worst.1,
                    worst.2
                );
            }
        }
    }

    #[test]
    fn temporal_params_pod_layout_is_48_bytes_uniform_aligned() {
        assert_eq!(std::mem::size_of::<TemporalParams>(), 48);
        assert_eq!(std::mem::size_of::<TemporalParams>() % 16, 0);
        assert_eq!(std::mem::align_of::<TemporalParams>(), 4);
    }

    #[test]
    fn temporal_params_zeroed_is_all_zero_bytes() {
        let zero = TemporalParams::zeroed();
        assert_eq!(bytemuck::bytes_of(&zero), &[0u8; 48]);
    }

    #[test]
    fn temporal_params_bytes_of_packs_fields_in_little_endian_wire_order() {
        let params = TemporalParams {
            width: 64,
            height: 32,
            state_row_stride: 128,
            state_base: 512,
            num_slices: 24,
            merge_mode: 1,
            op: TemporalOp::TrendSlope.gpu_mode().unwrap(),
            num_groups: 4,
            group_state_stride: 2048,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let bytes = bytemuck::bytes_of(&params);
        let expected: [u32; 12] = [64, 32, 128, 512, 24, 1, 4, 4, 2048, 0, 0, 0];
        for (i, val) in expected.iter().enumerate() {
            assert_eq!(&bytes[i * 4..(i + 1) * 4], &val.to_le_bytes());
        }
    }

    #[test]
    fn slice_meta_pod_layout_is_8_bytes() {
        assert_eq!(std::mem::size_of::<SliceMeta>(), 8);
        assert_eq!(std::mem::align_of::<SliceMeta>(), 4);
        assert_eq!(bytemuck::bytes_of(&SliceMeta::zeroed()), &[0u8; 8]);
    }

    #[test]
    fn slice_meta_bytes_of_packs_wire_fields() {
        let last = SliceMeta {
            t_val: -12.75,
            is_last: u32::from(true),
        };
        let bytes = bytemuck::bytes_of(&last);
        assert_eq!(&bytes[0..4], &(-12.75f32).to_bits().to_le_bytes());
        assert_eq!(&bytes[4..8], &1u32.to_le_bytes());

        let non_last = SliceMeta {
            t_val: 3.5,
            is_last: u32::from(false),
        };
        let bytes = bytemuck::bytes_of(&non_last);
        assert_eq!(&bytes[0..4], &3.5f32.to_bits().to_le_bytes());
        assert_eq!(&bytes[4..8], &0u32.to_le_bytes());
    }

    #[test]
    fn welford_state_bytes_matches_64_byte_16_scalar_layout() {
        assert_eq!(WELFORD_STATE_BYTES, 64);
        assert_eq!(WELFORD_STATE_BYTES % 16, 0);
    }

    #[test]
    fn temporal_welford_wgsl_parses_with_four_compute_entry_points() {
        let module = wgpu::naga::front::wgsl::parse_str(crate::shaders::TEMPORAL_WELFORD_WGSL)
            .expect("TEMPORAL_WELFORD_WGSL must parse");
        let entries: Vec<(&str, [u32; 3])> = module
            .entry_points
            .iter()
            .map(|ep| (ep.name.as_str(), ep.workgroup_size))
            .collect();
        for expected in [
            "temporal_welford_shift",
            "temporal_welford_accumulate",
            "temporal_welford_merge",
            "temporal_welford_finalize",
        ] {
            assert!(
                entries.contains(&(expected, [16, 16, 1])),
                "missing compute entry point {expected}"
            );
        }
    }

    #[test]
    fn temporal_bind_group_layout_entries_match_wgsl_bindings() {
        let entries = [
            bgl_uniform(0),
            bgl_storage_rw(1),
            bgl_storage_ro(2),
            bgl_storage_rw(3),
            bgl_storage_rw(4),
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
        assert!(matches!(
            entries[2].ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                ..
            }
        ));
        for idx in [1usize, 3, 4, 5] {
            assert!(matches!(
                entries[idx].ty,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    ..
                }
            ));
        }
    }

    #[test]
    fn temporal_op_gpu_modes_encode_contiguous_0_to_6() {
        let expected = [
            (TemporalOp::Mean, 0u32),
            (TemporalOp::Std, 1),
            (TemporalOp::Min, 2),
            (TemporalOp::Max, 3),
            (TemporalOp::TrendSlope, 4),
            (TemporalOp::Anomaly, 5),
            (TemporalOp::Zscore, 6),
        ];
        for (op, mode) in expected {
            assert!(op.supports_gpu(), "{op:?} should report supports_gpu()");
            assert_eq!(op.gpu_mode(), Some(mode));
        }
    }

    #[test]
    fn temporal_op_cpu_only_variants_return_none_gpu_mode() {
        let cpu_only = [
            TemporalOp::HarmonicAmp,
            TemporalOp::HarmonicPhase,
            TemporalOp::DeseasonalizedAnomaly,
            TemporalOp::TheilSen,
            TemporalOp::CountAbove,
            TemporalOp::CountBelow,
            TemporalOp::DegreeDays,
        ];
        for op in cpu_only {
            assert!(!op.supports_gpu(), "{op:?} should be CPU-only");
            assert_eq!(op.gpu_mode(), None);
        }
    }

    #[test]
    fn temporal_slot_batch_preserves_fields_on_copy() {
        let slices = [1.0f32, 2.0, 3.0, 4.0];
        let t_vals = [0.0f32, 1.0];
        let is_last = [false, true];
        let batch = TemporalSlotBatch {
            state_base: 16,
            state_row_stride: 8,
            width: 2,
            height: 1,
            slices_f32: &slices,
            t_vals: &t_vals,
            is_last: &is_last,
            merge: true,
        };
        let copied = batch;
        assert_eq!(copied.state_base, 16);
        assert_eq!(copied.state_row_stride, 8);
        assert_eq!(copied.width, 2);
        assert_eq!(copied.height, 1);
        assert_eq!(copied.slices_f32, &slices);
        assert_eq!(copied.t_vals, &t_vals);
        assert_eq!(copied.is_last, &is_last);
        assert!(copied.merge);
        assert!(format!("{copied:?}").contains("TemporalSlotBatch"));
    }

    #[test]
    fn create_grid_rejects_zero_elements() {
        let Some(ctx) = crate::context::test_gpu_context("create_grid_rejects_zero_elements")
        else {
            return;
        };
        let reducer = GpuTemporalReducer::new(&ctx);
        let err = reducer.create_grid(0).unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(_)));
    }

    #[test]
    fn create_grid_rejects_byte_size_overflow() {
        let Some(ctx) = crate::context::test_gpu_context("create_grid_rejects_byte_size_overflow")
        else {
            return;
        };
        let reducer = GpuTemporalReducer::new(&ctx);
        let err = reducer.create_grid(usize::MAX).unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(ref m) if m.contains("overflow")));
    }

    #[test]
    fn create_grid_rejects_elements_exceeding_device_limit() {
        let Some(ctx) =
            crate::context::test_gpu_context("create_grid_rejects_elements_exceeding_device_limit")
        else {
            return;
        };
        let reducer = GpuTemporalReducer::new(&ctx);
        let over_limit = reducer.max_grid_state_elems().saturating_add(1);
        let err = reducer.create_grid(over_limit).unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(ref m) if m.contains("exceeds device limit")));
    }

    #[test]
    fn begin_grid_rejects_zero_elements() {
        let Some(ctx) = crate::context::test_gpu_context("begin_grid_rejects_zero_elements") else {
            return;
        };
        let mut reducer = GpuTemporalReducer::new(&ctx);
        let err = reducer.begin_grid(0).unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(_)));
    }

    #[test]
    fn push_slot_batch_rejects_zero_width() {
        let Some(ctx) = crate::context::test_gpu_context("push_slot_batch_rejects_zero_width")
        else {
            return;
        };
        let mut reducer = GpuTemporalReducer::new(&ctx);
        reducer.begin_grid(4).unwrap();
        let err = reducer
            .push_slot_batch(TemporalSlotBatch {
                state_base: 0,
                state_row_stride: 2,
                width: 0,
                height: 2,
                slices_f32: &[],
                t_vals: &[0.0],
                is_last: &[true],
                merge: false,
            })
            .unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(_)));
    }

    #[test]
    fn push_slot_batch_rejects_mismatched_is_last_len() {
        let Some(ctx) =
            crate::context::test_gpu_context("push_slot_batch_rejects_mismatched_is_last_len")
        else {
            return;
        };
        let mut reducer = GpuTemporalReducer::new(&ctx);
        reducer.begin_grid(4).unwrap();
        let err = reducer
            .push_slot_batch(TemporalSlotBatch {
                state_base: 0,
                state_row_stride: 2,
                width: 2,
                height: 2,
                slices_f32: &[1.0; 8],
                t_vals: &[0.0, 1.0],
                is_last: &[true],
                merge: false,
            })
            .unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(_)));
    }

    #[test]
    fn push_slot_batch_rejects_mismatched_slice_buffer_len() {
        let Some(ctx) =
            crate::context::test_gpu_context("push_slot_batch_rejects_mismatched_slice_buffer_len")
        else {
            return;
        };
        let mut reducer = GpuTemporalReducer::new(&ctx);
        reducer.begin_grid(4).unwrap();
        let err = reducer
            .push_slot_batch(TemporalSlotBatch {
                state_base: 0,
                state_row_stride: 2,
                width: 2,
                height: 2,
                slices_f32: &[1.0; 7],
                t_vals: &[0.0, 1.0],
                is_last: &[false, true],
                merge: false,
            })
            .unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(_)));
    }

    #[test]
    fn push_grid_batch_rejects_out_of_bounds_slot() {
        let Some(ctx) =
            crate::context::test_gpu_context("push_grid_batch_rejects_out_of_bounds_slot")
        else {
            return;
        };
        let mut reducer = GpuTemporalReducer::new(&ctx);
        let grid = reducer.create_grid(4).unwrap();
        let err = reducer
            .push_grid_batch(
                &grid,
                TemporalSlotBatch {
                    state_base: 2,
                    state_row_stride: 2,
                    width: 2,
                    height: 2,
                    slices_f32: &[1.0; 4],
                    t_vals: &[0.0],
                    is_last: &[true],
                    merge: false,
                },
            )
            .unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(ref m) if m.contains("out of grid bounds")));
    }

    #[test]
    fn finish_grid_rejects_empty_slots() {
        let Some(ctx) = crate::context::test_gpu_context("finish_grid_rejects_empty_slots") else {
            return;
        };
        let mut reducer = GpuTemporalReducer::new(&ctx);
        let err = reducer.finish_grid(TemporalOp::Mean, &[], 4).unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(_)));
    }

    #[test]
    fn finish_grid_rejects_zero_output_elements() {
        let Some(ctx) =
            crate::context::test_gpu_context("finish_grid_rejects_zero_output_elements")
        else {
            return;
        };
        let mut reducer = GpuTemporalReducer::new(&ctx);
        let err = reducer
            .finish_grid(TemporalOp::Mean, &[(0, 2, 2, 2)], 0)
            .unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(_)));
    }

    #[test]
    fn finish_grid_rejects_cpu_only_op() {
        let Some(ctx) = crate::context::test_gpu_context("finish_grid_rejects_cpu_only_op") else {
            return;
        };
        let mut reducer = GpuTemporalReducer::new(&ctx);
        reducer.begin_grid(4).unwrap();
        let err = reducer
            .finish_grid(TemporalOp::TheilSen, &[(0, 2, 2, 2)], 4)
            .unwrap_err();
        assert!(matches!(err, GpuError::Unsupported(_)));
    }

    #[test]
    fn reduce_cube_rejects_cpu_only_op() {
        let Some(ctx) = crate::context::test_gpu_context("reduce_cube_rejects_cpu_only_op") else {
            return;
        };
        let mut reducer = GpuTemporalReducer::new(&ctx);
        let s = [1.0f32];
        let err = reducer
            .reduce_cube(TemporalOp::HarmonicAmp, &[&s], &[0.0], &[true], 1, 1)
            .unwrap_err();
        assert!(matches!(err, GpuError::Unsupported(_)));
    }

    #[test]
    fn reduce_cube_rejects_zero_dimensions() {
        let Some(ctx) = crate::context::test_gpu_context("reduce_cube_rejects_zero_dimensions")
        else {
            return;
        };
        let mut reducer = GpuTemporalReducer::new(&ctx);
        let s = [1.0f32; 4];
        let err = reducer
            .reduce_cube(TemporalOp::Mean, &[&s], &[0.0], &[true], 0, 2)
            .unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(_)));
    }

    #[test]
    fn reduce_cube_rejects_mismatched_timestamp_count() {
        let Some(ctx) =
            crate::context::test_gpu_context("reduce_cube_rejects_mismatched_timestamp_count")
        else {
            return;
        };
        let mut reducer = GpuTemporalReducer::new(&ctx);
        let s = [1.0f32; 4];
        let err = reducer
            .reduce_cube(TemporalOp::Mean, &[&s, &s], &[0.0], &[false, true], 2, 2)
            .unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(_)));
    }

    #[test]
    fn reduce_cube_rejects_short_slice() {
        let Some(ctx) = crate::context::test_gpu_context("reduce_cube_rejects_short_slice") else {
            return;
        };
        let mut reducer = GpuTemporalReducer::new(&ctx);
        let short = [1.0f32; 3];
        let err = reducer
            .reduce_cube(TemporalOp::Mean, &[&short], &[0.0], &[true], 2, 2)
            .unwrap_err();
        assert!(matches!(err, GpuError::InvalidDimensions(ref m) if m.contains("temporal slice 0 len")));
    }

    #[test]
    fn isolated_per_request_grids_compute_independent_means() {
        let Some(ctx) =
            crate::context::test_gpu_context("isolated_per_request_grids_compute_independent_means")
        else {
            return;
        };
        let mut reducer = GpuTemporalReducer::new(&ctx);
        let grid_a = reducer.create_grid(4).unwrap();
        let grid_b = reducer.create_grid(4).unwrap();
        assert!(format!("{grid_a:?}").contains("GpuTemporalGrid"));

        // Interleave pushes across two isolated grids to verify no cross-request clobbering.
        let a_slices = [10.0f32, 20.0, 30.0, 40.0, 30.0, 40.0, 50.0, 60.0];
        let b_slices = [100.0f32, 200.0, 300.0, 400.0, 100.0, 200.0, 300.0, 400.0];
        reducer
            .push_grid_batch(
                &grid_a,
                TemporalSlotBatch {
                    state_base: 0,
                    state_row_stride: 2,
                    width: 2,
                    height: 2,
                    slices_f32: &a_slices,
                    t_vals: &[0.0, 1.0],
                    is_last: &[false, true],
                    merge: false,
                },
            )
            .unwrap();
        reducer
            .push_grid_batch(
                &grid_b,
                TemporalSlotBatch {
                    state_base: 0,
                    state_row_stride: 2,
                    width: 2,
                    height: 2,
                    slices_f32: &b_slices,
                    t_vals: &[0.0, 1.0],
                    is_last: &[false, true],
                    merge: false,
                },
            )
            .unwrap();

        let out_a = reducer.finish_grid_buf(&grid_a, TemporalOp::Mean, 2).unwrap();
        let out_b = reducer.finish_grid_buf(&grid_b, TemporalOp::Mean, 2).unwrap();
        assert_eq!(out_a, vec![20.0, 30.0, 40.0, 50.0]);
        assert_eq!(out_b, vec![100.0, 200.0, 300.0, 400.0]);
    }

    #[test]
    fn small_create_grid_completions_do_not_wipe_open_oversized_begin_grid() {
        let Some(ctx) = crate::context::test_gpu_context(
            "small_create_grid_completions_do_not_wipe_open_oversized_begin_grid",
        ) else {
            return;
        };
        let mut reducer = GpuTemporalReducer::new(&ctx);
        // Open an oversized reducer-owned grid (> MAX_RETAINED_STATE_ELEMS = 512*512).
        let big_w = 512u32;
        let big_h = 513u32;
        let big_elems = (big_w * big_h) as usize;
        assert!(big_elems > MAX_RETAINED_STATE_ELEMS);
        reducer.begin_grid(big_elems).unwrap();
        // Push one small 2x2 slot into the live oversized reducer-owned state_buf.
        let big_slices = [10.0f32, 20.0, 30.0, 40.0, 30.0, 40.0, 50.0, 60.0];
        reducer
            .push_slot_batch(TemporalSlotBatch {
                state_base: 0,
                state_row_stride: big_w,
                width: 2,
                height: 2,
                slices_f32: &big_slices,
                t_vals: &[0.0, 1.0],
                is_last: &[false, true],
                merge: false,
            })
            .unwrap();

        // Complete 65 small per-request create_grid/finish_grid_buf cycles while begin_grid is open.
        let small_slices = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        for _ in 0..65 {
            let grid = reducer.create_grid(4).unwrap();
            reducer
                .push_grid_batch(
                    &grid,
                    TemporalSlotBatch {
                        state_base: 0,
                        state_row_stride: 2,
                        width: 2,
                        height: 2,
                        slices_f32: &small_slices,
                        t_vals: &[0.0, 1.0],
                        is_last: &[false, true],
                        merge: false,
                    },
                )
                .unwrap();
            let out = reducer.finish_grid_buf(&grid, TemporalOp::Mean, 2).unwrap();
            assert_eq!(out, vec![3.0, 4.0, 5.0, 6.0]);
        }

        // The live oversized begin_grid state must still be intact (not wiped to NaN).
        let out_big = reducer
            .finish_grid(TemporalOp::Mean, &[(0, big_w, big_w, big_h)], big_elems)
            .unwrap();
        assert_eq!(out_big[0], 20.0);
        assert_eq!(out_big[1], 30.0);
        assert_eq!(out_big[big_w as usize], 40.0);
        assert_eq!(out_big[big_w as usize + 1], 50.0);
    }
}
