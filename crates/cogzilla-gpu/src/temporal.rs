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
    BufSpec, IdleShrinkTracker, ShrinkableBuffer, bgl_storage_ro, bgl_storage_rw, bgl_uniform,
    create_bind_group_buffers, create_compute_pipeline, create_uniform_buf, encode_compute_pass,
    with_error_scopes,
};
use cogzilla_raster::TemporalOp;

const MAX_RETAINED_CUBE_ELEMS: usize = 512 * 512 * 8;
const MAX_RETAINED_META_ELEMS: usize = 512;
const MAX_RETAINED_OUT_ELEMS: usize = 512 * 512;
const MAX_RETAINED_STAGING_ELEMS: usize = 512 * 512;

const CUBE_SPEC: BufSpec = BufSpec {
    label: "cogzilla-temporal-cube",
    elem_bytes: 4,
    min_bytes: 4,
    usage: wgpu::BufferUsages::STORAGE
        .union(wgpu::BufferUsages::COPY_DST)
        .union(wgpu::BufferUsages::COPY_SRC),
    max_retained: MAX_RETAINED_CUBE_ELEMS,
};
const META_SPEC: BufSpec = BufSpec {
    label: "cogzilla-temporal-meta",
    elem_bytes: std::mem::size_of::<SliceMeta>(),
    min_bytes: std::mem::size_of::<SliceMeta>(),
    usage: wgpu::BufferUsages::STORAGE
        .union(wgpu::BufferUsages::COPY_DST)
        .union(wgpu::BufferUsages::COPY_SRC),
    max_retained: MAX_RETAINED_META_ELEMS,
};
const REQ_STATES_SPEC: BufSpec = BufSpec {
    label: "cogzilla-temporal-req-states",
    elem_bytes: WELFORD_STATE_BYTES,
    min_bytes: WELFORD_STATE_BYTES,
    usage: wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST),
    max_retained: 0,
};
const OUT_SPEC: BufSpec = BufSpec {
    label: "cogzilla-temporal-out",
    elem_bytes: 4,
    min_bytes: 4,
    usage: wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_SRC),
    max_retained: MAX_RETAINED_OUT_ELEMS,
};
const STAGING_SPEC: BufSpec = BufSpec {
    label: "cogzilla-temporal-staging",
    elem_bytes: 4,
    min_bytes: 4,
    usage: wgpu::BufferUsages::MAP_READ.union(wgpu::BufferUsages::COPY_DST),
    max_retained: MAX_RETAINED_STAGING_ELEMS,
};

/// Validated finalize-pass geometry for [`GpuTemporalReducer::finish_grid_buf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FinalizeDispatch {
    /// Logical dispatch width written to `TemporalParams::width`.
    width: u32,
    /// Logical dispatch height written to `TemporalParams::height`.
    height: u32,
    /// `(x, y, z)` workgroup counts, already checked against the device limit.
    workgroups: (u32, u32, u32),
    /// Bytes to copy from the output buffer into staging.
    copy_bytes: u64,
}

/// Compute the finalize dispatch for `total_out_elems` outputs with row width hint `tw`.
///
/// Returns `Ok(None)` for an empty grid. When `total_out_elems` is a multiple of `tw` the
/// dispatch is an exact `tw x (total / tw)` rectangle; otherwise it falls back to a
/// `min(total, 65_535)`-wide layout whose trailing threads are culled in the shader by
/// `arrayLength(&out_f32)`.
fn finalize_dispatch(
    total_out_elems: usize,
    tw: u32,
    max_workgroups_per_dim: u32,
) -> Result<Option<FinalizeDispatch>, GpuError> {
    if total_out_elems == 0 {
        return Ok(None);
    }
    let too_large = || {
        GpuError::InvalidDimensions(format!(
            "temporal finalize grid of {total_out_elems} elements overflows u32 dispatch"
        ))
    };
    let total = u32::try_from(total_out_elems).map_err(|_| too_large())?;
    let tw = tw.max(1);
    let (width, height) = if total.is_multiple_of(tw) {
        (tw, total / tw)
    } else {
        let fin_w = total.min(65_535);
        (fin_w, total.div_ceil(fin_w))
    };
    let workgroups = crate::wgpu_util::check_dispatch_workgroups(
        "temporal finalize",
        (width.div_ceil(16), height.div_ceil(16), 1),
        max_workgroups_per_dim,
    )?;
    let copy_bytes = u64::from(total).checked_mul(4).ok_or_else(too_large)?;
    Ok(Some(FinalizeDispatch {
        width,
        height,
        workgroups,
        copy_bytes,
    }))
}

fn build_slice_metas(t_vals: &[f32], is_last: &[bool]) -> Vec<SliceMeta> {
    t_vals
        .iter()
        .zip(is_last.iter())
        .map(|(&t_val, &last)| SliceMeta {
            t_val,
            is_last: u32::from(last),
        })
        .collect()
}

fn decode_f32_le(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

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

/// Streaming GPU temporal Welford reducer with per-request isolated [`GpuTemporalGrid`] VRAM state.
pub struct GpuTemporalReducer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    health: Arc<GpuHealth>,
    poller: Arc<crate::wgpu_util::GpuCompletionPoller>,
    bgl: wgpu::BindGroupLayout,
    pipe_shift: wgpu::ComputePipeline,
    pipe_accum: wgpu::ComputePipeline,
    pipe_finalize: wgpu::ComputePipeline,
    params_buf: wgpu::Buffer,
    cube_buf: ShrinkableBuffer<wgpu::Buffer>,
    meta_buf: ShrinkableBuffer<wgpu::Buffer>,
    shrink_tracker: IdleShrinkTracker,
    used_oversized_this_job: bool,
}

impl std::fmt::Debug for GpuTemporalReducer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuTemporalReducer")
            .field("cube_cap_elems", &self.cube_buf.capacity())
            .field("meta_cap_elems", &self.meta_buf.capacity())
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
                bgl_storage_ro(1),
                bgl_storage_ro(2),
                bgl_storage_rw(3),
                bgl_storage_rw(4),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cogzilla-temporal-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let mk_pipe =
            |label: &str, entry: &str| create_compute_pipeline(&device, label, &pl, &shader, entry);
        let pipe_shift = mk_pipe("cogzilla-temporal-shift", "temporal_welford_shift");
        let pipe_accum = mk_pipe("cogzilla-temporal-accum", "temporal_welford_accumulate");
        let pipe_finalize = mk_pipe("cogzilla-temporal-finalize", "temporal_welford_finalize");

        let params_buf = create_uniform_buf::<TemporalParams>(&device, "cogzilla-temporal-params");
        let cube_buf = CUBE_SPEC.new_shrinkable(&device);
        let meta_buf = META_SPEC.new_shrinkable(&device);

        Self {
            device,
            queue,
            health,
            poller,
            bgl,
            pipe_shift,
            pipe_accum,
            pipe_finalize,
            params_buf,
            cube_buf,
            meta_buf,
            shrink_tracker: IdleShrinkTracker::new(),
            used_oversized_this_job: false,
        }
    }

    pub fn max_grid_state_elems(&self) -> usize {
        self.max_binding_bytes() / WELFORD_STATE_BYTES
    }

    fn max_binding_bytes(&self) -> usize {
        let lim = self.device.limits();
        lim.max_storage_buffer_binding_size.min(lim.max_buffer_size) as usize
    }

    fn ensure_cube_and_meta(
        &mut self,
        cube_elems: usize,
        meta_elems: usize,
    ) -> Result<(), GpuError> {
        let max_b = self.max_binding_bytes();
        let req_cube_bytes = cube_elems
            .checked_mul(4)
            .ok_or_else(|| GpuError::InvalidDimensions("temporal cube size overflow".into()))?;
        if req_cube_bytes > max_b {
            return Err(GpuError::InvalidDimensions(format!(
                "temporal cube buffer ({req_cube_bytes} B) exceeds device limit ({max_b} B)"
            )));
        }
        if cube_elems > MAX_RETAINED_CUBE_ELEMS || meta_elems > MAX_RETAINED_META_ELEMS {
            self.used_oversized_this_job = true;
        }
        CUBE_SPEC.grow_pow2(
            &self.device,
            &mut self.cube_buf,
            cube_elems,
            Some(max_b / 4),
        )?;
        META_SPEC.grow_pow2(&self.device, &mut self.meta_buf, meta_elems, None)
    }

    fn clear_state_buf(&self, label: &str, buf: &wgpu::Buffer, bytes: u64) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        encoder.clear_buffer(buf, 0, Some(bytes));
        self.queue.submit(Some(encoder.finish()));
    }

    fn create_bg_for(&self, state_buf: &wgpu::Buffer, out_buf: &wgpu::Buffer) -> wgpu::BindGroup {
        create_bind_group_buffers(
            &self.device,
            "cogzilla-temporal-bg",
            &self.bgl,
            [
                &self.params_buf,
                self.cube_buf.get(),
                self.meta_buf.get(),
                state_buf,
                out_buf,
            ],
        )
    }

    /// Create an isolated per-request VRAM Welford state grid (`state_buf`, `out_buf`, `staging_buf`)
    /// so async Zarr chunk streams never race across requests or hold mutexes across `.await`.
    pub fn create_grid(&self, total_state_elems: usize) -> Result<GpuTemporalGrid, GpuError> {
        self.health.check()?;
        if total_state_elems == 0 {
            return Err(GpuError::InvalidDimensions(
                "zero temporal grid size".into(),
            ));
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
        let state_buf = with_error_scopes(&self.device, || {
            REQ_STATES_SPEC.alloc(&self.device, total_state_elems)
        })?;
        let out_buf = with_error_scopes(&self.device, || {
            OUT_SPEC.alloc(&self.device, total_state_elems)
        })?;
        let staging_buf = with_error_scopes(&self.device, || {
            STAGING_SPEC.alloc(&self.device, total_state_elems)
        })?;
        self.clear_state_buf(
            "cogzilla-temporal-req-clear",
            &state_buf,
            req_state_bytes as u64,
        );
        Ok(GpuTemporalGrid {
            state_buf,
            out_buf,
            staging_buf,
            total_state_elems,
        })
    }

    fn push_slot_batch_into(
        &mut self,
        state_buf: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
        extent: usize,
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
        let end = u64::from(state_base)
            + u64::from(height.saturating_sub(1)) * u64::from(state_row_stride)
            + u64::from(width);
        if end > extent as u64 {
            return Err(GpuError::InvalidDimensions(
                "temporal batch out of grid bounds".into(),
            ));
        }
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

        let (wg_x, wg_y, _) = crate::wgpu_util::check_dispatch_workgroups(
            "temporal push",
            (width.div_ceil(16), height.div_ceil(16), 1),
            self.device.limits().max_compute_workgroups_per_dimension,
        )?;

        let max_batch_bytes = self.max_binding_bytes().min(64 * 1024 * 1024);
        let max_t_per_batch = (max_batch_bytes / (plane * 4)).max(1).min(t_count);
        let mut t0 = 0usize;
        let mut cur_merge = merge;
        while t0 < t_count {
            let bt = (t_count - t0).min(max_t_per_batch);
            let sub_slices = &slices_f32[t0 * plane..(t0 + bt) * plane];
            let metas = build_slice_metas(&t_vals[t0..t0 + bt], &is_last[t0..t0 + bt]);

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
                .write_buffer(self.cube_buf.get(), 0, bytemuck::cast_slice(sub_slices));
            self.queue
                .write_buffer(self.meta_buf.get(), 0, bytemuck::cast_slice(&metas));

            let bg = self.create_bg_for(state_buf, out_buf);
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("cogzilla-temporal-push-enc"),
                });
            encode_compute_pass(
                &mut encoder,
                "cogzilla-temporal-push-shift-pass",
                &self.pipe_shift,
                &bg,
                (wg_x, wg_y, 1),
            );
            encode_compute_pass(
                &mut encoder,
                "cogzilla-temporal-push-pass",
                &self.pipe_accum,
                &bg,
                (wg_x, wg_y, 1),
            );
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
        self.push_slot_batch_into(
            &grid.state_buf,
            &grid.out_buf,
            grid.total_state_elems,
            batch,
        )
    }

    /// Preflight whether `total_state_elems` with tile width `tw` fits both GPU buffer capacity
    /// and [`finalize_dispatch`] workgroup limits before fetching chunks (#3356).
    pub fn can_finalize_grid(&self, total_state_elems: usize, tw: u32) -> bool {
        if total_state_elems > self.max_grid_state_elems() {
            return false;
        }
        let max_wg = self.device.limits().max_compute_workgroups_per_dimension;
        finalize_dispatch(total_state_elems, tw, max_wg).is_ok()
    }

    /// Encode and submit finalization for a per-request [`GpuTemporalGrid`] without blocking on
    /// readback, consuming `grid` into [`PendingTemporalReadback`] so callers release the shared
    /// reducer mutex before polling the GPU and cannot mismatch grids or double-finalize (#3356).
    pub fn submit_finish_grid(
        &mut self,
        grid: GpuTemporalGrid,
        op: TemporalOp,
        tw: u32,
    ) -> Result<Option<PendingTemporalReadback>, GpuError> {
        self.health.check()?;
        let op_mode = op.gpu_mode().ok_or_else(|| {
            GpuError::Unsupported(format!("unsupported GPU temporal op '{}'", op.as_str()))
        })?;
        let total_out_elems = grid.total_state_elems;
        let max_wg = self.device.limits().max_compute_workgroups_per_dimension;
        let Some(disp) = finalize_dispatch(total_out_elems, tw, max_wg)? else {
            return Ok(None);
        };
        let bg = self.create_bg_for(&grid.state_buf, &grid.out_buf);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cogzilla-temporal-fin-enc"),
            });
        let params = TemporalParams {
            width: disp.width,
            height: disp.height,
            state_row_stride: disp.width,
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
        encode_compute_pass(
            &mut encoder,
            "cogzilla-temporal-fin-pass",
            &self.pipe_finalize,
            &bg,
            disp.workgroups,
        );
        let copy_bytes = disp.copy_bytes;
        encoder.copy_buffer_to_buffer(&grid.out_buf, 0, &grid.staging_buf, 0, copy_bytes);
        self.queue.submit(Some(encoder.finish()));
        let used_oversized = std::mem::take(&mut self.used_oversized_this_job);
        self.maybe_shrink_oversized(used_oversized);
        Ok(Some(PendingTemporalReadback {
            grid,
            copy_bytes,
            poller: Arc::clone(&self.poller),
        }))
    }

    /// Finalize a per-request [`GpuTemporalGrid`] inside ONE `queue.submit()` and ONE readback.
    pub fn finish_grid_buf(
        &mut self,
        grid: &mut GpuTemporalGrid,
        op: TemporalOp,
        tw: u32,
    ) -> Result<Vec<f32>, GpuError> {
        self.health.check()?;
        let op_mode = op.gpu_mode().ok_or_else(|| {
            GpuError::Unsupported(format!("unsupported GPU temporal op '{}'", op.as_str()))
        })?;
        let total_out_elems = grid.total_state_elems;
        let max_wg = self.device.limits().max_compute_workgroups_per_dimension;
        let Some(disp) = finalize_dispatch(total_out_elems, tw, max_wg)? else {
            return Ok(Vec::new());
        };
        let bg = self.create_bg_for(&grid.state_buf, &grid.out_buf);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cogzilla-temporal-fin-enc"),
            });
        let params = TemporalParams {
            width: disp.width,
            height: disp.height,
            state_row_stride: disp.width,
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
        encode_compute_pass(
            &mut encoder,
            "cogzilla-temporal-fin-pass",
            &self.pipe_finalize,
            &bg,
            disp.workgroups,
        );
        let copy_bytes = disp.copy_bytes;
        encoder.copy_buffer_to_buffer(&grid.out_buf, 0, &grid.staging_buf, 0, copy_bytes);
        self.queue.submit(Some(encoder.finish()));

        let res = self
            .poller
            .readback_staging(&mut grid.staging_buf, copy_bytes, decode_f32_le);
        let used_oversized = std::mem::take(&mut self.used_oversized_this_job);
        if res.is_ok() {
            self.maybe_shrink_oversized(used_oversized);
        }
        let out = res?;
        if out.len() != grid.total_state_elems {
            return Err(GpuError::BufferMap(format!(
                "temporal readback length mismatch: expected {} f32s, got {}",
                grid.total_state_elems,
                out.len()
            )));
        }
        Ok(out)
    }

    fn maybe_shrink_oversized(&mut self, used_oversized: bool) {
        let is_oversized = self.cube_buf.capacity() > MAX_RETAINED_CUBE_ELEMS
            || self.meta_buf.capacity() > MAX_RETAINED_META_ELEMS;
        if !self
            .shrink_tracker
            .record_completion(is_oversized, used_oversized)
        {
            return;
        }
        CUBE_SPEC.shrink(&self.device, &mut self.cube_buf);
        META_SPEC.shrink(&self.device, &mut self.meta_buf);
    }
}

/// Owned handle returned by [`GpuTemporalReducer::submit_finish_grid`], bound exclusively to its
/// [`GpuTemporalGrid`] so callers can release the shared reducer mutex before blocking on GPU
/// staging readback without risking mismatched grids or double finalization (#3356).
pub struct PendingTemporalReadback {
    grid: GpuTemporalGrid,
    copy_bytes: u64,
    poller: Arc<crate::wgpu_util::GpuCompletionPoller>,
}

impl std::fmt::Debug for PendingTemporalReadback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingTemporalReadback")
            .field("total_state_elems", &self.grid.total_state_elems)
            .field("copy_bytes", &self.copy_bytes)
            .finish_non_exhaustive()
    }
}

impl PendingTemporalReadback {
    /// Complete the blocking staging readback for the owned grid and validate output length.
    /// `finalize_dispatch` sets `copy_bytes == total_state_elems * 4` (unpadded).
    pub fn readback(mut self) -> Result<Vec<f32>, GpuError> {
        let out = self.poller.readback_staging(
            &mut self.grid.staging_buf,
            self.copy_bytes,
            decode_f32_le,
        )?;
        if out.len() != self.grid.total_state_elems {
            return Err(GpuError::BufferMap(format!(
                "temporal readback length mismatch: expected {} f32s, got {}",
                self.grid.total_state_elems,
                out.len()
            )));
        }
        Ok(out)
    }
}

#[cfg(test)]
include!("temporal/layout_tests.rs");

#[cfg(test)]
mod tests;
