//! Single-submit GPU weighted zonal statistics, shared-memory histogram & percentile CDF.
//!
//! Backs `zonal::compute_native_exact_polygon_stats` and `compute_native_exact_multi_cog_expr_stats`
//! with exact analytical coverage-weighted & ellipsoidal area-weighted reductions in 1 GPU submit
//! and one packed readback per submit. Both entry points return [`GpuError::Unsupported`]
//! when the bounded table cannot group the observed values for exact categorical statistics.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::context::{GpuContext, GpuError, GpuHealth};
use crate::expr::GpuInstr;
use crate::stats::{CDF_BINS, MAX_WG, histogram_edges, histogram_thresholds, membership_bounds};
use crate::wgpu_util::{
    BufSpec, IdleShrinkTracker, ShrinkableBuffer, create_bind_group_buffers, create_buf,
    create_compute_pipeline, create_uniform_buf,
};

const MAX_RETAINED_ELEMS: usize = 512 * 512;
const MAX_RETAINED_RAW_BANDS_ELEMS: usize = 512 * 512 * 4;
const MAX_RETAINED_INSTRS: usize = 256;
const MAX_RETAINED_SLOTS: usize = 4;

const STORAGE_DST: wgpu::BufferUsages =
    wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST);
const SRC_SPEC: BufSpec = BufSpec {
    label: "wstats-src",
    elem_bytes: 4,
    min_bytes: 4,
    usage: STORAGE_DST,
    max_retained: MAX_RETAINED_ELEMS,
};
const COV_SPEC: BufSpec = BufSpec {
    label: "wstats-cov",
    elem_bytes: 4,
    min_bytes: 4,
    usage: STORAGE_DST,
    max_retained: MAX_RETAINED_ELEMS,
};
const ROW_AREA_SPEC: BufSpec = BufSpec {
    label: "wstats-row-areas",
    elem_bytes: 4,
    min_bytes: 4,
    usage: STORAGE_DST,
    max_retained: MAX_RETAINED_ELEMS,
};
const RAW_BANDS_SPEC: BufSpec = BufSpec {
    label: "wstats-raw-bands",
    elem_bytes: 4,
    min_bytes: 256,
    usage: STORAGE_DST,
    max_retained: MAX_RETAINED_RAW_BANDS_ELEMS,
};
const INSTRS_SPEC: BufSpec = BufSpec {
    label: "wstats-expr-instrs",
    elem_bytes: std::mem::size_of::<GpuInstr>(),
    min_bytes: 64,
    usage: STORAGE_DST,
    max_retained: MAX_RETAINED_INSTRS,
};
const STAGING_SPEC: BufSpec = BufSpec {
    label: "wstats-staging",
    elem_bytes: READBACK_BYTES as usize,
    min_bytes: READBACK_BYTES as usize,
    usage: wgpu::BufferUsages::MAP_READ.union(wgpu::BufferUsages::COPY_DST),
    max_retained: MAX_RETAINED_SLOTS,
};

/// Shared coverage mask, per-row area weights, and histogram/percentile options for
/// [`GpuWeightedStatsReducer::reduce_weighted_bands`] and
/// [`GpuWeightedStatsReducer::reduce_weighted_exprs`].
#[derive(Debug, Clone, Copy)]
pub struct WeightedStatsRequest<'a> {
    pub covs: &'a [f32],
    pub win_w: usize,
    pub row_areas: &'a [f32],
    pub area_weighted: bool,
    pub cov_eps: f32,
    pub pixel_set_eps: f32,
    pub num_bins: usize,
    pub hist_range: Option<(f64, f64)>,
    pub percentiles: &'a [f64],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct WeightedExprParams {
    len: u32,
    band_mask: u32,
    pc_start: u32,
    pc_end: u32,
    cov_eps: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct WeightedStatsParams {
    len: u32,
    win_w: u32,
    num_wg: u32,
    num_bins: u32,
    has_hist_range: u32,
    area_weighted: u32,
    h_min: f32,
    h_max: f32,
    cov_eps: f32,
    pixel_set_eps: f32,
    member_min: f32,
    member_max: f32,
    thresholds: [[f32; 4]; CDF_BINS / 4],
}

#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct WeightedPartial {
    min_val: [f32; 2],
    max_val: [f32; 2],
    w_total: f32,
    w_sum: f32,
    c_total: f32,
    c_sum: f32,
    area_valid: f32,
    _pad: f32,
    valid_px: [u32; 2],
    masked_px: [u32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct WeightedResolved {
    min_val: f32,
    max_val: f32,
    w_total: f32,
    w_sum: f32,
    mean: f32,
    c_total: f32,
    c_sum: f32,
    area_valid: f32,
    p_inv_span: f32,
    h_min: f32,
    h_max: f32,
    h_inv_span: f32,
    set_eps: f32,
    valid_px: u32,
    masked_px: u32,
    moment_scale: f32,
}

/// Complete coverage-weighted / area-weighted zonal statistics computed on the GPU.
#[derive(Debug, Clone)]
pub struct GpuWeightedBandStats {
    pub valid_pixels: usize,
    pub masked_pixels: usize,
    pub count_cov: f64,
    pub sum_cov: f64,
    pub w_total: f64,
    pub area_valid_m2: f64,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub std: f64,
    pub median: f64,
    pub majority: f64,
    pub minority: f64,
    pub unique_bins: usize,
    pub percentiles: Vec<(f64, f64)>,
    pub hist_counts: Vec<f64>,
    pub hist_edges: Vec<f64>,
}

const RESOLVED_BYTES: u64 = std::mem::size_of::<WeightedResolved>() as u64;
const HIST_BYTES: u64 = ((4 * CDF_BINS + 2) * std::mem::size_of::<u32>()) as u64;
const MOMENT_BYTES: usize = std::mem::size_of::<[f32; 2]>();
const VAR_BYTES: u64 = (MAX_WG as u64) * MOMENT_BYTES as u64;
const READBACK_BYTES: u64 = RESOLVED_BYTES + HIST_BYTES + VAR_BYTES;

struct WeightedBandSlot {
    src_buf: ShrinkableBuffer<wgpu::Buffer>,
    expr_params_buf: wgpu::Buffer,
    partials_buf: wgpu::Buffer,
    resolved_buf: wgpu::Buffer,
    hist_buf: wgpu::Buffer,
    var_buf: wgpu::Buffer,
}

impl WeightedBandSlot {
    fn new(device: &wgpu::Device, init_cap: usize) -> Self {
        let storage_src = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        Self {
            src_buf: ShrinkableBuffer::new(SRC_SPEC.alloc(device, init_cap), init_cap),
            expr_params_buf: create_uniform_buf::<WeightedExprParams>(device, "wstats-expr-params"),
            partials_buf: create_buf(
                device,
                "wstats-partials",
                (MAX_WG as u64) * (std::mem::size_of::<WeightedPartial>() as u64),
                wgpu::BufferUsages::STORAGE,
            ),
            resolved_buf: create_buf(device, "wstats-resolved", RESOLVED_BYTES, storage_src),
            hist_buf: create_buf(
                device,
                "wstats-hist",
                HIST_BYTES,
                storage_src | wgpu::BufferUsages::COPY_DST,
            ),
            var_buf: create_buf(device, "wstats-var", VAR_BYTES, storage_src),
        }
    }
}

/// Single-submit GPU weighted zonal statistics reducer (batches all bands or expressions of a
/// polygon into 1 submit).
pub struct GpuWeightedStatsReducer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    health: Arc<GpuHealth>,
    poller: Arc<crate::wgpu_util::GpuCompletionPoller>,
    bgl: wgpu::BindGroupLayout,
    pipe_pass1: wgpu::ComputePipeline,
    pipe_finalize1: wgpu::ComputePipeline,
    pipe_pass2: wgpu::ComputePipeline,
    expr_bgl: wgpu::BindGroupLayout,
    pipe_expr_eval: wgpu::ComputePipeline,
    params_buf: wgpu::Buffer,
    cov_buf: ShrinkableBuffer<wgpu::Buffer>,
    row_area_buf: ShrinkableBuffer<wgpu::Buffer>,
    raw_bands_buf: ShrinkableBuffer<wgpu::Buffer>,
    instrs_buf: ShrinkableBuffer<wgpu::Buffer>,
    max_storage_bytes: u64,
    slots: Vec<WeightedBandSlot>,
    staging_buf: ShrinkableBuffer<wgpu::Buffer>,
    shrink_tracker: IdleShrinkTracker,
    used_oversized_this_job: bool,
}

impl std::fmt::Debug for GpuWeightedStatsReducer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuWeightedStatsReducer")
            .field("cov_cap_elems", &self.cov_buf.capacity())
            .field("raw_bands_cap_elems", &self.raw_bands_buf.capacity())
            .field("staging_cap_bands", &self.staging_buf.capacity())
            .finish_non_exhaustive()
    }
}

impl GpuWeightedStatsReducer {
    pub fn new(ctx: &GpuContext) -> Self {
        let device = Arc::clone(&ctx.device);
        let queue = Arc::clone(&ctx.queue);
        let health = ctx.health_handle();
        let poller = ctx.poller();

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cogzilla-weighted-stats-wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::WEIGHTED_STATS_WGSL.into()),
        });

        use crate::wgpu_util::{bgl_storage_ro, bgl_storage_rw, bgl_uniform};
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("weighted-stats-bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage_ro(1),
                bgl_storage_ro(2),
                bgl_storage_ro(3),
                bgl_storage_rw(4),
                bgl_storage_rw(5),
                bgl_storage_rw(6),
                bgl_storage_rw(7),
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("weighted-stats-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let mk = |entry: &str| create_compute_pipeline(&device, entry, &layout, &shader, entry);

        let pipe_pass1 = mk("wstats_reduce_pass1");
        let pipe_finalize1 = mk("wstats_finalize_pass1");
        let pipe_pass2 = mk("wstats_hist_pass2");

        let expr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cogzilla-weighted-expr-wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::WEIGHTED_EXPR_WGSL.as_str().into()),
        });
        let expr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("weighted-expr-bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage_ro(1),
                bgl_storage_ro(2),
                bgl_storage_ro(3),
                bgl_storage_rw(4),
            ],
        });
        let expr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("weighted-expr-pl"),
            bind_group_layouts: &[Some(&expr_bgl)],
            immediate_size: 0,
        });
        let pipe_expr_eval = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("weighted_expr_eval"),
            layout: Some(&expr_pl),
            module: &expr_shader,
            entry_point: Some("weighted_expr_eval"),
            compilation_options: Default::default(),
            cache: None,
        });

        let params_buf = create_uniform_buf::<WeightedStatsParams>(&device, "wstats-params");
        let init_cap = 1024usize;
        let init_instrs = 64usize;
        let limits = device.limits();
        let max_storage_bytes =
            limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size);
        let slots = vec![WeightedBandSlot::new(&device, init_cap)];

        Self {
            cov_buf: ShrinkableBuffer::new(COV_SPEC.alloc(&device, init_cap), init_cap),
            row_area_buf: ShrinkableBuffer::new(ROW_AREA_SPEC.alloc(&device, init_cap), init_cap),
            raw_bands_buf: ShrinkableBuffer::new(RAW_BANDS_SPEC.alloc(&device, init_cap), init_cap),
            instrs_buf: ShrinkableBuffer::new(INSTRS_SPEC.alloc(&device, init_instrs), init_instrs),
            staging_buf: ShrinkableBuffer::new(STAGING_SPEC.alloc(&device, 4), 4),
            device,
            queue,
            health,
            poller,
            bgl,
            pipe_pass1,
            pipe_finalize1,
            pipe_pass2,
            expr_bgl,
            pipe_expr_eval,
            params_buf,
            max_storage_bytes,
            slots,
            shrink_tracker: IdleShrinkTracker::new(),
            used_oversized_this_job: false,
        }
    }

    /// Reduce one or more aligned band buffers sharing the same coverage mask `covs` and
    /// per-row areas `row_areas` (`covs` and `row_areas` are uploaded only ONCE).
    pub fn reduce_weighted_bands(
        &mut self,
        bands: &[&[f32]],
        req: WeightedStatsRequest<'_>,
    ) -> Result<Vec<GpuWeightedBandStats>, GpuError> {
        let WeightedStatsRequest {
            covs,
            win_w,
            row_areas,
            area_weighted,
            cov_eps,
            pixel_set_eps,
            num_bins,
            hist_range,
            percentiles,
        } = req;
        self.health.check()?;
        let len = covs.len();
        const MAX_HIST_PIXELS: usize = (u32::MAX / 64) as usize;
        if len == 0
            || len > MAX_HIST_PIXELS
            || win_w == 0
            || row_areas.len() < len.div_ceil(win_w)
            || bands.is_empty()
        {
            return Err(GpuError::InvalidDimensions(
                "weighted stats requires 1..=67108863 pixels, non-empty bands, win_w, and valid row_areas".into(),
            ));
        }
        let needed_bytes = (len as u64).saturating_mul(4);
        if needed_bytes > self.max_storage_bytes {
            return Err(GpuError::InvalidDimensions(format!(
                "weighted stats buffer {needed_bytes} B exceeds adapter limit {} B",
                self.max_storage_bytes
            )));
        }
        let max_elems = (self.max_storage_bytes / 4) as usize;
        for b in bands {
            if b.len() != len {
                return Err(GpuError::InvalidDimensions(
                    "weighted stats band length mismatch".into(),
                ));
            }
        }
        let n_bins = num_bins.clamp(1, 1000);
        let n_bands = bands.len();
        let (num_wg, bind_groups) = self.prepare_weighted_common(PrepareWeightedCommonParams {
            n_slots: n_bands,
            len,
            win_w,
            covs,
            row_areas,
            area_weighted,
            cov_eps,
            pixel_set_eps,
            n_bins,
            hist_range,
            max_elems,
        })?;
        for (bi, &band) in bands.iter().enumerate() {
            self.queue
                .write_buffer(self.slots[bi].src_buf.get(), 0, bytemuck::cast_slice(band));
        }
        self.execute_weighted_slots(ExecuteWeightedSlotsParams {
            n_slots: n_bands,
            num_wg,
            n_bins,
            hist_range,
            percentiles,
            stats_bgs: &bind_groups,
            expr_pass: None,
        })
    }

    fn prepare_weighted_common(
        &mut self,
        p: PrepareWeightedCommonParams<'_>,
    ) -> Result<(u32, Vec<wgpu::BindGroup>), GpuError> {
        let PrepareWeightedCommonParams {
            n_slots,
            len,
            win_w,
            covs,
            row_areas,
            area_weighted,
            cov_eps,
            pixel_set_eps,
            n_bins,
            hist_range,
            max_elems,
        } = p;
        let num_wg = ((len as u32).div_ceil(256)).clamp(1, MAX_WG);
        if n_slots > MAX_RETAINED_SLOTS
            || len > MAX_RETAINED_ELEMS
            || row_areas.len() > MAX_RETAINED_ELEMS
        {
            self.used_oversized_this_job = true;
        }
        while self.slots.len() < n_slots {
            self.slots.push(WeightedBandSlot::new(
                &self.device,
                len.next_power_of_two().max(1024).min(max_elems),
            ));
        }
        STAGING_SPEC.grow_exact(&self.device, &mut self.staging_buf, n_slots)?;
        for slot in self.slots.iter_mut().take(n_slots) {
            SRC_SPEC.grow_pow2(
                &self.device,
                &mut slot.src_buf,
                len.max(1024),
                Some(max_elems),
            )?;
        }
        COV_SPEC.grow_pow2(
            &self.device,
            &mut self.cov_buf,
            len.max(1024),
            Some(max_elems),
        )?;
        ROW_AREA_SPEC.grow_pow2(
            &self.device,
            &mut self.row_area_buf,
            row_areas.len().max(1024),
            Some(max_elems),
        )?;

        self.queue
            .write_buffer(self.cov_buf.get(), 0, bytemuck::cast_slice(covs));
        self.queue
            .write_buffer(self.row_area_buf.get(), 0, bytemuck::cast_slice(row_areas));

        let (lo, hi) = hist_range.unwrap_or_default();
        let (member_min, member_max) = membership_bounds(lo, hi);
        let params = WeightedStatsParams {
            len: len as u32,
            win_w: win_w as u32,
            num_wg,
            num_bins: n_bins as u32,
            has_hist_range: u32::from(hist_range.is_some()),
            area_weighted: u32::from(area_weighted),
            h_min: lo as f32,
            h_max: hi as f32,
            cov_eps,
            pixel_set_eps,
            member_min,
            member_max,
            thresholds: histogram_thresholds(hist_range, n_bins),
        };
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));

        let stats_bgs = self
            .slots
            .iter()
            .take(n_slots)
            .map(|slot| {
                create_bind_group_buffers(
                    &self.device,
                    "wstats-bg",
                    &self.bgl,
                    [
                        &self.params_buf,
                        slot.src_buf.get(),
                        self.cov_buf.get(),
                        self.row_area_buf.get(),
                        &slot.partials_buf,
                        &slot.resolved_buf,
                        &slot.hist_buf,
                        &slot.var_buf,
                    ],
                )
            })
            .collect();
        Ok((num_wg, stats_bgs))
    }

    fn execute_weighted_slots(
        &mut self,
        p: ExecuteWeightedSlotsParams<'_>,
    ) -> Result<Vec<GpuWeightedBandStats>, GpuError> {
        let ExecuteWeightedSlotsParams {
            n_slots,
            num_wg,
            n_bins,
            hist_range,
            percentiles,
            stats_bgs,
            expr_pass,
        } = p;
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wstats-batched-enc"),
            });
        for slot in self.slots.iter().take(n_slots) {
            enc.clear_buffer(&slot.hist_buf, 0, None);
        }
        if let Some((expr_wg, expr_bgs)) = expr_pass {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wstats-expr-eval-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_expr_eval);
            for bg in expr_bgs {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(expr_wg, 1, 1);
            }
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wstats-3stage-batched"),
                timestamp_writes: None,
            });
            for bg in stats_bgs {
                pass.set_bind_group(0, bg, &[]);
                pass.set_pipeline(&self.pipe_pass1);
                pass.dispatch_workgroups(num_wg, 1, 1);

                pass.set_pipeline(&self.pipe_finalize1);
                pass.dispatch_workgroups(1, 1, 1);

                pass.set_pipeline(&self.pipe_pass2);
                pass.dispatch_workgroups(num_wg, 1, 1);
            }
        }
        let var_copy_bytes = (num_wg as u64) * MOMENT_BYTES as u64;
        let per_band_bytes = RESOLVED_BYTES + HIST_BYTES + var_copy_bytes;
        for (bi, slot) in self.slots.iter().take(n_slots).enumerate() {
            let dst_off = (bi as u64) * per_band_bytes;
            enc.copy_buffer_to_buffer(
                &slot.resolved_buf,
                0,
                self.staging_buf.get(),
                dst_off,
                RESOLVED_BYTES,
            );
            enc.copy_buffer_to_buffer(
                &slot.hist_buf,
                0,
                self.staging_buf.get(),
                dst_off + RESOLVED_BYTES,
                HIST_BYTES,
            );
            enc.copy_buffer_to_buffer(
                &slot.var_buf,
                0,
                self.staging_buf.get(),
                dst_off + RESOLVED_BYTES + HIST_BYTES,
                var_copy_bytes,
            );
        }

        let _sub_idx = self.queue.submit(Some(enc.finish()));
        let total_readback = per_band_bytes * (n_slots as u64);
        let stride_bytes = per_band_bytes as usize;
        let res =
            self.poller
                .readback_staging(self.staging_buf.get_mut(), total_readback, |mapped| {
                    let mut results = Vec::with_capacity(n_slots);
                    for bi in 0..n_slots {
                        let off = bi * stride_bytes;
                        let raw = &mapped[off..off + stride_bytes];
                        let flag =
                            RESOLVED_BYTES as usize + 4 * CDF_BINS * std::mem::size_of::<u32>();
                        if raw[flag..flag + 4] != [0; 4] {
                            return Err(GpuError::Unsupported(
                                "weighted sample grouping exceeded the GPU table probe limit"
                                    .into(),
                            ));
                        }
                        results.push(decode_weighted_readback(
                            raw,
                            num_wg as usize,
                            n_bins,
                            hist_range,
                            percentiles,
                        ));
                    }
                    Ok(results)
                });
        let used_oversized = std::mem::take(&mut self.used_oversized_this_job);
        if res.is_ok() {
            self.maybe_shrink_oversized(used_oversized);
        }
        res?
    }

    fn maybe_shrink_oversized(&mut self, used_oversized: bool) {
        let is_oversized = self.cov_buf.capacity() > MAX_RETAINED_ELEMS
            || self.row_area_buf.capacity() > MAX_RETAINED_ELEMS
            || self.raw_bands_buf.capacity() > MAX_RETAINED_RAW_BANDS_ELEMS
            || self.instrs_buf.capacity() > MAX_RETAINED_INSTRS
            || self.staging_buf.capacity() > MAX_RETAINED_SLOTS
            || self.slots.len() > MAX_RETAINED_SLOTS
            || self
                .slots
                .iter()
                .any(|s| s.src_buf.capacity() > MAX_RETAINED_ELEMS);
        if !self
            .shrink_tracker
            .record_completion(is_oversized, used_oversized)
        {
            return;
        }
        let device = &self.device;
        COV_SPEC.shrink(device, &mut self.cov_buf);
        ROW_AREA_SPEC.shrink(device, &mut self.row_area_buf);
        RAW_BANDS_SPEC.shrink(device, &mut self.raw_bands_buf);
        INSTRS_SPEC.shrink(device, &mut self.instrs_buf);
        if self.slots.len() > MAX_RETAINED_SLOTS {
            self.slots.truncate(MAX_RETAINED_SLOTS);
        }
        for slot in &mut self.slots {
            SRC_SPEC.shrink(device, &mut slot.src_buf);
        }
        STAGING_SPEC.shrink(device, &mut self.staging_buf);
    }

    /// 1-pass fused GPU expression VM + exact weighted zonal statistics across `E` expressions
    /// over `1..=8` shared raw input bands in **1 `CommandEncoder` → 1 `queue.submit()` →
    /// 1 `map_async()`** (uploads `raw_bands`, `covs`, and `row_areas` ONCE; zero CPU expression
    /// evaluation, zero `E × N` CPU expression buffers, and only `E × 24 KiB` readback).
    ///
    /// Each entry in `exprs` is `(instructions, band_mask)` where `LoadBand(slot)` indexes
    /// `raw_bands[slot]` (`0..raw_bands.len()`) and `band_mask` has bit `slot` set for every
    /// band referenced by that expression (so pixels where any referenced band is non-finite are
    /// masked out to match CPU `all_valid` semantics).
    pub fn reduce_weighted_exprs(
        &mut self,
        raw_bands: &[&[f32]],
        exprs: &[(&[GpuInstr], u32)],
        req: WeightedStatsRequest<'_>,
    ) -> Result<Vec<GpuWeightedBandStats>, GpuError> {
        let WeightedStatsRequest {
            covs,
            win_w,
            row_areas,
            area_weighted,
            cov_eps,
            pixel_set_eps,
            num_bins,
            hist_range,
            percentiles,
        } = req;
        self.health.check()?;
        let len = covs.len();
        const MAX_HIST_PIXELS: usize = (u32::MAX / 64) as usize;
        if len == 0
            || len > MAX_HIST_PIXELS
            || win_w == 0
            || row_areas.len() < len.div_ceil(win_w)
            || raw_bands.is_empty()
            || raw_bands.len() > crate::expr::GPU_MAX_BANDS
            || exprs.is_empty()
        {
            return Err(GpuError::InvalidDimensions(format!(
                "weighted expr stats requires 1..={} raw bands, non-empty exprs, covs, win_w, and valid row_areas",
                crate::expr::GPU_MAX_BANDS,
            )));
        }
        let max_elems = (self.max_storage_bytes / 4) as usize;
        for b in raw_bands {
            if b.len() != len {
                return Err(GpuError::InvalidDimensions(
                    "weighted expr stats raw band length mismatch".into(),
                ));
            }
        }
        let total_raw_elems = len
            .checked_mul(raw_bands.len())
            .ok_or_else(|| GpuError::InvalidDimensions("raw bands elems overflow".into()))?;
        let total_raw_bytes = (total_raw_elems as u64) * 4;
        if total_raw_bytes > self.max_storage_bytes {
            return Err(GpuError::InvalidDimensions(format!(
                "raw bands buffer {total_raw_bytes} B exceeds adapter limit {} B",
                self.max_storage_bytes
            )));
        }
        let total_instrs: usize = exprs.iter().map(|(ins, _)| ins.len()).sum();
        if total_instrs == 0 {
            return Err(GpuError::InvalidDimensions(
                "weighted expr stats requires non-empty instructions".into(),
            ));
        }

        let n_bins = num_bins.clamp(1, 1000);
        let expr_wg = ((len as u32).div_ceil(256)).clamp(1, 65535);
        let n_exprs = exprs.len();

        let (num_wg, stats_bgs) = self.prepare_weighted_common(PrepareWeightedCommonParams {
            n_slots: n_exprs,
            len,
            win_w,
            covs,
            row_areas,
            area_weighted,
            cov_eps,
            pixel_set_eps,
            n_bins,
            hist_range,
            max_elems,
        })?;
        if total_raw_elems > MAX_RETAINED_RAW_BANDS_ELEMS || total_instrs > MAX_RETAINED_INSTRS {
            self.used_oversized_this_job = true;
        }
        RAW_BANDS_SPEC.grow_exact(&self.device, &mut self.raw_bands_buf, total_raw_elems)?;
        INSTRS_SPEC.grow_pow2(
            &self.device,
            &mut self.instrs_buf,
            total_instrs.max(64),
            None,
        )?;

        // Upload shared raw bands + packed instructions ONCE!
        let band_bytes = (len * 4) as u64;
        for (bi, &band) in raw_bands.iter().enumerate() {
            self.queue.write_buffer(
                self.raw_bands_buf.get(),
                (bi as u64) * band_bytes,
                bytemuck::cast_slice(band),
            );
        }

        let mut packed_instrs = Vec::with_capacity(total_instrs);
        let mut expr_ranges = Vec::with_capacity(n_exprs);
        for &(ins, band_mask) in exprs {
            let start = packed_instrs.len() as u32;
            packed_instrs.extend_from_slice(ins);
            let end = packed_instrs.len() as u32;
            expr_ranges.push((start, end, band_mask));
        }
        self.queue.write_buffer(
            self.instrs_buf.get(),
            0,
            bytemuck::cast_slice(&packed_instrs),
        );

        let mut expr_bgs = Vec::with_capacity(n_exprs);
        for (ei, &(pc_start, pc_end, band_mask)) in expr_ranges.iter().enumerate() {
            let slot = &self.slots[ei];
            let ep = WeightedExprParams {
                len: len as u32,
                band_mask,
                pc_start,
                pc_end,
                cov_eps,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            self.queue
                .write_buffer(&slot.expr_params_buf, 0, bytemuck::bytes_of(&ep));
            expr_bgs.push(create_bind_group_buffers(
                &self.device,
                "wstats-expr-bg",
                &self.expr_bgl,
                [
                    &slot.expr_params_buf,
                    self.raw_bands_buf.get(),
                    self.cov_buf.get(),
                    self.instrs_buf.get(),
                    slot.src_buf.get(),
                ],
            ));
        }

        self.execute_weighted_slots(ExecuteWeightedSlotsParams {
            n_slots: n_exprs,
            num_wg,
            n_bins,
            hist_range,
            percentiles,
            stats_bgs: &stats_bgs,
            expr_pass: Some((expr_wg, &expr_bgs)),
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct PrepareWeightedCommonParams<'a> {
    n_slots: usize,
    len: usize,
    win_w: usize,
    covs: &'a [f32],
    row_areas: &'a [f32],
    area_weighted: bool,
    cov_eps: f32,
    pixel_set_eps: f32,
    n_bins: usize,
    hist_range: Option<(f64, f64)>,
    max_elems: usize,
}

#[derive(Debug, Clone, Copy)]
struct ExecuteWeightedSlotsParams<'a> {
    n_slots: usize,
    num_wg: u32,
    n_bins: usize,
    hist_range: Option<(f64, f64)>,
    percentiles: &'a [f64],
    stats_bgs: &'a [wgpu::BindGroup],
    expr_pass: Option<(u32, &'a [wgpu::BindGroup])>,
}

fn decode_weighted_readback(
    raw: &[u8],
    num_wg: usize,
    n_bins: usize,
    hist_range: Option<(f64, f64)>,
    percentiles: &[f64],
) -> GpuWeightedBandStats {
    let rb = RESOLVED_BYTES as usize;
    let hb = HIST_BYTES as usize;
    let resolved: &WeightedResolved = bytemuck::from_bytes(&raw[..rb]);
    let hist_u32: &[u32] = bytemuck::cast_slice(&raw[rb..rb + hb]);
    let moments: &[[f32; 2]] = bytemuck::cast_slice(&raw[rb + hb..rb + hb + num_wg * MOMENT_BYTES]);

    let valid_pixels = resolved.valid_px as usize;
    let masked_pixels = resolved.masked_px as usize;
    let w_total = resolved.w_total as f64;
    if valid_pixels == 0 || w_total <= 0.0 {
        return GpuWeightedBandStats {
            valid_pixels: 0,
            masked_pixels,
            count_cov: 0.0,
            sum_cov: 0.0,
            w_total: 0.0,
            area_valid_m2: 0.0,
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            std: 0.0,
            median: 0.0,
            majority: 0.0,
            minority: 0.0,
            unique_bins: 0,
            percentiles: percentiles.iter().map(|&p| (p, 0.0)).collect(),
            hist_counts: vec![0.0; n_bins],
            hist_edges: vec![0.0; n_bins + 1],
        };
    }

    let min_v = resolved.min_val as f64;
    let max_v = resolved.max_val as f64;
    // The rounded first-pass mean is only an anchor. Remove the residual
    // mean *after* merging all workgroups, including between-group variance.
    let (first, second) = moments.iter().fold((0.0, 0.0), |(s, q), &[x, y]| {
        (s + f64::from(x), q + f64::from(y))
    });
    let offset = first / w_total;
    let scale = f64::from(resolved.moment_scale.max(1.0));
    let mean = f64::from(resolved.mean) + offset * scale;
    let std = (second / w_total - offset * offset).max(0.0).sqrt() * scale;

    let mut groups: Vec<_> = (0..CDF_BINS)
        .filter_map(|i| {
            let key = hist_u32[3 * CDF_BINS + i].checked_sub(1)?;
            let mass = f32::from_bits(hist_u32[CDF_BINS + i]);
            let coverage = f32::from_bits(hist_u32[2 * CDF_BINS + i]);
            Some((
                f64::from(f32::from_bits(key)),
                f64::from(mass),
                f64::from(coverage),
            ))
        })
        .collect();
    groups.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let total_mass: f64 = groups.iter().map(|(_, w, _)| w).sum();
    // Match exactcover's empirical CDF. Only an exact boundary between
    // positive masses averages adjacent values. Pin p100 even if sums round.
    let quantile = |pct: f64| {
        let q = (pct / 100.0).clamp(0.0, 1.0);
        let mut positive = groups.iter().copied().filter(|&(_, w, _)| w > 0.0);
        if q >= 1.0 {
            return positive.next_back().map_or(min_v, |(v, _, _)| v);
        }
        let target = q * total_mass;
        let (mut cum, mut prev_v) = (0.0, min_v);
        for (v, w, _) in positive {
            if target == cum {
                return if cum == 0.0 { v } else { prev_v.midpoint(v) };
            }
            cum += w;
            if target < cum {
                return v;
            }
            prev_v = v;
        }
        prev_v
    };
    let median = quantile(50.0);
    let pct_out = percentiles.iter().map(|&p| (p, quantile(p))).collect();
    let (mut majority, mut minority, mut unique_bins) = (min_v, min_v, 0);
    let (mut most, mut least) = (0.0, f64::INFINITY);
    for (v, _, coverage) in groups.into_iter().filter(|&(_, _, c)| c > 0.0) {
        unique_bins += 1;
        if coverage > most {
            majority = v;
            most = coverage;
        }
        if coverage < least {
            minority = v;
            least = coverage;
        }
    }

    let hist_edges = histogram_edges(hist_range, min_v, max_v, n_bins);
    let hist_counts = hist_u32[..n_bins]
        .iter()
        .map(|&bits| f64::from(f32::from_bits(bits)))
        .collect();

    GpuWeightedBandStats {
        valid_pixels,
        masked_pixels,
        count_cov: resolved.c_total as f64,
        sum_cov: resolved.c_sum as f64,
        w_total,
        area_valid_m2: resolved.area_valid as f64,
        min: min_v,
        max: max_v,
        mean,
        std,
        median,
        majority,
        minority,
        unique_bins,
        percentiles: pct_out,
        hist_counts,
        hist_edges,
    }
}

#[cfg(test)]
include!("weighted_stats/layout_tests.rs");

#[cfg(test)]
mod tests;
