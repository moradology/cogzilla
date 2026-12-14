//! Single-Submit GPU Raster Band Statistics, Shared-Memory Atomic Histogram & Percentile CDF.
//!
//! Executes all 3 WGSL stages inside **ONE `wgpu::CommandEncoder` → ONE `queue.submit()` →
//! ONE 12 KB `map_async()`** with zero CPU round-trips between passes:
//! 1. **Stage 1 (`stats_reduce_pass1`)**: Grid-stride workgroup reduction (Kahan sum, min, max, count).
//! 2. **Stage 1b (`stats_finalize_pass1`)**: Single-workgroup GPU reduction of `<= 1024` partials →
//!    `ResolvedStats` (`min`, `max`, `mean`, `valid_count`, histogram spans).
//! 3. **Stage 2 (`stats_hist_pass2`)**: 9 KB workgroup-privatized shared-memory atomic histograms
//!    (user `N`-bin + 1024-bin percentile CDF) + exact centered 2-pass variance (`std`).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::context::{GpuContext, GpuError, GpuHealth};
use crate::resample::GpuSlab;
use crate::wgpu_util::{
    BufSpec, IdleShrinkTracker, ShrinkableBuffer, create_bind_group_buffers, create_buf,
    create_compute_pipeline, create_uniform_buf, encode_compute_pass,
};

pub(crate) const MAX_WG: u32 = 1024;
pub(crate) const CDF_BINS: usize = 1024;
const MAX_RETAINED_SRC_ELEMS: usize = 1024 * 1024;
const SRC_BUF_SPEC: BufSpec = BufSpec {
    label: "cogzilla-stats-src",
    elem_bytes: std::mem::size_of::<f32>(),
    min_bytes: std::mem::size_of::<f32>(),
    usage: wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST),
    max_retained: MAX_RETAINED_SRC_ELEMS,
};

/// Inclusive membership in the original f64 range.
pub(crate) fn membership_bounds(lo: f64, hi: f64) -> (f32, f32) {
    let (a, b) = (lo as f32, hi as f32);
    (
        if f64::from(a) < lo { a.next_up() } else { a },
        if f64::from(b) > hi { b.next_down() } else { b },
    )
}

pub(crate) fn histogram_edges(
    range: Option<(f64, f64)>,
    min: f64,
    max: f64,
    bins: usize,
) -> Vec<f64> {
    let (lo, hi) = range.unwrap_or((min, max));
    let n = bins as f64;
    let mut edges = Vec::with_capacity(bins + 1);
    edges.push(lo);
    for i in 1..bins {
        let k = i as f64;
        let edge = if range.is_some() {
            let span = hi - lo;
            if (span * k).is_finite() {
                lo + span * k / n
            } else {
                lo * ((n - k) / n) + hi * (k / n)
            }
        } else {
            // Auto endpoints are f32. Both integer products are exact in f64.
            // Match the shader's cross multiplication even if a very small
            // addend would disappear at an exactly representable f32 sample.
            let a = lo * (n - k);
            let b = hi * k;
            let sum = a + b;
            let edge = sum / n;
            let (large, small) = if a.abs() >= b.abs() { (a, b) } else { (b, a) };
            let residual = small - (sum - large);
            if residual > 0.0 && edge == f64::from(edge as f32) && sum == edge * n {
                edge.next_up()
            } else {
                edge
            }
        };
        edges.push(edge);
    }
    edges.push(hi);
    edges
}

/// The least f32 >= each interior edge implements exactly the f64 comparison.
/// Pack four per vector for WGSL uniform array alignment.
pub(crate) fn histogram_thresholds(
    range: Option<(f64, f64)>,
    bins: usize,
) -> [[f32; 4]; CDF_BINS / 4] {
    let mut out = [[0.0; 4]; CDF_BINS / 4];
    if range.is_some() {
        let edges = histogram_edges(range, 0.0, 0.0, bins);
        for i in 1..bins {
            out[i / 4][i % 4] = membership_bounds(edges[i], edges[i]).0;
        }
    }
    out
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct StatsParams {
    pub(crate) len: u32,
    pub(crate) num_wg: u32,
    pub(crate) has_nodata: u32,
    pub(crate) num_bins: u32,
    pub(crate) width: u32,
    pub(crate) stride: u32,
    pub(crate) member_min: f32,
    pub(crate) member_max: f32,
    pub(crate) has_hist_range: u32,
    pub(crate) nodata_val: f32,
    pub(crate) h_min: f32,
    pub(crate) h_max: f32,
    pub(crate) thresholds: [[f32; 4]; CDF_BINS / 4],
}

impl StatsParams {
    pub(crate) fn new(
        len: usize,
        (width, stride): (u32, u32),
        nodata: Option<f32>,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
    ) -> Result<Self, GpuError> {
        let len = u32::try_from(len)
            .map_err(|_| GpuError::InvalidDimensions("stats len exceeds u32::MAX".into()))?;
        let (lo, hi) = hist_range.unwrap_or_default();
        let (member_min, member_max) = membership_bounds(lo, hi);
        Ok(Self {
            len,
            num_wg: len.div_ceil(256 * 16).clamp(1, MAX_WG),
            has_nodata: u32::from(nodata.is_some()),
            num_bins: num_bins.clamp(1, CDF_BINS) as u32,
            width,
            stride,
            member_min,
            member_max,
            has_hist_range: u32::from(hist_range.is_some()),
            nodata_val: nodata.unwrap_or_default(),
            h_min: lo as f32,
            h_max: hi as f32,
            thresholds: histogram_thresholds(hist_range, num_bins.clamp(1, CDF_BINS)),
        })
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct PartialStats {
    pub(crate) min_val: f32,
    pub(crate) max_val: f32,
    pub(crate) sum: f32,
    pub(crate) count: u32,
    pub(crate) anchor: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct ResolvedStats {
    pub(crate) min_val: f32,
    pub(crate) max_val: f32,
    pub(crate) sum: f32,
    pub(crate) mean: f32,
    pub(crate) p_inv_span: f32,
    pub(crate) h_min: f32,
    pub(crate) h_max: f32,
    pub(crate) h_inv_span: f32,
    pub(crate) valid_count: u32,
    pub(crate) anchor: f32,
    pub(crate) _pad1: u32,
    pub(crate) _pad2: u32,
}

/// Complete TiTiler-compatible band statistics computed on the GPU.
#[derive(Debug, Clone)]
pub struct GpuBandStats {
    pub total_pixels: usize,
    pub valid_pixels: usize,
    pub masked_pixels: usize,
    pub valid_percent: f64,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub mean: Option<f64>,
    pub sum: f64,
    pub std: Option<f64>,
    pub median: Option<f64>,
    pub majority: Option<f64>,
    pub minority: Option<f64>,
    pub unique_bins: usize,
    pub percentiles: Vec<(f64, Option<f64>)>,
    pub hist_counts: Vec<u64>,
    pub hist_edges: Vec<f64>,
}

/// Immutable compiled WGSL compute pipelines and bind-group layout for 3-stage GPU band
/// statistics (`stats.wgsl`).
///
/// Shared via `Arc` between [`GpuStatsReducer`] and [`crate::GpuCoalescer`] so startup compiles
/// the shader once instead of twice.
pub struct StatsPipeline {
    pub(crate) bgl: wgpu::BindGroupLayout,
    pub(crate) pipe_pass1: wgpu::ComputePipeline,
    pub(crate) pipe_finalize1: wgpu::ComputePipeline,
    pub(crate) pipe_pass2: wgpu::ComputePipeline,
}

impl std::fmt::Debug for StatsPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StatsPipeline").finish_non_exhaustive()
    }
}

impl StatsPipeline {
    /// Compile `stats.wgsl` and its 3 reduction/histogram pipelines on `device`.
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cogzilla-stats-wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::STATS_WGSL.into()),
        });

        use crate::wgpu_util::{bgl_storage_ro, bgl_storage_rw, bgl_uniform};
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cogzilla-stats-bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage_ro(1),
                bgl_storage_rw(2),
                bgl_storage_rw(3),
                bgl_storage_rw(4),
                bgl_storage_rw(5),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cogzilla-stats-pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let mk_pipe =
            |label: &str, entry: &str| create_compute_pipeline(device, label, &pl, &shader, entry);
        let pipe_pass1 = mk_pipe("cogzilla-stats-pass1", "stats_reduce_pass1");
        let pipe_finalize1 = mk_pipe("cogzilla-stats-finalize1", "stats_finalize_pass1");
        let pipe_pass2 = mk_pipe("cogzilla-stats-pass2", "stats_hist_pass2");
        Self {
            bgl,
            pipe_pass1,
            pipe_finalize1,
            pipe_pass2,
        }
    }
}

/// Shared 5-buffer working set for the 3-stage `stats.wgsl` reduction,
/// reused by both [`GpuStatsReducer`] and the coalescer's `JobSlot`.
pub(crate) struct StatsBuffers {
    pub(crate) params_buf: wgpu::Buffer,
    pub(crate) partials_buf: wgpu::Buffer,
    pub(crate) resolved_buf: wgpu::Buffer,
    pub(crate) hist_buf: wgpu::Buffer,
    pub(crate) var_buf: wgpu::Buffer,
}

impl StatsBuffers {
    pub(crate) const RESOLVED_BYTES: u64 = std::mem::size_of::<ResolvedStats>() as u64;
    pub(crate) const HIST_BYTES: u64 = (2 * CDF_BINS * std::mem::size_of::<u32>()) as u64;
    pub(crate) const MAX_VAR_BYTES: u64 = (MAX_WG as usize * std::mem::size_of::<f32>()) as u64;
    pub(crate) const MAX_STAGING_BYTES: u64 =
        Self::RESOLVED_BYTES + Self::HIST_BYTES + Self::MAX_VAR_BYTES;

    pub(crate) fn new(device: &wgpu::Device, label_prefix: &str) -> Self {
        let storage_src = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let partials_bytes = (MAX_WG as usize * std::mem::size_of::<PartialStats>()) as u64;
        Self {
            params_buf: create_uniform_buf::<StatsParams>(
                device,
                &format!("{label_prefix}-params"),
            ),
            partials_buf: create_buf(
                device,
                &format!("{label_prefix}-partials"),
                partials_bytes,
                wgpu::BufferUsages::STORAGE,
            ),
            resolved_buf: create_buf(
                device,
                &format!("{label_prefix}-resolved"),
                Self::RESOLVED_BYTES,
                storage_src,
            ),
            hist_buf: create_buf(
                device,
                &format!("{label_prefix}-hist"),
                Self::HIST_BYTES,
                storage_src | wgpu::BufferUsages::COPY_DST,
            ),
            var_buf: create_buf(
                device,
                &format!("{label_prefix}-var"),
                Self::MAX_VAR_BYTES,
                storage_src,
            ),
        }
    }

    pub(crate) fn create_bind_group(
        &self,
        device: &wgpu::Device,
        label: &str,
        bgl: &wgpu::BindGroupLayout,
        src_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        create_bind_group_buffers(
            device,
            label,
            bgl,
            [
                &self.params_buf,
                src_buf,
                &self.partials_buf,
                &self.resolved_buf,
                &self.hist_buf,
                &self.var_buf,
            ],
        )
    }

    /// Copy `[ResolvedStats | hist_out | var_partials[..num_wg]]` into `staging_buf`
    /// at `dst_byte_offset`, returning total bytes copied.
    pub(crate) fn copy_to_staging(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        staging_buf: &wgpu::Buffer,
        dst_byte_offset: u64,
        num_wg: u32,
    ) -> u64 {
        let var_bytes = (num_wg as usize * std::mem::size_of::<f32>()) as u64;
        encoder.copy_buffer_to_buffer(
            &self.resolved_buf,
            0,
            staging_buf,
            dst_byte_offset,
            Self::RESOLVED_BYTES,
        );
        encoder.copy_buffer_to_buffer(
            &self.hist_buf,
            0,
            staging_buf,
            dst_byte_offset + Self::RESOLVED_BYTES,
            Self::HIST_BYTES,
        );
        encoder.copy_buffer_to_buffer(
            &self.var_buf,
            0,
            staging_buf,
            dst_byte_offset + Self::RESOLVED_BYTES + Self::HIST_BYTES,
            var_bytes,
        );
        Self::RESOLVED_BYTES + Self::HIST_BYTES + var_bytes
    }
}

/// Single-submit GPU raster statistics & histogram reducer.
pub struct GpuStatsReducer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    health: Arc<GpuHealth>,
    poller: Arc<crate::wgpu_util::GpuCompletionPoller>,
    pipeline: Arc<StatsPipeline>,
    bufs: StatsBuffers,
    src_buf: ShrinkableBuffer<wgpu::Buffer>,
    staging_buf: wgpu::Buffer,
    shrink_tracker: IdleShrinkTracker,
    used_oversized_src_this_job: bool,
}

impl std::fmt::Debug for GpuStatsReducer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuStatsReducer")
            .field("src_cap_elems", &self.src_buf.capacity())
            .finish_non_exhaustive()
    }
}

impl GpuStatsReducer {
    pub fn new(ctx: &GpuContext) -> Self {
        let pipeline = Arc::new(StatsPipeline::new(&ctx.device));
        Self::with_pipeline(ctx, pipeline)
    }

    /// Construct a `GpuStatsReducer` reusing a precompiled [`StatsPipeline`].
    pub fn with_pipeline(ctx: &GpuContext, pipeline: Arc<StatsPipeline>) -> Self {
        let device = Arc::clone(&ctx.device);
        let queue = Arc::clone(&ctx.queue);
        let health = ctx.health_handle();
        let poller = ctx.poller();

        let bufs = StatsBuffers::new(&device, "cogzilla-stats");
        let src_buf = SRC_BUF_SPEC.new_shrinkable(&device);
        // Single packed staging buffer: [ResolvedStats (48 B) | hist_out (8192 B) | var_partials (<=4096 B)]
        let staging_buf = create_buf(
            &device,
            "cogzilla-stats-staging",
            StatsBuffers::MAX_STAGING_BYTES,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );

        Self {
            device,
            queue,
            health,
            poller,
            pipeline,
            bufs,
            src_buf,
            staging_buf,
            shrink_tracker: IdleShrinkTracker::new(),
            used_oversized_src_this_job: false,
        }
    }

    /// Shared handle to the compiled statistics pipelines used by this reducer.
    #[inline]
    pub fn pipeline(&self) -> &Arc<StatsPipeline> {
        &self.pipeline
    }

    /// Compute full band statistics, histogram, and percentiles from a host `f32` slice
    /// in a single GPU submission.
    pub fn reduce_f32(
        &mut self,
        pixels: &[f32],
        nodata: Option<f32>,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
        percentiles: &[f64],
    ) -> Result<GpuBandStats, GpuError> {
        self.health.check()?;
        if pixels.is_empty() {
            return Ok(empty_stats(0, percentiles));
        }
        let needed_bytes = (pixels.len() as u64).saturating_mul(4);
        let max_binding = self.device.limits().max_storage_buffer_binding_size as u64;
        if needed_bytes > max_binding {
            return Err(GpuError::InvalidDimensions(format!(
                "stats input ({needed_bytes} bytes) exceeds adapter max_storage_buffer_binding_size ({max_binding} bytes)"
            )));
        }
        SRC_BUF_SPEC.grow_pow2(
            &self.device,
            &mut self.src_buf,
            pixels.len(),
            Some((max_binding / 4) as usize),
        )?;
        self.used_oversized_src_this_job = pixels.len() > MAX_RETAINED_SRC_ELEMS;
        self.queue
            .write_buffer(self.src_buf.get(), 0, bytemuck::cast_slice(pixels));
        let src_buf = self.src_buf.get().clone();
        self.reduce_buffer(
            &src_buf,
            pixels.len(),
            nodata,
            num_bins,
            hist_range,
            percentiles,
        )
    }

    fn maybe_shrink_oversized(&mut self, used_oversized: bool) {
        if !self.shrink_tracker.record_completion(
            self.src_buf.capacity() > MAX_RETAINED_SRC_ELEMS,
            used_oversized,
        ) {
            return;
        }
        SRC_BUF_SPEC.shrink(&self.device, &mut self.src_buf);
    }

    /// Compute full band statistics directly on a GPU-resident `GpuSlab` (zero CPU→GPU upload!).
    pub fn reduce_slab(
        &mut self,
        slab: &GpuSlab,
        nodata: Option<f32>,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
        percentiles: &[f64],
    ) -> Result<GpuBandStats, GpuError> {
        self.health.check()?;
        let len = (slab.width as usize).saturating_mul(slab.height as usize);
        if len == 0 {
            return Ok(empty_stats(0, percentiles));
        }
        let params =
            StatsParams::new(len, (slab.width, slab.stride), nodata, num_bins, hist_range)?;
        self.reduce_rows(&slab.buffer, params, hist_range, percentiles)
    }

    /// Compute full band statistics directly on an arbitrary GPU `STORAGE` buffer of `f32` pixels
    /// in **one single GPU submission** (zero CPU→GPU upload, 12 KB total readback).
    pub fn reduce_buffer(
        &mut self,
        src_buf: &wgpu::Buffer,
        len: usize,
        nodata: Option<f32>,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
        percentiles: &[f64],
    ) -> Result<GpuBandStats, GpuError> {
        self.health.check()?;
        let params = StatsParams::new(len, (1, 1), nodata, num_bins, hist_range)?;
        self.reduce_rows(src_buf, params, hist_range, percentiles)
    }

    fn reduce_rows(
        &mut self,
        src_buf: &wgpu::Buffer,
        params: StatsParams,
        hist_range: Option<(f64, f64)>,
        percentiles: &[f64],
    ) -> Result<GpuBandStats, GpuError> {
        let num_wg = params.num_wg;
        let n_bins = params.num_bins;
        let len = params.len as usize;
        self.queue
            .write_buffer(&self.bufs.params_buf, 0, bytemuck::bytes_of(&params));

        let bg = self.bufs.create_bind_group(
            &self.device,
            "cogzilla-stats-bg",
            &self.pipeline.bgl,
            src_buf,
        );

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cogzilla-stats-enc"),
            });
        encoder.clear_buffer(&self.bufs.hist_buf, 0, None);
        encode_compute_pass(
            &mut encoder,
            "cogzilla-stats-pass1",
            &self.pipeline.pipe_pass1,
            &bg,
            (num_wg, 1, 1),
        );
        encode_compute_pass(
            &mut encoder,
            "cogzilla-stats-finalize1",
            &self.pipeline.pipe_finalize1,
            &bg,
            (1, 1, 1),
        );
        encode_compute_pass(
            &mut encoder,
            "cogzilla-stats-pass2",
            &self.pipeline.pipe_pass2,
            &bg,
            (num_wg, 1, 1),
        );
        let total_readback = self
            .bufs
            .copy_to_staging(&mut encoder, &self.staging_buf, 0, num_wg);
        self.queue.submit(Some(encoder.finish()));

        let res = self
            .poller
            .readback_staging(&mut self.staging_buf, total_readback, |mapped| {
                decode_stats_readback(mapped, len, n_bins as usize, hist_range, percentiles)
            });
        let used_oversized = std::mem::take(&mut self.used_oversized_src_this_job);
        if res.is_ok() {
            self.maybe_shrink_oversized(used_oversized);
        }
        res
    }
}

/// Decode the packed 12 KB readback buffer (`[ResolvedStats | hist_out | var_partials]`)
/// emitted by `GpuStatsReducer` or `CoalescedJob::with_stats` into a `GpuBandStats`.
pub fn decode_stats_readback(
    bytes: &[u8],
    total_pixels: usize,
    num_bins: usize,
    hist_range: Option<(f64, f64)>,
    percentiles: &[f64],
) -> GpuBandStats {
    let rb = std::mem::size_of::<ResolvedStats>();
    let hb = 2 * CDF_BINS * std::mem::size_of::<u32>();
    if bytes.len() < rb + hb || !(bytes.len() - rb - hb).is_multiple_of(4) {
        return empty_stats(total_pixels, percentiles);
    }
    let n_bins = num_bins.clamp(1, CDF_BINS);
    let res: ResolvedStats = bytemuck::pod_read_unaligned(&bytes[..rb]);
    let valid_px = res.valid_count as usize;
    if valid_px == 0 {
        return empty_stats(total_pixels, percentiles);
    }
    let h_owned: Vec<u32>;
    let h_all: &[u32] = match bytemuck::try_cast_slice(&bytes[rb..rb + hb]) {
        Ok(s) => s,
        Err(_) => {
            h_owned = bytes[rb..rb + hb]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            &h_owned
        }
    };
    let v_owned: Vec<f32>;
    let v_all: &[f32] = match bytemuck::try_cast_slice(&bytes[rb + hb..]) {
        Ok(s) => s,
        Err(_) => {
            v_owned = bytes[rb + hb..]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            &v_owned
        }
    };
    let hist_counts: Vec<u64> = h_all[..n_bins].iter().map(|&c| c as u64).collect();
    let cdf_counts: Vec<u64> = h_all[CDF_BINS..2 * CDF_BINS]
        .iter()
        .map(|&c| c as u64)
        .collect();
    let var_sum: f64 = v_all.iter().map(|&x| x as f64).sum();

    let min_v = res.min_val as f64;
    let max_v = res.max_val as f64;
    let sum = f64::from(res.anchor) * valid_px as f64 + f64::from(res.sum);
    let mean = sum / valid_px as f64;
    let std_dev = (var_sum / valid_px as f64).sqrt();
    let median = Some(cdf_percentile(
        &cdf_counts,
        valid_px as u64,
        min_v,
        max_v,
        50.0,
    ));
    let p_vals = percentiles
        .iter()
        .map(|&p| {
            (
                p,
                Some(cdf_percentile(
                    &cdf_counts,
                    valid_px as u64,
                    min_v,
                    max_v,
                    p,
                )),
            )
        })
        .collect();
    let hist_edges = if hist_range.is_none() && min_v == max_v {
        histogram_edges(Some((min_v, min_v + 1e-12)), min_v, max_v, n_bins)
    } else {
        histogram_edges(hist_range, min_v, max_v, n_bins)
    };
    let masked_pixels = total_pixels.saturating_sub(valid_px);
    let valid_percent = if total_pixels > 0 {
        ((valid_px as f64 / total_pixels as f64) * 100.0 * 100.0).round_ties_even() / 100.0
    } else {
        0.0
    };

    let mut maj_cnt = 0u64;
    let mut maj_bin = 0usize;
    let mut min_cnt = u64::MAX;
    let mut min_bin = 0usize;
    let mut unique_bins = 0usize;
    for (i, &c) in cdf_counts.iter().enumerate() {
        if c > 0 {
            unique_bins += 1;
            if c > maj_cnt {
                maj_cnt = c;
                maj_bin = i;
            }
            if c < min_cnt {
                min_cnt = c;
                min_bin = i;
            }
        }
    }
    let bin_w = (max_v - min_v) / (CDF_BINS as f64);
    let majority = Some(min_v + (maj_bin as f64 + 0.5) * bin_w);
    let minority = Some(min_v + (min_bin as f64 + 0.5) * bin_w);

    GpuBandStats {
        total_pixels,
        valid_pixels: valid_px,
        masked_pixels,
        valid_percent,
        min: Some(min_v),
        max: Some(max_v),
        mean: Some(mean),
        sum,
        std: Some(std_dev),
        median,
        majority,
        minority,
        unique_bins,
        percentiles: p_vals,
        hist_counts,
        hist_edges,
    }
}

fn cdf_percentile(cdf: &[u64], total: u64, min_v: f64, max_v: f64, p: f64) -> f64 {
    if total == 0 || max_v <= min_v || p <= 0.0 {
        return min_v;
    }
    if p >= 100.0 {
        return max_v;
    }
    let rank = (((p.clamp(0.0, 100.0) / 100.0) * total as f64).ceil() as u64).saturating_sub(1);
    let mut acc = 0u64;
    let span = max_v - min_v;
    let bin_w = span / (cdf.len() as f64);
    for (i, &c) in cdf.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let next = acc + c;
        if next > rank {
            if rank == 0 && i == 0 {
                return min_v;
            }
            if rank == total - 1 && i == cdf.len() - 1 {
                return max_v;
            }
            let frac = (rank - acc) as f64 / c as f64;
            return min_v + (i as f64 + frac) * bin_w;
        }
        acc = next;
    }
    max_v
}

fn empty_stats(total: usize, percentiles: &[f64]) -> GpuBandStats {
    GpuBandStats {
        total_pixels: total,
        valid_pixels: 0,
        masked_pixels: total,
        valid_percent: 0.0,
        min: None,
        max: None,
        mean: None,
        sum: 0.0,
        std: None,
        median: None,
        majority: None,
        minority: None,
        unique_bins: 0,
        percentiles: percentiles.iter().map(|&p| (p, None)).collect(),
        hist_counts: Vec::new(),
        hist_edges: Vec::new(),
    }
}

#[cfg(test)]
mod tests;
