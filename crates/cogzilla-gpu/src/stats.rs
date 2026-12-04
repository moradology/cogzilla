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
use crate::wgpu_util::{IdleShrinkTracker, create_buffer_checked};

pub(crate) const MAX_WG: u32 = 1024;
pub(crate) const CDF_BINS: usize = 1024;
const MAX_RETAINED_SRC_ELEMS: usize = 1024 * 1024;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct StatsParams {
    pub(crate) len: u32,
    pub(crate) num_wg: u32,
    pub(crate) has_nodata: u32,
    pub(crate) num_bins: u32,
    pub(crate) has_hist_range: u32,
    pub(crate) nodata_val: f32,
    pub(crate) h_min: f32,
    pub(crate) h_max: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct PartialStats {
    pub(crate) min_val: f32,
    pub(crate) max_val: f32,
    pub(crate) sum: f32,
    pub(crate) count: u32,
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
    pub(crate) _pad0: u32,
    pub(crate) _pad1: u32,
    pub(crate) _pad2: u32,
}

/// Complete TiTiler-compatible band statistics computed on the GPU (defined in `cogzilla-raster`).
pub use cogzilla_raster::GpuBandStats;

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

/// Single-submit GPU raster statistics & histogram reducer.
pub struct GpuStatsReducer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    health: Arc<GpuHealth>,
    poller: Arc<crate::wgpu_util::GpuCompletionPoller>,
    pipeline: Arc<StatsPipeline>,
    params_buf: wgpu::Buffer,
    src_buf: wgpu::Buffer,
    src_cap_elems: usize,
    partials_buf: wgpu::Buffer,
    resolved_buf: wgpu::Buffer,
    hist_buf: wgpu::Buffer,
    var_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    shrink_tracker: IdleShrinkTracker,
    used_oversized_src_this_job: bool,
}

impl std::fmt::Debug for GpuStatsReducer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuStatsReducer")
            .field("src_cap_elems", &self.src_cap_elems)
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

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-stats-params"),
            size: std::mem::size_of::<StatsParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let src_cap_elems = MAX_RETAINED_SRC_ELEMS;
        let src_buf = Self::alloc_src(&device, src_cap_elems);

        let partials_bytes = (MAX_WG as usize * std::mem::size_of::<PartialStats>()) as u64;
        let partials_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-stats-partials"),
            size: partials_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let resolved_bytes = std::mem::size_of::<ResolvedStats>() as u64;
        let resolved_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-stats-resolved"),
            size: resolved_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let hist_bytes = (2 * CDF_BINS * std::mem::size_of::<u32>()) as u64;
        let hist_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-stats-hist"),
            size: hist_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let var_bytes = (MAX_WG as usize * std::mem::size_of::<f32>()) as u64;
        let var_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-stats-var"),
            size: var_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Single packed staging buffer: [ResolvedStats (48 B) | hist_out (8192 B) | var_partials (<=4096 B)]
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-stats-staging"),
            size: resolved_bytes + hist_bytes + var_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            device,
            queue,
            health,
            poller,
            pipeline,
            params_buf,
            src_buf,
            src_cap_elems,
            partials_buf,
            resolved_buf,
            hist_buf,
            var_buf,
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

    fn alloc_src(device: &wgpu::Device, elems: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-stats-src"),
            size: (elems.max(1) * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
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
        if pixels.len() > self.src_cap_elems {
            let max_elems = (max_binding / 4) as usize;
            let next_cap = pixels.len().next_power_of_two().min(max_elems);
            self.src_buf = create_buffer_checked(
                &self.device,
                &wgpu::BufferDescriptor {
                    label: Some("cogzilla-stats-src"),
                    size: (next_cap.max(1) * std::mem::size_of::<f32>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )?;
            self.src_cap_elems = next_cap;
        }
        self.used_oversized_src_this_job = pixels.len() > MAX_RETAINED_SRC_ELEMS;
        self.queue
            .write_buffer(&self.src_buf, 0, bytemuck::cast_slice(pixels));
        let src_buf = self.src_buf.clone();
        self.reduce_buffer(&src_buf, pixels.len(), nodata, num_bins, hist_range, percentiles)
    }

    fn maybe_shrink_oversized(&mut self, used_oversized: bool) {
        if !self
            .shrink_tracker
            .record_completion(self.src_cap_elems > MAX_RETAINED_SRC_ELEMS, used_oversized)
        {
            return;
        }
        if let Ok(buf) = create_buffer_checked(
            &self.device,
            &wgpu::BufferDescriptor {
                label: Some("cogzilla-stats-src"),
                size: (MAX_RETAINED_SRC_ELEMS * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        ) {
            self.src_buf = buf;
            self.src_cap_elems = MAX_RETAINED_SRC_ELEMS;
        }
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
        let len = (slab.stride as usize).saturating_mul(slab.height as usize);
        if len == 0 {
            return Ok(empty_stats(0, percentiles));
        }
        self.reduce_buffer(
            &slab.buffer,
            len,
            nodata,
            num_bins,
            hist_range,
            percentiles,
        )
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
        let len_u32 = u32::try_from(len)
            .map_err(|_| GpuError::InvalidDimensions("stats len exceeds u32::MAX".into()))?;
        let num_wg = len_u32.div_ceil(256 * 16).clamp(1, MAX_WG);
        let n_bins = num_bins.clamp(1, CDF_BINS) as u32;
        let (hr_min, hr_max) = hist_range.unwrap_or((0.0, 0.0));

        let params = StatsParams {
            len: len_u32,
            num_wg,
            has_nodata: u32::from(nodata.is_some()),
            num_bins: n_bins,
            has_hist_range: u32::from(hist_range.is_some()),
            nodata_val: nodata.unwrap_or(0.0),
            h_min: hr_min as f32,
            h_max: hr_max as f32,
        };
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cogzilla-stats-bg"),
            layout: &self.pipeline.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.partials_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.resolved_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.hist_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.var_buf.as_entire_binding(),
                },
            ],
        });

        let resolved_bytes = std::mem::size_of::<ResolvedStats>() as u64;
        let hist_bytes = (2 * CDF_BINS * std::mem::size_of::<u32>()) as u64;
        let var_bytes = (num_wg as usize * std::mem::size_of::<f32>()) as u64;
        let total_readback = resolved_bytes + hist_bytes + var_bytes;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cogzilla-stats-enc"),
            });
        encoder.clear_buffer(&self.hist_buf, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cogzilla-stats-pass1"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline.pipe_pass1);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(num_wg, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cogzilla-stats-finalize1"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline.pipe_finalize1);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cogzilla-stats-pass2"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline.pipe_pass2);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(num_wg, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.resolved_buf, 0, &self.staging_buf, 0, resolved_bytes);
        encoder.copy_buffer_to_buffer(
            &self.hist_buf,
            0,
            &self.staging_buf,
            resolved_bytes,
            hist_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.var_buf,
            0,
            &self.staging_buf,
            resolved_bytes + hist_bytes,
            var_bytes,
        );
        self.queue.submit(Some(encoder.finish()));

        let res = crate::wgpu_util::readback_staging_sync(
            &self.poller,
            &mut self.staging_buf,
            total_readback,
            |mapped| decode_stats_readback(mapped, len, n_bins as usize, hist_range, percentiles),
        );
        let used_oversized = std::mem::take(&mut self.used_oversized_src_this_job);
        if res.is_ok() {
            self.maybe_shrink_oversized(used_oversized);
        }
        res
    }
}

/// Decode the packed 12 KB readback buffer (`[ResolvedStats | hist_out | var_partials]`)
/// emitted by `GpuStatsReducer` or `CoalescedJob::WithStats` into a `GpuBandStats`.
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
    let sum = res.sum as f64;
    let mean = sum / valid_px as f64;
    let std_dev = (var_sum / valid_px as f64).sqrt();
    let median = Some(cdf_percentile(&cdf_counts, valid_px as u64, min_v, max_v, 50.0));
    let p_vals = percentiles
        .iter()
        .map(|&p| (p, Some(cdf_percentile(&cdf_counts, valid_px as u64, min_v, max_v, p))))
        .collect();
    let (h_min, h_max) = hist_range.unwrap_or((min_v, max_v));
    let h_span = (h_max - h_min).max(1e-12);
    let hist_edges: Vec<f64> = (0..=n_bins)
        .map(|i| h_min + h_span * (i as f64 / n_bins as f64))
        .collect();
    let masked_pixels = total_pixels.saturating_sub(valid_px);
    let valid_percent = if total_pixels > 0 {
        ((valid_px as f64 / total_pixels as f64) * 100.0 * 100.0).round() / 100.0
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
    if total == 0 || max_v <= min_v {
        return min_v;
    }
    let rank = (p.clamp(0.0, 100.0) / 100.0) * (total - 1) as f64;
    let mut acc = 0u64;
    let span = max_v - min_v;
    let bin_w = span / (cdf.len() as f64);
    for (i, &c) in cdf.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let next = acc + c;
        if (next as f64) > rank {
            let frac = ((rank - acc as f64) / (c as f64)).clamp(0.0, 1.0);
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
mod tests {
    use super::*;

    fn pack_stats_readback(
        resolved: ResolvedStats,
        user_hist: &[u32],
        cdf_hist: &[u32],
        var_partials: &[f32],
    ) -> Vec<u8> {
        let mut hist = vec![0u32; 2 * CDF_BINS];
        for (i, &c) in user_hist.iter().enumerate() {
            hist[i] = c;
        }
        for (i, &c) in cdf_hist.iter().enumerate() {
            hist[CDF_BINS + i] = c;
        }
        let mut bytes = Vec::with_capacity(
            std::mem::size_of::<ResolvedStats>()
                + std::mem::size_of_val(hist.as_slice())
                + std::mem::size_of_val(var_partials),
        );
        bytes.extend_from_slice(bytemuck::bytes_of(&resolved));
        bytes.extend_from_slice(bytemuck::cast_slice(&hist));
        bytes.extend_from_slice(bytemuck::cast_slice(var_partials));
        bytes
    }

    #[test]
    fn stats_params_pod_layout() {
        assert_eq!(std::mem::size_of::<StatsParams>(), 32);
        assert_eq!(std::mem::align_of::<StatsParams>(), 4);
        assert_eq!(std::mem::size_of::<StatsParams>() % 16, 0);
        let zeroed: StatsParams = Zeroable::zeroed();
        assert_eq!(bytemuck::bytes_of(&zeroed), &[0u8; 32]);
    }

    #[test]
    fn partial_stats_pod_layout() {
        assert_eq!(std::mem::size_of::<PartialStats>(), 16);
        assert_eq!(std::mem::align_of::<PartialStats>(), 4);
        assert_eq!(std::mem::size_of::<PartialStats>() % 16, 0);
        let zeroed: PartialStats = Zeroable::zeroed();
        assert_eq!(bytemuck::bytes_of(&zeroed), &[0u8; 16]);
    }

    #[test]
    fn resolved_stats_pod_layout() {
        assert_eq!(std::mem::size_of::<ResolvedStats>(), 48);
        assert_eq!(std::mem::align_of::<ResolvedStats>(), 4);
        assert_eq!(std::mem::size_of::<ResolvedStats>() % 16, 0);
        let zeroed: ResolvedStats = Zeroable::zeroed();
        assert_eq!(bytemuck::bytes_of(&zeroed), &[0u8; 48]);
    }

    #[test]
    fn empty_stats_marks_all_pixels_masked() {
        let stats = empty_stats(120, &[5.0, 50.0, 95.0]);
        assert_eq!(stats.total_pixels, 120);
        assert_eq!(stats.valid_pixels, 0);
        assert_eq!(stats.masked_pixels, 120);
        assert_eq!(stats.valid_percent, 0.0);
        assert_eq!(stats.min, None);
        assert_eq!(stats.max, None);
        assert_eq!(stats.mean, None);
        assert_eq!(stats.sum, 0.0);
        assert_eq!(stats.std, None);
        assert_eq!(stats.median, None);
        assert_eq!(stats.majority, None);
        assert_eq!(stats.minority, None);
        assert_eq!(stats.unique_bins, 0);
        assert_eq!(stats.percentiles, vec![(5.0, None), (50.0, None), (95.0, None)]);
        assert!(stats.hist_counts.is_empty());
        assert!(stats.hist_edges.is_empty());
    }

    #[test]
    fn cdf_percentile_returns_min_when_total_is_zero() {
        assert_eq!(cdf_percentile(&[0, 0, 0, 0], 0, 10.0, 50.0, 50.0), 10.0);
    }

    #[test]
    fn cdf_percentile_returns_min_for_constant_range() {
        assert_eq!(cdf_percentile(&[5, 0, 0, 0], 5, 42.0, 42.0, 75.0), 42.0);
        assert_eq!(cdf_percentile(&[5, 0, 0, 0], 5, 42.0, 10.0, 50.0), 42.0);
    }

    #[test]
    fn cdf_percentile_interpolates_within_single_bin() {
        // 4 bins over [0.0, 4.0] => bin_w = 1.0; all 4 samples in bin 1 ([1.0, 2.0)).
        let cdf = [0u64, 4, 0, 0];
        assert!((cdf_percentile(&cdf, 4, 0.0, 4.0, 0.0) - 1.0).abs() < 1e-12);
        // p = 50% => rank = 0.5 * (4 - 1) = 1.5 => frac = 1.5 / 4 = 0.375 => 1.375
        assert!((cdf_percentile(&cdf, 4, 0.0, 4.0, 50.0) - 1.375).abs() < 1e-12);
        // p = 100% => rank = 3.0 => frac = 3.0 / 4 = 0.75 => 1.75
        assert!((cdf_percentile(&cdf, 4, 0.0, 4.0, 100.0) - 1.75).abs() < 1e-12);
    }

    #[test]
    fn cdf_percentile_skips_empty_bins_across_distribution() {
        // 4 bins over [10.0, 50.0] => bin_w = 10.0; 2 in bin 0, 3 in bin 3.
        let cdf = [2u64, 0, 0, 3];
        // p = 50% => rank = 0.5 * 4 = 2.0; bin 0 reaches acc=2 (not > 2.0), so bin 3 with frac=0.0 => 40.0
        assert!((cdf_percentile(&cdf, 5, 10.0, 50.0, 50.0) - 40.0).abs() < 1e-12);
        // p = 75% => rank = 0.75 * 4 = 3.0; bin 3 with frac = (3.0 - 2.0) / 3.0 = 1/3 => 40 + 10/3
        let expected = 40.0 + 10.0 / 3.0;
        assert!((cdf_percentile(&cdf, 5, 10.0, 50.0, 75.0) - expected).abs() < 1e-12);
    }

    #[test]
    fn cdf_percentile_clamps_out_of_range_percentiles() {
        let cdf = [1u64, 2, 1, 0];
        assert_eq!(
            cdf_percentile(&cdf, 4, 0.0, 4.0, -25.0),
            cdf_percentile(&cdf, 4, 0.0, 4.0, 0.0)
        );
        assert_eq!(
            cdf_percentile(&cdf, 4, 0.0, 4.0, 150.0),
            cdf_percentile(&cdf, 4, 0.0, 4.0, 100.0)
        );
    }

    #[test]
    fn cdf_percentile_falls_back_to_max_when_cdf_underfilled() {
        let cdf = [1u64, 0, 0, 0];
        assert_eq!(cdf_percentile(&cdf, 10, 0.0, 100.0, 50.0), 100.0);
    }

    #[test]
    fn decode_stats_readback_returns_empty_on_truncated_buffer() {
        let min_len = std::mem::size_of::<ResolvedStats>() + 2 * CDF_BINS * std::mem::size_of::<u32>();
        let short = vec![0u8; min_len - 1];
        let stats = decode_stats_readback(&short, 50, 8, None, &[50.0]);
        assert_eq!(stats.total_pixels, 50);
        assert_eq!(stats.valid_pixels, 0);
        assert_eq!(stats.masked_pixels, 50);
        assert_eq!(stats.min, None);
    }

    #[test]
    fn decode_stats_readback_returns_empty_on_unaligned_trailing_bytes() {
        let base_len = std::mem::size_of::<ResolvedStats>() + 2 * CDF_BINS * std::mem::size_of::<u32>();
        let bad = vec![0u8; base_len + 3];
        let stats = decode_stats_readback(&bad, 20, 4, None, &[25.0]);
        assert_eq!(stats.valid_pixels, 0);
        assert_eq!(stats.masked_pixels, 20);
        assert_eq!(stats.percentiles, vec![(25.0, None)]);
    }

    #[test]
    fn decode_stats_readback_returns_empty_when_valid_count_is_zero() {
        let res = ResolvedStats {
            valid_count: 0,
            ..Zeroable::zeroed()
        };
        let bytes = pack_stats_readback(res, &[], &[], &[0.0]);
        let stats = decode_stats_readback(&bytes, 64, 10, None, &[2.0, 98.0]);
        assert_eq!(stats.total_pixels, 64);
        assert_eq!(stats.valid_pixels, 0);
        assert_eq!(stats.masked_pixels, 64);
        assert_eq!(stats.mean, None);
        assert_eq!(stats.percentiles, vec![(2.0, None), (98.0, None)]);
    }

    #[test]
    fn decode_stats_readback_computes_mean_from_sum() {
        let res = ResolvedStats {
            min_val: 10.0,
            max_val: 40.0,
            sum: 100.0,
            mean: 999.0, // decode derives mean from sum / valid_count
            valid_count: 4,
            ..Zeroable::zeroed()
        };
        let bytes = pack_stats_readback(res, &[1, 1, 1, 1], &[1], &[0.0]);
        let stats = decode_stats_readback(&bytes, 5, 4, None, &[50.0]);
        assert_eq!(stats.min, Some(10.0));
        assert_eq!(stats.max, Some(40.0));
        assert_eq!(stats.sum, 100.0);
        assert_eq!(stats.mean, Some(25.0));
        assert_eq!(stats.valid_pixels, 4);
        assert_eq!(stats.masked_pixels, 1);
        assert_eq!(stats.valid_percent, 80.0);
    }

    #[test]
    fn decode_stats_readback_computes_std_across_workgroup_partials() {
        // Values {10, 20, 30, 40}, mean = 25 => sum((x - 25)^2) = 225 + 25 + 25 + 225 = 500
        let res = ResolvedStats {
            min_val: 10.0,
            max_val: 40.0,
            sum: 100.0,
            valid_count: 4,
            ..Zeroable::zeroed()
        };
        let bytes = pack_stats_readback(res, &[2, 2], &[4], &[250.0, 250.0]);
        let stats = decode_stats_readback(&bytes, 4, 2, None, &[]);
        let expected_std = (500.0_f64 / 4.0).sqrt();
        assert!((stats.std.unwrap() - expected_std).abs() < 1e-12);
    }

    #[test]
    fn decode_stats_readback_zero_var_partials_yields_zero_std() {
        let res = ResolvedStats {
            min_val: 5.0,
            max_val: 15.0,
            sum: 20.0,
            valid_count: 2,
            ..Zeroable::zeroed()
        };
        let bytes = pack_stats_readback(res, &[1, 1], &[2], &[]);
        let stats = decode_stats_readback(&bytes, 2, 2, None, &[]);
        assert_eq!(stats.std, Some(0.0));
    }

    #[test]
    fn decode_stats_readback_handles_unaligned_byte_slice() {
        let res = ResolvedStats {
            min_val: 0.0,
            max_val: 100.0,
            sum: 200.0,
            valid_count: 4,
            ..Zeroable::zeroed()
        };
        let aligned = pack_stats_readback(res, &[1, 2, 1], &[1, 2, 1], &[100.0, 300.0]);
        let mut padded = Vec::with_capacity(aligned.len() + 1);
        padded.push(0xAA);
        padded.extend_from_slice(&aligned);

        let expected = decode_stats_readback(&aligned, 4, 3, None, &[25.0, 50.0, 75.0]);
        let unaligned = decode_stats_readback(&padded[1..], 4, 3, None, &[25.0, 50.0, 75.0]);
        assert_eq!(unaligned.mean, expected.mean);
        assert_eq!(unaligned.std, expected.std);
        assert_eq!(unaligned.hist_counts, expected.hist_counts);
        assert_eq!(unaligned.median, expected.median);
        assert_eq!(unaligned.percentiles, expected.percentiles);
    }

    #[test]
    fn decode_stats_readback_clamps_num_bins_bounds() {
        let res = ResolvedStats {
            min_val: 0.0,
            max_val: 10.0,
            sum: 10.0,
            valid_count: 2,
            ..Zeroable::zeroed()
        };
        let bytes = pack_stats_readback(res, &[2], &[2], &[0.0]);

        let min_bins = decode_stats_readback(&bytes, 2, 0, None, &[]);
        assert_eq!(min_bins.hist_counts.len(), 1);
        assert_eq!(min_bins.hist_edges.len(), 2);

        let max_bins = decode_stats_readback(&bytes, 2, CDF_BINS + 500, None, &[]);
        assert_eq!(max_bins.hist_counts.len(), CDF_BINS);
        assert_eq!(max_bins.hist_edges.len(), CDF_BINS + 1);
    }

    #[test]
    fn decode_stats_readback_uses_explicit_hist_range_for_edges() {
        let res = ResolvedStats {
            min_val: 10.0,
            max_val: 20.0,
            sum: 30.0,
            valid_count: 2,
            ..Zeroable::zeroed()
        };
        let bytes = pack_stats_readback(res, &[1, 1, 0, 0], &[2], &[50.0]);
        let stats = decode_stats_readback(&bytes, 2, 4, Some((0.0, 100.0)), &[]);
        assert_eq!(stats.min, Some(10.0));
        assert_eq!(stats.max, Some(20.0));
        assert_eq!(stats.hist_edges, vec![0.0, 25.0, 50.0, 75.0, 100.0]);
    }

    #[test]
    fn decode_stats_readback_constant_raster_edge_case() {
        let res = ResolvedStats {
            min_val: 7.5,
            max_val: 7.5,
            sum: 75.0,
            valid_count: 10,
            ..Zeroable::zeroed()
        };
        let bytes = pack_stats_readback(res, &[10, 0], &[10], &[0.0]);
        let stats = decode_stats_readback(&bytes, 10, 2, None, &[2.0, 98.0]);
        assert_eq!(stats.std, Some(0.0));
        assert_eq!(stats.median, Some(7.5));
        assert_eq!(stats.majority, Some(7.5));
        assert_eq!(stats.minority, Some(7.5));
        assert_eq!(stats.unique_bins, 1);
        assert_eq!(stats.percentiles, vec![(2.0, Some(7.5)), (98.0, Some(7.5))]);
        assert_eq!(stats.hist_edges.len(), 3);
        assert!((stats.hist_edges[0] - 7.5).abs() < 1e-15);
        assert!((stats.hist_edges[2] - (7.5 + 1e-12)).abs() < 1e-15);
    }

    #[test]
    fn decode_stats_readback_majority_minority_bin_centers() {
        // min=0, max=1024 => bin_w = 1.0 exactly, so bin i has center i + 0.5
        let res = ResolvedStats {
            min_val: 0.0,
            max_val: 1024.0,
            sum: 5000.0,
            valid_count: 19,
            ..Zeroable::zeroed()
        };
        let mut cdf = vec![0u32; CDF_BINS];
        cdf[10] = 5;
        cdf[200] = 12;
        cdf[900] = 2;
        let bytes = pack_stats_readback(res, &[19], &cdf, &[0.0]);
        let stats = decode_stats_readback(&bytes, 19, 1, None, &[]);
        assert_eq!(stats.unique_bins, 3);
        assert_eq!(stats.majority, Some(200.5));
        assert_eq!(stats.minority, Some(900.5));
    }

    #[test]
    fn decode_stats_readback_rounds_valid_percent_to_two_decimals() {
        let res_one = ResolvedStats {
            min_val: 1.0,
            max_val: 1.0,
            sum: 1.0,
            valid_count: 1,
            ..Zeroable::zeroed()
        };
        let s1 = decode_stats_readback(&pack_stats_readback(res_one, &[1], &[1], &[0.0]), 3, 1, None, &[]);
        assert_eq!(s1.valid_percent, 33.33);
        assert_eq!(s1.masked_pixels, 2);

        let res_two = ResolvedStats {
            valid_count: 2,
            sum: 2.0,
            ..res_one
        };
        let s2 = decode_stats_readback(&pack_stats_readback(res_two, &[2], &[2], &[0.0]), 3, 1, None, &[]);
        assert_eq!(s2.valid_percent, 66.67);
        assert_eq!(s2.masked_pixels, 1);
    }

    #[test]
    fn decode_stats_readback_saturates_masked_pixels_when_total_is_zero() {
        let res = ResolvedStats {
            min_val: 1.0,
            max_val: 2.0,
            sum: 7.0,
            valid_count: 5,
            ..Zeroable::zeroed()
        };
        let bytes = pack_stats_readback(res, &[5], &[5], &[0.0]);
        let stats = decode_stats_readback(&bytes, 0, 1, None, &[]);
        assert_eq!(stats.masked_pixels, 0);
        assert_eq!(stats.valid_percent, 0.0);
    }

    #[test]
    fn gpu_stats_reducer_matches_cpu_exact_and_percentiles() {
        let Some(ctx) = crate::context::test_gpu_context("gpu_stats_reducer_matches_cpu_exact_and_percentiles") else {
            return;
        };
        let mut reducer = GpuStatsReducer::new(&ctx);
        let n = 512 * 512usize;
        let mut data = Vec::with_capacity(n);
        for i in 0..n {
            if i % 17 == 0 {
                data.push(f32::NAN);
            } else if i % 29 == 0 {
                data.push(-9999.0);
            } else {
                let x = (i as f32) / (n as f32);
                data.push(100.0 + 900.0 * x + 50.0 * (x * 37.0).sin());
            }
        }
        let stats = reducer
            .reduce_f32(&data, Some(-9999.0), 10, None, &[2.0, 50.0, 98.0])
            .expect("gpu stats");

        let mut valid: Vec<f32> = data
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v != -9999.0)
            .collect();
        valid.sort_unstable_by(|a, b| a.total_cmp(b));
        let cpu_min = valid[0] as f64;
        let cpu_max = *valid.last().unwrap() as f64;
        let cpu_mean = valid.iter().map(|&v| v as f64).sum::<f64>() / valid.len() as f64;
        let cpu_std = (valid
            .iter()
            .map(|&v| {
                let d = v as f64 - cpu_mean;
                d * d
            })
            .sum::<f64>()
            / valid.len() as f64)
            .sqrt();
        let cpu_p2 = valid[((valid.len() - 1) as f64 * 0.02) as usize] as f64;
        let cpu_p50 = valid[((valid.len() - 1) as f64 * 0.50) as usize] as f64;
        let cpu_p98 = valid[((valid.len() - 1) as f64 * 0.98) as usize] as f64;

        assert_eq!(stats.valid_pixels, valid.len());
        assert_eq!(stats.masked_pixels, n - valid.len());
        assert!((stats.min.unwrap() - cpu_min).abs() < 1e-4);
        assert!((stats.max.unwrap() - cpu_max).abs() < 1e-4);
        assert!((stats.mean.unwrap() - cpu_mean).abs() < 1e-1);
        assert!((stats.std.unwrap() - cpu_std).abs() < 1e-1);
        assert_eq!(stats.hist_counts.iter().sum::<u64>(), valid.len() as u64);
        let span = cpu_max - cpu_min;
        assert!((stats.percentiles[0].1.unwrap() - cpu_p2).abs() < span * 0.002);
        assert!((stats.percentiles[1].1.unwrap() - cpu_p50).abs() < span * 0.002);
        assert!((stats.percentiles[2].1.unwrap() - cpu_p98).abs() < span * 0.002);
    }

    #[test]
    fn gpu_histogram_inner_bin_edge_ties_match_numpy() {
        let Some(ctx) = crate::context::test_gpu_context("gpu_histogram_inner_bin_edge_ties_match_numpy") else {
            return;
        };
        let mut reducer = GpuStatsReducer::new(&ctx);
        for &(lo, hi, n_bins) in &[
            (0.0f32, 3.0f32, 3usize),
            (0.0, 7.0, 7),
            (0.0, 10.0, 10),
            (0.1, 0.8, 7),
            (-5.0, 8.0, 13),
        ] {
            let step = (hi - lo) / (n_bins as f32);
            let mut edges: Vec<f32> = (0..=n_bins).map(|k| (k as f32) * step + lo).collect();
            edges[n_bins] = hi;
            // Place 1 sample on every edge (0..=n_bins), plus 1 extra on each inner edge.
            // Under numpy.histogram (`edges[i] <= v < edges[i+1]`, last bin closed):
            // bin 0 gets edge 0 (count 1); inner bins 1..n_bins-1 get 2 samples each;
            // last bin gets edge n_bins-1 (2 samples) + edge n_bins (1 sample) = 3 samples.
            let mut data = Vec::new();
            data.push(edges[0]);
            for &e in &edges[1..n_bins] {
                data.push(e);
                data.push(e);
            }
            data.push(edges[n_bins]);

            let stats = reducer
                .reduce_f32(&data, None, n_bins, None, &[50.0])
                .expect("gpu stats");
            let mut expected = vec![0u64; n_bins];
            for &v in &data {
                let bin = edges[1..n_bins].partition_point(|&e| e <= v);
                expected[bin] += 1;
            }
            assert_eq!(
                stats.hist_counts, expected,
                "GPU histogram bin-edge mismatch for [{lo}, {hi}] with {n_bins} bins"
            );
        }
    }
}
