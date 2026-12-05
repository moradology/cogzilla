use std::sync::OnceLock;
use std::time::{Duration, Instant};

use cogzilla_raster::DemAlgorithm;

use crate::colormap::GpuColormapMode;
use crate::context::GpuContext;

/// Environment variable overriding [`PolicyOverride`].
pub const GPU_POLICY_ENV: &str = "COGZILLA_GPU_POLICY";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyOverride {
    Auto,
    Always,
    Never,
}

impl PolicyOverride {
    /// Canonical lowercase representation (`"auto"`, `"always"`, or `"never"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Always => "always",
            Self::Never => "never",
        }
    }

    /// Parse `COGZILLA_GPU_POLICY` from an arbitrary lookup function (used by [`Self::global`]
    /// and unit tests). Unrecognized non-empty values log a warning and default to `Auto`.
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<String>) -> Self {
        let Some(raw) = get(GPU_POLICY_ENV) else {
            return Self::Auto;
        };
        let normalized = raw.trim().to_ascii_lowercase();
        if normalized.is_empty() {
            return Self::Auto;
        }
        match normalized.as_str() {
            "auto" => Self::Auto,
            "always" | "force" | "gpu" => Self::Always,
            "never" | "cpu" | "off" => Self::Never,
            _ => {
                eprintln!(
                    "cogzilla-gpu: warning: {GPU_POLICY_ENV}={raw:?} ignored (expected auto/always/never; using default auto)"
                );
                Self::Auto
            }
        }
    }

    /// Process-wide policy override parsed once from `COGZILLA_GPU_POLICY` and cached in a
    /// [`OnceLock`].
    pub fn global() -> Self {
        static OVERRIDE: OnceLock<PolicyOverride> = OnceLock::new();
        *OVERRIDE.get_or_init(|| Self::from_lookup(&|k| std::env::var(k).ok()))
    }

    /// Return the process-wide [`PolicyOverride`] cached from `COGZILLA_GPU_POLICY`.
    pub fn from_env() -> Self {
        Self::global()
    }
}

/// DEM / terrain algorithm identity for [`GpuOp::Dem`] cost modeling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuDemAlg {
    Hillshade,
    MultidirectionalHillshade,
    ShadedRelief { horizon_lighting: bool },
    Slope,
    Aspect,
    Curvature,
    Tri,
    Roughness,
    Tpi { wide_radius: bool },
    Svf,
    Openness,
    Shadows,
    Contours,
    Terrarium,
    TerrainRgb,
}

impl From<DemAlgorithm> for GpuDemAlg {
    fn from(alg: DemAlgorithm) -> Self {
        match alg {
            DemAlgorithm::Hillshade { .. } => Self::Hillshade,
            DemAlgorithm::MultidirectionalHillshade { .. } => Self::MultidirectionalHillshade,
            DemAlgorithm::ShadedRelief { .. } => Self::ShadedRelief {
                horizon_lighting: alg.uses_horizon_lighting(),
            },
            DemAlgorithm::Slope { .. } => Self::Slope,
            DemAlgorithm::Aspect => Self::Aspect,
            DemAlgorithm::Curvature { .. } => Self::Curvature,
            DemAlgorithm::Tri { .. } => Self::Tri,
            DemAlgorithm::Roughness { .. } => Self::Roughness,
            DemAlgorithm::Tpi { radius, .. } => Self::Tpi {
                wide_radius: (2..=32).contains(&radius),
            },
            DemAlgorithm::Svf { .. } => Self::Svf,
            DemAlgorithm::Openness { .. } => Self::Openness,
            DemAlgorithm::Shadows { .. } => Self::Shadows,
            DemAlgorithm::Contours { .. } => Self::Contours,
            DemAlgorithm::Terrarium { .. } => Self::Terrarium,
            DemAlgorithm::TerrainRgb { .. } => Self::TerrainRgb,
        }
    }
}

/// Supported GPU-offloadable operation families for cost estimation and deterministic gates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuOp {
    ResampleBilinear,
    ResampleCubic,
    ResampleLanczos3,
    FusedColormapBilinear,
    FusedColormapCubic,
    FusedColormapLanczos3,
    Expr(GpuColormapMode),
    Rgb(GpuColormapMode),
    SarRgb(GpuColormapMode),
    Dem {
        alg: GpuDemAlg,
        mode: GpuColormapMode,
    },
    SpeckleWindowed,
    Pansharpen,
    TemporalWelford,
    MosaicSimple,
    MosaicOrder,
    MosaicOrderHeavy,
    Stats,
    WeightedStats,
    Jpeg,
}

impl GpuOp {
    /// Construct a [`GpuOp::Dem`] from a resolved [`DemAlgorithm`] and sampling mode.
    #[inline]
    pub fn dem(alg: DemAlgorithm, mode: GpuColormapMode) -> Self {
        Self::Dem {
            alg: GpuDemAlg::from(alg),
            mode,
        }
    }
}

/// Startup-calibrated hardware profile for a `GpuContext`.
#[derive(Debug, Clone, Copy)]
pub struct GpuProfile {
    /// Synchronous submit + wait floor latency in microseconds.
    pub dispatch_floor_us: f64,
    /// Host -> GPU upload throughput in GB/s.
    pub upload_gb_s: f64,
    /// GPU -> Host readback throughput in GB/s.
    pub readback_gb_s: f64,
    /// True on Apple Silicon unified memory.
    pub unified_memory: bool,
}

impl GpuProfile {
    /// Run a fast (<15 ms) startup micro-probe to measure dispatch floor and transfer bandwidth.
    pub fn calibrate(ctx: &GpuContext) -> Self {
        let noop_shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cogzilla-cal-noop-wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                "@compute @workgroup_size(1, 1, 1) fn noop_dispatch() {}".into(),
            ),
        });
        let noop_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("cogzilla-cal-noop-pl"),
                bind_group_layouts: &[],
                push_constant_ranges: &[],
            });
        let noop_pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cogzilla-cal-noop-pipe"),
                layout: Some(&noop_layout),
                module: &noop_shader,
                entry_point: Some("noop_dispatch"),
                compilation_options: Default::default(),
                cache: None,
            });
        let noop_dispatch_sync = || {
            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("cogzilla-noop-enc"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cogzilla-noop-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&noop_pipeline);
                pass.dispatch_workgroups(1, 1, 1);
            }
            ctx.queue.submit(Some(encoder.finish()));
            ctx.device.poll(wgpu::Maintain::Wait);
        };

        // 1. Measure dispatch + poll(Wait) floor (take p20 of 7 samples so a noisy neighbor
        //    spiking the GPU during startup does not permanently inflate the dispatch floor).
        for _ in 0..2 {
            noop_dispatch_sync();
        }
        let mut noop_samples = Vec::with_capacity(7);
        for _ in 0..7 {
            let t0 = Instant::now();
            noop_dispatch_sync();
            noop_samples.push(t0.elapsed());
        }
        noop_samples.sort();
        let dispatch_floor_us = (noop_samples[1].as_secs_f64() * 1e6).max(50.0);

        // 2. Measure 4 MiB upload + readback bandwidth
        let probe_bytes: usize = 4 * 1024 * 1024;
        let payload = vec![0x3fu8; probe_bytes];
        let gpu_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-cal-gpu"),
            size: probe_bytes as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-cal-staging"),
            size: probe_bytes as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        // Warmup upload
        ctx.queue.write_buffer(&gpu_buf, 0, &payload);
        ctx.queue.submit(None);
        ctx.device.poll(wgpu::Maintain::Wait);

        let t_up0 = Instant::now();
        ctx.queue.write_buffer(&gpu_buf, 0, &payload);
        ctx.queue.submit(None);
        ctx.device.poll(wgpu::Maintain::Wait);
        let up_s = t_up0.elapsed().as_secs_f64().max(1e-6);
        let upload_gb_s = ((probe_bytes as f64 / 1e9) / up_s).clamp(1.0, 200.0);

        // Measure copy + map readback
        let t_dn0 = Instant::now();
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cogzilla-cal-enc"),
            });
        enc.copy_buffer_to_buffer(&gpu_buf, 0, &staging_buf, 0, probe_bytes as u64);
        ctx.queue.submit(Some(enc.finish()));
        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        ctx.device.poll(wgpu::Maintain::Wait);
        let readback_gb_s = if matches!(rx.recv(), Ok(Ok(()))) {
            {
                let _unmap = crate::wgpu_util::UnmapGuard(&staging_buf);
                let mapped = slice.get_mapped_range();
                // Touch first and last byte to ensure pages are faulted
                std::hint::black_box(mapped[0]);
                std::hint::black_box(mapped[mapped.len() - 1]);
            }
            let dn_s = t_dn0.elapsed().as_secs_f64().max(1e-6);
            ((probe_bytes as f64 / 1e9) / dn_s).clamp(0.5, 200.0)
        } else {
            upload_gb_s
        };

        Self {
            dispatch_floor_us,
            upload_gb_s,
            readback_gb_s,
            unified_memory: ctx.info.unified_memory,
        }
    }

    /// Construct a deterministic profile for unit tests without needing GPU hardware.
    pub fn synthetic(
        dispatch_floor_us: f64,
        upload_gb_s: f64,
        readback_gb_s: f64,
        unified_memory: bool,
    ) -> Self {
        Self {
            dispatch_floor_us,
            upload_gb_s,
            readback_gb_s,
            unified_memory,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DispatchRequest {
    pub op: GpuOp,
    /// Total output pixels (`dst_w * dst_h`).
    pub dst_pixels: usize,
    /// Source upload size in bytes (`0` when slab is already GPU-resident / warm).
    pub upload_bytes: usize,
    /// Readback size in bytes (e.g. `dst_pixels * 1` for indexed u8, `* 4` for RGBA8/f32).
    pub readback_bytes: usize,
    /// Number of tiles batched into one command buffer (`1` for single-tile synchronous dispatch).
    pub batch_size: usize,
    /// Number of GPU submissions currently in flight on this device.
    pub in_flight: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchReason {
    PolicyForcedGpu,
    PolicyForcedCpu,
    QueueBackpressure,
    GpuFasterByMargin,
    CpuFasterOrBelowMargin,
    SizeThresholdMet,
    BelowSizeThreshold,
}

#[derive(Debug, Clone, Copy)]
pub struct DispatchDecision {
    pub use_gpu: bool,
    pub est_cpu_us: f64,
    pub est_gpu_us: f64,
    pub reason: DispatchReason,
}

/// Adaptive CPU-vs-GPU dispatch policy driven by a startup-calibrated `GpuProfile`.
#[derive(Debug, Clone, Copy)]
pub struct DispatchPolicy {
    pub profile: GpuProfile,
    pub override_mode: PolicyOverride,
    /// Require `est_gpu_us * safety_margin < est_cpu_us` before offloading (default `1.25`).
    pub safety_margin: f64,
    /// Fall back to CPU if `in_flight >= max_in_flight` to avoid queueing behind busy GPUs.
    pub max_in_flight: usize,
}

impl DispatchPolicy {
    pub fn new(profile: GpuProfile) -> Self {
        Self {
            profile,
            override_mode: PolicyOverride::from_env(),
            safety_margin: 1.25,
            max_in_flight: 4,
        }
    }

    pub fn calibrate(ctx: &GpuContext) -> Self {
        Self::new(GpuProfile::calibrate(ctx))
    }

    /// Deterministic `Auto` minimum pixel cutoff for operations whose GPU vs CPU outputs differ
    /// in representation (1024-bin GPU statistics approximation, GPU vs CPU JPEG bytes/ETags),
    /// independent of startup calibration and transient queue load.
    #[inline]
    pub const fn deterministic_min_pixels(&self, op: GpuOp, batch_size: usize) -> Option<usize> {
        match op {
            GpuOp::Stats => Some(if self.profile.unified_memory {
                512 * 1024
            } else {
                512 * 512
            }),
            GpuOp::WeightedStats => Some(if self.profile.unified_memory && batch_size < 2 {
                512 * 512
            } else {
                256 * 256
            }),
            GpuOp::Jpeg => Some(if self.profile.unified_memory {
                1024 * 1024
            } else {
                512 * 512
            }),
            _ => None,
        }
    }

    /// `(cpu_us_per_pixel, gpu_compute_us_per_pixel)` cost class for adaptive routing.
    /// Calibrated after separable SIMD + LUT Lanczos3/Cubic optimization (`~230 us` per 512² band,
    /// `~690 us` per 512² 3-band RGB on Apple M5; non-separable DEM Horn stays high).
    fn cost_class(op: GpuOp) -> (f64, f64) {
        match op {
            GpuOp::ResampleBilinear => (0.0012, 0.00008),
            GpuOp::ResampleCubic => (0.0016, 0.00020),
            GpuOp::ResampleLanczos3 => (0.0018, 0.00050),
            GpuOp::FusedColormapBilinear
            | GpuOp::Expr(GpuColormapMode::Bilinear | GpuColormapMode::Nearest)
            | GpuOp::Rgb(GpuColormapMode::Bilinear | GpuColormapMode::Nearest)
            | GpuOp::SarRgb(GpuColormapMode::Bilinear | GpuColormapMode::Nearest)
            | GpuOp::MosaicSimple => (0.0022, 0.00008),
            GpuOp::FusedColormapCubic
            | GpuOp::Expr(GpuColormapMode::Cubic)
            | GpuOp::Rgb(GpuColormapMode::Cubic)
            | GpuOp::SarRgb(GpuColormapMode::Cubic) => (0.0024, 0.00020),
            GpuOp::FusedColormapLanczos3
            | GpuOp::Expr(GpuColormapMode::Lanczos3)
            | GpuOp::Rgb(GpuColormapMode::Lanczos3)
            | GpuOp::SarRgb(GpuColormapMode::Lanczos3) => (0.0028, 0.00050),
            GpuOp::Dem { alg, mode } => match alg {
                GpuDemAlg::Tpi { wide_radius: true } => (0.0120, 0.00070),
                GpuDemAlg::Terrarium | GpuDemAlg::TerrainRgb => match mode {
                    GpuColormapMode::Lanczos3 => (0.0018, 0.00050),
                    _ => (0.0055, 0.00020),
                },
                GpuDemAlg::Svf
                | GpuDemAlg::Openness
                | GpuDemAlg::Shadows
                | GpuDemAlg::ShadedRelief {
                    horizon_lighting: true,
                } => (0.0650, 0.00050),
                GpuDemAlg::Hillshade
                | GpuDemAlg::MultidirectionalHillshade
                | GpuDemAlg::ShadedRelief {
                    horizon_lighting: false,
                }
                | GpuDemAlg::Slope
                | GpuDemAlg::Aspect
                | GpuDemAlg::Curvature
                | GpuDemAlg::Tri
                | GpuDemAlg::Roughness
                | GpuDemAlg::Tpi { wide_radius: false }
                | GpuDemAlg::Contours => match mode {
                    GpuColormapMode::Lanczos3 => (0.0650, 0.00050),
                    _ => (0.0085, 0.00030),
                },
            },
            GpuOp::SpeckleWindowed => (0.0180, 0.00090),
            GpuOp::Pansharpen => (0.0045, 0.00030),
            GpuOp::TemporalWelford => (0.0150, 0.00070),
            GpuOp::MosaicOrder => (0.0085, 0.00030),
            GpuOp::MosaicOrderHeavy => (0.0650, 0.00050),
            // Deterministic-cutoff ops bypass the adaptive cost comparison in `decide()`.
            GpuOp::Stats | GpuOp::WeightedStats | GpuOp::Jpeg => (0.0022, 0.00008),
        }
    }

    pub fn decide(&self, req: &DispatchRequest) -> DispatchDecision {
        let pixels = req.dst_pixels as f64;
        let batch = req.batch_size.max(1) as f64;
        let (cpu_us_px, gpu_us_px) = Self::cost_class(req.op);

        let est_cpu_us = pixels * cpu_us_px;
        let dispatch_us = self.profile.dispatch_floor_us / batch;
        let upload_us = (req.upload_bytes as f64 / 1e3) / self.profile.upload_gb_s;
        let readback_us = (req.readback_bytes as f64 / 1e3) / self.profile.readback_gb_s;
        let compute_us = pixels * gpu_us_px;
        let est_gpu_us = dispatch_us + upload_us + compute_us + readback_us;

        match self.override_mode {
            PolicyOverride::Always => {
                return DispatchDecision {
                    use_gpu: true,
                    est_cpu_us,
                    est_gpu_us,
                    reason: DispatchReason::PolicyForcedGpu,
                };
            }
            PolicyOverride::Never => {
                return DispatchDecision {
                    use_gpu: false,
                    est_cpu_us,
                    est_gpu_us,
                    reason: DispatchReason::PolicyForcedCpu,
                };
            }
            PolicyOverride::Auto => {}
        }

        if let Some(min_pixels) = self.deterministic_min_pixels(req.op, req.batch_size) {
            let use_gpu = req.dst_pixels >= min_pixels;
            return DispatchDecision {
                use_gpu,
                est_cpu_us,
                est_gpu_us,
                reason: if use_gpu {
                    DispatchReason::SizeThresholdMet
                } else {
                    DispatchReason::BelowSizeThreshold
                },
            };
        }

        if req.in_flight >= self.max_in_flight {
            return DispatchDecision {
                use_gpu: false,
                est_cpu_us,
                est_gpu_us,
                reason: DispatchReason::QueueBackpressure,
            };
        }

        let use_gpu = est_gpu_us * self.safety_margin < est_cpu_us;
        DispatchDecision {
            use_gpu,
            est_cpu_us,
            est_gpu_us,
            reason: if use_gpu {
                DispatchReason::GpuFasterByMargin
            } else {
                DispatchReason::CpuFasterOrBelowMargin
            },
        }
    }
}

/// Helper for formatting durations in benchmark output.
pub fn duration_us(d: Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_routes_tiny_cubic_to_cpu_and_lanczos_or_large_crops_to_gpu() {
        // Synthetic M5-like profile: 1500 us floor, 12 GB/s upload, 8 GB/s readback
        let mut policy = DispatchPolicy::new(GpuProfile::synthetic(1500.0, 12.0, 8.0, true));
        policy.override_mode = PolicyOverride::Auto;

        // 256x256 warm Cubic -> should stay on CPU
        let d_small_cubic = policy.decide(&DispatchRequest {
            op: GpuOp::FusedColormapCubic,
            dst_pixels: 256 * 256,
            upload_bytes: 0,
            readback_bytes: 256 * 256,
            batch_size: 1,
            in_flight: 0,
        });
        assert!(!d_small_cubic.use_gpu);
        assert_eq!(d_small_cubic.reason, DispatchReason::CpuFasterOrBelowMargin);

        // 256x256 warm Lanczos3 -> now stays on CPU after separable SIMD + LUT optimization
        let d_small_lanczos = policy.decide(&DispatchRequest {
            op: GpuOp::FusedColormapLanczos3,
            dst_pixels: 256 * 256,
            upload_bytes: 0,
            readback_bytes: 256 * 256,
            batch_size: 1,
            in_flight: 0,
        });
        assert!(!d_small_lanczos.use_gpu);
        assert_eq!(d_small_lanczos.reason, DispatchReason::CpuFasterOrBelowMargin);

        // 256x256 warm DEM Horn Lanczos3 -> still routes to GPU (non-separable stencil)
        let d_small_dem = policy.decide(&DispatchRequest {
            op: GpuOp::Dem {
                alg: GpuDemAlg::Hillshade,
                mode: GpuColormapMode::Lanczos3,
            },
            dst_pixels: 256 * 256,
            upload_bytes: 0,
            readback_bytes: 256 * 256,
            batch_size: 1,
            in_flight: 0,
        });
        assert!(d_small_dem.use_gpu);
        assert_eq!(d_small_dem.reason, DispatchReason::GpuFasterByMargin);

        // 2048x2048 warm Cubic & Lanczos3 with indexed u8 readback -> should route to GPU
        let d_large_cubic = policy.decide(&DispatchRequest {
            op: GpuOp::FusedColormapCubic,
            dst_pixels: 2048 * 2048,
            upload_bytes: 0,
            readback_bytes: 2048 * 2048,
            batch_size: 1,
            in_flight: 0,
        });
        assert!(d_large_cubic.use_gpu);
        let d_large_lanczos = policy.decide(&DispatchRequest {
            op: GpuOp::FusedColormapLanczos3,
            dst_pixels: 2048 * 2048,
            upload_bytes: 0,
            readback_bytes: 2048 * 2048,
            batch_size: 1,
            in_flight: 0,
        });
        assert!(d_large_lanczos.use_gpu);

        // Backpressure fallback when queue is full
        let d_busy = policy.decide(&DispatchRequest {
            op: GpuOp::FusedColormapLanczos3,
            dst_pixels: 2048 * 2048,
            upload_bytes: 0,
            readback_bytes: 2048 * 2048,
            batch_size: 1,
            in_flight: 4,
        });
        assert!(!d_busy.use_gpu);
        assert_eq!(d_busy.reason, DispatchReason::QueueBackpressure);
    }

    #[test]
    fn policy_override_from_lookup_parses_aliases_and_defaults_on_invalid() {
        assert_eq!(PolicyOverride::from_lookup(&|_| None), PolicyOverride::Auto);
        for v in ["auto", "AUTO", "  auto  ", "", "   ", "bogus"] {
            assert_eq!(
                PolicyOverride::from_lookup(&|k| (k == GPU_POLICY_ENV).then(|| v.into())),
                PolicyOverride::Auto,
                "value: {v:?}"
            );
        }
        for v in ["always", "FORCE", " gpu "] {
            assert_eq!(
                PolicyOverride::from_lookup(&|k| (k == GPU_POLICY_ENV).then(|| v.into())),
                PolicyOverride::Always,
                "value: {v:?}"
            );
        }
        for v in ["never", "CPU", " off "] {
            assert_eq!(
                PolicyOverride::from_lookup(&|k| (k == GPU_POLICY_ENV).then(|| v.into())),
                PolicyOverride::Never,
                "value: {v:?}"
            );
        }
        assert_eq!(PolicyOverride::Auto.as_str(), "auto");
        assert_eq!(PolicyOverride::Always.as_str(), "always");
        assert_eq!(PolicyOverride::Never.as_str(), "never");
    }

    #[test]
    fn policy_override_always_and_never_bypass_cost_model_and_backpressure() {
        let profile = GpuProfile::synthetic(1500.0, 12.0, 8.0, true);
        let tiny_busy_req = DispatchRequest {
            op: GpuOp::ResampleBilinear,
            dst_pixels: 1,
            upload_bytes: 0,
            readback_bytes: 4,
            batch_size: 1,
            in_flight: 100,
        };
        let huge_dem_req = DispatchRequest {
            op: GpuOp::Dem {
                alg: GpuDemAlg::Hillshade,
                mode: GpuColormapMode::Lanczos3,
            },
            dst_pixels: 2048 * 2048,
            upload_bytes: 0,
            readback_bytes: 2048 * 2048,
            batch_size: 1,
            in_flight: 0,
        };

        let mut always = DispatchPolicy::new(profile);
        always.override_mode = PolicyOverride::Always;
        let d_always = always.decide(&tiny_busy_req);
        assert!(d_always.use_gpu);
        assert_eq!(d_always.reason, DispatchReason::PolicyForcedGpu);

        let mut never = DispatchPolicy::new(profile);
        never.override_mode = PolicyOverride::Never;
        let d_never = never.decide(&huge_dem_req);
        assert!(!d_never.use_gpu);
        assert_eq!(d_never.reason, DispatchReason::PolicyForcedCpu);
    }

    #[test]
    fn policy_decide_handles_zero_pixels_and_zero_batch_size() {
        let mut policy = DispatchPolicy::new(GpuProfile::synthetic(1000.0, 10.0, 10.0, false));
        policy.override_mode = PolicyOverride::Auto;

        let decision = policy.decide(&DispatchRequest {
            op: GpuOp::ResampleCubic,
            dst_pixels: 0,
            upload_bytes: 0,
            readback_bytes: 0,
            batch_size: 0,
            in_flight: 0,
        });
        assert!(!decision.use_gpu);
        assert_eq!(decision.reason, DispatchReason::CpuFasterOrBelowMargin);
        assert_eq!(decision.est_cpu_us, 0.0);
        assert!(decision.est_gpu_us.is_finite());
        assert!((decision.est_gpu_us - 1000.0).abs() < 1e-9);
    }

    #[test]
    fn policy_batch_amortizes_dispatch_floor_and_flips_decision() {
        let mut policy = DispatchPolicy::new(GpuProfile::synthetic(1600.0, 12.0, 8.0, true));
        policy.override_mode = PolicyOverride::Auto;

        let single = policy.decide(&DispatchRequest {
            op: GpuOp::FusedColormapLanczos3,
            dst_pixels: 512 * 512,
            upload_bytes: 0,
            readback_bytes: 512 * 512,
            batch_size: 1,
            in_flight: 0,
        });
        assert!(!single.use_gpu);
        assert_eq!(single.reason, DispatchReason::CpuFasterOrBelowMargin);

        let batched = policy.decide(&DispatchRequest {
            op: GpuOp::FusedColormapLanczos3,
            dst_pixels: 512 * 512,
            upload_bytes: 0,
            readback_bytes: 512 * 512,
            batch_size: 16,
            in_flight: 0,
        });
        assert!(batched.use_gpu);
        assert_eq!(batched.reason, DispatchReason::GpuFasterByMargin);
        assert!(batched.est_gpu_us < single.est_gpu_us);
    }

    #[test]
    fn policy_backpressure_and_safety_margin_boundaries() {
        let mut policy = DispatchPolicy::new(GpuProfile::synthetic(100.0, 10.0, 10.0, true));
        policy.override_mode = PolicyOverride::Auto;
        policy.max_in_flight = 3;

        let base_req = DispatchRequest {
            op: GpuOp::Dem {
                alg: GpuDemAlg::Hillshade,
                mode: GpuColormapMode::Lanczos3,
            },
            dst_pixels: 256 * 256,
            upload_bytes: 0,
            readback_bytes: 256 * 256,
            batch_size: 1,
            in_flight: 2,
        };
        let below_cap = policy.decide(&base_req);
        assert!(below_cap.use_gpu);
        assert_eq!(below_cap.reason, DispatchReason::GpuFasterByMargin);

        let at_cap = policy.decide(&DispatchRequest {
            in_flight: 3,
            ..base_req
        });
        assert!(!at_cap.use_gpu);
        assert_eq!(at_cap.reason, DispatchReason::QueueBackpressure);

        // Exact safety_margin boundary uses strict `<`, so equality stays on CPU.
        policy.safety_margin = below_cap.est_cpu_us / below_cap.est_gpu_us;
        let at_margin = policy.decide(&base_req);
        assert!(!at_margin.use_gpu);
        assert_eq!(at_margin.reason, DispatchReason::CpuFasterOrBelowMargin);

        policy.safety_margin *= 0.99;
        let under_margin = policy.decide(&base_req);
        assert!(under_margin.use_gpu);
        assert_eq!(under_margin.reason, DispatchReason::GpuFasterByMargin);
    }

    #[test]
    fn policy_covers_all_gpu_ops_and_transfer_costs() {
        let mut policy = DispatchPolicy::new(GpuProfile::synthetic(500.0, 10.0, 5.0, false));
        policy.override_mode = PolicyOverride::Auto;

        let all_ops = [
            GpuOp::ResampleBilinear,
            GpuOp::ResampleCubic,
            GpuOp::ResampleLanczos3,
            GpuOp::FusedColormapBilinear,
            GpuOp::FusedColormapCubic,
            GpuOp::FusedColormapLanczos3,
            GpuOp::Expr(GpuColormapMode::Bilinear),
            GpuOp::Expr(GpuColormapMode::Cubic),
            GpuOp::Expr(GpuColormapMode::Lanczos3),
            GpuOp::Rgb(GpuColormapMode::Bilinear),
            GpuOp::Rgb(GpuColormapMode::Cubic),
            GpuOp::Rgb(GpuColormapMode::Lanczos3),
            GpuOp::SarRgb(GpuColormapMode::Cubic),
            GpuOp::Dem { alg: GpuDemAlg::Hillshade, mode: GpuColormapMode::Cubic },
            GpuOp::Dem { alg: GpuDemAlg::MultidirectionalHillshade, mode: GpuColormapMode::Cubic },
            GpuOp::Dem { alg: GpuDemAlg::ShadedRelief { horizon_lighting: false }, mode: GpuColormapMode::Cubic },
            GpuOp::Dem { alg: GpuDemAlg::ShadedRelief { horizon_lighting: true }, mode: GpuColormapMode::Cubic },
            GpuOp::Dem { alg: GpuDemAlg::Slope, mode: GpuColormapMode::Lanczos3 },
            GpuOp::Dem { alg: GpuDemAlg::Aspect, mode: GpuColormapMode::Cubic },
            GpuOp::Dem { alg: GpuDemAlg::Curvature, mode: GpuColormapMode::Cubic },
            GpuOp::Dem { alg: GpuDemAlg::Tri, mode: GpuColormapMode::Cubic },
            GpuOp::Dem { alg: GpuDemAlg::Roughness, mode: GpuColormapMode::Cubic },
            GpuOp::Dem { alg: GpuDemAlg::Tpi { wide_radius: false }, mode: GpuColormapMode::Cubic },
            GpuOp::Dem { alg: GpuDemAlg::Tpi { wide_radius: true }, mode: GpuColormapMode::Cubic },
            GpuOp::Dem { alg: GpuDemAlg::Svf, mode: GpuColormapMode::Cubic },
            GpuOp::Dem { alg: GpuDemAlg::Openness, mode: GpuColormapMode::Cubic },
            GpuOp::Dem { alg: GpuDemAlg::Shadows, mode: GpuColormapMode::Cubic },
            GpuOp::Dem { alg: GpuDemAlg::Contours, mode: GpuColormapMode::Cubic },
            GpuOp::Dem { alg: GpuDemAlg::Terrarium, mode: GpuColormapMode::Cubic },
            GpuOp::Dem { alg: GpuDemAlg::TerrainRgb, mode: GpuColormapMode::Lanczos3 },
            GpuOp::SpeckleWindowed,
            GpuOp::Pansharpen,
            GpuOp::TemporalWelford,
            GpuOp::MosaicSimple,
            GpuOp::MosaicOrder,
            GpuOp::MosaicOrderHeavy,
            GpuOp::Stats,
            GpuOp::WeightedStats,
            GpuOp::Jpeg,
        ];

        for op in all_ops {
            let warm = policy.decide(&DispatchRequest {
                op,
                dst_pixels: 512 * 512,
                upload_bytes: 0,
                readback_bytes: 0,
                batch_size: 1,
                in_flight: 0,
            });
            let with_transfer = policy.decide(&DispatchRequest {
                op,
                dst_pixels: 512 * 512,
                upload_bytes: 1_000_000,
                readback_bytes: 500_000,
                batch_size: 1,
                in_flight: 0,
            });
            assert!(warm.est_cpu_us.is_finite() && warm.est_cpu_us > 0.0);
            assert!(warm.est_gpu_us.is_finite() && warm.est_gpu_us > 0.0);
            // 1 MB / 10 GB/s = 100 us upload; 0.5 MB / 5 GB/s = 100 us readback -> +200 us.
            assert!(
                ((with_transfer.est_gpu_us - warm.est_gpu_us) - 200.0).abs() < 1e-6,
                "unexpected transfer delta for {op:?}"
            );
        }
    }

    #[test]
    fn policy_deterministic_cutoffs_for_stats_weighted_stats_and_jpeg() {
        for (unified, expected) in [
            (
                true,
                [
                    (GpuOp::Stats, 512 * 1024),
                    (GpuOp::WeightedStats, 512 * 512),
                    (GpuOp::Jpeg, 1024 * 1024),
                ],
            ),
            (
                false,
                [
                    (GpuOp::Stats, 512 * 512),
                    (GpuOp::WeightedStats, 256 * 256),
                    (GpuOp::Jpeg, 512 * 512),
                ],
            ),
        ] {
            let mut policy = DispatchPolicy::new(GpuProfile::synthetic(999_999.0, 0.5, 0.5, unified));
            policy.override_mode = PolicyOverride::Auto;

            for (op, min_px) in expected {
                let below = policy.decide(&DispatchRequest {
                    op,
                    dst_pixels: min_px - 1,
                    upload_bytes: 0,
                    readback_bytes: 0,
                    batch_size: 1,
                    in_flight: 100, // busy queue must not change deterministic decision
                });
                assert!(!below.use_gpu, "{op:?} unified={unified}");
                assert_eq!(below.reason, DispatchReason::BelowSizeThreshold);

                let at = policy.decide(&DispatchRequest {
                    op,
                    dst_pixels: min_px,
                    upload_bytes: 0,
                    readback_bytes: 0,
                    batch_size: 1,
                    in_flight: 100, // busy queue must not block deterministic GPU offload
                });
                assert!(at.use_gpu, "{op:?} unified={unified}");
                assert_eq!(at.reason, DispatchReason::SizeThresholdMet);
            }
        }
    }

    #[test]
    fn duration_us_converts_subsecond_and_multi_second_durations() {
        assert_eq!(duration_us(Duration::ZERO), 0.0);
        assert!((duration_us(Duration::from_micros(250)) - 250.0).abs() < 1e-9);
        assert!((duration_us(Duration::from_millis(1500)) - 1_500_000.0).abs() < 1e-6);
    }
}
