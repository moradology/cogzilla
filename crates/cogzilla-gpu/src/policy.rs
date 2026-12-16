use std::sync::OnceLock;
use std::time::{Duration, Instant};

use cogzilla_raster::DemAlgorithm;

use crate::colormap::GpuColormapMode;
use crate::context::{GpuContext, GpuError};

/// Environment variable overriding [`PolicyOverride`].
pub const GPU_POLICY_ENV: &str = "COGZILLA_GPU_POLICY";

/// Selection rule for eligible GPU operations.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum PolicyOverride {
    /// Use the calibrated cost estimate.
    #[default]
    Auto,
    /// Prefer the GPU for eligible operations.
    Always,
    /// Always use the CPU.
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
        *OVERRIDE.get_or_init(|| crate::GpuOptions::from_env().policy)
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
            DemAlgorithm::TerrainRgb { .. } | DemAlgorithm::TerrainRgbCustom { .. } => {
                Self::TerrainRgb
            }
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
    const CALIBRATION_TIMEOUT: Duration = Duration::from_secs(5);

    /// Measure costs or use conservative estimates if any probe fails.
    /// Use [`Self::try_calibrate`] to distinguish failure from a measured profile.
    pub fn calibrate(ctx: &GpuContext) -> Self {
        Self::try_calibrate(ctx).unwrap_or_else(|_| Self::conservative(ctx))
    }

    fn conservative(ctx: &GpuContext) -> Self {
        // Discard partial measurements. Use the deadline and the lower bounds
        // of the two independent bandwidth probes.
        Self {
            dispatch_floor_us: duration_us(Self::CALIBRATION_TIMEOUT),
            upload_gb_s: 1.0,
            readback_gb_s: 0.5,
            unified_memory: ctx.info.unified_memory,
        }
    }

    /// Measure dispatch and transfer costs. Fail on device loss, timeout or map error
    /// so the caller can fall back to CPU without publishing a partial profile.
    pub fn try_calibrate(ctx: &GpuContext) -> Result<Self, GpuError> {
        Self::calibrate_until(
            ctx,
            Instant::now() + Self::CALIBRATION_TIMEOUT,
            |slice, timeout| ctx.poller().wait_map_async_with_timeout(slice, timeout),
        )
    }

    fn calibrate_until(
        ctx: &GpuContext,
        deadline: Instant,
        map_read: impl FnOnce(&wgpu::BufferSlice<'_>, Duration) -> Result<(), GpuError>,
    ) -> Result<Self, GpuError> {
        let check = || {
            ctx.check_healthy()?;
            if Instant::now() >= deadline {
                return Err(GpuError::DeviceError("GPU calibration timed out".into()));
            }
            Ok(())
        };
        // Wait for this submission only. A blocking poll cannot observe the deadline.
        let submit = |command: Option<wgpu::CommandBuffer>| {
            check()?;
            ctx.queue.submit(command);
            let (tx, rx) = std::sync::mpsc::channel();
            ctx.queue.on_submitted_work_done(move || {
                let _ = tx.send(());
            });
            loop {
                check()?;
                let _ = ctx.device.poll(wgpu::PollType::Poll);
                check()?;
                match rx.try_recv() {
                    Ok(()) => return Ok(()),
                    Err(std::sync::mpsc::TryRecvError::Empty) => std::thread::yield_now(),
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        return Err(GpuError::DeviceError(
                            "GPU calibration callback dropped".into(),
                        ));
                    }
                }
            }
        };

        check()?;
        let noop_shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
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
                immediate_size: 0,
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
            check()?;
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
            submit(Some(encoder.finish()))
        };

        // 1. Measure dispatch + completion floor (take p20 of 7 samples so a noisy neighbor
        //    spiking the GPU during startup does not permanently inflate the dispatch floor).
        for _ in 0..2 {
            noop_dispatch_sync()?;
        }
        let mut noop_samples = Vec::with_capacity(7);
        for _ in 0..7 {
            let t0 = Instant::now();
            noop_dispatch_sync()?;
            noop_samples.push(t0.elapsed());
        }
        noop_samples.sort();
        let dispatch_floor_us = (noop_samples[1].as_secs_f64() * 1e6).max(50.0);

        // 2. Measure 4 MiB upload + readback bandwidth
        check()?;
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

        let upload = || {
            check()?;
            ctx.queue.write_buffer(&gpu_buf, 0, &payload);
            submit(None)
        };
        upload()?; // warm up
        let t_up0 = Instant::now();
        upload()?;
        let up_s = t_up0.elapsed().as_secs_f64().max(1e-6);
        let upload_gb_s = ((probe_bytes as f64 / 1e9) / up_s).clamp(1.0, 200.0);

        // Measure copy + map readback
        check()?;
        let t_dn0 = Instant::now();
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cogzilla-cal-enc"),
            });
        enc.copy_buffer_to_buffer(&gpu_buf, 0, &staging_buf, 0, probe_bytes as u64);
        let command = enc.finish();
        check()?;
        ctx.queue.submit(Some(command));
        check()?;
        let slice = staging_buf.slice(..);
        // This staging buffer is local to the probe and never reused on failure.
        map_read(&slice, deadline.saturating_duration_since(Instant::now()))?;
        check()?;
        {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| GpuError::BufferMap(e.to_string()))?;
            std::hint::black_box(mapped[0]);
            std::hint::black_box(mapped[mapped.len() - 1]);
        }
        staging_buf.unmap();
        check()?;
        let dn_s = t_dn0.elapsed().as_secs_f64().max(1e-6);
        let readback_gb_s = ((probe_bytes as f64 / 1e9) / dn_s).clamp(0.5, 200.0);

        Ok(Self {
            dispatch_floor_us,
            upload_gb_s,
            readback_gb_s,
            unified_memory: ctx.info.unified_memory,
        })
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

/// Explicit GPU name for [`DispatchPolicy`].
pub use DispatchPolicy as GpuDispatchPolicy;

impl DispatchPolicy {
    pub fn new(profile: GpuProfile) -> Self {
        Self {
            profile,
            override_mode: PolicyOverride::Auto,
            safety_margin: 1.25,
            max_in_flight: 4,
        }
    }

    /// Calibrate or force CPU dispatch if any probe fails, even for operations
    /// that bypass the cost estimate. See [`Self::try_calibrate`] for the error.
    pub fn calibrate(ctx: &GpuContext) -> Self {
        Self::try_calibrate(ctx).unwrap_or_else(|_| Self {
            override_mode: PolicyOverride::Never,
            ..Self::new(GpuProfile::conservative(ctx))
        })
    }

    /// Build a policy only if all calibration probes succeed.
    pub fn try_calibrate(ctx: &GpuContext) -> Result<Self, GpuError> {
        Ok(Self {
            override_mode: ctx.options.policy,
            ..Self::new(GpuProfile::try_calibrate(ctx)?)
        })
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
mod tests;
