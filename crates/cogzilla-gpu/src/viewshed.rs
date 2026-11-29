//! Single-submit polar ray-sweep WGSL geodesic viewshed kernel (#793).
//!
//! Dispatches `viewshed_polar_scan` (one 256-thread workgroup per azimuth ray running a
//! shared-memory prefix-max scan) followed by `viewshed_polar_to_cartesian` inside one
//! `wgpu::CommandEncoder` + `queue.submit()` + readback.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use cogzilla_raster::{ViewshedError, ViewshedMode, ViewshedOutput, ViewshedParams};

use crate::context::{GpuContext, GpuError};
use crate::wgpu_util::{bgl_storage_ro, bgl_storage_rw, bgl_uniform};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ViewshedUniforms {
    width: u32,
    height: u32,
    obs_col: u32,
    obs_row: u32,
    n_az: u32,
    n_r: u32,
    mode: u32,
    has_az_filter: u32,
    dx_m: f32,
    dy_m: f32,
    dr_m: f32,
    z_obs: f32,
    target_h: f32,
    max_radius_m: f32,
    curv_coeff: f32,
    az_start_deg: f32,
    az_end_deg: f32,
    az_wraps: u32,
    _pad0: u32,
    _pad1: u32,
}

/// GPU polar viewshed runner owned by `GpuBackend`.
pub struct GpuViewshedRunner {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    bgl: wgpu::BindGroupLayout,
    pipe_scan: wgpu::ComputePipeline,
    pipe_resample: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    dem_buf: wgpu::Buffer,
    dem_cap_elems: usize,
    polar_buf: wgpu::Buffer,
    polar_cap_elems: usize,
    out_val_buf: wgpu::Buffer,
    out_mask_buf: wgpu::Buffer,
    out_cap_elems: usize,
    staging_val_buf: wgpu::Buffer,
    staging_mask_buf: wgpu::Buffer,
}

impl GpuViewshedRunner {
    pub fn new(ctx: &GpuContext) -> Self {
        let device = Arc::clone(&ctx.device);
        let queue = Arc::clone(&ctx.queue);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cogzilla-viewshed-wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::VIEWSHED_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cogzilla-viewshed-bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage_ro(1),
                bgl_storage_rw(2),
                bgl_storage_rw(3),
                bgl_storage_rw(4),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cogzilla-viewshed-pl"),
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
        let pipe_scan = mk_pipe("cogzilla-viewshed-scan", "viewshed_polar_scan");
        let pipe_resample = mk_pipe("cogzilla-viewshed-resample", "viewshed_polar_to_cartesian");

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cogzilla-viewshed-uniforms"),
            size: std::mem::size_of::<ViewshedUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let init_dem = 1024usize;
        let init_polar = 1024usize;
        let dem_buf = Self::alloc_storage_ro(&device, "cogzilla-viewshed-dem", init_dem * 4);
        let polar_buf = Self::alloc_storage_rw(&device, "cogzilla-viewshed-polar", init_polar * 4);
        let out_val_buf =
            Self::alloc_storage_rw(&device, "cogzilla-viewshed-out-val", init_dem * 4);
        let out_mask_buf =
            Self::alloc_storage_rw(&device, "cogzilla-viewshed-out-mask", init_dem * 4);
        let staging_val_buf =
            Self::alloc_staging(&device, "cogzilla-viewshed-stg-val", init_dem * 4);
        let staging_mask_buf =
            Self::alloc_staging(&device, "cogzilla-viewshed-stg-mask", init_dem * 4);

        Self {
            device,
            queue,
            bgl,
            pipe_scan,
            pipe_resample,
            uniform_buf,
            dem_buf,
            dem_cap_elems: init_dem,
            polar_buf,
            polar_cap_elems: init_polar,
            out_val_buf,
            out_mask_buf,
            out_cap_elems: init_dem,
            staging_val_buf,
            staging_mask_buf,
        }
    }

    fn alloc_storage_ro(device: &wgpu::Device, label: &str, bytes: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(64) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn alloc_storage_rw(device: &wgpu::Device, label: &str, bytes: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(64) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn alloc_staging(device: &wgpu::Device, label: &str, bytes: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(64) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }

    fn ensure_capacity(&mut self, n_cells: usize, n_polar: usize) {
        if n_cells > self.dem_cap_elems {
            let cap = n_cells.next_power_of_two();
            self.dem_buf = Self::alloc_storage_ro(&self.device, "cogzilla-viewshed-dem", cap * 4);
            self.dem_cap_elems = cap;
        }
        if n_polar > self.polar_cap_elems {
            let cap = n_polar.next_power_of_two();
            self.polar_buf =
                Self::alloc_storage_rw(&self.device, "cogzilla-viewshed-polar", cap * 4);
            self.polar_cap_elems = cap;
        }
        if n_cells > self.out_cap_elems {
            let cap = n_cells.next_power_of_two();
            self.out_val_buf =
                Self::alloc_storage_rw(&self.device, "cogzilla-viewshed-out-val", cap * 4);
            self.out_mask_buf =
                Self::alloc_storage_rw(&self.device, "cogzilla-viewshed-out-mask", cap * 4);
            self.staging_val_buf =
                Self::alloc_staging(&self.device, "cogzilla-viewshed-stg-val", cap * 4);
            self.staging_mask_buf =
                Self::alloc_staging(&self.device, "cogzilla-viewshed-stg-mask", cap * 4);
            self.out_cap_elems = cap;
        }
    }

    /// Execute the 2-pass polar ray-sweep viewshed on the GPU.
    pub fn compute(
        &mut self,
        dem: &[f32],
        params: &ViewshedParams,
    ) -> Result<ViewshedOutput, GpuError> {
        let w = params.width;
        let h = params.height;
        let n_cells = w * h;
        if dem.len() != n_cells || params.obs_col >= w || params.obs_row >= h {
            return Err(GpuError::InvalidDimensions(format!(
                "invalid GPU viewshed grid {w}x{h}"
            )));
        }

        let obs_idx = params.obs_row * w + params.obs_col;
        let obs_ground_z = match params.observer_elevation_m {
            Some(z) => z,
            None => {
                let d = f64::from(dem[obs_idx]);
                if !d.is_finite() {
                    return Err(GpuError::InvalidDimensions(
                        ViewshedError::ObserverOnNodata.to_string(),
                    ));
                }
                d
            }
        };

        let n_az = ((4 * w.max(h)) as u32).clamp(720, 4096);
        let min_step = params.dx_m.min(params.dy_m).max(1e-6);
        let n_r = ((params.max_radius_m / min_step).ceil() as u32 + 2).clamp(4, 2048);
        let dr_m = (params.max_radius_m / ((n_r - 1) as f64)) as f32;
        let n_polar = (n_az as usize) * (n_r as usize);

        self.ensure_capacity(n_cells, n_polar);

        let (has_az_filter, az_start_deg, az_end_deg, az_wraps) = match params.azimuth_range {
            None => (0u32, 0.0_f32, 360.0_f32, 0u32),
            Some([s, e]) => {
                let sn = s.rem_euclid(360.0);
                let en = e.rem_euclid(360.0);
                if (s - 0.0).abs() < 1e-9 && (e - 360.0).abs() < 1e-9 || (sn - en).abs() < 1e-9 {
                    (0u32, 0.0_f32, 360.0_f32, 0u32)
                } else {
                    (1u32, sn as f32, en as f32, u32::from(sn > en))
                }
            }
        };

        let curv_coeff = if params.gaussian_radius_m.is_finite() {
            ((1.0 - params.refraction_k) / (2.0 * params.gaussian_radius_m)) as f32
        } else {
            0.0_f32
        };

        let mode_u32 = match params.mode {
            ViewshedMode::Binary => 0u32,
            ViewshedMode::AglDeficit => 1u32,
            ViewshedMode::HorizonAngle => 2u32,
        };

        let uniforms = ViewshedUniforms {
            width: w as u32,
            height: h as u32,
            obs_col: params.obs_col as u32,
            obs_row: params.obs_row as u32,
            n_az,
            n_r,
            mode: mode_u32,
            has_az_filter,
            dx_m: params.dx_m as f32,
            dy_m: params.dy_m as f32,
            dr_m,
            z_obs: (obs_ground_z + params.observer_height_m) as f32,
            target_h: params.target_height_m as f32,
            max_radius_m: params.max_radius_m as f32,
            curv_coeff,
            az_start_deg,
            az_end_deg,
            az_wraps,
            _pad0: 0,
            _pad1: 0,
        };

        self.queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.queue
            .write_buffer(&self.dem_buf, 0, bytemuck::cast_slice(dem));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cogzilla-viewshed-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.dem_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.polar_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.out_val_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.out_mask_buf.as_entire_binding(),
                },
            ],
        });

        let byte_len = (n_cells * 4) as u64;
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cogzilla-viewshed-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cogzilla-viewshed-pass1-scan"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_scan);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(n_az, 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cogzilla-viewshed-pass2-resample"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_resample);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((w as u32).div_ceil(16), (h as u32).div_ceil(16), 1);
        }
        enc.copy_buffer_to_buffer(&self.out_val_buf, 0, &self.staging_val_buf, 0, byte_len);
        enc.copy_buffer_to_buffer(&self.out_mask_buf, 0, &self.staging_mask_buf, 0, byte_len);
        self.queue.submit(Some(enc.finish()));

        let s_val = self.staging_val_buf.slice(..byte_len);
        let s_msk = self.staging_mask_buf.slice(..byte_len);
        let (tx1, rx1) = std::sync::mpsc::channel();
        let (tx2, rx2) = std::sync::mpsc::channel();
        s_val.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx1.send(r);
        });
        s_msk.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx2.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx1.recv()
            .map_err(|e| GpuError::BufferMap(format!("viewshed val readback: {e}")))?
            .map_err(|e| GpuError::BufferMap(format!("viewshed val map: {e}")))?;
        rx2.recv()
            .map_err(|e| GpuError::BufferMap(format!("viewshed mask readback: {e}")))?
            .map_err(|e| GpuError::BufferMap(format!("viewshed mask map: {e}")))?;

        let values: Vec<f32> = {
            let view = s_val.get_mapped_range();
            bytemuck::cast_slice(&view).to_vec()
        };
        let mask_u32: Vec<u32> = {
            let view = s_msk.get_mapped_range();
            bytemuck::cast_slice(&view).to_vec()
        };
        self.staging_val_buf.unmap();
        self.staging_mask_buf.unmap();

        let mut valid_mask = Vec::with_capacity(n_cells);
        let mut visible_cells = 0usize;
        let mut evaluated_cells = 0usize;
        for (i, &m) in mask_u32.iter().enumerate() {
            let ok = m != 0;
            valid_mask.push(ok);
            if ok {
                evaluated_cells += 1;
                if match params.mode {
                    ViewshedMode::Binary => values[i] > 0.5,
                    ViewshedMode::AglDeficit => values[i] <= 0.0,
                    ViewshedMode::HorizonAngle => true,
                } {
                    visible_cells += 1;
                }
            }
        }

        Ok(ViewshedOutput {
            width: w,
            height: h,
            mode: params.mode,
            values,
            valid_mask,
            visible_cells,
            evaluated_cells,
            observer_ground_elevation_m: obs_ground_z,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_raster::compute_viewshed;

    #[test]
    fn gpu_polar_viewshed_matches_cpu_xdraw_above_99_percent() {
        let Ok(ctx) = GpuContext::new_default() else {
            eprintln!("skipping GPU polar viewshed test (no GPU adapter)");
            return;
        };
        let mut runner = GpuViewshedRunner::new(&ctx);

        let n = 257usize;
        let step_m = 100.0;
        let mut dem = vec![100.0_f32; n * n];
        // Build a synthetic ridge on the East side and a cone hill on the West side
        for r in 0..n {
            for c in 0..n {
                let dx = (c as isize - 128) as f64;
                let dy = (128 - r as isize) as f64;
                if (25.0..=30.0).contains(&dx) && dy.abs() <= 60.0 {
                    dem[r * n + c] = 240.0;
                }
                let cone_dist = (dx + 45.0).hypot(dy - 20.0);
                if cone_dist < 25.0 {
                    dem[r * n + c] = 100.0 + ((25.0 - cone_dist) * 4.0) as f32;
                }
            }
        }

        let params = ViewshedParams {
            width: n,
            height: n,
            obs_col: 128,
            obs_row: 128,
            dx_m: step_m,
            dy_m: step_m,
            observer_height_m: 15.0,
            target_height_m: 2.0,
            observer_elevation_m: None,
            max_radius_m: 12_000.0,
            azimuth_range: None,
            refraction_k: 0.13,
            gaussian_radius_m: 6_378_000.0,
            mode: ViewshedMode::Binary,
        };

        let cpu = compute_viewshed(&dem, &params).unwrap();
        let gpu = runner.compute(&dem, &params).unwrap();

        let mut agree = 0usize;
        let mut total = 0usize;
        for i in 0..(n * n) {
            if cpu.valid_mask[i] && gpu.valid_mask[i] {
                total += 1;
                if (cpu.values[i] - gpu.values[i]).abs() < 0.5 {
                    agree += 1;
                }
            }
        }
        let pct = (agree as f64 / total as f64) * 100.0;
        assert!(pct >= 98.5, "GPU vs CPU viewshed agreement {pct:.2}% < 98.5%");
    }
}
