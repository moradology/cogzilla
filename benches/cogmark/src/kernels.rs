use super::*;
use cogzilla_gpu::{
    GpuContext, GpuError, GpuMosaicCompositor, GpuOptions, GpuPixelSelection,
    MosaicCompositeResult, MosaicOutput, MosaicUpload,
};
use cogzilla_kernel::{DemAlgorithm, eval_horizon_plane_with_clean};

pub fn gpu(metrics: &mut metrics::Metrics) {
    let ctx = match GpuContext::new(GpuOptions::from_env()) {
        Ok(ctx) => Some(ctx),
        Err(GpuError::NoAdapter { .. }) => {
            metrics.skipped("BM-20-gpu-mean-upload-readback", "no adapter");
            None
        }
        Err(e) => panic!("GPU initialization failed: {e}"),
    };
    let mut gpu = ctx.as_ref().map(GpuMosaicCompositor::new);
    let a: Vec<f32> = (0..65536).map(|i| (i % 127) as f32).collect();
    let b: Vec<f32> = a.iter().rev().copied().collect();
    let cpu = || {
        a.iter()
            .zip(&b)
            .map(|(a, b)| (a + b) * 0.5)
            .collect::<Vec<_>>()
    };
    let expected = cpu();
    let mut samples = vec![Vec::new(); if gpu.is_some() { 2 } else { 1 }];
    let mut run_case = |i: usize| {
        let start = Instant::now();
        let out = if i == 0 {
            cpu()
        } else {
            let result = gpu
                .as_mut()
                .unwrap()
                .composite(
                    MosaicUpload::Direct {
                        planes: &[&a, &b],
                        width: 256,
                        height: 256,
                    },
                    GpuPixelSelection::Mean,
                    MosaicOutput::F32,
                )
                .unwrap();
            let MosaicCompositeResult::F32(out) = result else {
                unreachable!()
            };
            out
        };
        let us = fixtures::elapsed_us(start);
        assert_eq!(out, expected);
        us
    };
    for i in 0..samples.len() {
        run_case(i);
    }
    for i in metrics::timings(samples.len()) {
        samples[i].push(run_case(i));
    }
    for (id, times) in ["BM-20-cpu-mean-control", "BM-20-gpu-mean-upload-readback"]
        .into_iter()
        .zip(samples)
    {
        metrics.time(id, times);
    }
}

pub fn horizon(metrics: &mut metrics::Metrics) {
    const W: usize = 96;
    const H: usize = 96;
    const R: usize = 8;
    let dem: Vec<_> = (0..(W + 2 * R) * (H + 2 * R))
        .map(|i| ((i * 17) % 199) as f32)
        .collect();
    let alg = DemAlgorithm::Svf {
        radius: R as u8,
        directions: 8,
        z_factor: 1.,
    };
    let mut samples = [Vec::new(), Vec::new()];
    let mut reference = None;
    let mut run_case = |i: usize| {
        let start = Instant::now();
        let out = eval_horizon_plane_with_clean(&dem, W, H, R, 30., 30., alg, i == 1);
        let us = fixtures::elapsed_us(start);
        let expected = reference.get_or_insert_with(|| out.clone());
        assert!(expected.iter().zip(out).all(|(a, b)| (a - b).abs() < 1e-4));
        us
    };
    for i in 0..samples.len() {
        run_case(i);
    }
    for i in metrics::timings(samples.len()) {
        samples[i].push(run_case(i));
    }
    #[cfg(target_arch = "aarch64")]
    let backend = "neon";
    #[cfg(target_arch = "x86_64")]
    let backend = if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        "avx2-fma"
    } else {
        "scalar"
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let backend = "native";
    for (label, times) in ["nodata-aware-control", backend].into_iter().zip(samples) {
        let id = format!("BM-21-svf-{label}");
        let us = metrics.time(&id, times);
        metrics.add(
            &id,
            "pixels_per_second",
            (W * H) as f64 * 1e6 / us,
            "pixels/s",
            false,
        );
    }
}
