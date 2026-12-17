use super::*;
use crate::coalesce::{CoalescedJob, CoalescedOutput, GpuCoalescer, OwnedCoordPlan};
use crate::colormap::GpuColormapMode;
use crate::resample::GpuSlab;

#[test]
fn uncaptured_error_marks_context_unhealthy_without_panicking() {
    let Some(ctx) = test_gpu_context("uncaptured_error_marks_context_unhealthy_without_panicking")
    else {
        return;
    };
    assert!(ctx.is_healthy());
    assert!(ctx.last_error().is_none());

    // Trigger a wgpu validation error outside any error scope (oversized buffer).
    // Without on_uncaptured_error, wgpu's default handler panics (and aborts under panic=abort).
    let oversized = ctx.device.limits().max_buffer_size.saturating_add(4096);
    let _bad = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test-oversized-uncaptured"),
        size: oversized,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

    assert!(
        !ctx.is_healthy(),
        "uncaptured wgpu error must mark GpuContext unhealthy"
    );
    assert!(
        ctx.last_error().is_some(),
        "uncaptured wgpu error must record last_error"
    );
    let err = ctx.check_healthy().unwrap_err();
    assert!(
        matches!(err, GpuError::DeviceLost(_)),
        "expected DeviceLost, got {err:?}"
    );
}

#[test]
fn checked_buffer_allocation_catches_oversized_buffer_without_tripping_uncaptured_error() {
    let Some(ctx) = test_gpu_context(
        "checked_buffer_allocation_catches_oversized_buffer_without_tripping_uncaptured_error",
    ) else {
        return;
    };
    assert!(ctx.is_healthy());

    let oversized = ctx.device.limits().max_buffer_size.saturating_add(4096);
    let err = crate::wgpu_util::create_buffer_checked(
        &ctx.device,
        &wgpu::BufferDescriptor {
            label: Some("test-oversized-scoped"),
            size: oversized,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        },
    )
    .unwrap_err();
    assert!(
        matches!(err, GpuError::DeviceError(_)),
        "expected DeviceError from error scope, got {err:?}"
    );
    assert!(
        ctx.is_healthy(),
        "scoped allocation error must not trip on_uncaptured_error"
    );
}

#[test]
fn device_destroy_marks_context_unhealthy_and_coalescer_returns_err() {
    let Some(ctx) =
        test_gpu_context("device_destroy_marks_context_unhealthy_and_coalescer_returns_err")
    else {
        return;
    };
    let coalescer = GpuCoalescer::new(&ctx, 4, 0);
    let data = vec![0.5f32; 16];
    let slab = Arc::new(GpuSlab::upload(&ctx.device, &data, 4, 4, 4).unwrap());
    let plan = OwnedCoordPlan::Separable1D {
        u: vec![0.0, 1.0, 2.0, 3.0],
        v: vec![0.0, 1.0, 2.0, 3.0],
    };

    // Sanity check: renders cleanly while healthy.
    let ok = coalescer
        .submit(CoalescedJob::Colormap {
            slab: Arc::clone(&slab),
            plan: plan.clone(),
            mode: GpuColormapMode::Nearest,
            rescale_min: 0.0,
            rescale_max: 1.0,
            lut_u32: [0xFF00_00FF; 256],
            output: CoalescedOutput::Rgba8,
        })
        .unwrap();
    assert_eq!(ok.len(), 4 * 4 * 4);

    // Destroy the wgpu device. Must not panic/abort, must mark unhealthy, and subsequent
    // submissions must return Err so callers can fall back to CPU cleanly.
    ctx.device.destroy();
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    assert!(
        !ctx.is_healthy(),
        "device.destroy() must mark GpuContext unhealthy via device-lost callback"
    );

    let err = coalescer
        .submit(CoalescedJob::Colormap {
            slab,
            plan,
            mode: GpuColormapMode::Nearest,
            rescale_min: 0.0,
            rescale_max: 1.0,
            lut_u32: [0xFF00_00FF; 256],
            output: CoalescedOutput::Rgba8,
        })
        .unwrap_err();
    assert!(
        matches!(err, GpuError::DeviceLost(_)),
        "expected DeviceLost after device.destroy(), got {err:?}"
    );
}

#[test]
fn gpu_health_initial_state_and_transitions() {
    let health = GpuHealth::new();
    assert!(health.is_healthy());
    assert!(health.last_error().is_none());
    assert!(health.check().is_ok());

    health.mark_unhealthy("uncaptured validation error");
    assert!(!health.is_healthy());
    assert_eq!(
        health.last_error().as_deref(),
        Some("uncaptured validation error")
    );

    let err = health.check().unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::Internal);
    assert!(
        matches!(&err, GpuError::DeviceLost(msg) if msg == "uncaptured validation error"),
        "unexpected error: {err:?}"
    );
}

#[test]
fn gpu_health_preserves_first_error_on_subsequent_marks() {
    let health = GpuHealth::new();
    health.mark_unhealthy("root cause");
    health.mark_unhealthy("secondary failure");

    assert!(!health.is_healthy());
    assert_eq!(health.last_error().as_deref(), Some("root cause"));
    let err = health.check().unwrap_err();
    assert!(err.to_string().contains("root cause"));
}

#[test]
fn gpu_options_default_and_custom_fields() {
    let defaults = GpuOptions::default();
    assert_eq!(defaults.adapter_index, None);
    assert!(!defaults.allow_software);

    let custom = GpuOptions {
        adapter_index: Some(1),
        allow_software: true,
        ..Default::default()
    };
    let cloned = custom.clone();
    assert_eq!(cloned.adapter_index, Some(1));
    assert!(cloned.allow_software);
    assert!(format!("{cloned:?}").contains("allow_software: true"));
}

#[test]
fn gpu_options_parse_all_process_overrides() {
    let options = GpuOptions::from_lookup(&|key| {
        Some(
            match key {
                "COGZILLA_GPU_INDEX" => " 2 ",
                "COGZILLA_ALLOW_SOFTWARE_GPU" => "yes",
                "COGZILLA_REQUIRE_GPU" => "ON",
                "COGZILLA_GPU_POLICY" => "cpu",
                "COGZILLA_GPU_COALESCE_US" => "0",
                "COGZILLA_GPU_RING_DEPTH" => "4",
                "COGZILLA_GPU_MAX_QUEUED" => "128",
                _ => return None,
            }
            .into(),
        )
    });
    assert_eq!(options.adapter_index, Some(2));
    assert!(options.allow_software && options.require_gpu);
    assert_eq!(options.policy, crate::PolicyOverride::Never);
    assert_eq!(options.coalesce_us, Some(0));
    assert_eq!(options.ring_depth, Some(4));
    assert_eq!(options.max_queued, Some(128));
}

#[test]
fn gpu_adapter_info_is_software_for_every_device_type() {
    let make_info = |device_type| GpuAdapterInfo {
        index: 0,
        name: "test-adapter".into(),
        backend: wgpu::Backend::Vulkan,
        device_type,
        driver: "test-driver".into(),
        driver_info: "1.0".into(),
        unified_memory: false,
    };

    assert!(make_info(wgpu::DeviceType::Cpu).is_software());
    assert!(!make_info(wgpu::DeviceType::DiscreteGpu).is_software());
    assert!(!make_info(wgpu::DeviceType::IntegratedGpu).is_software());
    assert!(!make_info(wgpu::DeviceType::VirtualGpu).is_software());
    assert!(!make_info(wgpu::DeviceType::Other).is_software());
}

#[test]
fn gpu_adapter_info_from_wgpu_sets_unified_memory_only_for_metal_integrated() {
    let make_raw = |device_type, backend| wgpu::AdapterInfo {
        name: "Adapter".into(),
        vendor: 0x106B,
        device: 1,
        device_type,
        device_pci_bus_id: String::new(),
        driver: "drv".into(),
        driver_info: "drv-info".into(),
        backend,
        subgroup_min_size: 0,
        subgroup_max_size: 0,
        transient_saves_memory: Some(false),
        limit_bucket: None,
    };

    let apple = GpuAdapterInfo::from_wgpu(
        0,
        &make_raw(wgpu::DeviceType::IntegratedGpu, wgpu::Backend::Metal),
    );
    assert!(apple.unified_memory);
    assert!(!apple.is_software());
    assert_eq!(apple.index, 0);
    assert_eq!(apple.name, "Adapter");
    assert_eq!(apple.driver, "drv");
    assert_eq!(apple.driver_info, "drv-info");

    let discrete_metal = GpuAdapterInfo::from_wgpu(
        1,
        &make_raw(wgpu::DeviceType::DiscreteGpu, wgpu::Backend::Metal),
    );
    assert!(!discrete_metal.unified_memory);

    let igpu_vulkan = GpuAdapterInfo::from_wgpu(
        2,
        &make_raw(wgpu::DeviceType::IntegratedGpu, wgpu::Backend::Vulkan),
    );
    assert!(!igpu_vulkan.unified_memory);

    let lavapipe =
        GpuAdapterInfo::from_wgpu(3, &make_raw(wgpu::DeviceType::Cpu, wgpu::Backend::Vulkan));
    assert!(!lavapipe.unified_memory);
    assert!(lavapipe.is_software());
}

#[test]
fn gpu_init_lock_serializes_concurrent_init_calls() {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const THREADS: usize = 4;
    let barrier = Arc::new(Barrier::new(THREADS));
    let in_critical = Arc::new(AtomicUsize::new(0));
    let max_concurrent = Arc::new(AtomicUsize::new(0));

    let handles: Vec<_> = (0..THREADS)
        .map(|_| {
            let barrier = Arc::clone(&barrier);
            let in_critical = Arc::clone(&in_critical);
            let max_concurrent = Arc::clone(&max_concurrent);
            std::thread::spawn(move || {
                barrier.wait();
                let _guard = GPU_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                let active = in_critical.fetch_add(1, Ordering::SeqCst) + 1;
                max_concurrent.fetch_max(active, Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(5));
                in_critical.fetch_sub(1, Ordering::SeqCst);
            })
        })
        .collect();

    for h in handles {
        h.join().expect("worker thread must not panic");
    }
    assert_eq!(
        max_concurrent.load(Ordering::SeqCst),
        1,
        "GPU_INIT_LOCK must serialize concurrent callers"
    );
}

#[test]
fn concurrent_gpu_context_new_default_serializes_cleanly() {
    use std::sync::Barrier;

    let Some(_probe) = test_gpu_context("concurrent_gpu_context_new_default_serializes_cleanly")
    else {
        return;
    };

    const THREADS: usize = 4;
    let barrier = Arc::new(Barrier::new(THREADS));
    let handles: Vec<_> = (0..THREADS)
        .map(|_| {
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                barrier.wait();
                let ctx = GpuContext::new(crate::GpuOptions::from_env())
                    .expect("concurrent GpuContext::new_default must succeed");
                assert!(ctx.is_healthy());
            })
        })
        .collect();

    for h in handles {
        h.join()
            .expect("concurrent GpuContext init thread must not panic");
    }
}

pub(crate) fn test_gpu_context(test_name: &str) -> Option<GpuContext> {
    match GpuContext::new(crate::GpuOptions::from_env()) {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            if gpu_required_by_env() {
                panic!(
                    "COGZILLA_REQUIRE_GPU is set, but GPU initialization failed in {test_name}: {e}"
                );
            }
            eprintln!("skipping {test_name} (no GPU adapter): {e}");
            None
        }
    }
}

#[test]
fn malformed_index_uses_default_adapter() {
    for bad in ["-1", "x", ""] {
        let options = GpuOptions::from_lookup(&|k| (k == "COGZILLA_GPU_INDEX").then(|| bad.into()));
        assert_eq!(options.adapter_index, None);
    }
}

#[test]
fn gpu_health_mark_unhealthy_invokes_registered_wakers_immediately_3356() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let health = Arc::new(GpuHealth::new());
    let wakes = Arc::new(AtomicUsize::new(0));
    let w1 = Arc::clone(&wakes);
    let _g1 = health.register_wake(move || {
        w1.fetch_add(1, Ordering::SeqCst);
    });
    // Dropping a guard before failure unregisters it so it never fires.
    let w_dropped = Arc::clone(&wakes);
    let g_drop = health.register_wake(move || {
        w_dropped.fetch_add(100, Ordering::SeqCst);
    });
    drop(g_drop);
    assert_eq!(wakes.load(Ordering::SeqCst), 0);

    // First failure wakes registered listeners once; subsequent marks do not double-fire.
    health.mark_unhealthy("injected device lost");
    assert_eq!(wakes.load(Ordering::SeqCst), 1);
    health.mark_unhealthy("second error");
    assert_eq!(wakes.load(Ordering::SeqCst), 1);

    // Registering after unhealthy fires immediately without parking.
    let w2 = Arc::clone(&wakes);
    let _g2 = health.register_wake(move || {
        w2.fetch_add(1, Ordering::SeqCst);
    });
    assert_eq!(wakes.load(Ordering::SeqCst), 2);
}
