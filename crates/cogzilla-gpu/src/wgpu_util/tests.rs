use super::*;

#[test]
fn wait_map_rx_times_out_when_pending_through_deadline() {
    let health = GpuHealth::new();
    let (_tx, rx) = mpsc::channel();
    let start = Instant::now();
    let err = GpuCompletionPoller::wait_map_rx(&rx, Duration::from_millis(60), &health)
        .expect_err("pending map must time out");
    assert!(matches!(err, GpuError::BufferMap(_)), "got {err:?}");
    assert!(start.elapsed() >= Duration::from_millis(50));
}

#[test]
fn wait_map_rx_fails_fast_on_device_loss_while_waiting() {
    let health = Arc::new(GpuHealth::new());
    let (_tx, rx) = mpsc::channel();
    let h = Arc::clone(&health);
    let killer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(25));
        h.mark_unhealthy("simulated device loss");
    });
    let start = Instant::now();
    let err = GpuCompletionPoller::wait_map_rx(&rx, Duration::from_secs(5), &health)
        .expect_err("device loss must abort waiter");
    killer.join().unwrap();
    assert!(matches!(err, GpuError::DeviceLost(_)), "got {err:?}");
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "device loss took too long to wake waiter: {:?}",
        start.elapsed()
    );
}

#[test]
fn pending_map_guard_handles_late_callback_after_drop() {
    let state = Arc::new((
        Mutex::new(PollerState {
            pending: 0,
            generation: 0,
            shutdown: false,
        }),
        Condvar::new(),
    ));
    let guard = PendingMapGuard::new_inactive(Arc::clone(&state));
    guard.activate();
    assert_eq!(state.0.lock().unwrap().pending, 1);
    let late_cb_guard = Arc::clone(&guard);
    // Simulate waiter timing out / cancelling and releasing the guard first.
    guard.release();
    assert_eq!(state.0.lock().unwrap().pending, 0);
    // Late callback fires afterwards and calls release() + drops: must stay at 0 without underflow.
    late_cb_guard.release();
    drop(late_cb_guard);
    drop(guard);
    assert_eq!(state.0.lock().unwrap().pending, 0);

    // Synchronous callback releasing before activate() must leave pending at 0.
    let sync_guard = PendingMapGuard::new_inactive(Arc::clone(&state));
    sync_guard.release();
    sync_guard.activate();
    assert_eq!(state.0.lock().unwrap().pending, 0);
}

#[test]
fn wait_map_rx_classified_distinguishes_all_outcomes() {
    let health = GpuHealth::new();

    // Ok
    let (tx, rx) = mpsc::channel();
    tx.send(Ok(())).unwrap();
    assert!(
        GpuCompletionPoller::wait_map_rx_classified(&rx, Duration::from_millis(50), &health)
            .is_ok()
    );

    // Map error
    let (tx, rx) = mpsc::channel();
    tx.send(Err(wgpu::BufferAsyncError)).unwrap();
    let err =
        GpuCompletionPoller::wait_map_rx_classified(&rx, Duration::from_millis(50), &health)
            .expect_err("map error must fail");
    assert!(matches!(err, MapWaitError::Map(_)), "got {err:?}");

    // Callback dropped
    let (tx, rx) = mpsc::channel::<Result<(), wgpu::BufferAsyncError>>();
    drop(tx);
    let err =
        GpuCompletionPoller::wait_map_rx_classified(&rx, Duration::from_millis(50), &health)
            .expect_err("dropped callback must fail");
    assert!(matches!(err, MapWaitError::CallbackDropped), "got {err:?}");

    // Timeout
    let (_tx, rx) = mpsc::channel();
    let err =
        GpuCompletionPoller::wait_map_rx_classified(&rx, Duration::from_millis(20), &health)
            .expect_err("pending channel must time out");
    assert!(matches!(err, MapWaitError::Timeout(_)), "got {err:?}");

    // Device lost
    let lost_health = GpuHealth::new();
    lost_health.mark_unhealthy("simulated lost");
    let (tx, rx) = mpsc::channel();
    tx.send(Ok(())).unwrap();
    let err = GpuCompletionPoller::wait_map_rx_classified(
        &rx,
        Duration::from_millis(50),
        &lost_health,
    )
    .expect_err("unhealthy device must fail even with ready callback");
    assert!(matches!(err, MapWaitError::DeviceLost(_)), "got {err:?}");
}

fn staging_buffer_with_bytes(ctx: &crate::context::GpuContext, data: &[u8]) -> wgpu::Buffer {
    let len = data.len() as u64;
    let src = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("unmap-guard-test-src"),
        size: len,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let staging_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("unmap-guard-test-staging"),
        size: len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue.write_buffer(&src, 0, data);
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("unmap-guard-test-copy"),
        });
    encoder.copy_buffer_to_buffer(&src, 0, &staging_buf, 0, len);
    ctx.queue.submit([encoder.finish()]);
    staging_buf
}

#[test]
fn readback_staging_unmaps_buffer_on_callback_panic_1666() {
    let Some(ctx) = crate::context::test_gpu_context(
        "readback_staging_unmaps_buffer_on_callback_panic_1666",
    ) else {
        return;
    };
    let poller = ctx.poller();
    let expected = vec![0xA5u8; 64];
    let mut staging_buf = staging_buffer_with_bytes(&ctx, &expected);

    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = poller.readback_staging(&mut staging_buf, expected.len() as u64, |mapped| {
            assert_eq!(mapped, expected.as_slice());
            panic!("intentional readback callback panic (#1666)");
        });
    }));
    assert!(panicked.is_err(), "callback panic must unwind out of readback_staging");

    // If UnmapGuard failed to drop BufferView first and unmap `staging_buf` during unwind,
    // this immediate re-map on the same buffer would fail or poison the device.
    let reread = poller
        .readback_staging(&mut staging_buf, expected.len() as u64, |mapped| {
            mapped.to_vec()
        })
        .expect("staging_buf must be cleanly unmapped after callback panic");
    assert_eq!(reread, expected);
    ctx.check_healthy()
        .expect("UnmapGuard unwind must not trigger any wgpu validation error");
}

#[test]
fn readback_staging_normal_and_early_error_unmap_without_double_unmap_1666() {
    let Some(ctx) = crate::context::test_gpu_context(
        "readback_staging_normal_and_early_error_unmap_without_double_unmap_1666",
    ) else {
        return;
    };
    let poller = ctx.poller();
    let expected = vec![0x5Au8; 64];
    let mut staging_buf = staging_buffer_with_bytes(&ctx, &expected);

    // Early error return from the user closure must still unmap cleanly once.
    let early: Result<Vec<u8>, &'static str> = poller
        .readback_staging(&mut staging_buf, expected.len() as u64, |mapped| {
            if mapped.first() == Some(&0x5A) {
                return Err("early-return");
            }
            Ok(mapped.to_vec())
        })
        .expect("readback_staging itself must succeed");
    assert_eq!(early, Err("early-return"));

    // Two consecutive normal readbacks verify single unmap per call with no double-unmap.
    for _ in 0..2 {
        let reread = poller
            .readback_staging(&mut staging_buf, expected.len() as u64, |mapped| {
                mapped.to_vec()
            })
            .expect("repeated readback must succeed cleanly");
        assert_eq!(reread, expected);
    }
    ctx.check_healthy()
        .expect("repeated readbacks must not trigger any wgpu validation error");
}

#[test]
fn shrinkable_buffer_grow_and_shrink_invariants() {
    let mut buf = ShrinkableBuffer::new("init", 64);

    // No-op when target <= capacity (allocator must not be called).
    buf.grow_to(64, |_| panic!("must not allocate when already at capacity"))
        .unwrap();
    assert_eq!((*buf.get(), buf.capacity()), ("init", 64));

    // Failed grow leaves existing value and capacity intact.
    let err = buf
        .grow_to(256, |_| Err(GpuError::DeviceError("oom".into())))
        .expect_err("failed grow must propagate error");
    assert!(matches!(err, GpuError::DeviceError(_)));
    assert_eq!((*buf.get(), buf.capacity()), ("init", 64));

    // Successful grow commits value and capacity together.
    buf.grow_to(256, |cap| {
        assert_eq!(cap, 256);
        Ok("grown")
    })
    .unwrap();
    assert_eq!((*buf.get(), buf.capacity()), ("grown", 256));

    // Failed shrink is best-effort and preserves oversized value + capacity.
    assert!(!buf.shrink_to(64, |_| Err(GpuError::DeviceError("oom".into()))));
    assert_eq!((*buf.get(), buf.capacity()), ("grown", 256));

    // Successful shrink replaces value and resets capacity.
    assert!(buf.shrink_to(64, |cap| {
        assert_eq!(cap, 64);
        Ok("shrunk")
    }));
    assert_eq!((*buf.get(), buf.capacity()), ("shrunk", 64));

    // No-op shrink when already at or below retained cap.
    assert!(!buf.shrink_to(64, |_| panic!("must not shrink when <= retained")));
}
