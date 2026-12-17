use super::*;

#[test]
fn fork_safe_runtime_tracks_pid_and_executes() {
    let rt = ForkSafeRuntime::new().expect("rt");
    assert_eq!(rt.owner_pid(), std::process::id());
    let val = rt.block_on(async { 40usize + 2 }).expect("block_on");
    assert_eq!(val, 42);
}

#[test]
fn fork_safe_runtime_rebuilds_on_simulated_pid_mismatch() {
    let rt = ForkSafeRuntime::new().expect("rt");
    // Simulate a child process after os.fork() by mutating recorded PID.
    rt.state.simulate_fork_pid();
    let val = rt.block_on(async { 99u32 }).expect("rebuild after fork");
    assert_eq!(val, 99);
    assert_eq!(rt.owner_pid(), std::process::id());
}

#[test]
fn fork_safe_survives_locked_parent_mutex_and_child_drop() {
    use std::sync::atomic::AtomicBool;

    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    // 1. Even if a parent thread held the mutex at fork(), child access must not deadlock
    //    and must rebuild fresh state without touching or dropping the inherited slot.
    let rt = ForkSafeRuntime::new().expect("rt");
    let leaked_guard = rt.state.lock_active_slot_for_test();
    rt.state.simulate_fork_pid();
    // Keep the old slot's mutex permanently locked (simulating a dead parent thread).
    std::mem::forget(leaked_guard);

    let val = rt
        .block_on(async { 123u32 })
        .expect("child runtime must not deadlock on parent-held mutex");
    assert_eq!(val, 123);
    assert_eq!(rt.owner_pid(), std::process::id());

    // 2. Dropping an inherited ForkSafe<T> in a child process must never run T::drop
    //    and must never touch a parent-held mutex.
    let dropped = Arc::new(AtomicBool::new(false));
    let cell = SyncHandle::new(DropFlag(Arc::clone(&dropped)));
    let cell_guard = cell.lock_active_slot_for_test();
    cell.simulate_fork_pid();
    std::mem::forget(cell_guard);
    drop(cell);
    assert!(
        !dropped.load(Ordering::SeqCst),
        "dropping an inherited pre-fork slot in a child must not drop inner state"
    );

    // 3. Dropping a same-process ForkSafe<T> must drop inner state normally.
    let dropped_same = Arc::new(AtomicBool::new(false));
    let cell_same = SyncHandle::new(DropFlag(Arc::clone(&dropped_same)));
    drop(cell_same);
    assert!(
        dropped_same.load(Ordering::SeqCst),
        "dropping a same-process slot must drop inner state normally"
    );
}

#[test]
fn context_fork_rebuilds_tiler_and_disables_disk_cache() {
    let dir =
        std::env::temp_dir().join(format!("cogzilla_py_ctx_fork_disk_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create disk cache dir");

    let ctx = ContextInner::new(16, Some(dir.clone()), 4, false).expect("context");
    let tiler_before = ctx.tiler().expect("tiler before fork");
    let store_before = match &tiler_before.store {
        crate::store::PyByteStore::Native(s) => Arc::clone(s),
        crate::store::PyByteStore::Memory(_) => panic!("expected native store"),
    };
    assert!(
        store_before.disk_cache.is_some(),
        "parent context must enable DiskBlockCache when disk_cache_dir and disk_cache_mb > 0"
    );

    // Simulate os.fork() in child process.
    ctx.simulate_fork_pid();

    let tiler_after = ctx.tiler().expect("tiler after fork");
    let store_after = match &tiler_after.store {
        crate::store::PyByteStore::Native(s) => Arc::clone(s),
        crate::store::PyByteStore::Memory(_) => panic!("expected native store"),
    };
    assert!(
        !Arc::ptr_eq(&store_before, &store_after),
        "forked child must rebuild a fresh CogStore"
    );
    assert!(
        !Arc::ptr_eq(&tiler_before, &tiler_after),
        "forked child must rebuild a fresh TilerContext"
    );
    assert!(
        store_after.disk_cache.is_none(),
        "forked child must disable shared DiskBlockCache to prevent cross-worker races"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn context_gpu_false_disables_tiler_gpu() {
    let ctx = ContextInner::new(16, None, 0, false).expect("cpu context");
    assert!(!ctx.gpu);
    let tiler = ctx.tiler().expect("tiler");
    assert!(tiler.gpu.is_none());
}

#[cfg(not(feature = "gpu"))]
#[test]
fn context_gpu_true_without_feature_is_rejected() {
    let err = ContextInner::new(16, None, 0, true)
        .err()
        .expect("gpu=true must fail without gpu feature");
    assert!(err.contains("gpu"), "unexpected error: {err}");

    Python::initialize();
    Python::attach(|py| {
        let py_err = PyContext::new(16, None, 0, true)
            .err()
            .expect("PyContext(gpu=True) must raise ValueError without gpu feature");
        assert!(py_err.is_instance_of::<PyValueError>(py));
    });
}
