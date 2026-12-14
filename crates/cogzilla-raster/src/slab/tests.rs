use super::*;

#[test]
fn slab_arena_recycles_standard_block_allocations() {
    let s1 = AlignedF32Slab::new_uninit(256 * 256);
    let p1 = s1.as_slice().as_ptr();
    drop(s1);
    let s2 = AlignedF32Slab::new_uninit(256 * 256);
    let p2 = s2.as_slice().as_ptr();
    assert_eq!(
        p1, p2,
        "expected 256x256 slab pointer to be recycled from free-list"
    );
}

#[test]
#[should_panic(expected = "AlignedF32Slab size overflow")]
fn slab_new_uninit_panics_on_size_overflow_wrap_to_zero() {
    let _ = AlignedF32Slab::new_uninit(usize::MAX / std::mem::size_of::<f32>() + 1);
}

#[test]
#[should_panic(expected = "AlignedF32Slab size overflow")]
fn slab_new_uninit_panics_on_size_overflow_small_wrap() {
    let _ = AlignedF32Slab::new_uninit(usize::MAX / std::mem::size_of::<f32>() + 2);
}

#[test]
fn slab_hugepage_size_is_zero_initialized_and_page_aligned() {
    let len = HUGE_SLAB_BYTES / std::mem::size_of::<f32>();
    let slab = AlignedF32Slab::new_uninit(len);
    assert_eq!(slab.len(), len);
    assert_eq!((slab.as_slice().as_ptr() as usize) % 4096, 0);
    assert!(slab.as_slice().iter().all(|&v| v == 0.0));
}

#[test]
fn sample_and_validity_cover_all_band_data_variants() {
    // U8 with nodata = 255 and valid 0
    let u8_band = BandData::U8 {
        data: Box::new([0, 42, u8::MAX]),
        nodata: Some(u8::MAX),
    };
    assert_eq!(u8_band.as_u8_slice(), Some(&[0, 42, u8::MAX][..]));
    assert_eq!(u8_band.as_u16_slice(), None);
    assert_eq!(
        u8_band.sample(0),
        Some(Sample {
            value: SampleValue::U8(0),
            valid: true
        })
    );
    assert_eq!(
        u8_band.sample(1),
        Some(Sample {
            value: SampleValue::U8(42),
            valid: true
        })
    );
    assert_eq!(
        u8_band.sample(2),
        Some(Sample {
            value: SampleValue::U8(u8::MAX),
            valid: false
        })
    );
    assert_eq!(u8_band.sample(3), None);
    assert_eq!(u8_band.validity().len(), 3);
    assert!(!u8_band.validity().is_empty());
    assert_eq!(u8_band.validity().is_valid(0), Some(true));
    assert_eq!(u8_band.validity().is_valid(1), Some(true));
    assert_eq!(u8_band.validity().is_valid(2), Some(false));
    assert_eq!(u8_band.validity().is_valid(3), None);

    // U16 with nodata = u16::MAX and valid 0
    let u16_band = BandData::U16 {
        data: Box::new([0, u16::MAX]),
        nodata: Some(u16::MAX),
    };
    assert_eq!(u16_band.as_u16_slice(), Some(&[0, u16::MAX][..]));
    assert_eq!(u16_band.as_u8_slice(), None);
    assert_eq!(
        u16_band.sample(0),
        Some(Sample {
            value: SampleValue::U16(0),
            valid: true
        })
    );
    assert_eq!(
        u16_band.sample(1),
        Some(Sample {
            value: SampleValue::U16(u16::MAX),
            valid: false
        })
    );
    assert_eq!(u16_band.sample(2), None);
    assert_eq!(u16_band.validity().is_valid(0), Some(true));
    assert_eq!(u16_band.validity().is_valid(1), Some(false));
    assert_eq!(u16_band.validity().is_valid(2), None);

    // I64 with both nodata sentinel and per-pixel validity mask
    let i64_band = BandData::I64 {
        data: Box::new([0, i64::MIN, 9_007_199_254_740_993]),
        nodata: Some(i64::MIN),
        valid: Some(Box::new([1, 1, 0])),
    };
    assert_eq!(
        i64_band.as_i64_slice(),
        Some(&[0, i64::MIN, 9_007_199_254_740_993][..])
    );
    assert_eq!(
        i64_band.sample(0),
        Some(Sample {
            value: SampleValue::I64(0),
            valid: true
        })
    );
    assert_eq!(
        i64_band.sample(1),
        Some(Sample {
            value: SampleValue::I64(i64::MIN),
            valid: false
        })
    );
    assert_eq!(
        i64_band.sample(2),
        Some(Sample {
            value: SampleValue::I64(9_007_199_254_740_993),
            valid: false
        })
    );
    assert_eq!(i64_band.sample(3), None);
    assert_eq!(i64_band.validity().is_valid(0), Some(true));
    assert_eq!(i64_band.validity().is_valid(1), Some(false));
    assert_eq!(i64_band.validity().is_valid(2), Some(false));
    assert_eq!(i64_band.validity().is_valid(3), None);

    // U64 with both nodata sentinel and per-pixel validity mask
    let u64_band = BandData::U64 {
        data: Box::new([0, u64::MAX, 18_000_000_000_000_000_001]),
        nodata: Some(u64::MAX),
        valid: Some(Box::new([1, 1, 0])),
    };
    assert_eq!(
        u64_band.as_u64_slice(),
        Some(&[0, u64::MAX, 18_000_000_000_000_000_001][..])
    );
    assert_eq!(
        u64_band.sample(0),
        Some(Sample {
            value: SampleValue::U64(0),
            valid: true
        })
    );
    assert_eq!(
        u64_band.sample(1),
        Some(Sample {
            value: SampleValue::U64(u64::MAX),
            valid: false
        })
    );
    assert_eq!(
        u64_band.sample(2),
        Some(Sample {
            value: SampleValue::U64(18_000_000_000_000_000_001),
            valid: false
        })
    );
    assert_eq!(u64_band.sample(3), None);
    assert_eq!(u64_band.validity().is_valid(0), Some(true));
    assert_eq!(u64_band.validity().is_valid(1), Some(false));
    assert_eq!(u64_band.validity().is_valid(2), Some(false));
    assert_eq!(u64_band.validity().is_valid(3), None);

    // F32 with valid 0.0 and NaN nodata
    let mut f32_slab = AlignedF32Slab::new_uninit(2);
    f32_slab.as_mut_slice().copy_from_slice(&[0.0, f32::NAN]);
    let f32_band = BandData::F32(f32_slab);
    assert_eq!(
        f32_band.sample(0),
        Some(Sample {
            value: SampleValue::F32(0.0),
            valid: true
        })
    );
    let f32_nan = f32_band.sample(1).unwrap();
    assert!(!f32_nan.valid);
    assert!(matches!(f32_nan.value, SampleValue::F32(v) if v.is_nan()));
    assert_eq!(f32_band.sample(2), None);
    assert_eq!(f32_band.validity().is_valid(0), Some(true));
    assert_eq!(f32_band.validity().is_valid(1), Some(false));
    assert_eq!(f32_band.validity().is_valid(2), None);

    // F64 with valid 0.0 and NaN nodata
    let f64_band = BandData::F64(Box::new([0.0, f64::NAN]));
    assert_eq!(
        f64_band.sample(0),
        Some(Sample {
            value: SampleValue::F64(0.0),
            valid: true
        })
    );
    let f64_nan = f64_band.sample(1).unwrap();
    assert!(!f64_nan.valid);
    assert!(matches!(f64_nan.value, SampleValue::F64(v) if v.is_nan()));
    assert_eq!(f64_band.sample(2), None);
    assert_eq!(f64_band.validity().is_valid(0), Some(true));
    assert_eq!(f64_band.validity().is_valid(1), Some(false));
    assert_eq!(f64_band.validity().is_valid(2), None);

    // RgbU8Channel (interleaved, non-contiguous so as_u8_slice is None)
    let rgb: Arc<[u8]> = Arc::from([10u8, 0, 255, 20, 255, 30]);
    let g_band = BandData::RgbU8Channel {
        rgb,
        channel: 1,
        nodata: Some(255),
    };
    assert_eq!(g_band.as_u8_slice(), None);
    assert_eq!(
        g_band.sample(0),
        Some(Sample {
            value: SampleValue::U8(0),
            valid: true
        })
    );
    assert_eq!(
        g_band.sample(1),
        Some(Sample {
            value: SampleValue::U8(255),
            valid: false
        })
    );
    assert_eq!(g_band.sample(2), None);
    assert_eq!(g_band.validity().is_valid(0), Some(true));
    assert_eq!(g_band.validity().is_valid(1), Some(false));
    assert_eq!(g_band.validity().is_valid(2), None);

    // ComplexF32 with valid (0.0, 0.0) and NaN imaginary part
    let mut re32 = AlignedF32Slab::new_uninit(2);
    let mut im32 = AlignedF32Slab::new_uninit(2);
    re32.as_mut_slice().copy_from_slice(&[0.0, 1.0]);
    im32.as_mut_slice().copy_from_slice(&[0.0, f32::NAN]);
    let c32_band = BandData::ComplexF32 { re: re32, im: im32 };
    assert_eq!(
        c32_band.sample(0),
        Some(Sample {
            value: SampleValue::ComplexF32(0.0, 0.0),
            valid: true
        })
    );
    let c32_bad = c32_band.sample(1).unwrap();
    assert!(!c32_bad.valid);
    assert!(matches!(c32_bad.value, SampleValue::ComplexF32(r, i) if r == 1.0 && i.is_nan()));
    assert_eq!(c32_band.sample(2), None);
    assert_eq!(c32_band.validity().is_valid(0), Some(true));
    assert_eq!(c32_band.validity().is_valid(1), Some(false));
    assert_eq!(c32_band.validity().is_valid(2), None);

    // ComplexF64 with valid (0.0, -3.5) and non-finite real part
    let c64_band = BandData::ComplexF64 {
        re: Box::new([0.0, f64::INFINITY]),
        im: Box::new([-3.5, 2.0]),
    };
    assert_eq!(
        c64_band.sample(0),
        Some(Sample {
            value: SampleValue::ComplexF64(0.0, -3.5),
            valid: true
        })
    );
    assert_eq!(
        c64_band.sample(1),
        Some(Sample {
            value: SampleValue::ComplexF64(f64::INFINITY, 2.0),
            valid: false
        })
    );
    assert_eq!(c64_band.sample(2), None);
    assert_eq!(c64_band.validity().is_valid(0), Some(true));
    assert_eq!(c64_band.validity().is_valid(1), Some(false));
    assert_eq!(c64_band.validity().is_valid(2), None);
}

#[test]
fn aligned_slab_empty_filled_alignment_and_debug() {
    let mut empty = AlignedF32Slab::new_uninit(0);
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.as_slice(), &[0.0_f32; 0]);
    assert_eq!(empty.as_mut_slice(), &mut [0.0_f32; 0]);
    assert_eq!(&*empty, &[0.0_f32; 0]);
    assert_eq!(&mut *empty, &mut [0.0_f32; 0]);

    let empty_filled = AlignedF32Slab::filled(0, 7.0);
    assert!(empty_filled.is_empty());

    let mut s = AlignedF32Slab::filled(17, 3.25);
    assert_eq!(s.len(), 17);
    assert!(!s.is_empty());
    assert_eq!((s.as_slice().as_ptr() as usize) % 64, 0);
    assert!(s.iter().all(|&v| v == 3.25));
    s[0] = -1.5;
    assert_eq!(s[0], -1.5);
    assert!(format!("{s:?}").contains("len: 17"));

    // BlockStats::ALL_NODATA
    const {
        assert!(BlockStats::ALL_NODATA.all_nodata);
        assert!(!BlockStats::ALL_NODATA.no_nodata);
    }
    assert!(BlockStats::ALL_NODATA.min.is_nan());
    assert!(BlockStats::ALL_NODATA.max.is_nan());

    // From<AlignedF32Slab> for BandData
    let b: BandData = s.into();
    assert_eq!(b.len(), 17);
    assert_eq!(b.byte_len(), 17 * 4);
    assert_eq!(b.as_f32_slice().unwrap()[0], -1.5);
}

#[test]
fn band_data_metadata_accessors_and_get_f32_f64_i64_u64_agree() {
    // Empty band
    let empty = BandData::U8 {
        data: Box::new([]),
        nodata: None,
    };
    assert!(empty.is_empty());
    assert!(empty.validity().is_empty());
    assert_eq!(empty.byte_len(), 0);

    // RgbU8Channel with invalid channel >= 3 returns None from sample()
    let rgb: Arc<[u8]> = Arc::from([10u8, 20, 30, 40, 50, 60]);
    let bad_ch = BandData::RgbU8Channel {
        rgb: rgb.clone(),
        channel: 3,
        nodata: None,
    };
    assert_eq!(bad_ch.sample(0), None);

    // Build all 9 variants with 2 pixels: pixel 0 valid, pixel 1 nodata/masked/non-finite
    let mut f32_slab = AlignedF32Slab::new_uninit(2);
    f32_slab.copy_from_slice(&[12.5, f32::NAN]);
    let mut re32 = AlignedF32Slab::new_uninit(2);
    let mut im32 = AlignedF32Slab::new_uninit(2);
    re32.copy_from_slice(&[3.0, f32::NAN]);
    im32.copy_from_slice(&[4.0, 1.0]);

    let bands: Vec<(BandData, f64, usize, bool)> = vec![
        (BandData::F32(f32_slab), 12.5, 8, false),
        (BandData::F64(Box::new([12.5, f64::NAN])), 12.5, 16, false),
        (
            BandData::U16 {
                data: Box::new([500, 0]),
                nodata: Some(0),
            },
            500.0,
            4,
            false,
        ),
        (
            BandData::U8 {
                data: Box::new([77, 255]),
                nodata: Some(255),
            },
            77.0,
            2,
            false,
        ),
        (
            BandData::I64 {
                data: Box::new([-99, 10]),
                nodata: None,
                valid: Some(Box::new([1, 0])),
            },
            -99.0,
            18,
            false,
        ),
        (
            BandData::U64 {
                data: Box::new([123, 999]),
                nodata: Some(999),
                valid: None,
            },
            123.0,
            16,
            false,
        ),
        (
            BandData::RgbU8Channel {
                rgb,
                channel: 2,
                nodata: Some(60),
            },
            30.0,
            2,
            false,
        ),
        (BandData::ComplexF32 { re: re32, im: im32 }, 5.0, 16, true),
        (
            BandData::ComplexF64 {
                re: Box::new([3.0, 1.0]),
                im: Box::new([4.0, f64::INFINITY]),
            },
            5.0,
            32,
            true,
        ),
    ];

    for (band, expected0, expected_bytes, expected_complex) in &bands {
        assert_eq!(band.len(), 2);
        assert!(!band.is_empty());
        assert_eq!(band.byte_len(), *expected_bytes);
        assert_eq!(band.is_complex(), *expected_complex);

        // Checked and unchecked f32/f64 getters agree
        assert!((band.get_f32(0) - *expected0 as f32).abs() < 1e-5);
        assert!((band.get_f64(0) - *expected0).abs() < 1e-9);
        assert!(band.get_f32(1).is_nan());
        assert!(band.get_f64(1).is_nan());
        // SAFETY: idx 0 and 1 are < band.len() == 2.
        unsafe {
            assert!((band.get_f32_unchecked(0) - *expected0 as f32).abs() < 1e-5);
            assert!((band.get_f64_unchecked(0) - *expected0).abs() < 1e-9);
            assert!(band.get_f32_unchecked(1).is_nan());
            assert!(band.get_f64_unchecked(1).is_nan());
        }

        // Complex getters on scalar vs complex bands
        let (cr32, ci32) = band.get_complex_f32(0);
        let (cr64, ci64) = band.get_complex_f64(0);
        if *expected_complex {
            assert_eq!((cr32, ci32), (3.0, 4.0));
            assert_eq!((cr64, ci64), (3.0, 4.0));
        } else {
            assert_eq!((cr32, ci32), (*expected0 as f32, 0.0));
            assert_eq!((cr64, ci64), (*expected0, 0.0));
            let (nr32, ni32) = band.get_complex_f32(1);
            let (nr64, ni64) = band.get_complex_f64(1);
            assert!(nr32.is_nan() && ni32.is_nan());
            assert!(nr64.is_nan() && ni64.is_nan());
        }
    }

    // Exact i64/u64 getters preserve >2^53 integers and return None on mismatch/nodata/masked
    let big_i64 = (1i64 << 53) + 7;
    let i64_band = BandData::I64 {
        data: Box::new([big_i64, -1, 42]),
        nodata: Some(-1),
        valid: Some(Box::new([1, 1, 0])),
    };
    assert_eq!(i64_band.get_i64(0), Some(big_i64));
    assert_eq!(i64_band.get_i64(1), None);
    assert_eq!(i64_band.get_i64(2), None);
    assert_eq!(i64_band.get_u64(0), None);
    // SAFETY: indices 0..3 are < len == 3.
    unsafe {
        assert_eq!(i64_band.get_i64_unchecked(0), Some(big_i64));
        assert_eq!(i64_band.get_i64_unchecked(1), None);
        assert_eq!(i64_band.get_i64_unchecked(2), None);
        assert_eq!(i64_band.get_u64_unchecked(0), None);
    }

    let big_u64 = (1u64 << 53) + 9;
    let u64_band = BandData::U64 {
        data: Box::new([big_u64, 0, 5]),
        nodata: Some(0),
        valid: Some(Box::new([1, 1, 0])),
    };
    assert_eq!(u64_band.get_u64(0), Some(big_u64));
    assert_eq!(u64_band.get_u64(1), None);
    assert_eq!(u64_band.get_u64(2), None);
    assert_eq!(u64_band.get_i64(0), None);
    // SAFETY: indices 0..3 are < len == 3.
    unsafe {
        assert_eq!(u64_band.get_u64_unchecked(0), Some(big_u64));
        assert_eq!(u64_band.get_u64_unchecked(1), None);
        assert_eq!(u64_band.get_u64_unchecked(2), None);
        assert_eq!(u64_band.get_i64_unchecked(0), None);
    }

    // Typed slice accessors on complex and f64 bands
    assert!(bands[1].0.as_f64_slice().is_some());
    assert!(bands[0].0.as_f64_slice().is_none());
    assert!(bands[7].0.as_complex_f32().is_some());
    assert!(bands[7].0.as_complex_f64().is_none());
    assert!(bands[8].0.as_complex_f64().is_some());
    assert!(bands[8].0.as_complex_f32().is_none());
}

#[test]
fn unsigned_promotion_matches_checked_reads() {
    fn check(mut band: BandData) {
        let expected: Vec<_> = (0..band.len()).map(|i| band.get_f32(i).to_bits()).collect();
        let actual = band.make_f32_mut();
        assert!(actual.iter().map(|v| v.to_bits()).eq(expected));
    }

    for nodata in [None, Some(0), Some(u8::MAX)] {
        let data = [0, 1, 127, 255].into_iter().cycle().take(35).collect();
        check(BandData::U8 { data, nodata });
    }
    for nodata in [None, Some(0), Some(u16::MAX)] {
        let data = [0, 255, 256, u16::MAX]
            .into_iter()
            .cycle()
            .take(35)
            .collect();
        check(BandData::U16 { data, nodata });
    }
}

#[test]
fn make_f32_mut_promotes_and_normalizes_nodata_to_nan() {
    // U16 promotion
    let mut u16_band = BandData::U16 {
        data: Box::new([10, 65535, 20]),
        nodata: Some(65535),
    };
    let slice = u16_band.make_f32_mut();
    assert_eq!(slice[0], 10.0);
    assert!(slice[1].is_nan());
    assert_eq!(slice[2], 20.0);
    slice[2] = 99.0;
    assert_eq!(u16_band.as_f32_slice().unwrap()[2], 99.0);

    // ComplexF64 promotion computes amplitude and normalizes non-finite to NaN
    let mut c64 = BandData::ComplexF64 {
        re: Box::new([6.0, f64::NAN]),
        im: Box::new([8.0, 2.0]),
    };
    let cs = c64.make_f32_mut();
    assert!((cs[0] - 10.0).abs() < 1e-6);
    assert!(cs[1].is_nan());

    // Already F32 stays in-place (same pointer)
    let mut f32_band = BandData::F32(AlignedF32Slab::filled(4, 1.0));
    let ptr_before = f32_band.as_f32_slice().unwrap().as_ptr();
    let fs = f32_band.make_f32_mut();
    assert_eq!(fs.as_ptr(), ptr_before);
    fs[1] = 2.0;
    assert_eq!(f32_band.as_f32_slice().unwrap()[1], 2.0);
}

#[cfg(unix)]
#[test]
fn slab_pool_survives_fork_while_parent_holds_mutex() {
    use std::sync::mpsc;

    // SAFETY: Standard POSIX libc symbols for Unix fork regression test.
    unsafe extern "C" {
        fn fork() -> std::ffi::c_int;
        fn waitpid(
            pid: std::ffi::c_int,
            status: *mut std::ffi::c_int,
            options: std::ffi::c_int,
        ) -> std::ffi::c_int;
        fn alarm(seconds: std::ffi::c_uint) -> std::ffi::c_uint;
        fn _exit(status: std::ffi::c_int) -> !;
    }

    // Warm up the 256×256 slab pool in the parent process.
    drop(AlignedF32Slab::filled(65_536, 1.0));

    let (locked_tx, locked_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let holder = std::thread::spawn(move || {
        let _guard = slab_pools().p256.lock().unwrap();
        locked_tx.send(()).unwrap();
        let _ = release_rx.recv();
    });

    // Wait until the parent thread is guaranteed to hold `p256`'s mutex.
    locked_rx.recv().unwrap();

    // SAFETY: Child only uses fork-safe `slab_pools()`, allocation, and `_exit`.
    let pid = unsafe { fork() };
    assert!(pid >= 0, "fork() failed");
    if pid == 0 {
        // SAFETY: Set a 5-second watchdog so any deadlock fails loudly via SIGALRM.
        unsafe { alarm(5) };
        let slab = AlignedF32Slab::filled(65_536, 42.5);
        if (slab[0] - 42.5).abs() > 1e-6 || (slab[65_535] - 42.5).abs() > 1e-6 {
            // SAFETY: Immediate child termination without running parent atexit handlers.
            unsafe { _exit(2) };
        }
        drop(slab);
        // Re-pop from the child's own fresh recycle pool.
        let recycled = AlignedF32Slab::new_uninit(65_536);
        if recycled.len() != 65_536 {
            // SAFETY: Immediate child termination.
            unsafe { _exit(3) };
        }
        drop(recycled);
        // SAFETY: Immediate child termination without running parent atexit handlers.
        unsafe { _exit(0) };
    }

    let mut status: std::ffi::c_int = 0;
    // SAFETY: `pid > 0` is the child returned by `fork()`.
    let waited = unsafe { waitpid(pid, &mut status, 0) };
    let _ = release_tx.send(());
    holder.join().unwrap();

    assert_eq!(waited, pid, "waitpid failed");
    let exited = (status & 0x7f) == 0;
    let code = (status >> 8) & 0xff;
    assert!(
        exited && code == 0,
        "child failed or deadlocked under held slab mutex (raw status={status})"
    );
}

#[test]
#[should_panic(expected = "validity mask length")]
fn make_f32_mut_panics_on_short_i64_valid_mask() {
    let mut band = BandData::I64 {
        data: vec![1, 2, 3, 4].into_boxed_slice(),
        nodata: None,
        valid: Some(vec![1].into_boxed_slice()),
    };
    let _ = band.make_f32_mut();
}

#[test]
#[should_panic(expected = "validity mask length")]
fn make_f32_mut_panics_on_short_u64_valid_mask() {
    let mut band = BandData::U64 {
        data: vec![1, 2, 3, 4].into_boxed_slice(),
        nodata: None,
        valid: Some(vec![1, 1].into_boxed_slice()),
    };
    let _ = band.make_f32_mut();
}

#[test]
#[should_panic(expected = "im length")]
fn make_f32_mut_panics_on_short_complex_f32_im() {
    let mut band = BandData::ComplexF32 {
        re: AlignedF32Slab::filled(3, 1.0),
        im: AlignedF32Slab::filled(1, 4.0),
    };
    let _ = band.make_f32_mut();
}

#[test]
#[should_panic(expected = "im length")]
fn make_f32_mut_panics_on_short_complex_f64_im() {
    let mut band = BandData::ComplexF64 {
        re: vec![1.0, 2.0, 3.0].into_boxed_slice(),
        im: vec![4.0].into_boxed_slice(),
    };
    let _ = band.make_f32_mut();
}

#[test]
#[should_panic(expected = "out of range 0..3")]
fn make_f32_mut_panics_on_invalid_rgb_channel() {
    let mut band = BandData::RgbU8Channel {
        rgb: Arc::from([10u8, 20, 30, 40, 50, 60]),
        channel: 3,
        nodata: None,
    };
    let _ = band.make_f32_mut();
}

#[test]
fn get_complex_normalizes_non_finite_and_preserves_finite_zeros() {
    let mut cf32_re = AlignedF32Slab::filled(6, 0.0);
    let mut cf32_im = AlignedF32Slab::filled(6, 0.0);
    cf32_re
        .as_mut_slice()
        .copy_from_slice(&[0.0, -0.0, f32::NAN, 5.0, f32::NEG_INFINITY, 2.0]);
    cf32_im
        .as_mut_slice()
        .copy_from_slice(&[0.0, 3.0, 5.0, f32::NAN, 1.0, f32::INFINITY]);
    let cf32 = BandData::ComplexF32 {
        re: cf32_re,
        im: cf32_im,
    };
    assert_eq!(cf32.get_complex_f32(0), (0.0, 0.0));
    assert_eq!(cf32.get_complex_f64(0), (0.0, 0.0));
    assert_eq!(cf32.get_complex_f32(1), (-0.0, 3.0));
    assert_eq!(cf32.get_complex_f64(1), (-0.0, 3.0));
    for idx in 2..6 {
        let (r32, i32) = cf32.get_complex_f32(idx);
        let (r64, i64) = cf32.get_complex_f64(idx);
        assert!(r32.is_nan() && i32.is_nan(), "cf32 f32 idx {idx}");
        assert!(r64.is_nan() && i64.is_nan(), "cf32 f64 idx {idx}");
    }

    let cf64 = BandData::ComplexF64 {
        re: vec![0.0, 1e300, f64::NAN, 5.0, f64::INFINITY, 2.0].into_boxed_slice(),
        im: vec![0.0, 1.0, 5.0, f64::NAN, 1.0, f64::NEG_INFINITY].into_boxed_slice(),
    };
    assert_eq!(cf64.get_complex_f64(0), (0.0, 0.0));
    assert_eq!(cf64.get_complex_f32(0), (0.0, 0.0));
    // Finite in f64, overflows f32 to Inf -> normalized to (NaN, NaN) in f32 only.
    assert_eq!(cf64.get_complex_f64(1), (1e300, 1.0));
    let (ov_r, ov_i) = cf64.get_complex_f32(1);
    assert!(ov_r.is_nan() && ov_i.is_nan());
    for idx in 2..6 {
        let (r32, i32) = cf64.get_complex_f32(idx);
        let (r64, i64) = cf64.get_complex_f64(idx);
        assert!(r32.is_nan() && i32.is_nan(), "cf64 f32 idx {idx}");
        assert!(r64.is_nan() && i64.is_nan(), "cf64 f64 idx {idx}");
    }

    // Scalar bands: finite 0.0 preserved, Inf/NaN/nodata/masked normalized to (NaN, NaN).
    let mut f32_slab = AlignedF32Slab::filled(3, 0.0);
    f32_slab
        .as_mut_slice()
        .copy_from_slice(&[0.0, f32::INFINITY, f32::NAN]);
    let scalar_f32 = BandData::F32(f32_slab);
    assert_eq!(scalar_f32.get_complex_f32(0), (0.0, 0.0));
    assert_eq!(scalar_f32.get_complex_f64(0), (0.0, 0.0));
    for idx in 1..3 {
        let (r32, i32) = scalar_f32.get_complex_f32(idx);
        let (r64, i64) = scalar_f32.get_complex_f64(idx);
        assert!(r32.is_nan() && i32.is_nan());
        assert!(r64.is_nan() && i64.is_nan());
    }

    let masked_i64 = BandData::I64 {
        data: vec![0, -999, 7].into_boxed_slice(),
        nodata: Some(-999),
        valid: Some(vec![1, 1, 0].into_boxed_slice()),
    };
    assert_eq!(masked_i64.get_complex_f32(0), (0.0, 0.0));
    assert_eq!(masked_i64.get_complex_f64(0), (0.0, 0.0));
    for idx in 1..3 {
        let (r32, i32) = masked_i64.get_complex_f32(idx);
        let (r64, i64) = masked_i64.get_complex_f64(idx);
        assert!(r32.is_nan() && i32.is_nan());
        assert!(r64.is_nan() && i64.is_nan());
    }
}
