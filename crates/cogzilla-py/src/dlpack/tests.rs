use super::*;
use cogzilla_tiler::{
    Affine2D, AlignedF32Slab, BandBuffer, BandMeta, CrsModel, GeoBox, RasterMask,
};

fn geobox(w: u32, h: u32) -> GeoBox {
    GeoBox::new(
        CrsModel::WGS84,
        Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 4.0,
        },
        w,
        h,
    )
    .unwrap()
}

fn slab(vals: &[f32]) -> AlignedF32Slab {
    let mut s = AlignedF32Slab::new_uninit(vals.len());
    s.as_mut_slice().copy_from_slice(vals);
    s
}

fn raster(w: u32, h: u32, storage: RasterStorage) -> Arc<RasterBuffer> {
    let bands = storage.bands();
    Arc::new(
        RasterBuffer::try_new(
            geobox(w, h),
            storage,
            RasterMask::AllValid,
            vec![BandMeta::default(); bands],
        )
        .unwrap(),
    )
}

/// Read everything a DLPack consumer would read through the exported pointers, compare it with
/// the caller's independently built oracle, then write through `shape`/`strides` (they are
/// `*mut` in the ABI) and, for writable exports, through `data`.
///
/// # Safety
/// `t` must be the `dl_tensor` of a live managed tensor exporting `[c, h, w]`.
unsafe fn assert_tensor_matches(
    t: &DLTensor,
    [c, h, w]: [usize; 3],
    dtype: DLDataType,
    bytes: &[u8],
    writable: bool,
    what: &str,
) {
    assert_eq!(t.ndim, 3, "{what}");
    assert_eq!(t.dtype, dtype, "{what}");
    assert_eq!(t.byte_offset, 0, "{what}");
    let ndim = usize::try_from(t.ndim).unwrap();
    // SAFETY: per the contract above, `shape`/`strides` point at `ndim` live `i64`s and `data`
    // at `c * h * w` elements of `dtype`.
    unsafe {
        let shape = std::slice::from_raw_parts_mut(t.shape, ndim);
        assert_eq!(shape, [c as i64, h as i64, w as i64], "{what}");
        shape.copy_from_slice(&[c as i64, h as i64, w as i64]);
        let strides = std::slice::from_raw_parts_mut(t.strides, ndim);
        assert_eq!(strides, [(h * w) as i64, w as i64, 1], "{what}");
        strides.copy_from_slice(&[(h * w) as i64, w as i64, 1]);

        assert_eq!(
            bytes.len(),
            c * h * w * usize::from(dtype.bits / 8),
            "{what}"
        );
        let data = t.data.cast::<u8>();
        assert_eq!(
            std::slice::from_raw_parts(data, bytes.len()),
            bytes,
            "{what}"
        );
        if writable {
            std::slice::from_raw_parts_mut(data, bytes.len()).fill(0xA5);
        }
    }
}

/// Export `buf` through all three builders, check each against the oracle, and run each deleter.
fn assert_exports_match(
    buf: &Arc<RasterBuffer>,
    chw: [usize; 3],
    dtype: DLDataType,
    bytes: &[u8],
    what: &str,
) {
    let contiguous = buf.is_contiguous_chw();
    for force_copy in [false, true] {
        let borrowed = contiguous && !force_copy;
        let m = build_dl_managed_tensor_versioned(Arc::clone(buf), force_copy).unwrap();
        // SAFETY: `m` was just built and is freed exactly once, by its own deleter.
        unsafe {
            let flags = if borrowed {
                DLPACK_FLAG_BITMASK_READ_ONLY
            } else {
                DLPACK_FLAG_BITMASK_IS_COPIED
            };
            assert_eq!((*m).flags, flags, "{what}");
            assert_eq!(Arc::strong_count(buf), 1 + usize::from(borrowed), "{what}");
            assert_tensor_matches(&(*m).dl_tensor, chw, dtype, bytes, !borrowed, what);
            ((*m).deleter.expect("deleter"))(m);
        }
        assert_eq!(Arc::strong_count(buf), 1, "{what}");
    }

    let m = build_dl_managed_tensor(Arc::clone(buf)).unwrap();
    // SAFETY: as above.
    unsafe {
        assert_tensor_matches(&(*m).dl_tensor, chw, dtype, bytes, true, what);
        ((*m).deleter.expect("deleter"))(m);
    }
    assert_eq!(Arc::strong_count(buf), 1, "{what}");
}

fn dl(code: u8, bits: u8) -> DLDataType {
    DLDataType {
        code,
        bits,
        lanes: 1,
    }
}

/// #2793: `shape`/`strides`/`data` must stay dereferenceable (readable and writable) from export
/// until the deleter runs, for every dtype, shape and export mode.
#[test]
fn dlpack_exports_match_oracle_across_dtypes_and_shapes() {
    macro_rules! ne_bytes {
        ($vals:expr) => {
            $vals
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>()
        };
    }

    for chw @ [c, h, w] in [[1, 1, 1], [2, 3, 4], [3, 2, 5], [4, 1, 7]] {
        let n = c * h * w;
        let u8s: Vec<u8> = (0..n).map(|i| (i * 7 + 3) as u8).collect();
        let i16s: Vec<i16> = (0..n).map(|i| i as i16 * 257 - 1000).collect();
        let u32s: Vec<u32> = (0..n).map(|i| i as u32 * 0x0101_0101 + 5).collect();
        let i64s: Vec<i64> = (0..n).map(|i| i as i64 * -0x0123_4567_89AB + 9).collect();
        let f32s: Vec<f32> = (0..n).map(|i| i as f32 * 1.5 - 4.25).collect();
        let f64s: Vec<f64> = (0..n).map(|i| i as f64 * -0.125 + 1e-9).collect();
        let c32s: Vec<[f32; 2]> = (0..n).map(|i| [i as f32 + 0.5, -(i as f32)]).collect();

        let cases = [
            (RasterPlanes::U8(u8s.clone()), dl(K_DL_UINT, 8), u8s.clone()),
            (
                RasterPlanes::Bool(u8s.iter().map(|v| v & 1).collect()),
                dl(K_DL_BOOL, 8),
                u8s.iter().map(|v| v & 1).collect(),
            ),
            (
                RasterPlanes::I16(i16s.clone()),
                dl(K_DL_INT, 16),
                ne_bytes!(i16s),
            ),
            (
                RasterPlanes::U32(u32s.clone()),
                dl(K_DL_UINT, 32),
                ne_bytes!(u32s),
            ),
            (
                RasterPlanes::I64(i64s.clone()),
                dl(K_DL_INT, 64),
                ne_bytes!(i64s),
            ),
            (
                RasterPlanes::F32(slab(&f32s)),
                dl(K_DL_FLOAT, 32),
                ne_bytes!(f32s),
            ),
            (
                RasterPlanes::F64(f64s.clone()),
                dl(K_DL_FLOAT, 64),
                ne_bytes!(f64s),
            ),
            (
                RasterPlanes::ComplexF32(c32s.clone()),
                dl(K_DL_COMPLEX, 64),
                ne_bytes!(c32s.as_flattened()),
            ),
        ];
        for (data, dtype, bytes) in cases {
            let what = format!("{:?} {chw:?}", data.sample_type());
            let buf = raster(
                w as u32,
                h as u32,
                RasterStorage::ContiguousChw { bands: c, data },
            );
            assert_exports_match(&buf, chw, dtype, &bytes, &what);
        }
    }
}

/// Mixed-dtype bands export as one flattened `f32` copy.
#[test]
fn dlpack_heterogeneous_exports_flattened_f32_copy() {
    for (h, w) in [(1usize, 1usize), (2, 3), (3, 2)] {
        let px = h * w;
        let u8s: Vec<u8> = (0..px).map(|i| (i * 11 + 1) as u8).collect();
        let f32s: Vec<f32> = (0..px).map(|i| i as f32 * 0.25 - 1.0).collect();
        let i16s: Vec<i16> = (0..px).map(|i| i as i16 * -300).collect();

        let oracle: Vec<f32> = (u8s.iter().map(|&v| f32::from(v)))
            .chain(f32s.iter().copied())
            .chain(i16s.iter().map(|&v| f32::from(v)))
            .collect();
        let bytes: Vec<u8> = oracle.iter().flat_map(|v| v.to_ne_bytes()).collect();

        let buf = raster(
            w as u32,
            h as u32,
            RasterStorage::Heterogeneous(vec![
                BandBuffer::Scalar(RasterPlanes::U8(u8s)),
                BandBuffer::Scalar(RasterPlanes::F32(slab(&f32s))),
                BandBuffer::Scalar(RasterPlanes::I16(i16s)),
            ]),
        );
        let what = format!("heterogeneous {h}x{w}");
        assert_exports_match(&buf, [3, h, w], dl(K_DL_FLOAT, 32), &bytes, &what);
    }
}

#[test]
fn flatten_bands_f32_rejects_short_and_missing_bands() {
    let planes = [vec![1.0f32, 2.0], vec![3.0, 4.0], vec![5.0]];
    let band = |b: usize| planes.get(b).cloned();

    assert_eq!(flatten_bands_f32(2, 4, band).unwrap(), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        flatten_bands_f32(3, 6, band).unwrap_err(),
        "heterogeneous buffer too small: 5 < 6"
    );
    assert_eq!(flatten_bands_f32(4, 5, band).unwrap_err(), "missing band 3");
    assert_eq!(flatten_bands_f32(0, 0, band).unwrap(), [0.0f32; 0]);
}

fn make_u16_buf(val: u16) -> (Arc<RasterBuffer>, *const c_void) {
    let geobox = geobox(4, 3);
    let data = vec![val; 2 * 3 * 4];
    let expected_ptr = data.as_ptr().cast::<c_void>();
    let buf = Arc::new(
        RasterBuffer::try_new(
            geobox,
            RasterStorage::ContiguousChw {
                bands: 2,
                data: RasterPlanes::U16(data),
            },
            RasterMask::AllValid,
            vec![BandMeta::default(); 2],
        )
        .unwrap(),
    );
    (buf, expected_ptr)
}

#[test]
fn dlpack_versioned_zero_copy_readonly_and_copy_preserves_dtype() {
    assert_eq!(std::mem::size_of::<DLPackVersion>(), 8);
    assert_eq!(std::mem::size_of::<DLDevice>(), 8);
    assert_eq!(std::mem::size_of::<DLDataType>(), 4);
    assert_eq!(
        std::mem::align_of::<DLManagedTensor>(),
        std::mem::align_of::<*mut c_void>()
    );
    assert_eq!(
        std::mem::align_of::<DLManagedTensorVersioned>(),
        std::mem::align_of::<*mut c_void>()
    );
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(std::mem::size_of::<DLTensor>(), 48);
        assert_eq!(std::mem::size_of::<DLManagedTensor>(), 64);
        assert_eq!(std::mem::size_of::<DLManagedTensorVersioned>(), 80);
    }

    let (buf, expected_ptr) = make_u16_buf(10);
    assert_eq!(Arc::strong_count(&buf), 1);

    // 1. Versioned zero-copy: shares pointer, sets READ_ONLY, increments Arc refcount.
    let versioned = build_dl_managed_tensor_versioned(Arc::clone(&buf), false).unwrap();
    assert_eq!(Arc::strong_count(&buf), 2);
    // SAFETY: `versioned` was just constructed by `build_dl_managed_tensor_versioned`.
    unsafe {
        assert_eq!((*versioned).version, DLPackVersion { major: 1, minor: 0 });
        assert_eq!((*versioned).flags, DLPACK_FLAG_BITMASK_READ_ONLY);
        let t = &(*versioned).dl_tensor;
        assert_eq!(t.data, expected_ptr as *mut c_void);
        assert_eq!(
            t.device,
            DLDevice {
                device_type: K_DL_CPU,
                device_id: 0
            }
        );
        assert_eq!(t.ndim, 3);
        assert_eq!(
            t.dtype,
            DLDataType {
                code: K_DL_UINT,
                bits: 16,
                lanes: 1
            }
        );
        assert_eq!(std::slice::from_raw_parts(t.shape, 3), &[2, 3, 4]);
        assert_eq!(std::slice::from_raw_parts(t.strides, 3), &[12, 4, 1]);
        let deleter = (*versioned).deleter.expect("deleter");
        deleter(versioned);
    }
    assert_eq!(Arc::strong_count(&buf), 1);

    // 2. Versioned copy=true: isolated writable copy, preserves uint16 dtype, sets IS_COPIED.
    let copied = build_dl_managed_tensor_versioned(Arc::clone(&buf), true).unwrap();
    assert_eq!(Arc::strong_count(&buf), 1);
    // SAFETY: `copied` was just constructed with `force_copy = true`.
    unsafe {
        assert_eq!((*copied).flags, DLPACK_FLAG_BITMASK_IS_COPIED);
        assert_eq!((*copied).flags & DLPACK_FLAG_BITMASK_READ_ONLY, 0);
        let t = &(*copied).dl_tensor;
        assert_ne!(t.data, expected_ptr as *mut c_void);
        assert_eq!(
            t.dtype,
            DLDataType {
                code: K_DL_UINT,
                bits: 16,
                lanes: 1
            }
        );
        let slice = std::slice::from_raw_parts_mut(t.data.cast::<u16>(), 24);
        assert_eq!(slice[0], 10);
        slice[0] = 9999;
        let deleter = (*copied).deleter.expect("deleter");
        deleter(copied);
    }
    // Original buffer must be untouched!
    if let RasterStorage::ContiguousChw {
        data: RasterPlanes::U16(ref orig),
        ..
    } = *buf.storage()
    {
        assert_eq!(orig[0], 10);
    } else {
        panic!("expected U16 storage");
    }

    // 3. Legacy DLManagedTensor (< 1.0): always isolated typed copy, preserves uint16 dtype.
    let legacy = build_dl_managed_tensor(Arc::clone(&buf)).unwrap();
    assert_eq!(Arc::strong_count(&buf), 1);
    // SAFETY: `legacy` was just constructed by `build_dl_managed_tensor`.
    unsafe {
        let t = &(*legacy).dl_tensor;
        assert_ne!(t.data, expected_ptr as *mut c_void);
        assert_eq!(
            t.dtype,
            DLDataType {
                code: K_DL_UINT,
                bits: 16,
                lanes: 1
            }
        );
        let slice = std::slice::from_raw_parts_mut(t.data.cast::<u16>(), 24);
        assert_eq!(slice[0], 10);
        slice[0] = 7777;
        let deleter = (*legacy).deleter.expect("deleter");
        deleter(legacy);
    }
    if let RasterStorage::ContiguousChw {
        data: RasterPlanes::U16(ref orig),
        ..
    } = *buf.storage()
    {
        assert_eq!(orig[0], 10);
    } else {
        panic!("expected U16 storage");
    }
}
