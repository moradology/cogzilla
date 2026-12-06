use super::*;
use cogzilla_tiler::{Affine2D, BandMeta, CrsModel, GeoBox, RasterMask};

fn make_u16_buf(val: u16) -> (Arc<RasterBuffer>, *const c_void) {
    let geobox = GeoBox::new(
        CrsModel::Geographic,
        Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 4.0,
        },
        4,
        3,
    )
    .unwrap();
    let data = vec![val; 2 * 3 * 4];
    let expected_ptr = data.as_ptr().cast::<c_void>();
    let buf = Arc::new(RasterBuffer {
        geobox,
        storage: RasterStorage::ContiguousChw {
            bands: 2,
            data: RasterPlanes::U16(data),
        },
        mask: RasterMask::AllValid,
        band_meta: vec![BandMeta::default(); 2],
    });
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
        assert_eq!(
            (*versioned).version,
            DLPackVersion {
                major: 1,
                minor: 0
            }
        );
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
    } = buf.storage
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
    } = buf.storage
    {
        assert_eq!(orig[0], 10);
    } else {
        panic!("expected U16 storage");
    }
}
