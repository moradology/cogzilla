//! Isolated FFI module #2: Pure-C-ABI DLPack (`DLManagedTensor`) export via `PyCapsule`
//! `c"dltensor"` (`__dlpack__` / `__dlpack_device__`) with zero-copy `Arc<RasterBuffer>` ownership.
//!
//! Every `unsafe` block carries an explicit `// SAFETY:` justification.

use std::ffi::{CStr, c_void};
use std::sync::Arc;

use cogzilla_tiler::{RasterBuffer, RasterPlanes, RasterStorage};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// DLPack device type: CPU (`kDLCPU = 1`).
pub const K_DL_CPU: i32 = 1;

/// DLPack data type codes (`DLDataTypeCode`).
pub const K_DL_INT: u8 = 0;
pub const K_DL_UINT: u8 = 1;
pub const K_DL_FLOAT: u8 = 2;
pub const K_DL_COMPLEX: u8 = 5;
pub const K_DL_BOOL: u8 = 6;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

#[repr(C)]
#[derive(Debug)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// Heap-owned manager context keeping the `Arc<RasterBuffer>` (or packed `Vec<f32>`) and
/// `shape`/`strides` arrays alive until the DLPack consumer invokes `deleter`.
struct DlPackManager {
    _owner: DlPackOwner,
    shape: [i64; 3],
    strides: [i64; 3],
}

#[allow(dead_code)]
enum DlPackOwner {
    Raster(Arc<RasterBuffer>),
    PackedF32(Vec<f32>),
}

/// Pure-C-ABI deleter called either by the DLPack consumer or by the `PyCapsule` destructor
/// if the capsule was never consumed.
///
/// # Safety
/// `self_ptr` must be a valid pointer previously allocated by [`build_dl_managed_tensor`] and
/// must only be freed once.
unsafe extern "C" fn dlpack_deleter(self_ptr: *mut DLManagedTensor) {
    if self_ptr.is_null() {
        return;
    }
    // SAFETY: `self_ptr` was created with `Box::into_raw(Box::new(DLManagedTensor { .. }))` and
    // `manager_ctx` was created with `Box::into_raw(Box::new(DlPackManager { .. }))`.
    unsafe {
        let managed = Box::from_raw(self_ptr);
        if !managed.manager_ctx.is_null() {
            let _ = Box::from_raw(managed.manager_ctx.cast::<DlPackManager>());
        }
    }
}

fn planes_dlpack_info(planes: &RasterPlanes) -> (*const u8, DLDataType, usize) {
    match planes {
        RasterPlanes::Bool(v) => (
            v.as_ptr(),
            DLDataType {
                code: K_DL_BOOL,
                bits: 8,
                lanes: 1,
            },
            v.len(),
        ),
        RasterPlanes::U8(v) => (
            v.as_ptr(),
            DLDataType {
                code: K_DL_UINT,
                bits: 8,
                lanes: 1,
            },
            v.len(),
        ),
        RasterPlanes::I8(v) => (
            v.as_ptr().cast::<u8>(),
            DLDataType {
                code: K_DL_INT,
                bits: 8,
                lanes: 1,
            },
            v.len(),
        ),
        RasterPlanes::U16(v) => (
            v.as_ptr().cast::<u8>(),
            DLDataType {
                code: K_DL_UINT,
                bits: 16,
                lanes: 1,
            },
            v.len(),
        ),
        RasterPlanes::I16(v) => (
            v.as_ptr().cast::<u8>(),
            DLDataType {
                code: K_DL_INT,
                bits: 16,
                lanes: 1,
            },
            v.len(),
        ),
        RasterPlanes::U32(v) => (
            v.as_ptr().cast::<u8>(),
            DLDataType {
                code: K_DL_UINT,
                bits: 32,
                lanes: 1,
            },
            v.len(),
        ),
        RasterPlanes::I32(v) => (
            v.as_ptr().cast::<u8>(),
            DLDataType {
                code: K_DL_INT,
                bits: 32,
                lanes: 1,
            },
            v.len(),
        ),
        RasterPlanes::U64(v) => (
            v.as_ptr().cast::<u8>(),
            DLDataType {
                code: K_DL_UINT,
                bits: 64,
                lanes: 1,
            },
            v.len(),
        ),
        RasterPlanes::I64(v) => (
            v.as_ptr().cast::<u8>(),
            DLDataType {
                code: K_DL_INT,
                bits: 64,
                lanes: 1,
            },
            v.len(),
        ),
        RasterPlanes::F16(v) => (
            v.as_ptr().cast::<u8>(),
            DLDataType {
                code: K_DL_FLOAT,
                bits: 16,
                lanes: 1,
            },
            v.len(),
        ),
        RasterPlanes::F32(s) => (
            s.as_slice().as_ptr().cast::<u8>(),
            DLDataType {
                code: K_DL_FLOAT,
                bits: 32,
                lanes: 1,
            },
            s.len(),
        ),
        RasterPlanes::F64(v) => (
            v.as_ptr().cast::<u8>(),
            DLDataType {
                code: K_DL_FLOAT,
                bits: 64,
                lanes: 1,
            },
            v.len(),
        ),
        RasterPlanes::ComplexF32(v) => (
            v.as_ptr().cast::<u8>(),
            DLDataType {
                code: K_DL_COMPLEX,
                bits: 64,
                lanes: 1,
            },
            v.len(),
        ),
        RasterPlanes::ComplexF64(v) => (
            v.as_ptr().cast::<u8>(),
            DLDataType {
                code: K_DL_COMPLEX,
                bits: 128,
                lanes: 1,
            },
            v.len(),
        ),
    }
}

/// Build a heap-allocated [`DLManagedTensor`] pointing directly into `buf`'s contiguous `(C, H, W)`
/// allocation (or a packed `f32` fallback for heterogeneous buffers).
pub fn build_dl_managed_tensor(buf: Arc<RasterBuffer>) -> Result<*mut DLManagedTensor, String> {
    let c = buf.bands();
    let h = buf.height();
    let w = buf.width();
    let expected = c
        .checked_mul(h)
        .and_then(|v| v.checked_mul(w))
        .ok_or_else(|| "raster dimensions overflow".to_string())?;

    let (data_ptr, dtype, owner) = match &buf.storage {
        RasterStorage::ContiguousChw { data, .. } => {
            let (ptr, dt, len) = planes_dlpack_info(data);
            if len < expected {
                return Err(format!("contiguous buffer too small: {len} < {expected}"));
            }
            (ptr, dt, DlPackOwner::Raster(buf))
        }
        RasterStorage::Heterogeneous(_) => {
            let mut flat = Vec::with_capacity(expected);
            for b in 0..c {
                let plane = buf
                    .band_to_f32(b)
                    .ok_or_else(|| format!("missing band {b}"))?;
                flat.extend_from_slice(&plane);
            }
            let ptr = flat.as_ptr().cast::<u8>();
            (
                ptr,
                DLDataType {
                    code: K_DL_FLOAT,
                    bits: 32,
                    lanes: 1,
                },
                DlPackOwner::PackedF32(flat),
            )
        }
    };

    let shape = [c as i64, h as i64, w as i64];
    // DLPack strides are in elements (not bytes).
    let strides = [(h * w) as i64, w as i64, 1i64];

    let mut manager = Box::new(DlPackManager {
        _owner: owner,
        shape,
        strides,
    });
    let shape_ptr = manager.shape.as_mut_ptr();
    let strides_ptr = manager.strides.as_mut_ptr();
    let manager_ctx = Box::into_raw(manager).cast::<c_void>();

    let managed = Box::new(DLManagedTensor {
        dl_tensor: DLTensor {
            data: data_ptr as *mut c_void,
            device: DLDevice {
                device_type: K_DL_CPU,
                device_id: 0,
            },
            ndim: 3,
            dtype,
            shape: shape_ptr,
            strides: strides_ptr,
            byte_offset: 0,
        },
        manager_ctx,
        deleter: Some(dlpack_deleter),
    });

    Ok(Box::into_raw(managed))
}

/// PyCapsule destructor: invokes `DLManagedTensor::deleter` ONLY if the capsule has NOT been
/// consumed (i.e. its name is still `c"dltensor"`, not renamed to `c"used_dltensor"`).
unsafe extern "C" fn dlpack_capsule_destructor(capsule: *mut pyo3::ffi::PyObject) {
    // SAFETY: Called by CPython when refcount of our `PyCapsule` reaches zero.
    unsafe {
        let name = pyo3::ffi::PyCapsule_GetName(capsule);
        if name.is_null() {
            return;
        }
        if CStr::from_ptr(name) != c"dltensor" {
            return;
        }
        let ptr = pyo3::ffi::PyCapsule_GetPointer(capsule, name).cast::<DLManagedTensor>();
        if !ptr.is_null()
            && let Some(deleter) = (*ptr).deleter
        {
            deleter(ptr);
        }
    }
}

/// Export `buf` as a DLPack `PyCapsule("dltensor")` for `torch.from_dlpack` / `numpy.from_dlpack` / JAX.
pub fn raster_buffer_to_dlpack(
    py: Python<'_>,
    buf: Arc<RasterBuffer>,
    dl_device: Option<(i32, i32)>,
    copy: Option<bool>,
) -> PyResult<Py<PyAny>> {
    if let Some((dev_type, dev_id)) = dl_device
        && (dev_type != K_DL_CPU || dev_id != 0)
    {
        return Err(PyValueError::new_err(format!(
            "unsupported DLPack target device ({dev_type}, {dev_id}); only CPU (1, 0) is supported"
        )));
    }
    if copy == Some(true) {
        // Materialize an independent copy when explicitly requested by the Array API caller.
        let c = buf.bands();
        let h = buf.height();
        let w = buf.width();
        let mut flat = Vec::with_capacity(c * h * w);
        for b in 0..c {
            let plane = buf
                .band_to_f32(b)
                .ok_or_else(|| PyValueError::new_err(format!("missing band {b}")))?;
            flat.extend_from_slice(&plane);
        }
        let ptr = flat.as_ptr().cast::<u8>();
        let shape = [c as i64, h as i64, w as i64];
        let strides = [(h * w) as i64, w as i64, 1i64];
        let mut manager = Box::new(DlPackManager {
            _owner: DlPackOwner::PackedF32(flat),
            shape,
            strides,
        });
        let shape_ptr = manager.shape.as_mut_ptr();
        let strides_ptr = manager.strides.as_mut_ptr();
        let manager_ctx = Box::into_raw(manager).cast::<c_void>();
        let managed = Box::into_raw(Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: ptr as *mut c_void,
                device: DLDevice {
                    device_type: K_DL_CPU,
                    device_id: 0,
                },
                ndim: 3,
                dtype: DLDataType {
                    code: K_DL_FLOAT,
                    bits: 32,
                    lanes: 1,
                },
                shape: shape_ptr,
                strides: strides_ptr,
                byte_offset: 0,
            },
            manager_ctx,
            deleter: Some(dlpack_deleter),
        }));
        return wrap_dlmanaged_in_capsule(py, managed);
    }

    let managed = build_dl_managed_tensor(buf).map_err(PyValueError::new_err)?;
    wrap_dlmanaged_in_capsule(py, managed)
}

fn wrap_dlmanaged_in_capsule(
    py: Python<'_>,
    managed: *mut DLManagedTensor,
) -> PyResult<Py<PyAny>> {
    // SAFETY: `managed` is a valid heap pointer allocated via `Box::into_raw`, `c"dltensor"` has
    // `'static` lifetime as required by `PyCapsule_New` (which stores the raw pointer without
    // copying), and `dlpack_capsule_destructor` frees `managed` iff dropped unconsumed.
    let capsule_ptr = unsafe {
        pyo3::ffi::PyCapsule_New(
            managed.cast::<c_void>(),
            c"dltensor".as_ptr(),
            Some(dlpack_capsule_destructor),
        )
    };
    if capsule_ptr.is_null() {
        // SAFETY: Capsule creation failed; clean up `managed` immediately to avoid leaking.
        unsafe {
            dlpack_deleter(managed);
        }
        return Err(PyErr::fetch(py));
    }
    // SAFETY: `capsule_ptr` is a freshly created owned `PyCapsule` reference.
    let bound = unsafe { Bound::from_owned_ptr(py, capsule_ptr) };
    Ok(bound.unbind())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_proj::CrsModel;
    use cogzilla_raster::Affine2D;
    use cogzilla_tiler::{BandMeta, RasterMask};
    use cogzilla_tms::GeoBox;

    #[test]
    fn dlpack_c_abi_layout_and_lifecycle() {
        assert_eq!(std::mem::size_of::<DLDevice>(), 8);
        assert_eq!(std::mem::size_of::<DLDataType>(), 4);
        assert_eq!(std::mem::align_of::<DLManagedTensor>(), std::mem::align_of::<*mut c_void>());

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
        let data = vec![10u16; 2 * 3 * 4];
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
        assert_eq!(Arc::strong_count(&buf), 1);

        let managed = build_dl_managed_tensor(Arc::clone(&buf)).unwrap();
        assert_eq!(Arc::strong_count(&buf), 2);

        // SAFETY: `managed` was just constructed by `build_dl_managed_tensor`.
        unsafe {
            let t = &(*managed).dl_tensor;
            assert_eq!(t.data, expected_ptr as *mut c_void);
            assert_eq!(t.device, DLDevice { device_type: K_DL_CPU, device_id: 0 });
            assert_eq!(t.ndim, 3);
            assert_eq!(t.dtype, DLDataType { code: K_DL_UINT, bits: 16, lanes: 1 });
            assert_eq!(std::slice::from_raw_parts(t.shape, 3), &[2, 3, 4]);
            assert_eq!(std::slice::from_raw_parts(t.strides, 3), &[12, 4, 1]);
            let deleter = (*managed).deleter.expect("deleter");
            deleter(managed);
        }
        assert_eq!(Arc::strong_count(&buf), 1);
    }
}
