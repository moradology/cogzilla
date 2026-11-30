//! Isolated FFI module #2: Pure-C-ABI DLPack (`DLManagedTensor` & `DLManagedTensorVersioned`)
//! export via `PyCapsule` `c"dltensor_versioned"` (DLPack >= 1.0, zero-copy `READ_ONLY`) and
//! legacy `c"dltensor"` (isolated uniquely-owned typed copy).
//!
//! Every `unsafe` block carries an explicit `// SAFETY:` justification.

use std::ffi::{CStr, c_void};
use std::sync::Arc;

use cogzilla_tiler::{RasterBuffer, RasterPlanes, RasterStorage};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// DLPack version constants (DLPack 1.0).
pub const DLPACK_MAJOR_VERSION: u32 = 1;
pub const DLPACK_MINOR_VERSION: u32 = 0;

/// DLPack 1.0 flag bitmask: exported buffer is read-only (must not be mutated in-place).
pub const DLPACK_FLAG_BITMASK_READ_ONLY: u64 = 1 << 0;

/// DLPack 1.0 flag bitmask: exported buffer is a copy of the original array.
pub const DLPACK_FLAG_BITMASK_IS_COPIED: u64 = 1 << 1;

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
pub struct DLPackVersion {
    pub major: u32,
    pub minor: u32,
}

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

/// DLPack >= 1.0 versioned managed tensor (exact C ABI per `dlpack/dlpack.h`).
#[repr(C)]
pub struct DLManagedTensorVersioned {
    pub version: DLPackVersion,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    pub flags: u64,
    pub dl_tensor: DLTensor,
}

/// Heap-owned manager context keeping the backing buffer (`Arc<RasterBuffer>` or uniquely-owned
/// typed `Vec<T>`) and `shape`/`strides` arrays alive until the DLPack consumer invokes `deleter`.
struct DlPackManager {
    _owner: DlPackOwner,
    shape: [i64; 3],
    strides: [i64; 3],
}

#[allow(dead_code)]
enum DlPackOwner {
    /// Shared zero-copy reference (MUST only be exported with `DLPACK_FLAG_BITMASK_READ_ONLY`).
    Raster(Arc<RasterBuffer>),
    /// Uniquely-owned typed copies (safe for writable DLPack tensors).
    OwnedU8(Vec<u8>),
    OwnedI8(Vec<i8>),
    OwnedU16(Vec<u16>),
    OwnedI16(Vec<i16>),
    OwnedU32(Vec<u32>),
    OwnedI32(Vec<i32>),
    OwnedU64(Vec<u64>),
    OwnedI64(Vec<i64>),
    OwnedF16(Vec<half::f16>),
    OwnedF32(Vec<f32>),
    OwnedF64(Vec<f64>),
    OwnedComplexF32(Vec<[f32; 2]>),
    OwnedComplexF64(Vec<[f64; 2]>),
}

/// Pure-C-ABI deleter for legacy [`DLManagedTensor`].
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

/// Pure-C-ABI deleter for versioned [`DLManagedTensorVersioned`].
///
/// # Safety
/// `self_ptr` must be a valid pointer previously allocated by
/// [`build_dl_managed_tensor_versioned`] and must only be freed once.
unsafe extern "C" fn dlpack_versioned_deleter(self_ptr: *mut DLManagedTensorVersioned) {
    if self_ptr.is_null() {
        return;
    }
    // SAFETY: `self_ptr` was created with `Box::into_raw(Box::new(DLManagedTensorVersioned { .. }))`
    // and `manager_ctx` was created with `Box::into_raw(Box::new(DlPackManager { .. }))`.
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

/// Clone a [`RasterPlanes`] into a uniquely-owned typed [`DlPackOwner`], preserving native dtype.
fn clone_planes_owned(planes: &RasterPlanes) -> (*mut u8, DLDataType, usize, DlPackOwner) {
    match planes {
        RasterPlanes::Bool(v) => {
            let mut copy = v.clone();
            let ptr = copy.as_mut_ptr();
            let len = copy.len();
            (
                ptr,
                DLDataType {
                    code: K_DL_BOOL,
                    bits: 8,
                    lanes: 1,
                },
                len,
                DlPackOwner::OwnedU8(copy),
            )
        }
        RasterPlanes::U8(v) => {
            let mut copy = v.clone();
            let ptr = copy.as_mut_ptr();
            let len = copy.len();
            (
                ptr,
                DLDataType {
                    code: K_DL_UINT,
                    bits: 8,
                    lanes: 1,
                },
                len,
                DlPackOwner::OwnedU8(copy),
            )
        }
        RasterPlanes::I8(v) => {
            let mut copy = v.clone();
            let ptr = copy.as_mut_ptr().cast::<u8>();
            let len = copy.len();
            (
                ptr,
                DLDataType {
                    code: K_DL_INT,
                    bits: 8,
                    lanes: 1,
                },
                len,
                DlPackOwner::OwnedI8(copy),
            )
        }
        RasterPlanes::U16(v) => {
            let mut copy = v.clone();
            let ptr = copy.as_mut_ptr().cast::<u8>();
            let len = copy.len();
            (
                ptr,
                DLDataType {
                    code: K_DL_UINT,
                    bits: 16,
                    lanes: 1,
                },
                len,
                DlPackOwner::OwnedU16(copy),
            )
        }
        RasterPlanes::I16(v) => {
            let mut copy = v.clone();
            let ptr = copy.as_mut_ptr().cast::<u8>();
            let len = copy.len();
            (
                ptr,
                DLDataType {
                    code: K_DL_INT,
                    bits: 16,
                    lanes: 1,
                },
                len,
                DlPackOwner::OwnedI16(copy),
            )
        }
        RasterPlanes::U32(v) => {
            let mut copy = v.clone();
            let ptr = copy.as_mut_ptr().cast::<u8>();
            let len = copy.len();
            (
                ptr,
                DLDataType {
                    code: K_DL_UINT,
                    bits: 32,
                    lanes: 1,
                },
                len,
                DlPackOwner::OwnedU32(copy),
            )
        }
        RasterPlanes::I32(v) => {
            let mut copy = v.clone();
            let ptr = copy.as_mut_ptr().cast::<u8>();
            let len = copy.len();
            (
                ptr,
                DLDataType {
                    code: K_DL_INT,
                    bits: 32,
                    lanes: 1,
                },
                len,
                DlPackOwner::OwnedI32(copy),
            )
        }
        RasterPlanes::U64(v) => {
            let mut copy = v.clone();
            let ptr = copy.as_mut_ptr().cast::<u8>();
            let len = copy.len();
            (
                ptr,
                DLDataType {
                    code: K_DL_UINT,
                    bits: 64,
                    lanes: 1,
                },
                len,
                DlPackOwner::OwnedU64(copy),
            )
        }
        RasterPlanes::I64(v) => {
            let mut copy = v.clone();
            let ptr = copy.as_mut_ptr().cast::<u8>();
            let len = copy.len();
            (
                ptr,
                DLDataType {
                    code: K_DL_INT,
                    bits: 64,
                    lanes: 1,
                },
                len,
                DlPackOwner::OwnedI64(copy),
            )
        }
        RasterPlanes::F16(v) => {
            let mut copy = v.clone();
            let ptr = copy.as_mut_ptr().cast::<u8>();
            let len = copy.len();
            (
                ptr,
                DLDataType {
                    code: K_DL_FLOAT,
                    bits: 16,
                    lanes: 1,
                },
                len,
                DlPackOwner::OwnedF16(copy),
            )
        }
        RasterPlanes::F32(s) => {
            let mut copy = s.as_slice().to_vec();
            let ptr = copy.as_mut_ptr().cast::<u8>();
            let len = copy.len();
            (
                ptr,
                DLDataType {
                    code: K_DL_FLOAT,
                    bits: 32,
                    lanes: 1,
                },
                len,
                DlPackOwner::OwnedF32(copy),
            )
        }
        RasterPlanes::F64(v) => {
            let mut copy = v.clone();
            let ptr = copy.as_mut_ptr().cast::<u8>();
            let len = copy.len();
            (
                ptr,
                DLDataType {
                    code: K_DL_FLOAT,
                    bits: 64,
                    lanes: 1,
                },
                len,
                DlPackOwner::OwnedF64(copy),
            )
        }
        RasterPlanes::ComplexF32(v) => {
            let mut copy = v.clone();
            let ptr = copy.as_mut_ptr().cast::<u8>();
            let len = copy.len();
            (
                ptr,
                DLDataType {
                    code: K_DL_COMPLEX,
                    bits: 64,
                    lanes: 1,
                },
                len,
                DlPackOwner::OwnedComplexF32(copy),
            )
        }
        RasterPlanes::ComplexF64(v) => {
            let mut copy = v.clone();
            let ptr = copy.as_mut_ptr().cast::<u8>();
            let len = copy.len();
            (
                ptr,
                DLDataType {
                    code: K_DL_COMPLEX,
                    bits: 128,
                    lanes: 1,
                },
                len,
                DlPackOwner::OwnedComplexF64(copy),
            )
        }
    }
}

struct PreparedTensor {
    dl_tensor: DLTensor,
    manager_ctx: *mut c_void,
    is_copied: bool,
}

fn prepare_dl_tensor(buf: Arc<RasterBuffer>, force_copy: bool) -> Result<PreparedTensor, String> {
    let c = buf.bands();
    let h = buf.height();
    let w = buf.width();
    let expected = c
        .checked_mul(h)
        .and_then(|v| v.checked_mul(w))
        .ok_or_else(|| "raster dimensions overflow".to_string())?;

    let (data_ptr, dtype, owner, is_copied) = match &buf.storage {
        RasterStorage::ContiguousChw { data, .. } => {
            if force_copy {
                let (ptr, dt, len, owned) = clone_planes_owned(data);
                if len < expected {
                    return Err(format!("contiguous buffer too small: {len} < {expected}"));
                }
                (ptr as *const u8, dt, owned, true)
            } else {
                let (ptr, dt, len) = planes_dlpack_info(data);
                if len < expected {
                    return Err(format!("contiguous buffer too small: {len} < {expected}"));
                }
                (ptr, dt, DlPackOwner::Raster(buf), false)
            }
        }
        RasterStorage::Heterogeneous(_) => {
            let mut flat = Vec::with_capacity(expected);
            for b in 0..c {
                let plane = buf
                    .band_to_f32(b)
                    .ok_or_else(|| format!("missing band {b}"))?;
                flat.extend_from_slice(&plane);
            }
            let ptr = flat.as_mut_ptr().cast::<u8>();
            (
                ptr as *const u8,
                DLDataType {
                    code: K_DL_FLOAT,
                    bits: 32,
                    lanes: 1,
                },
                DlPackOwner::OwnedF32(flat),
                true,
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

    let dl_tensor = DLTensor {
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
    };

    Ok(PreparedTensor {
        dl_tensor,
        manager_ctx,
        is_copied,
    })
}

/// Build a heap-allocated legacy [`DLManagedTensor`] (DLPack < 1.0).
///
/// Because legacy `DLManagedTensor` has no `READ_ONLY` flag, this ALWAYS allocates a uniquely-owned
/// typed copy of `buf` (preserving native dtype) so in-place consumer mutations can never alias
/// or race with shared `Arc<RasterBuffer>` views.
pub fn build_dl_managed_tensor(buf: Arc<RasterBuffer>) -> Result<*mut DLManagedTensor, String> {
    let prepared = prepare_dl_tensor(buf, true)?;
    let managed = Box::new(DLManagedTensor {
        dl_tensor: prepared.dl_tensor,
        manager_ctx: prepared.manager_ctx,
        deleter: Some(dlpack_deleter),
    });
    Ok(Box::into_raw(managed))
}

/// Build a heap-allocated versioned [`DLManagedTensorVersioned`] (DLPack 1.0).
///
/// When `force_copy` is `false` and `buf` is contiguous, exports a zero-copy view with
/// [`DLPACK_FLAG_BITMASK_READ_ONLY`] set. When `force_copy` is `true` (or `buf` is heterogeneous),
/// allocates a uniquely-owned typed copy (preserving native dtype) with
/// [`DLPACK_FLAG_BITMASK_IS_COPIED`] set (writable).
pub fn build_dl_managed_tensor_versioned(
    buf: Arc<RasterBuffer>,
    force_copy: bool,
) -> Result<*mut DLManagedTensorVersioned, String> {
    let prepared = prepare_dl_tensor(buf, force_copy)?;
    let flags = if prepared.is_copied {
        DLPACK_FLAG_BITMASK_IS_COPIED
    } else {
        DLPACK_FLAG_BITMASK_READ_ONLY
    };
    let managed = Box::new(DLManagedTensorVersioned {
        version: DLPackVersion {
            major: DLPACK_MAJOR_VERSION,
            minor: DLPACK_MINOR_VERSION,
        },
        manager_ctx: prepared.manager_ctx,
        deleter: Some(dlpack_versioned_deleter),
        flags,
        dl_tensor: prepared.dl_tensor,
    });
    Ok(Box::into_raw(managed))
}

/// PyCapsule destructor for legacy `"dltensor"`: invokes `DLManagedTensor::deleter` ONLY if the
/// capsule has NOT been consumed (i.e. its name is still `c"dltensor"`, not `c"used_dltensor"`).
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

/// PyCapsule destructor for versioned `"dltensor_versioned"`: invokes
/// `DLManagedTensorVersioned::deleter` ONLY if the capsule has NOT been consumed (i.e. its name is
/// still `c"dltensor_versioned"`, not renamed to `c"used_dltensor_versioned"`).
unsafe extern "C" fn dlpack_versioned_capsule_destructor(capsule: *mut pyo3::ffi::PyObject) {
    // SAFETY: Called by CPython when refcount of our `PyCapsule` reaches zero.
    unsafe {
        let name = pyo3::ffi::PyCapsule_GetName(capsule);
        if name.is_null() {
            return;
        }
        if CStr::from_ptr(name) != c"dltensor_versioned" {
            return;
        }
        let ptr = pyo3::ffi::PyCapsule_GetPointer(capsule, name).cast::<DLManagedTensorVersioned>();
        if !ptr.is_null()
            && let Some(deleter) = (*ptr).deleter
        {
            deleter(ptr);
        }
    }
}

/// Export `buf` as a DLPack `PyCapsule`:
/// - When `max_version` is `Some((major, _))` with `major >= 1`: exports
///   `PyCapsule("dltensor_versioned")` (`DLManagedTensorVersioned` v1.0) with
///   `DLPACK_FLAG_BITMASK_READ_ONLY` for zero-copy views (`copy != Some(true)`), or a writable
///   uniquely-owned typed copy with `DLPACK_FLAG_BITMASK_IS_COPIED` when `copy == Some(true)`.
/// - When `max_version` is `None` or `< (1, 0)`: exports legacy `PyCapsule("dltensor")`
///   (`DLManagedTensor`) backed by a uniquely-owned typed copy so legacy consumers without
///   `READ_ONLY` support can never mutate shared `Arc<RasterBuffer>` memory.
pub fn raster_buffer_to_dlpack(
    py: Python<'_>,
    buf: Arc<RasterBuffer>,
    max_version: Option<(u32, u32)>,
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

    let use_versioned = matches!(max_version, Some((major, _)) if major >= 1);
    if use_versioned {
        let force_copy = copy == Some(true);
        let managed =
            build_dl_managed_tensor_versioned(buf, force_copy).map_err(PyValueError::new_err)?;
        wrap_dlmanaged_versioned_in_capsule(py, managed)
    } else {
        let managed = build_dl_managed_tensor(buf).map_err(PyValueError::new_err)?;
        wrap_dlmanaged_in_capsule(py, managed)
    }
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

fn wrap_dlmanaged_versioned_in_capsule(
    py: Python<'_>,
    managed: *mut DLManagedTensorVersioned,
) -> PyResult<Py<PyAny>> {
    // SAFETY: `managed` is a valid heap pointer allocated via `Box::into_raw`,
    // `c"dltensor_versioned"` has `'static` lifetime as required by `PyCapsule_New`, and
    // `dlpack_versioned_capsule_destructor` frees `managed` iff dropped unconsumed.
    let capsule_ptr = unsafe {
        pyo3::ffi::PyCapsule_New(
            managed.cast::<c_void>(),
            c"dltensor_versioned".as_ptr(),
            Some(dlpack_versioned_capsule_destructor),
        )
    };
    if capsule_ptr.is_null() {
        // SAFETY: Capsule creation failed; clean up `managed` immediately to avoid leaking.
        unsafe {
            dlpack_versioned_deleter(managed);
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
}
