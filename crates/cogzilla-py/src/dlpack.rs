//! Isolated FFI module #2: Pure-C-ABI DLPack (`DLManagedTensor` & `DLManagedTensorVersioned`)
//! export via `PyCapsule` `c"dltensor_versioned"` (DLPack >= 1.0, zero-copy `READ_ONLY`) and
//! legacy `c"dltensor"` (isolated uniquely-owned typed copy).
//!
//! Every `unsafe` block carries an explicit `// SAFETY:` justification.

use std::ffi::{CStr, c_void};
use std::sync::Arc;

pub use cogzilla_tiler::ffi_abi::{
    DLDataType, DLDevice, DLManagedTensor, DLManagedTensorVersioned, DLPACK_FLAG_BITMASK_IS_COPIED,
    DLPACK_FLAG_BITMASK_READ_ONLY, DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION, DLPackVersion,
    DLTensor, K_DL_BOOL, K_DL_COMPLEX, K_DL_CPU, K_DL_FLOAT, K_DL_INT, K_DL_UINT,
};
use cogzilla_tiler::ffi_abi::{
    compute_chw_shape_strides, sample_type_to_dlpack_dtype, validate_dlpack_dtype,
};
use cogzilla_tiler::{RasterBuffer, RasterPlanes, RasterStorage};
use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::prelude::*;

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
    /// Uniquely-owned typed copy (safe for writable DLPack tensors).
    Owned(RasterPlanes),
    /// Uniquely-owned flattened `f32` copy for heterogeneous bands.
    OwnedF32(Vec<f32>),
}

/// Pure-C-ABI deleter for legacy [`DLManagedTensor`].
///
trait DlPackManaged: Sized {
    const CAPSULE_NAME: &'static CStr;
    fn manager_ctx(&self) -> *mut c_void;
    fn deleter_fn(&self) -> Option<unsafe extern "C" fn(*mut Self)>;
}

impl DlPackManaged for DLManagedTensor {
    const CAPSULE_NAME: &'static CStr = c"dltensor";
    fn manager_ctx(&self) -> *mut c_void {
        self.manager_ctx
    }
    fn deleter_fn(&self) -> Option<unsafe extern "C" fn(*mut Self)> {
        self.deleter
    }
}

impl DlPackManaged for DLManagedTensorVersioned {
    const CAPSULE_NAME: &'static CStr = c"dltensor_versioned";
    fn manager_ctx(&self) -> *mut c_void {
        self.manager_ctx
    }
    fn deleter_fn(&self) -> Option<unsafe extern "C" fn(*mut Self)> {
        self.deleter
    }
}

/// Pure-C-ABI deleter for [`DLManagedTensor`] and [`DLManagedTensorVersioned`].
///
/// # Safety
/// `self_ptr` must be a valid pointer previously allocated via `Box::into_raw` with a
/// `Box::into_raw(Box::new(DlPackManager { .. }))` context and must only be freed once.
unsafe extern "C" fn dlpack_deleter<T: DlPackManaged>(self_ptr: *mut T) {
    if self_ptr.is_null() {
        return;
    }
    // SAFETY: `self_ptr` and `manager_ctx` were created with `Box::into_raw`.
    unsafe {
        let managed = Box::from_raw(self_ptr);
        let ctx = managed.manager_ctx();
        if !ctx.is_null() {
            let _ = Box::from_raw(ctx.cast::<DlPackManager>());
        }
    }
}

fn sample_type_dlpack_dtype(st: cogzilla_tiler::SampleType) -> DLDataType {
    sample_type_to_dlpack_dtype(st)
        .unwrap_or_else(|| unreachable!("RasterPlanes does not store {st:?}"))
}

/// Concatenate per-band `f32` planes into one `(C, H, W)` buffer, rejecting a result shorter
/// than the `expected` sample count the exported shape promises to the DLPack consumer.
fn flatten_bands_f32(
    bands: usize,
    expected: usize,
    band_to_f32: impl Fn(usize) -> Option<Vec<f32>>,
) -> Result<Vec<f32>, String> {
    let mut flat = Vec::with_capacity(expected);
    for b in 0..bands {
        let plane = band_to_f32(b).ok_or_else(|| format!("missing band {b}"))?;
        flat.extend_from_slice(&plane);
    }
    let len = flat.len();
    if len < expected {
        return Err(format!(
            "heterogeneous buffer too small: {len} < {expected}"
        ));
    }
    Ok(flat)
}

struct PreparedTensor {
    dl_tensor: DLTensor,
    manager_ctx: *mut c_void,
    flags: u64,
}

fn prepare_dl_tensor(buf: Arc<RasterBuffer>, force_copy: bool) -> Result<PreparedTensor, String> {
    let c = buf.bands();
    let h = buf.height();
    let w = buf.width();
    let (shape, strides, expected) = compute_chw_shape_strides(c, h, w).map_err(str::to_string)?;

    let (data_ptr, dtype, owner) = match buf.storage() {
        RasterStorage::ContiguousChw { data, .. } => {
            let len = data.len();
            if len < expected {
                return Err(format!("contiguous buffer too small: {len} < {expected}"));
            }
            let dtype = sample_type_dlpack_dtype(data.sample_type());
            validate_dlpack_dtype(dtype).map_err(str::to_string)?;
            if force_copy {
                let mut copy = data.clone();
                (
                    copy.as_mut_raw_bytes().as_mut_ptr().cast_const(),
                    dtype,
                    DlPackOwner::Owned(copy),
                )
            } else {
                (
                    data.as_raw_bytes().as_ptr(),
                    dtype,
                    DlPackOwner::Raster(buf),
                )
            }
        }
        RasterStorage::Heterogeneous(_) => {
            let mut flat = flatten_bands_f32(c, expected, |b| buf.band_to_f32(b))?;
            let ptr = flat.as_mut_ptr().cast::<u8>();
            let dtype = DLDataType {
                code: K_DL_FLOAT,
                bits: 32,
                lanes: 1,
            };
            validate_dlpack_dtype(dtype).map_err(str::to_string)?;
            (ptr as *const u8, dtype, DlPackOwner::OwnedF32(flat))
        }
    };

    let flags = match owner {
        DlPackOwner::Raster(_) => DLPACK_FLAG_BITMASK_READ_ONLY,
        DlPackOwner::Owned(_) | DlPackOwner::OwnedF32(_) => DLPACK_FLAG_BITMASK_IS_COPIED,
    };
    // Derive `shape`/`strides` from the raw manager pointer, never from the `Box`: moving a `Box`
    // by value (into `Box::into_raw`) reasserts unique ownership of the allocation and would
    // invalidate any pointer taken from it beforehand (#2793).
    let manager_raw = Box::into_raw(Box::new(DlPackManager {
        _owner: owner,
        shape,
        strides,
    }));
    // SAFETY: `manager_raw` is a live, uniquely-owned allocation fresh out of `Box::into_raw`;
    // `addr_of_mut!` projects to the fields without creating an intermediate reference.
    let (shape_ptr, strides_ptr) = unsafe {
        (
            std::ptr::addr_of_mut!((*manager_raw).shape).cast::<i64>(),
            std::ptr::addr_of_mut!((*manager_raw).strides).cast::<i64>(),
        )
    };
    let manager_ctx = manager_raw.cast::<c_void>();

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
        flags,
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
        deleter: Some(dlpack_deleter::<DLManagedTensor>),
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
    let managed = Box::new(DLManagedTensorVersioned {
        version: DLPackVersion {
            major: DLPACK_MAJOR_VERSION,
            minor: DLPACK_MINOR_VERSION,
        },
        manager_ctx: prepared.manager_ctx,
        deleter: Some(dlpack_deleter::<DLManagedTensorVersioned>),
        flags: prepared.flags,
        dl_tensor: prepared.dl_tensor,
    });
    Ok(Box::into_raw(managed))
}

/// PyCapsule destructor for legacy `"dltensor"`: invokes `DLManagedTensor::deleter` ONLY if the
/// capsule has NOT been consumed (i.e. its name is still `T::CAPSULE_NAME`, not `used_*`).
unsafe extern "C" fn dlpack_capsule_destructor<T: DlPackManaged>(
    capsule: *mut pyo3::ffi::PyObject,
) {
    // SAFETY: Called by CPython when refcount of our `PyCapsule` reaches zero.
    unsafe {
        let name = pyo3::ffi::PyCapsule_GetName(capsule);
        if name.is_null() || CStr::from_ptr(name) != T::CAPSULE_NAME {
            return;
        }
        let ptr = pyo3::ffi::PyCapsule_GetPointer(capsule, name).cast::<T>();
        if !ptr.is_null()
            && let Some(deleter) = (*ptr).deleter_fn()
        {
            deleter(ptr);
        }
    }
}

/// Export `buf` as a DLPack `PyCapsule`. A request for `copy=False` requires a versioned,
/// contiguous export. With `copy=None`, copy whenever borrowing is unavailable.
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
    let can_borrow = use_versioned && matches!(buf.storage(), RasterStorage::ContiguousChw { .. });
    let force_copy = match copy {
        Some(false) if !can_borrow => {
            return Err(PyBufferError::new_err(
                "copy=False requires a versioned DLPack export with contiguous storage",
            ));
        }
        Some(required) => required,
        None => !can_borrow,
    };
    if use_versioned {
        let managed =
            build_dl_managed_tensor_versioned(buf, force_copy).map_err(PyValueError::new_err)?;
        wrap_dlmanaged_in_capsule(py, managed)
    } else {
        let managed = build_dl_managed_tensor(buf).map_err(PyValueError::new_err)?;
        wrap_dlmanaged_in_capsule(py, managed)
    }
}

fn wrap_dlmanaged_in_capsule<T: DlPackManaged>(
    py: Python<'_>,
    managed: *mut T,
) -> PyResult<Py<PyAny>> {
    // SAFETY: `managed` is a valid heap pointer allocated via `Box::into_raw`, `T::CAPSULE_NAME`
    // has `'static` lifetime as required by `PyCapsule_New` (which stores the raw pointer without
    // copying), and `dlpack_capsule_destructor::<T>` frees `managed` iff dropped unconsumed.
    let capsule_ptr = unsafe {
        pyo3::ffi::PyCapsule_New(
            managed.cast::<c_void>(),
            T::CAPSULE_NAME.as_ptr(),
            Some(dlpack_capsule_destructor::<T>),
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
mod tests;
