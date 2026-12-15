//! Isolated FFI module #1: Rust <-> NumPy (`PyCapsule` `base`, read-only
//! `OWNDATA == False`, `WRITEABLE == False`) and Python buffer protocol
//! (`bytes`/`bytearray`/`memoryview`) -> `bytes::Bytes` (`PyByteStore`).
//!
//! Every `unsafe` block carries an explicit `// SAFETY:` justification.

use std::ffi::c_void;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::{
    BandBuffer, BurnedLabels, RasterBuffer, RasterMask, RasterPlanes, RasterStorage,
};
use numpy::npyffi::{NPY_TYPES, PY_ARRAY_API, PyArrayObject, npy_intp};
use pyo3::exceptions::{PyBufferError, PyIndexError, PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyCapsule};

/// Raw pointer + NumPy type code + element byte width for a contiguous typed slice.
struct RawPlaneInfo {
    ptr: *const u8,
    npy_type: NPY_TYPES,
    itemsize: usize,
    len_elems: usize,
    len_bytes: usize,
}

fn plane_raw_info(planes: &RasterPlanes) -> RawPlaneInfo {
    use cogzilla_tiler::SampleType;
    let st = planes.sample_type();
    let npy_type = match st {
        SampleType::Bool => NPY_TYPES::NPY_BOOL,
        SampleType::Uint8 => NPY_TYPES::NPY_UBYTE,
        SampleType::Int8 => NPY_TYPES::NPY_BYTE,
        SampleType::Uint16 => NPY_TYPES::NPY_USHORT,
        SampleType::Int16 => NPY_TYPES::NPY_SHORT,
        SampleType::Uint32 => NPY_TYPES::NPY_UINT,
        SampleType::Int32 => NPY_TYPES::NPY_INT,
        SampleType::Uint64 => NPY_TYPES::NPY_ULONGLONG,
        SampleType::Int64 => NPY_TYPES::NPY_LONGLONG,
        SampleType::Float16 => NPY_TYPES::NPY_HALF,
        SampleType::Float32 => NPY_TYPES::NPY_FLOAT,
        SampleType::Float64 => NPY_TYPES::NPY_DOUBLE,
        SampleType::CFloat32 => NPY_TYPES::NPY_CFLOAT,
        SampleType::CFloat64 => NPY_TYPES::NPY_CDOUBLE,
        SampleType::Uint1
        | SampleType::Uint4
        | SampleType::Uint12
        | SampleType::CInt16
        | SampleType::CInt32 => unreachable!("RasterPlanes does not store {st:?}"),
    };
    let raw = planes.as_raw_bytes();
    RawPlaneInfo {
        ptr: raw.as_ptr(),
        len_bytes: raw.len(),
        npy_type,
        itemsize: st.bytes_per_sample(),
        len_elems: planes.len(),
    }
}

/// C-contiguous NumPy dims/strides for `dims` x `itemsize`, rejecting any layout whose byte size
/// overflows `usize`/`npy_intp` or exceeds `backing_bytes`.
fn checked_view_layout(
    dims: &[usize],
    itemsize: usize,
    backing_bytes: usize,
) -> Result<(Vec<npy_intp>, Vec<npy_intp>), String> {
    let required = dims
        .iter()
        .try_fold(itemsize, |acc, &d| acc.checked_mul(d))
        .ok_or("array byte size overflows usize")?;
    if required > backing_bytes {
        return Err(format!(
            "backing buffer too small for array view: {backing_bytes} < {required} bytes"
        ));
    }
    let npy_dims = dims
        .iter()
        .map(|&d| npy_intp::try_from(d).map_err(|_| "dimension exceeds npy_intp::MAX"))
        .collect::<Result<Vec<_>, _>>()?;
    let mut npy_strides: Vec<npy_intp> = vec![0; dims.len()];
    let mut stride = npy_intp::try_from(itemsize).map_err(|_| "itemsize exceeds npy_intp::MAX")?;
    for i in (0..dims.len()).rev() {
        npy_strides[i] = stride;
        stride = stride
            .checked_mul(npy_dims[i])
            .ok_or("array stride overflow")?;
    }
    Ok((npy_dims, npy_strides))
}

/// Construct a read-only (`WRITEABLE = false`, `OWNDATA = false`) NumPy array backed by a
/// `PyCapsule` owning `owner`.
///
/// Fails with `ValueError` (before calling into NumPy) when `dims.iter().product() * itemsize`
/// overflows or exceeds `backing_bytes`.
///
/// # Safety
/// `data_ptr` must remain valid and immutable for as long as `owner` is alive, and must point
/// to at least `backing_bytes` readable bytes.
#[allow(clippy::too_many_arguments)]
unsafe fn build_readonly_numpy_view<T: Send + 'static>(
    py: Python<'_>,
    owner: T,
    capsule_name: &'static std::ffi::CStr,
    data_ptr: *const u8,
    backing_bytes: usize,
    npy_type: NPY_TYPES,
    itemsize: usize,
    dims: &[usize],
) -> PyResult<Py<PyAny>> {
    let nd = i32::try_from(dims.len())
        .map_err(|_| PyValueError::new_err("array rank exceeds i32::MAX"))?;
    let (mut npy_dims, mut npy_strides) =
        checked_view_layout(dims, itemsize, backing_bytes).map_err(PyValueError::new_err)?;

    let capsule = PyCapsule::new_with_value(py, owner, capsule_name)?;

    // SAFETY: We hold the GIL (`py`), `PY_ARRAY_API` initializes NumPy's C-API table on first use,
    // `PyArray_DescrFromType` returns a new reference stolen by `PyArray_NewFromDescr`, and
    // `flags = 0` ensures `NPY_ARRAY_WRITEABLE` and `NPY_ARRAY_OWNDATA` are both false.
    // `PyArray_SetBaseObject` steals a reference to `capsule`, guaranteeing `owner` outlives
    // the returned NumPy array and every view derived from it.
    let arr_obj: Bound<'_, PyAny> = unsafe {
        let subtype = numpy::npyffi::get_type_object(py, numpy::npyffi::NpyTypes::PyArray_Type);
        let descr = PY_ARRAY_API.PyArray_DescrFromType(py, npy_type as i32);
        if descr.is_null() {
            return Err(PyMemoryError::new_err("NumPy PyArray_DescrFromType failed"));
        }
        let arr_ptr = PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            subtype,
            descr,
            nd,
            npy_dims.as_mut_ptr(),
            npy_strides.as_mut_ptr(),
            data_ptr as *mut c_void,
            0, // flags = 0 -> read-only (WRITEABLE=False), non-owning (OWNDATA=False)
            std::ptr::null_mut(),
        );
        if arr_ptr.is_null() {
            return Err(PyErr::fetch(py));
        }
        let rc = PY_ARRAY_API.PyArray_SetBaseObject(
            py,
            arr_ptr as *mut PyArrayObject,
            capsule.into_ptr(),
        );
        if rc != 0 {
            pyo3::ffi::Py_DECREF(arr_ptr);
            return Err(PyErr::fetch(py));
        }
        Bound::from_owned_ptr(py, arr_ptr)
    };

    Ok(arr_obj.unbind())
}

/// Export a `(C, H, W)` read-only NumPy array backed by `Arc<RasterBuffer>` via `PyCapsule` `base`.
///
/// For `RasterStorage::ContiguousChw`, zero bytes are copied for all 14 dtypes (`bool`, `u8`,
/// `i8`, `u16`, `i16`, `u32`, `i32`, `u64`, `i64`, `f16`, `f32`, `f64`, `complex64`, `complex128`).
/// For `RasterStorage::Heterogeneous`, materializes a contiguous `f32` `(C, H, W)` buffer
/// owned by a `PyCapsule` (use [`raster_band_to_numpy`] for zero-copy per-band 2D views).
pub fn raster_buffer_to_numpy(py: Python<'_>, buf: Arc<RasterBuffer>) -> PyResult<Py<PyAny>> {
    let c = buf.bands();
    let h = buf.height();
    let w = buf.width();
    let expected = c
        .checked_mul(h)
        .and_then(|v| v.checked_mul(w))
        .ok_or_else(|| PyValueError::new_err("raster dimensions overflow"))?;

    match buf.storage() {
        RasterStorage::ContiguousChw { data, .. } => {
            let info = plane_raw_info(data);
            if info.len_elems < expected {
                return Err(PyValueError::new_err(format!(
                    "contiguous raster buffer too small: {} < {expected}",
                    info.len_elems
                )));
            }
            let ptr = info.ptr;
            // SAFETY: `buf` is an `Arc<RasterBuffer>` moved into the `PyCapsule` base of the
            // returned read-only NumPy array. Its `ContiguousChw` backing allocation is immutable
            // and contains at least `c * h * w` elements of size `info.itemsize`.
            unsafe {
                build_readonly_numpy_view(
                    py,
                    buf,
                    c"cogzilla.RasterBuffer",
                    ptr,
                    info.len_bytes,
                    info.npy_type,
                    info.itemsize,
                    &[c, h, w],
                )
            }
        }
        RasterStorage::Heterogeneous(_) => {
            // Heterogeneous bands have distinct dtypes/allocations; pack into a single f32 Vec.
            let mut flat = Vec::with_capacity(expected);
            for b in 0..c {
                let plane = buf
                    .band_to_f32(b)
                    .ok_or_else(|| PyValueError::new_err(format!("missing band {b}")))?;
                flat.extend_from_slice(&plane);
            }
            let ptr = flat.as_ptr().cast::<u8>();
            let backing = std::mem::size_of_val(flat.as_slice());
            // SAFETY: `flat` is moved into the `PyCapsule` base and stays valid & immutable
            // for the lifetime of the read-only NumPy array.
            unsafe {
                build_readonly_numpy_view(
                    py,
                    flat,
                    c"cogzilla.RasterBufferF32",
                    ptr,
                    backing,
                    NPY_TYPES::NPY_FLOAT,
                    std::mem::size_of::<f32>(),
                    &[c, h, w],
                )
            }
        }
    }
}

/// 2D `(H, W)` read-only NumPy view of a single 0-based band of `buf` (zero-copy for contiguous
/// and scalar heterogeneous bands; copies to interleave split complex bands).
pub fn raster_band_to_numpy(
    py: Python<'_>,
    buf: Arc<RasterBuffer>,
    band_idx: usize,
) -> PyResult<Py<PyAny>> {
    let c = buf.bands();
    if band_idx >= c {
        return Err(PyIndexError::new_err(format!(
            "band index {band_idx} out of range for {c}-band raster"
        )));
    }
    let h = buf.height();
    let w = buf.width();
    let pixels = buf.pixels();

    match buf.storage() {
        RasterStorage::ContiguousChw { data, .. } => {
            let info = plane_raw_info(data);
            let elem_off = band_idx
                .checked_mul(pixels)
                .ok_or_else(|| PyValueError::new_err("band offset overflow"))?;
            let end = elem_off
                .checked_add(pixels)
                .ok_or_else(|| PyValueError::new_err("band end overflow"))?;
            if end > info.len_elems {
                return Err(PyValueError::new_err("band slice out of bounds"));
            }
            let byte_off = elem_off
                .checked_mul(info.itemsize)
                .ok_or_else(|| PyValueError::new_err("byte offset overflow"))?;
            // SAFETY: `elem_off + pixels <= info.len_elems`, so `info.ptr.add(byte_off)` is
            // within the same allocation owned by `buf` (`Arc<RasterBuffer>`).
            let ptr = unsafe { info.ptr.add(byte_off) };
            let backing = info.len_bytes.saturating_sub(byte_off);
            // SAFETY: `buf` is moved into the `PyCapsule` base; `ptr` points to `h * w` valid
            // immutable elements of `info.itemsize` bytes.
            unsafe {
                build_readonly_numpy_view(
                    py,
                    buf,
                    c"cogzilla.RasterBand",
                    ptr,
                    backing,
                    info.npy_type,
                    info.itemsize,
                    &[h, w],
                )
            }
        }
        RasterStorage::Heterogeneous(bands) => match &bands[band_idx] {
            BandBuffer::Scalar(planes) => {
                let info = plane_raw_info(planes);
                if info.len_elems < pixels {
                    return Err(PyValueError::new_err("band plane too small"));
                }
                let ptr = info.ptr;
                // SAFETY: `buf` owns `bands[band_idx]`; moving `buf` into the `PyCapsule` base
                // keeps `ptr` valid and immutable for the array lifetime.
                unsafe {
                    build_readonly_numpy_view(
                        py,
                        buf,
                        c"cogzilla.RasterBand",
                        ptr,
                        info.len_bytes,
                        info.npy_type,
                        info.itemsize,
                        &[h, w],
                    )
                }
            }
            BandBuffer::ComplexF32 { re, im } => {
                let mut interleaved: Vec<[f32; 2]> = Vec::with_capacity(pixels);
                for (&r, &i) in re.as_slice().iter().zip(im.as_slice().iter()) {
                    interleaved.push([r, i]);
                }
                let ptr = interleaved.as_ptr().cast::<u8>();
                let backing = std::mem::size_of_val(interleaved.as_slice());
                // SAFETY: `interleaved` is moved into the `PyCapsule` base.
                unsafe {
                    build_readonly_numpy_view(
                        py,
                        interleaved,
                        c"cogzilla.ComplexBandF32",
                        ptr,
                        backing,
                        NPY_TYPES::NPY_CFLOAT,
                        std::mem::size_of::<[f32; 2]>(),
                        &[h, w],
                    )
                }
            }
            BandBuffer::ComplexF64 { re, im } => {
                let mut interleaved: Vec<[f64; 2]> = Vec::with_capacity(pixels);
                for (&r, &i) in re.iter().zip(im.iter()) {
                    interleaved.push([r, i]);
                }
                let ptr = interleaved.as_ptr().cast::<u8>();
                let backing = std::mem::size_of_val(interleaved.as_slice());
                // SAFETY: `interleaved` is moved into the `PyCapsule` base.
                unsafe {
                    build_readonly_numpy_view(
                        py,
                        interleaved,
                        c"cogzilla.ComplexBandF64",
                        ptr,
                        backing,
                        NPY_TYPES::NPY_CDOUBLE,
                        std::mem::size_of::<[f64; 2]>(),
                        &[h, w],
                    )
                }
            }
        },
    }
}

/// 2D `(H, W)` read-only `uint8` validity mask (`255` valid, `0` nodata; zero-copy for
/// `RasterMask::AlphaU8`, allocates a filled buffer for `RasterMask::AllValid`).
pub fn raster_mask_to_numpy(py: Python<'_>, buf: Arc<RasterBuffer>) -> PyResult<Py<PyAny>> {
    let h = buf.height();
    let w = buf.width();
    let pixels = buf.pixels();
    match buf.mask() {
        RasterMask::AlphaU8(alpha) => {
            if alpha.len() < pixels {
                return Err(PyValueError::new_err("mask buffer smaller than H*W"));
            }
            let ptr = alpha.as_ptr();
            let backing = alpha.len();
            // SAFETY: `buf` owns `RasterMask::AlphaU8(alpha)` and is moved into the `PyCapsule`
            // base of the read-only NumPy array.
            unsafe {
                build_readonly_numpy_view(
                    py,
                    buf,
                    c"cogzilla.RasterMask",
                    ptr,
                    backing,
                    NPY_TYPES::NPY_UBYTE,
                    std::mem::size_of::<u8>(),
                    &[h, w],
                )
            }
        }
        RasterMask::AllValid => {
            let valid = vec![255u8; pixels];
            let ptr = valid.as_ptr();
            let backing = valid.len();
            // SAFETY: `valid` is moved into the `PyCapsule` base of the read-only NumPy array.
            unsafe {
                build_readonly_numpy_view(
                    py,
                    valid,
                    c"cogzilla.RasterMaskAllValid",
                    ptr,
                    backing,
                    NPY_TYPES::NPY_UBYTE,
                    std::mem::size_of::<u8>(),
                    &[h, w],
                )
            }
        }
    }
}

/// Zero-copy NumPy export for [`BurnedLabels`] (`(H, W)` `int32`/`uint32` or `(K, H, W)` `float32`).
pub fn burned_labels_to_numpy(py: Python<'_>, labels: BurnedLabels) -> PyResult<Py<PyAny>> {
    let labels = Arc::new(labels);
    match labels.as_ref() {
        BurnedLabels::I32 {
            data,
            width,
            height,
        } => {
            let ptr = data.as_ptr().cast::<u8>();
            let backing = std::mem::size_of_val(&data[..]);
            let dims = [*height as usize, *width as usize];
            // SAFETY: `labels` (`Arc<BurnedLabels>`) owns `data` and is moved into the `PyCapsule` base.
            unsafe {
                build_readonly_numpy_view(
                    py,
                    labels,
                    c"cogzilla.BurnedLabelsI32",
                    ptr,
                    backing,
                    NPY_TYPES::NPY_INT,
                    std::mem::size_of::<i32>(),
                    &dims,
                )
            }
        }
        BurnedLabels::U32 {
            data,
            width,
            height,
        } => {
            let ptr = data.as_ptr().cast::<u8>();
            let backing = std::mem::size_of_val(&data[..]);
            let dims = [*height as usize, *width as usize];
            // SAFETY: `labels` (`Arc<BurnedLabels>`) owns `data` and is moved into the `PyCapsule` base.
            unsafe {
                build_readonly_numpy_view(
                    py,
                    labels,
                    c"cogzilla.BurnedLabelsU32",
                    ptr,
                    backing,
                    NPY_TYPES::NPY_UINT,
                    std::mem::size_of::<u32>(),
                    &dims,
                )
            }
        }
        BurnedLabels::FractionalF32 {
            data,
            classes,
            width,
            height,
        } => {
            let ptr = data.as_ptr().cast::<u8>();
            let backing = std::mem::size_of_val(&data[..]);
            let dims = [*classes, *height as usize, *width as usize];
            // SAFETY: `labels` (`Arc<BurnedLabels>`) owns `data` and is moved into the `PyCapsule` base.
            unsafe {
                build_readonly_numpy_view(
                    py,
                    labels,
                    c"cogzilla.BurnedLabelsF32",
                    ptr,
                    backing,
                    NPY_TYPES::NPY_FLOAT,
                    std::mem::size_of::<f32>(),
                    &dims,
                )
            }
        }
    }
}

/// Zero-copy owner wrapping an immutable Python `bytes` object (`Py<PyBytes>`) so
/// `bytes::Bytes::from_owner` serves COG ranges directly from Python memory without copying,
/// while remaining 100% compatible with the Python 3.9 Limited API (`abi3-py39`).
struct PyBytesOwner {
    _py_bytes: Py<PyBytes>,
    ptr: *const u8,
    len: usize,
}

// SAFETY: `Py<PyBytes>` is `Send + Sync` (PyO3 decrefs under the GIL on Drop), and Python `bytes`
// objects are strictly immutable, so `ptr..ptr+len` remains valid and unchanged for the entire
// lifetime of `PyBytesOwner`.
unsafe impl Send for PyBytesOwner {}
// SAFETY: Immutable `&[u8]` access over an immutable Python `bytes` buffer.
unsafe impl Sync for PyBytesOwner {}

impl AsRef<[u8]> for PyBytesOwner {
    fn as_ref(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `self._py_bytes` keeps the Python `bytes` object alive and immutable for `len` bytes.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

fn py_bytes_zero_copy(b: &Bound<'_, PyBytes>) -> Bytes {
    let slice = b.as_bytes();
    let len = slice.len();
    let ptr = if len == 0 {
        std::ptr::NonNull::<u8>::dangling().as_ptr()
    } else {
        slice.as_ptr()
    };
    let owner = PyBytesOwner {
        _py_bytes: b.clone().unbind(),
        ptr,
        len,
    };
    Bytes::from_owner(owner)
}

/// Wrap a Python `bytes`, `memoryview`, `bytearray`, or buffer-like object as [`bytes::Bytes`].
///
/// - `bytes`: zero-copy via `Py<PyBytes>` + `Bytes::from_owner`.
/// - `memoryview` backed by `bytes` covering the full buffer: zero-copy via `mv.obj`.
/// - `bytearray` / sliced `memoryview` / other buffer objects: copied into owned `Bytes`.
pub fn py_buffer_to_bytes(obj: &Bound<'_, PyAny>) -> PyResult<Bytes> {
    if let Ok(b) = obj.cast::<PyBytes>() {
        return Ok(py_bytes_zero_copy(b));
    }
    // Fast zero-copy path for `memoryview(some_bytes)` (the common case in Python).
    if obj.hasattr("obj")? && obj.hasattr("c_contiguous")? && obj.hasattr("nbytes")? {
        let is_contig: bool = obj.getattr("c_contiguous")?.extract().unwrap_or(false);
        if !is_contig {
            return Err(PyBufferError::new_err(
                "memoryview must be C-contiguous for reading",
            ));
        }
        let nbytes: usize = obj.getattr("nbytes")?.extract().unwrap_or(0);
        if let Ok(backing) = obj.getattr("obj")
            && let Ok(b) = backing.cast::<PyBytes>()
            && b.as_bytes().len() == nbytes
        {
            return Ok(py_bytes_zero_copy(b));
        }
        let tobytes = obj.call_method0("tobytes")?;
        if let Ok(b) = tobytes.cast::<PyBytes>() {
            return Ok(py_bytes_zero_copy(b));
        }
    }
    if let Ok(ba) = obj.cast::<PyByteArray>() {
        // SAFETY: We hold the GIL while copying from the mutable `bytearray` into an owned `Bytes`
        // so concurrent Python mutations cannot race with Rust background reads.
        let vec = unsafe { ba.as_bytes().to_vec() };
        return Ok(Bytes::from(vec));
    }
    // Generic fallback for any object exposing `.tobytes()` (e.g. `numpy.ndarray`).
    if obj.hasattr("tobytes")? {
        let tobytes = obj.call_method0("tobytes")?;
        if let Ok(b) = tobytes.cast::<PyBytes>() {
            return Ok(py_bytes_zero_copy(b));
        }
    }
    Err(PyBufferError::new_err(
        "expected a str or os.PathLike path/URL, bytes, bytearray, or memoryview",
    ))
}

#[cfg(test)]
mod tests {
    use super::checked_view_layout;

    /// Exact-arithmetic oracle: required bytes as `u128` (cannot overflow for these inputs).
    fn oracle_bytes(dims: &[usize], itemsize: usize) -> u128 {
        dims.iter()
            .fold(itemsize as u128, |acc, &d| acc * d as u128)
    }

    #[test]
    fn layout_matches_exact_oracle_and_rejects_short_buffers() {
        let shapes: &[&[usize]] = &[
            &[],
            &[0],
            &[7],
            &[3, 0],
            &[256, 256],
            &[4, 3, 5],
            &[1, 1, 1],
        ];
        // bool/u8, i16, f32, f64/complex64, complex128.
        for &itemsize in &[1usize, 2, 4, 8, 16] {
            for &dims in shapes {
                let required = usize::try_from(oracle_bytes(dims, itemsize)).unwrap();
                let (npy_dims, strides) = checked_view_layout(dims, itemsize, required)
                    .unwrap_or_else(|e| panic!("{dims:?} x {itemsize}: {e}"));
                assert_eq!(npy_dims.len(), dims.len());
                if let Some(&last) = strides.last() {
                    assert_eq!(last as usize, itemsize);
                }
                assert!(checked_view_layout(dims, itemsize, required + 1).is_ok());
                if required > 0 {
                    assert!(checked_view_layout(dims, itemsize, required - 1).is_err());
                }
            }
        }
    }

    #[test]
    fn layout_rejects_overflowing_dims() {
        assert!(checked_view_layout(&[usize::MAX, 2], 1, usize::MAX).is_err());
        assert!(checked_view_layout(&[usize::MAX / 8 + 1], 8, usize::MAX).is_err());
        // Fits `usize` and the backing size, but the dimension exceeds `npy_intp::MAX`.
        assert!(checked_view_layout(&[usize::MAX], 1, usize::MAX).is_err());
    }
}
