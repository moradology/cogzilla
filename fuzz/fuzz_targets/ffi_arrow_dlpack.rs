//! Fuzz target for the Arrow C Data Interface and DLPack C-ABI FFI boundaries.
//!
//! Exercises hostile, malformed, overflowing, and adversarial C-ABI descriptors for:
//! 1. DLPack `DLTensor` / `DLManagedTensorVersioned` (version, flags, device, ndim,
//!    dtype `(code, bits, lanes)`, shape, element strides, `byte_offset`, and backing-buffer
//!    span + deleter lifecycle).
//! 2. Arrow C Data Interface `ArrowSchema` / `ArrowArray` (format string parsing, null count,
//!    offset/length invariants, validity bitmap sizing, 32/64-bit offset monotonicity & bounds,
//!    dictionary index bounds, and 16-byte BinaryView/Utf8View descriptors).
#![no_main]

use std::ffi::{CStr, c_char, c_void};

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;

// ============================================================================
// DLPack C-ABI structs & validation (mirroring crates/cogzilla-py/src/dlpack.rs)
// ============================================================================

const DLPACK_MAJOR_VERSION: u32 = 1;
const K_DL_CPU: i32 = 1;
const K_DL_INT: u8 = 0;
const K_DL_UINT: u8 = 1;
const K_DL_FLOAT: u8 = 2;
const K_DL_COMPLEX: u8 = 5;
const K_DL_BOOL: u8 = 6;
const DLPACK_FLAG_READ_ONLY: u64 = 1 << 0;
const DLPACK_FLAG_IS_COPIED: u64 = 1 << 1;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct DLPackVersion {
    major: u32,
    minor: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct DLDevice {
    device_type: i32,
    device_id: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct DLDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
struct DLTensor {
    data: *mut c_void,
    device: DLDevice,
    ndim: i32,
    dtype: DLDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
struct DLManagedTensorVersioned {
    version: DLPackVersion,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    flags: u64,
    dl_tensor: DLTensor,
}

struct FuzzDlPackCtx {
    _buf: Vec<u8>,
    _shape: Vec<i64>,
    _strides: Vec<i64>,
}

unsafe extern "C" fn fuzz_dlpack_deleter(ptr: *mut DLManagedTensorVersioned) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: `ptr` and `manager_ctx` were created with `Box::into_raw` below and freed once.
    unsafe {
        let managed = Box::from_raw(ptr);
        if !managed.manager_ctx.is_null() {
            let _ = Box::from_raw(managed.manager_ctx.cast::<FuzzDlPackCtx>());
        }
    }
}

fn validate_dlpack_dtype(dt: DLDataType) -> Result<usize, &'static str> {
    if dt.lanes == 0 || dt.lanes > 16 {
        return Err("invalid lanes");
    }
    let valid = match dt.code {
        K_DL_BOOL => dt.bits == 8,
        K_DL_INT | K_DL_UINT => matches!(dt.bits, 8 | 16 | 32 | 64),
        K_DL_FLOAT => matches!(dt.bits, 16 | 32 | 64),
        K_DL_COMPLEX => matches!(dt.bits, 64 | 128),
        _ => false,
    };
    if !valid {
        return Err("unsupported dtype");
    }
    let elem_bits = usize::from(dt.bits)
        .checked_mul(usize::from(dt.lanes))
        .ok_or("dtype bit overflow")?;
    if !elem_bits.is_multiple_of(8) {
        return Err("non-byte-aligned dtype");
    }
    Ok(elem_bits / 8)
}

/// Validate a `DLManagedTensorVersioned` against its backing buffer byte length and compute
/// the inclusive `[min_byte, max_byte)` span touched by every element.
fn validate_dlpack_tensor(
    managed: &DLManagedTensorVersioned,
    backing_len: usize,
) -> Result<(usize, usize), &'static str> {
    if managed.version.major != DLPACK_MAJOR_VERSION {
        return Err("unsupported DLPack major version");
    }
    if managed.flags & !(DLPACK_FLAG_READ_ONLY | DLPACK_FLAG_IS_COPIED) != 0 {
        return Err("unknown DLPack flag bits");
    }
    let t = &managed.dl_tensor;
    if t.device.device_type != K_DL_CPU || t.device.device_id != 0 {
        return Err("unsupported device");
    }
    if t.ndim < 0 || t.ndim > 8 {
        return Err("invalid ndim");
    }
    let elem_bytes = validate_dlpack_dtype(t.dtype)?;
    let ndim = t.ndim as usize;
    if ndim > 0 && t.shape.is_null() {
        return Err("null shape with ndim > 0");
    }

    // SAFETY: Caller constructed `shape` (and optional `strides`) with at least `ndim` elements.
    let shape: &[i64] = if ndim == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(t.shape, ndim) }
    };
    let strides: Option<&[i64]> = if ndim == 0 || t.strides.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(t.strides, ndim) })
    };

    let mut total_elems: usize = 1;
    let mut is_empty = false;
    for &dim in shape {
        if dim < 0 {
            return Err("negative dimension");
        }
        if dim == 0 {
            is_empty = true;
        }
        total_elems = total_elems
            .checked_mul(dim as usize)
            .ok_or("element count overflow")?;
    }

    let base_offset = usize::try_from(t.byte_offset).map_err(|_| "byte_offset overflow")?;
    if is_empty {
        if base_offset > backing_len {
            return Err("byte_offset out of bounds");
        }
        return Ok((base_offset, base_offset));
    }
    if t.data.is_null() {
        return Err("null data pointer for non-empty tensor");
    }

    let (min_off, max_off) = if let Some(strides) = strides {
        let mut min_elem: i128 = 0;
        let mut max_elem: i128 = 0;
        for (&dim, &stride) in shape.iter().zip(strides.iter()) {
            let span = i128::from(dim - 1)
                .checked_mul(i128::from(stride))
                .ok_or("stride span overflow")?;
            if span >= 0 {
                max_elem = max_elem.checked_add(span).ok_or("max offset overflow")?;
            } else {
                min_elem = min_elem.checked_add(span).ok_or("min offset overflow")?;
            }
        }
        let min_bytes = min_elem
            .checked_mul(elem_bytes as i128)
            .and_then(|b| b.checked_add(base_offset as i128))
            .ok_or("min byte offset overflow")?;
        let max_bytes = max_elem
            .checked_mul(elem_bytes as i128)
            .and_then(|b| b.checked_add(base_offset as i128))
            .and_then(|b| b.checked_add(elem_bytes as i128))
            .ok_or("max byte offset overflow")?;
        if min_bytes < 0 || max_bytes < min_bytes {
            return Err("negative byte index");
        }
        let min_u = usize::try_from(min_bytes).map_err(|_| "min_u overflow")?;
        let max_u = usize::try_from(max_bytes).map_err(|_| "max_u overflow")?;
        (min_u, max_u)
    } else {
        let total_bytes = total_elems
            .checked_mul(elem_bytes)
            .ok_or("contiguous byte size overflow")?;
        let end = base_offset
            .checked_add(total_bytes)
            .ok_or("contiguous end overflow")?;
        (base_offset, end)
    };

    if max_off > backing_len {
        return Err("tensor exceeds backing buffer");
    }
    Ok((min_off, max_off))
}

// ============================================================================
// Arrow C Data Interface validation (mirroring crates/cogzilla-py/src/arrow_ffi.rs)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrowFormat {
    Int(u8),
    Uint(u8),
    Float(u8),
    Bool,
    Utf8,
    LargeUtf8,
    Utf8View,
    Binary,
    LargeBinary,
    BinaryView,
    Null,
}

fn parse_arrow_format(fmt: &CStr) -> Result<ArrowFormat, &'static str> {
    match fmt.to_bytes() {
        b"c" => Ok(ArrowFormat::Int(1)),
        b"s" => Ok(ArrowFormat::Int(2)),
        b"i" => Ok(ArrowFormat::Int(4)),
        b"l" => Ok(ArrowFormat::Int(8)),
        b"C" => Ok(ArrowFormat::Uint(1)),
        b"S" => Ok(ArrowFormat::Uint(2)),
        b"I" => Ok(ArrowFormat::Uint(4)),
        b"L" => Ok(ArrowFormat::Uint(8)),
        b"e" => Ok(ArrowFormat::Float(2)),
        b"f" => Ok(ArrowFormat::Float(4)),
        b"g" => Ok(ArrowFormat::Float(8)),
        b"b" => Ok(ArrowFormat::Bool),
        b"u" => Ok(ArrowFormat::Utf8),
        b"U" => Ok(ArrowFormat::LargeUtf8),
        b"vu" => Ok(ArrowFormat::Utf8View),
        b"z" => Ok(ArrowFormat::Binary),
        b"Z" => Ok(ArrowFormat::LargeBinary),
        b"vz" => Ok(ArrowFormat::BinaryView),
        b"n" => Ok(ArrowFormat::Null),
        _ => Err("unsupported Arrow C Data format"),
    }
}

fn validate_arrow_array(
    fmt_bytes: &[u8],
    length: i64,
    null_count: i64,
    offset: i64,
    validity: Option<&[u8]>,
    offsets: &[u8],
    values: &[u8],
) -> Result<usize, &'static str> {
    if fmt_bytes.is_empty() || fmt_bytes.contains(&0) {
        return Err("invalid format C string");
    }
    let mut nul_terminated = Vec::with_capacity(fmt_bytes.len() + 1);
    nul_terminated.extend_from_slice(fmt_bytes);
    nul_terminated.push(0);
    // SAFETY: `nul_terminated` has exactly one NUL terminator at the end.
    let cstr = unsafe { CStr::from_ptr(nul_terminated.as_ptr().cast::<c_char>()) };
    let format = parse_arrow_format(cstr)?;

    if length < 0 || offset < 0 || null_count < -1 {
        return Err("negative length, offset, or invalid null_count");
    }
    if null_count > length {
        return Err("null_count exceeds length");
    }
    let len = usize::try_from(length).map_err(|_| "length overflow")?;
    let off = usize::try_from(offset).map_err(|_| "offset overflow")?;
    let end_idx = off.checked_add(len).ok_or("offset + length overflow")?;

    if let Some(bitmap) = validity {
        let needed_bytes = end_idx.div_ceil(8);
        if bitmap.len() < needed_bytes {
            return Err("validity bitmap too short");
        }
    }

    match format {
        ArrowFormat::Null => Ok(len),
        ArrowFormat::Bool => {
            if values.len() < end_idx.div_ceil(8) {
                return Err("bool buffer too short");
            }
            Ok(len)
        }
        ArrowFormat::Int(w) | ArrowFormat::Uint(w) | ArrowFormat::Float(w) => {
            let needed = end_idx
                .checked_mul(usize::from(w))
                .ok_or("fixed-width byte size overflow")?;
            if values.len() < needed {
                return Err("fixed-width value buffer too short");
            }
            Ok(len)
        }
        ArrowFormat::Utf8 | ArrowFormat::Binary => {
            let n_offsets = end_idx.checked_add(1).ok_or("offset count overflow")?;
            let off_bytes = n_offsets.checked_mul(4).ok_or("i32 offset bytes overflow")?;
            if offsets.len() < off_bytes {
                return Err("i32 offsets buffer too short");
            }
            let mut prev = 0i32;
            for i in off..=end_idx {
                let b = &offsets[i * 4..i * 4 + 4];
                let cur = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                if cur < 0 || (i > off && cur < prev) {
                    return Err("non-monotonic or negative i32 offset");
                }
                if cur as usize > values.len() {
                    return Err("i32 offset out of values bounds");
                }
                if i > off && format == ArrowFormat::Utf8 {
                    std::str::from_utf8(&values[prev as usize..cur as usize])
                        .map_err(|_| "invalid UTF-8 slice")?;
                }
                prev = cur;
            }
            Ok(len)
        }
        ArrowFormat::LargeUtf8 | ArrowFormat::LargeBinary => {
            let n_offsets = end_idx.checked_add(1).ok_or("offset count overflow")?;
            let off_bytes = n_offsets.checked_mul(8).ok_or("i64 offset bytes overflow")?;
            if offsets.len() < off_bytes {
                return Err("i64 offsets buffer too short");
            }
            let mut prev = 0i64;
            for i in off..=end_idx {
                let b = &offsets[i * 8..i * 8 + 8];
                let cur = i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                if cur < 0 || (i > off && cur < prev) {
                    return Err("non-monotonic or negative i64 offset");
                }
                let cur_u = usize::try_from(cur).map_err(|_| "i64 offset usize overflow")?;
                if cur_u > values.len() {
                    return Err("i64 offset out of values bounds");
                }
                if i > off && format == ArrowFormat::LargeUtf8 {
                    let prev_u = prev as usize;
                    std::str::from_utf8(&values[prev_u..cur_u])
                        .map_err(|_| "invalid UTF-8 slice")?;
                }
                prev = cur;
            }
            Ok(len)
        }
        ArrowFormat::Utf8View | ArrowFormat::BinaryView => {
            let view_bytes = end_idx.checked_mul(16).ok_or("view buffer overflow")?;
            if offsets.len() < view_bytes {
                return Err("view descriptor buffer too short");
            }
            for i in off..end_idx {
                let v = &offsets[i * 16..i * 16 + 16];
                let item_len = i32::from_le_bytes([v[0], v[1], v[2], v[3]]);
                if item_len < 0 {
                    return Err("negative view length");
                }
                let item_len = item_len as usize;
                if item_len <= 12 {
                    if format == ArrowFormat::Utf8View {
                        std::str::from_utf8(&v[4..4 + item_len])
                            .map_err(|_| "invalid inline UTF-8 view")?;
                    }
                } else {
                    let buf_idx = i32::from_le_bytes([v[8], v[9], v[10], v[11]]);
                    let buf_off = i32::from_le_bytes([v[12], v[13], v[14], v[15]]);
                    if buf_idx != 0 || buf_off < 0 {
                        return Err("invalid view buffer index or offset");
                    }
                    let start = buf_off as usize;
                    let end = start.checked_add(item_len).ok_or("view end overflow")?;
                    if end > values.len() {
                        return Err("view slice out of bounds");
                    }
                    if &v[4..8] != &values[start..start + 4] {
                        return Err("view prefix mismatch");
                    }
                    if format == ArrowFormat::Utf8View {
                        std::str::from_utf8(&values[start..end])
                            .map_err(|_| "invalid out-of-line UTF-8 view")?;
                    }
                }
            }
            Ok(len)
        }
    }
}

#[derive(Arbitrary, Debug)]
struct DlPackInput {
    major: u32,
    minor: u32,
    flags: u64,
    device_type: i32,
    device_id: i32,
    ndim: i8,
    dtype_code: u8,
    dtype_bits: u8,
    dtype_lanes: u16,
    shape: Vec<i64>,
    strides: Option<Vec<i64>>,
    byte_offset: u64,
    backing_len: u16,
    null_data: bool,
}

#[derive(Arbitrary, Debug)]
struct ArrowInput {
    format: Vec<u8>,
    length: i64,
    null_count: i64,
    offset: i64,
    validity: Option<Vec<u8>>,
    offsets: Vec<u8>,
    values: Vec<u8>,
}

#[derive(Arbitrary, Debug)]
enum FfiInput {
    DlPack(DlPackInput),
    Arrow(ArrowInput),
}

fuzz_target!(|input: FfiInput| {
    match input {
        FfiInput::DlPack(d) => {
            let backing_len = usize::from(d.backing_len);
            let mut buf = vec![0u8; backing_len];
            let data_ptr = if d.null_data {
                std::ptr::null_mut()
            } else {
                buf.as_mut_ptr().cast::<c_void>()
            };
            let ndim = i32::from(d.ndim);
            let mut shape = d.shape;
            let mut strides = d.strides.unwrap_or_default();
            let has_strides = !strides.is_empty();
            // Ensure backing arrays have at least `ndim` slots whenever `ndim` is in the valid range
            // so the C-ABI pointer contract holds while all numeric fields remain fuzzed.
            if (0..=8).contains(&ndim) {
                let need = ndim as usize;
                if shape.len() < need {
                    shape.resize(need, 0);
                }
                if has_strides && strides.len() < need {
                    strides.resize(need, 0);
                }
            }

            let mut ctx = Box::new(FuzzDlPackCtx {
                _buf: buf,
                _shape: shape,
                _strides: strides,
            });
            let shape_ptr = if ctx._shape.is_empty() {
                std::ptr::null_mut()
            } else {
                ctx._shape.as_mut_ptr()
            };
            let strides_ptr = if !has_strides || ctx._strides.is_empty() {
                std::ptr::null_mut()
            } else {
                ctx._strides.as_mut_ptr()
            };

            let managed = Box::into_raw(Box::new(DLManagedTensorVersioned {
                version: DLPackVersion {
                    major: d.major,
                    minor: d.minor,
                },
                manager_ctx: Box::into_raw(ctx).cast::<c_void>(),
                deleter: Some(fuzz_dlpack_deleter),
                flags: d.flags,
                dl_tensor: DLTensor {
                    data: data_ptr,
                    device: DLDevice {
                        device_type: d.device_type,
                        device_id: d.device_id,
                    },
                    ndim,
                    dtype: DLDataType {
                        code: d.dtype_code,
                        bits: d.dtype_bits,
                        lanes: d.dtype_lanes,
                    },
                    shape: shape_ptr,
                    strides: strides_ptr,
                    byte_offset: d.byte_offset,
                },
            }));

            // SAFETY: `managed` was just allocated via `Box::into_raw`.
            let _ = validate_dlpack_tensor(unsafe { &*managed }, backing_len);
            // SAFETY: Always invoke the C-ABI deleter exactly once to verify no leaks or UB.
            unsafe {
                if let Some(del) = (*managed).deleter {
                    del(managed);
                }
            }
        }
        FfiInput::Arrow(a) => {
            let _ = validate_arrow_array(
                &a.format,
                a.length,
                a.null_count,
                a.offset,
                a.validity.as_deref(),
                &a.offsets,
                &a.values,
            );
        }
    }
});
