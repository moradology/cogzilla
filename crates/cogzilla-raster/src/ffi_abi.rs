//! Pure-Rust C-ABI descriptors and validation helpers for DLPack and the Arrow C Data Interface.
//!
//! Shared between the Python FFI layer (`cogzilla-py`) and the libFuzzer harness
//! (`fuzz/fuzz_targets/ffi_arrow_dlpack.rs`) so both exercise the exact same layout,
//! dtype, stride, offset, bitmap, view, and dictionary validation logic without requiring
//! `libpython` linkage in fuzzers or leaf-crate tests.

use std::ffi::{CStr, c_char, c_void};

use crate::SampleType;

// ============================================================================
// DLPack C-ABI definitions and validation (dlpack/dlpack.h >= 1.0)
// ============================================================================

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
#[derive(Debug)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// DLPack >= 1.0 versioned managed tensor (exact C ABI per `dlpack/dlpack.h`).
#[repr(C)]
#[derive(Debug)]
pub struct DLManagedTensorVersioned {
    pub version: DLPackVersion,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    pub flags: u64,
    pub dl_tensor: DLTensor,
}

/// Map a [`SampleType`] representable in contiguous CHW planes to its DLPack [`DLDataType`].
pub fn sample_type_to_dlpack_dtype(st: SampleType) -> Option<DLDataType> {
    let (code, bits) = match st {
        SampleType::Bool => (K_DL_BOOL, 8),
        SampleType::Uint8 => (K_DL_UINT, 8),
        SampleType::Int8 => (K_DL_INT, 8),
        SampleType::Uint16 => (K_DL_UINT, 16),
        SampleType::Int16 => (K_DL_INT, 16),
        SampleType::Uint32 => (K_DL_UINT, 32),
        SampleType::Int32 => (K_DL_INT, 32),
        SampleType::Uint64 => (K_DL_UINT, 64),
        SampleType::Int64 => (K_DL_INT, 64),
        SampleType::Float16 => (K_DL_FLOAT, 16),
        SampleType::Float32 => (K_DL_FLOAT, 32),
        SampleType::Float64 => (K_DL_FLOAT, 64),
        SampleType::CFloat32 => (K_DL_COMPLEX, 64),
        SampleType::CFloat64 => (K_DL_COMPLEX, 128),
        SampleType::Uint1
        | SampleType::Uint4
        | SampleType::Uint12
        | SampleType::CInt16
        | SampleType::CInt32 => return None,
    };
    Some(DLDataType {
        code,
        bits,
        lanes: 1,
    })
}

/// Compute checked CHW `(shape, element_strides, total_elements)` for a 3D DLPack tensor.
pub fn compute_chw_shape_strides(
    c: usize,
    h: usize,
    w: usize,
) -> Result<([i64; 3], [i64; 3], usize), &'static str> {
    let hw = h.checked_mul(w).ok_or("raster dimensions overflow")?;
    let expected = c.checked_mul(hw).ok_or("raster dimensions overflow")?;
    let c_i64 = i64::try_from(c).map_err(|_| "raster bands overflow i64")?;
    let h_i64 = i64::try_from(h).map_err(|_| "raster height overflow i64")?;
    let w_i64 = i64::try_from(w).map_err(|_| "raster width overflow i64")?;
    let hw_i64 = i64::try_from(hw).map_err(|_| "raster stride overflow i64")?;
    Ok(([c_i64, h_i64, w_i64], [hw_i64, w_i64, 1], expected))
}

/// Validate a DLPack [`DLDataType`] and return its element size in bytes.
pub fn validate_dlpack_dtype(dt: DLDataType) -> Result<usize, &'static str> {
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

/// Validate a [`DLManagedTensorVersioned`] against its backing buffer byte length and compute
/// the inclusive `[min_byte, max_byte)` span touched by every element.
///
/// # Safety
/// Whenever `managed.dl_tensor.ndim` is in `1..=8`, `managed.dl_tensor.shape` must be either
/// null or point to at least `ndim` readable `i64` elements, and `managed.dl_tensor.strides`
/// must be either null or point to at least `ndim` readable `i64` elements.
pub unsafe fn validate_dlpack_tensor(
    managed: &DLManagedTensorVersioned,
    backing_len: usize,
) -> Result<(usize, usize), &'static str> {
    if managed.version.major != DLPACK_MAJOR_VERSION {
        return Err("unsupported DLPack major version");
    }
    if managed.flags & !(DLPACK_FLAG_BITMASK_READ_ONLY | DLPACK_FLAG_BITMASK_IS_COPIED) != 0 {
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

    let shape: &[i64] = if ndim == 0 {
        &[]
    } else {
        // SAFETY: The caller provides ndim readable shape entries when ndim is positive.
        unsafe { std::slice::from_raw_parts(t.shape, ndim) }
    };
    let strides: Option<&[i64]> = if ndim == 0 || t.strides.is_null() {
        None
    } else {
        // SAFETY: The caller provides ndim readable entries for non-null strides.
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
// Arrow C Data Interface format & buffer validation
// ============================================================================

/// Subset of Arrow C Data Interface format codes supported at the Cogzilla FFI boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArrowFormat {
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

impl ArrowFormat {
    /// Whether this format is a signed or unsigned integer (valid as Arrow dictionary key or integer attribute).
    #[must_use]
    pub const fn is_integer(self) -> bool {
        matches!(self, Self::Int(_) | Self::Uint(_))
    }

    /// Whether this format is a UTF-8 string type (`Utf8`, `LargeUtf8`, or `Utf8View`).
    #[must_use]
    pub const fn is_utf8(self) -> bool {
        matches!(self, Self::Utf8 | Self::LargeUtf8 | Self::Utf8View)
    }

    /// Whether this format is a WKB binary geometry type (`Binary`, `LargeBinary`, or `BinaryView`).
    #[must_use]
    pub const fn is_binary(self) -> bool {
        matches!(self, Self::Binary | Self::LargeBinary | Self::BinaryView)
    }
}

/// Parse an Arrow C Data Interface `ArrowSchema.format` C string.
pub fn parse_arrow_format(fmt: &CStr) -> Result<ArrowFormat, &'static str> {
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

/// Verify that a variable-width `Utf8`/`Binary` Arrow column fits in 32-bit offsets.
pub fn validate_arrow_32bit_offset_bytes(name: &str, total_bytes: usize) -> Result<(), String> {
    if total_bytes > i32::MAX as usize {
        return Err(format!(
            "column '{name}' holds {total_bytes} bytes, more than a 32-bit Arrow offset can address"
        ));
    }
    Ok(())
}

/// Validate an Arrow dictionary attribute's `(key_format, value_format)` pair.
pub fn validate_arrow_dictionary_formats(
    field_name: &str,
    key_format: ArrowFormat,
    value_format: ArrowFormat,
) -> Result<(), String> {
    if !key_format.is_integer() {
        return Err(format!(
            "Arrow dictionary attribute '{field_name}' has unsupported index type '{key_format:?}'"
        ));
    }
    if !value_format.is_integer() && !value_format.is_utf8() {
        return Err(format!(
            "Arrow dictionary attribute '{field_name}' has unsupported value type '{value_format:?}'"
        ));
    }
    Ok(())
}

/// Select the WKB geometry column index from `(field_name, is_binary)` schema entries:
/// prefers the last binary field named `geometry` or `wkb_geometry`, falling back to the
/// first binary field if neither name matches.
#[must_use]
pub fn select_wkb_geometry_field<'a>(
    fields: impl IntoIterator<Item = (&'a str, bool)>,
) -> Option<usize> {
    let mut geom_idx = None;
    for (idx, (name, is_binary)) in fields.into_iter().enumerate() {
        if is_binary && (matches!(name, "geometry" | "wkb_geometry") || geom_idx.is_none()) {
            geom_idx = Some(idx);
        }
    }
    geom_idx
}

/// Validate a raw Arrow C Data Interface array descriptor and its backing buffers.
///
/// Checks format string parsing, `length`/`null_count`/`offset` invariants, validity bitmap
/// byte length, fixed-width / boolean value buffer bounds, monotonic in-bounds `i32`/`i64`
/// offsets + UTF-8 validity, 16-byte `BinaryView`/`Utf8View` descriptors + prefix matching,
/// and optional dictionary index bounds (`dict_values_len = Some(n)`).
#[allow(clippy::too_many_arguments)]
pub fn validate_arrow_c_array(
    fmt_bytes: &[u8],
    length: i64,
    null_count: i64,
    offset: i64,
    validity: Option<&[u8]>,
    offsets: &[u8],
    values: &[u8],
    dict_values_len: Option<usize>,
) -> Result<usize, &'static str> {
    if fmt_bytes.is_empty() || fmt_bytes.contains(&0) {
        return Err("invalid format C string");
    }
    let mut nul_terminated = Vec::with_capacity(fmt_bytes.len() + 1);
    nul_terminated.extend_from_slice(fmt_bytes);
    nul_terminated.push(0);
    // SAFETY: `nul_terminated` has no interior NULs and ends with a single NUL byte.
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

    let is_valid = |i: usize| -> bool {
        match validity {
            None => true,
            Some(bitmap) => (bitmap[i / 8] & (1u8 << (i % 8))) != 0,
        }
    };

    if let Some(dict_len) = dict_values_len {
        if !format.is_integer() {
            return Err("dictionary keys must have an integer format");
        }
        let width = match format {
            ArrowFormat::Int(w) | ArrowFormat::Uint(w) => usize::from(w),
            _ => unreachable!(),
        };
        let needed = end_idx
            .checked_mul(width)
            .ok_or("dictionary key byte size overflow")?;
        if values.len() < needed {
            return Err("dictionary key buffer too short");
        }
        for i in off..end_idx {
            if !is_valid(i) {
                continue;
            }
            let raw = &values[i * width..(i + 1) * width];
            let key_ok = match format {
                ArrowFormat::Int(1) => {
                    i8::from_le_bytes([raw[0]]) >= 0 && (raw[0] as usize) < dict_len
                }
                ArrowFormat::Int(2) => {
                    let v = i16::from_le_bytes([raw[0], raw[1]]);
                    v >= 0 && (v as usize) < dict_len
                }
                ArrowFormat::Int(4) => {
                    let v = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                    v >= 0 && (v as usize) < dict_len
                }
                ArrowFormat::Int(8) => {
                    let v = i64::from_le_bytes([
                        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                    ]);
                    v >= 0 && usize::try_from(v).is_ok_and(|u| u < dict_len)
                }
                ArrowFormat::Uint(1) => usize::from(raw[0]) < dict_len,
                ArrowFormat::Uint(2) => {
                    usize::from(u16::from_le_bytes([raw[0], raw[1]])) < dict_len
                }
                ArrowFormat::Uint(4) => {
                    usize::try_from(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
                        .is_ok_and(|u| u < dict_len)
                }
                ArrowFormat::Uint(8) => {
                    let v = u64::from_le_bytes([
                        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                    ]);
                    usize::try_from(v).is_ok_and(|u| u < dict_len)
                }
                _ => false,
            };
            if !key_ok {
                return Err("dictionary key out of bounds");
            }
        }
        return Ok(len);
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
            let off_bytes = n_offsets
                .checked_mul(4)
                .ok_or("i32 offset bytes overflow")?;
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
            let off_bytes = n_offsets
                .checked_mul(8)
                .ok_or("i64 offset bytes overflow")?;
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
                    if v[4..8] != values[start..start + 4] {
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

/// Outcome of decoding and validating one raw fuzz input against the shared DLPack / Arrow FFI
/// boundary validators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfiFuzzOutcome {
    /// Input was too short to contain a valid header.
    TooShort,
    /// Exercised `validate_dlpack_tensor` + C-ABI deleter lifecycle.
    DlPack(Result<(usize, usize), &'static str>),
    /// Exercised `validate_arrow_c_array`.
    Arrow(Result<usize, &'static str>),
    /// Exercised `validate_arrow_dictionary_formats` + `validate_arrow_c_array` with dict keys.
    ArrowDict(Result<usize, &'static str>),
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

/// Decode a raw byte slice into a DLPack, Arrow C Data, or Arrow Dictionary FFI descriptor
/// and run the shared production validators (plus C-ABI deleter lifecycle for DLPack).
pub fn eval_ffi_fuzz_input(data: &[u8]) -> FfiFuzzOutcome {
    let Some((&tag, rest)) = data.split_first() else {
        return FfiFuzzOutcome::TooShort;
    };
    match tag % 3 {
        0 => {
            if rest.len() < 40 {
                return FfiFuzzOutcome::TooShort;
            }
            let major = u32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]]);
            let minor = u32::from_le_bytes([rest[4], rest[5], rest[6], rest[7]]);
            let flags = u64::from_le_bytes([
                rest[8], rest[9], rest[10], rest[11], rest[12], rest[13], rest[14], rest[15],
            ]);
            let device_type = i32::from_le_bytes([rest[16], rest[17], rest[18], rest[19]]);
            let device_id = i32::from_le_bytes([rest[20], rest[21], rest[22], rest[23]]);
            let ndim = i32::from(rest[24] as i8);
            let dtype_code = rest[25];
            let dtype_bits = rest[26];
            let dtype_lanes = u16::from_le_bytes([rest[27], rest[28]]);
            let byte_offset = u64::from_le_bytes([
                rest[29], rest[30], rest[31], rest[32], rest[33], rest[34], rest[35], rest[36],
            ]);
            let backing_len = usize::from(u16::from_le_bytes([rest[37], rest[38]]));
            let opts = rest[39];
            let null_data = (opts & 1) != 0;
            let has_strides = (opts & 2) != 0;

            let mut cur = &rest[40..];
            let read_i64 = |slice: &mut &[u8]| -> i64 {
                if slice.len() >= 8 {
                    let v = i64::from_le_bytes([
                        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6],
                        slice[7],
                    ]);
                    *slice = &slice[8..];
                    v
                } else {
                    0
                }
            };

            let need = if (0..=8).contains(&ndim) {
                ndim as usize
            } else {
                0
            };
            let mut shape = Vec::with_capacity(need);
            for _ in 0..need {
                shape.push(read_i64(&mut cur));
            }
            let mut strides = Vec::new();
            if has_strides {
                strides.reserve(need);
                for _ in 0..need {
                    strides.push(read_i64(&mut cur));
                }
            }

            let mut buf = vec![0u8; backing_len];
            let data_ptr = if null_data {
                std::ptr::null_mut()
            } else {
                buf.as_mut_ptr().cast::<c_void>()
            };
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
                version: DLPackVersion { major, minor },
                manager_ctx: Box::into_raw(ctx).cast::<c_void>(),
                deleter: Some(fuzz_dlpack_deleter),
                flags,
                dl_tensor: DLTensor {
                    data: data_ptr,
                    device: DLDevice {
                        device_type,
                        device_id,
                    },
                    ndim,
                    dtype: DLDataType {
                        code: dtype_code,
                        bits: dtype_bits,
                        lanes: dtype_lanes,
                    },
                    shape: shape_ptr,
                    strides: strides_ptr,
                    byte_offset,
                },
            }));

            // SAFETY: `managed` was just allocated via `Box::into_raw`, and `shape`/`strides`
            // have at least `ndim` readable elements whenever `ndim` is in `0..=8`.
            let res = unsafe { validate_dlpack_tensor(&*managed, backing_len) };
            // SAFETY: Invoke the C-ABI deleter exactly once to verify no leaks or UB.
            unsafe {
                if let Some(del) = (*managed).deleter {
                    del(managed);
                }
            }
            FfiFuzzOutcome::DlPack(res)
        }
        variant => {
            if rest.is_empty() {
                return FfiFuzzOutcome::TooShort;
            }
            let fmt_len = usize::from(rest[0]);
            let rest = &rest[1..];
            if rest.len() < fmt_len + 28 {
                return FfiFuzzOutcome::TooShort;
            }
            let fmt_bytes = &rest[..fmt_len];
            let hdr = &rest[fmt_len..];
            let length = i64::from_le_bytes([
                hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], hdr[5], hdr[6], hdr[7],
            ]);
            let null_count = i64::from_le_bytes([
                hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
            ]);
            let offset = i64::from_le_bytes([
                hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
            ]);
            let validity_len = u16::from_le_bytes([hdr[24], hdr[25]]);
            let offsets_len = usize::from(u16::from_le_bytes([hdr[26], hdr[27]]));
            let mut body = &hdr[28..];

            let dict_len = if variant == 2 {
                if body.len() < 3 {
                    return FfiFuzzOutcome::TooShort;
                }
                let dlen = usize::from(u16::from_le_bytes([body[0], body[1]]));
                let val_fmt_len = usize::from(body[2]);
                body = &body[3..];
                if body.len() < val_fmt_len {
                    return FfiFuzzOutcome::TooShort;
                }
                let val_fmt_bytes = &body[..val_fmt_len];
                body = &body[val_fmt_len..];
                if let (Ok(kf), Ok(vf)) = (
                    parse_arrow_format_bytes(fmt_bytes),
                    parse_arrow_format_bytes(val_fmt_bytes),
                ) {
                    let _ = validate_arrow_dictionary_formats("attr", kf, vf);
                }
                Some(dlen)
            } else {
                None
            };

            let validity = if validity_len == u16::MAX {
                None
            } else {
                let vlen = usize::from(validity_len).min(body.len());
                let (v, tail) = body.split_at(vlen);
                body = tail;
                Some(v)
            };
            let olen = offsets_len.min(body.len());
            let (offsets, values) = body.split_at(olen);

            let res = validate_arrow_c_array(
                fmt_bytes, length, null_count, offset, validity, offsets, values, dict_len,
            );
            if variant == 2 {
                FfiFuzzOutcome::ArrowDict(res)
            } else {
                FfiFuzzOutcome::Arrow(res)
            }
        }
    }
}

fn parse_arrow_format_bytes(fmt_bytes: &[u8]) -> Result<ArrowFormat, &'static str> {
    if fmt_bytes.is_empty() || fmt_bytes.contains(&0) {
        return Err("invalid format C string");
    }
    let mut nul_terminated = Vec::with_capacity(fmt_bytes.len() + 1);
    nul_terminated.extend_from_slice(fmt_bytes);
    nul_terminated.push(0);
    // SAFETY: `nul_terminated` has no interior NULs and ends with a single NUL byte.
    let cstr = unsafe { CStr::from_ptr(nul_terminated.as_ptr().cast::<c_char>()) };
    parse_arrow_format(cstr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlpack_valid_and_hostile_tensors() {
        let mut buf = vec![0u8; 3 * 4 * 5 * 4];
        let (mut shape, mut strides, expected) = compute_chw_shape_strides(3, 4, 5).unwrap();
        assert_eq!(expected, 60);
        let dtype = sample_type_to_dlpack_dtype(SampleType::Float32).unwrap();
        let managed = DLManagedTensorVersioned {
            version: DLPackVersion {
                major: DLPACK_MAJOR_VERSION,
                minor: DLPACK_MINOR_VERSION,
            },
            manager_ctx: std::ptr::null_mut(),
            deleter: None,
            flags: DLPACK_FLAG_BITMASK_READ_ONLY,
            dl_tensor: DLTensor {
                data: buf.as_mut_ptr().cast::<c_void>(),
                device: DLDevice {
                    device_type: K_DL_CPU,
                    device_id: 0,
                },
                ndim: 3,
                dtype,
                shape: shape.as_mut_ptr(),
                strides: strides.as_mut_ptr(),
                byte_offset: 0,
            },
        };
        // SAFETY: `shape` and `strides` have 3 readable elements matching `ndim = 3`.
        let span = unsafe { validate_dlpack_tensor(&managed, buf.len()) }.unwrap();
        assert_eq!(span, (0, buf.len()));

        // Backing buffer 1 byte too short must be rejected.
        // SAFETY: Both arrays still contain ndim entries. Only the reported byte limit changes.
        assert!(unsafe { validate_dlpack_tensor(&managed, buf.len() - 1) }.is_err());
    }

    #[test]
    fn arrow_utf8_and_dictionary_validation() {
        // ["foo", "bar"] with i32 offsets [0, 3, 6]
        let mut offsets = Vec::new();
        for o in [0i32, 3, 6] {
            offsets.extend_from_slice(&o.to_le_bytes());
        }
        assert_eq!(
            validate_arrow_c_array(b"u", 2, 0, 0, None, &offsets, b"foobar", None),
            Ok(2)
        );
        // Out-of-bounds dictionary key rejected, in-bounds accepted.
        assert_eq!(
            validate_arrow_c_array(b"c", 2, 0, 0, None, &[], &[0u8, 2u8], Some(3)),
            Ok(2)
        );
        assert!(validate_arrow_c_array(b"c", 2, 0, 0, None, &[], &[0u8, 3u8], Some(3)).is_err());
    }

    #[test]
    fn fuzz_seed_files_decode_to_intended_variants_and_validate() {
        let dlpack_seed = include_bytes!("../../../fuzz/seeds/ffi_arrow_dlpack/dlpack_valid.bin");
        assert_eq!(
            eval_ffi_fuzz_input(dlpack_seed),
            FfiFuzzOutcome::DlPack(Ok((0, 3 * 4 * 4 * 4)))
        );

        let arrow_seed = include_bytes!("../../../fuzz/seeds/ffi_arrow_dlpack/arrow_utf8.bin");
        assert_eq!(
            eval_ffi_fuzz_input(arrow_seed),
            FfiFuzzOutcome::Arrow(Ok(2))
        );

        let dict_seed = include_bytes!("../../../fuzz/seeds/ffi_arrow_dlpack/arrow_dict.bin");
        assert_eq!(
            eval_ffi_fuzz_input(dict_seed),
            FfiFuzzOutcome::ArrowDict(Ok(2))
        );

        let hostile_seed = include_bytes!("../../../fuzz/seeds/ffi_arrow_dlpack/hostile_ff.bin");
        assert!(matches!(
            eval_ffi_fuzz_input(hostile_seed),
            FfiFuzzOutcome::DlPack(Err(_))
        ));
    }
}
