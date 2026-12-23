//! Pure-Rust C-ABI descriptors and checks for DLPack and the Arrow C Data Interface, used by the
//! Python FFI layer (`cogzilla-py`) and testable here without `libpython` linkage.

use std::ffi::c_void;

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

// ============================================================================
// Arrow C Data Interface helpers
// ============================================================================

/// Verify that a variable-width `Utf8`/`Binary` Arrow column fits in 32-bit offsets.
pub fn validate_arrow_32bit_offset_bytes(name: &str, total_bytes: usize) -> Result<(), String> {
    if total_bytes > i32::MAX as usize {
        return Err(format!(
            "column '{name}' holds {total_bytes} bytes, more than a 32-bit Arrow offset can address"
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chw_layout_and_dlpack_dtypes() {
        assert_eq!(
            compute_chw_shape_strides(3, 4, 5),
            Ok(([3, 4, 5], [20, 5, 1], 60))
        );
        let dtype = sample_type_to_dlpack_dtype(SampleType::Float32).unwrap();
        assert_eq!(
            dtype,
            DLDataType {
                code: K_DL_FLOAT,
                bits: 32,
                lanes: 1
            }
        );
        assert_eq!(validate_dlpack_dtype(dtype), Ok(4));
        assert!(validate_dlpack_dtype(DLDataType { bits: 24, ..dtype }).is_err());
    }
}
