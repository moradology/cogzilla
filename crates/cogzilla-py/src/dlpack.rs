use std::sync::Arc;

use cogzilla_tiler::{RasterBuffer, RasterPlanes, RasterStorage};
use dlpark::allocation::fixed::{Copied, Initialized};
use dlpark::ffi::{DLDataType, DLDevice, DLManagedTensor, DLManagedTensorVersioned, DLPackVersion};
use dlpark::metadata::{Fixed, PreparedFixed};
use dlpark::{DlpackFlags, ManagedTensorBase};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// DLPack version constants (DLPack 1.0).
pub const DLPACK_MAJOR_VERSION: u32 = 1;
pub const DLPACK_MINOR_VERSION: u32 = 0;

/// DLPack device type: CPU (`kDLCPU = 1`).
pub const K_DL_CPU: i32 = 1;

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

    if matches!(max_version, Some((major, _)) if major >= DLPACK_MAJOR_VERSION) {
        let (mut tensor, is_copied) =
            prepare_dl_tensor::<DLManagedTensorVersioned>(buf, copy == Some(true))?;
        tensor
            .set_version(DLPackVersion {
                major: DLPACK_MAJOR_VERSION,
                minor: DLPACK_MINOR_VERSION,
            })
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        if is_copied {
            // SAFETY: the context owns the newly allocated Vec exclusively and its data is writable.
            unsafe { tensor.set_flags_unchecked(DlpackFlags::IS_COPIED) };
        } else {
            tensor
                .set_flags(DlpackFlags::READ_ONLY)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
        }
        // SAFETY: dlpark owns the explicit CHW metadata and the context retains the backing
        // allocation, whose length covers the shape. The flags describe its mutability.
        let managed = unsafe { tensor.finish() };
        Ok(managed.into_pyobject(py)?.unbind())
    } else {
        let (tensor, _) = prepare_dl_tensor::<DLManagedTensor>(buf, true)?;
        // SAFETY: dlpark owns the explicit CHW metadata and the context owns a writable copy
        // whose length covers the shape.
        let managed = unsafe { tensor.finish() };
        Ok(managed.into_pyobject(py)?.unbind())
    }
}

fn prepare_dl_tensor<M: ManagedTensorBase>(
    buf: Arc<RasterBuffer>,
    force_copy: bool,
) -> PyResult<(Initialized<M, 3>, bool)> {
    let c = buf.bands();
    let h = buf.height();
    let w = buf.width();
    let overflow = || PyValueError::new_err("raster dimensions overflow");
    let band_stride = h.checked_mul(w).ok_or_else(overflow)?;
    let expected = c.checked_mul(band_stride).ok_or_else(overflow)?;
    let metadata = Fixed::new([c, h, w], [band_stride, w, 1])
        .prepare_as::<M>()
        .map_err(|err| PyValueError::new_err(err.to_string()))?;

    let (mut tensor, is_copied) = match &buf.storage {
        RasterStorage::ContiguousChw { data, .. } => {
            let len = data.len();
            if len < expected {
                return Err(PyValueError::new_err(format!(
                    "contiguous buffer too small: {len} < {expected}"
                )));
            }

            macro_rules! initialize_plane {
                ($values:expr, $dtype:expr) => {{
                    let values = $values;
                    if force_copy {
                        initialize_copy(metadata, values.to_vec(), $dtype)
                    } else {
                        let data = values.as_ptr().cast_mut().cast();
                        let mut tensor = metadata.initialize(buf);
                        tensor.set_data(data).set_dtype($dtype);
                        tensor
                    }
                }};
            }

            let tensor = match data {
                RasterPlanes::Bool(v) => initialize_plane!(v, DLDataType::BOOL),
                RasterPlanes::U8(v) => initialize_plane!(v, DLDataType::U8),
                RasterPlanes::I8(v) => initialize_plane!(v, DLDataType::I8),
                RasterPlanes::U16(v) => initialize_plane!(v, DLDataType::U16),
                RasterPlanes::I16(v) => initialize_plane!(v, DLDataType::I16),
                RasterPlanes::U32(v) => initialize_plane!(v, DLDataType::U32),
                RasterPlanes::I32(v) => initialize_plane!(v, DLDataType::I32),
                RasterPlanes::U64(v) => initialize_plane!(v, DLDataType::U64),
                RasterPlanes::I64(v) => initialize_plane!(v, DLDataType::I64),
                RasterPlanes::F16(v) => initialize_plane!(v, DLDataType::F16),
                RasterPlanes::F32(s) => initialize_plane!(s.as_slice(), DLDataType::F32),
                RasterPlanes::F64(v) => initialize_plane!(v, DLDataType::F64),
                RasterPlanes::ComplexF32(v) => initialize_plane!(v, DLDataType::C64),
                RasterPlanes::ComplexF64(v) => initialize_plane!(v, DLDataType::C128),
            };
            (tensor, force_copy)
        }
        RasterStorage::Heterogeneous(_) => {
            let mut flat = Vec::with_capacity(expected);
            for band in 0..c {
                let plane = buf
                    .band_to_f32(band)
                    .ok_or_else(|| PyValueError::new_err(format!("missing band {band}")))?;
                flat.extend_from_slice(&plane);
            }
            if flat.len() < expected {
                return Err(PyValueError::new_err(format!(
                    "heterogeneous buffer too small: {} < {expected}",
                    flat.len()
                )));
            }
            (initialize_copy(metadata, flat, DLDataType::F32), true)
        }
    };
    tensor.set_device(DLDevice::CPU);
    Ok((tensor, is_copied))
}

fn initialize_copy<M: ManagedTensorBase, T: Send + 'static>(
    metadata: PreparedFixed<M, 3, Copied, Copied>,
    mut values: Vec<T>,
    dtype: DLDataType,
) -> Initialized<M, 3> {
    let data = values.as_mut_ptr().cast();
    let mut tensor = metadata.initialize(Box::new(values));
    tensor.set_data(data).set_dtype(dtype);
    tensor
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_tiler::{Affine2D, BandMeta, CrsModel, GeoBox, RasterMask};
    use dlpark::python::{ImportedDlpack, from_dlpack};

    fn make_u16_buf(val: u16) -> (Arc<RasterBuffer>, *const u16) {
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
        let expected_ptr = data.as_ptr();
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
        Python::initialize();
        Python::attach(|py| {
            let (buf, expected_ptr) = make_u16_buf(10);
            assert_eq!(Arc::strong_count(&buf), 1);

            for (max_version, copy, flags, zero_copy) in [
                (Some((1, 0)), Some(false), DlpackFlags::READ_ONLY, true),
                (Some((1, 0)), Some(true), DlpackFlags::IS_COPIED, false),
                (None, None, DlpackFlags::empty(), false),
            ] {
                let capsule =
                    raster_buffer_to_dlpack(py, Arc::clone(&buf), max_version, None, copy)
                        .unwrap()
                        .into_bound(py);
                assert_eq!(Arc::strong_count(&buf), 1 + usize::from(zero_copy));

                let imported = from_dlpack(capsule.as_borrowed(), None, None).unwrap();
                drop(capsule);
                let version = match &imported {
                    ImportedDlpack::Versioned(tensor) => {
                        let version = tensor.version();
                        Some((version.major, version.minor))
                    }
                    ImportedDlpack::Legacy(_) => None,
                };
                assert_eq!(version, max_version);
                assert_eq!(imported.flags(), flags);
                let tensor = imported.validate().unwrap();
                assert_eq!(tensor.device(), DLDevice::CPU);
                assert_eq!(tensor.dtype(), DLDataType::U16);
                assert_eq!(tensor.ndim(), 3);
                assert_eq!(tensor.shape(), &[2, 3, 4]);
                assert_eq!(tensor.strides(), Some([12, 4, 1].as_slice()));
                assert_eq!(tensor.data_ptr().cast::<u16>() == expected_ptr, zero_copy);
                assert_eq!(Arc::strong_count(&buf), 1 + usize::from(zero_copy));

                drop(imported);
                assert_eq!(Arc::strong_count(&buf), 1);
            }
        });
    }
}
