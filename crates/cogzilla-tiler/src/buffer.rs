//! Contiguous `(C, H, W)` typed raster cube (`RasterBuffer`) aligned to a [`GeoBox`].

use std::borrow::Cow;

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_codec::AlignedF32Slab;
use cogzilla_raster::SampleType;
use cogzilla_tms::GeoBox;

use crate::error::TilerError;

/// Validated `(C, H, W)` raster cube dimensions with checked byte-length arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChwShape {
    pub bands: usize,
    pub height: usize,
    pub width: usize,
}

impl ChwShape {
    pub(crate) const fn new(bands: usize, height: usize, width: usize) -> Self {
        Self {
            bands,
            height,
            width,
        }
    }

    pub(crate) fn pixels(self) -> Option<usize> {
        self.height.checked_mul(self.width)
    }

    pub(crate) fn samples(self) -> Option<usize> {
        self.bands.checked_mul(self.pixels()?)
    }

    pub(crate) fn byte_len(self, scalar_bytes: usize) -> Option<usize> {
        self.samples()?.checked_mul(scalar_bytes)
    }

    pub(crate) fn validate_byte_len(
        self,
        scalar_bytes: usize,
        actual_bytes: usize,
    ) -> Result<usize, TilerError> {
        let expected = self.byte_len(scalar_bytes).ok_or_else(|| {
            TilerError::BadRequest(format!(
                "CHW raster byte length overflow ({}x{}x{} x {scalar_bytes}B)",
                self.bands, self.height, self.width
            ))
        })?;
        if actual_bytes != expected {
            return Err(TilerError::BadRequest(format!(
                "CHW raster byte length mismatch: expected {expected} bytes ({}x{}x{} x {scalar_bytes}B), got {actual_bytes}",
                self.bands, self.height, self.width
            )));
        }
        Ok(expected)
    }
}

/// Raw little-endian `(C, H, W)` buffer whose byte length has been validated against its
/// [`ChwShape`] and `scalar_bytes`.
#[derive(Debug, Clone)]
pub(crate) struct RawChw {
    pub shape: ChwShape,
    pub scalar_bytes: usize,
    pub bytes: Bytes,
}

impl RawChw {
    pub(crate) fn new(
        shape: ChwShape,
        scalar_bytes: usize,
        bytes: Bytes,
    ) -> Result<Self, TilerError> {
        shape.validate_byte_len(scalar_bytes, bytes.len())?;
        Ok(Self {
            shape,
            scalar_bytes,
            bytes,
        })
    }

    pub(crate) fn from_f32_bytes(shape: ChwShape, bytes: Bytes) -> Result<Self, TilerError> {
        Self::new(shape, 4, bytes)
    }

    pub(crate) fn widen_f32_to_f64(&self) -> Result<Self, TilerError> {
        if self.scalar_bytes != 4 {
            return Err(TilerError::BadRequest(format!(
                "cannot widen {}-byte RawChw as f32",
                self.scalar_bytes
            )));
        }
        let out_bytes = self
            .shape
            .byte_len(8)
            .ok_or_else(|| TilerError::BadRequest("CHW f64 raster byte length overflow".into()))?;
        let mut out = BytesMut::with_capacity(out_bytes);
        for &chunk in self.bytes.as_chunks::<4>().0 {
            out.put_slice(&f64::from(f32::from_le_bytes(chunk)).to_le_bytes());
        }
        Self::new(self.shape, 8, out.freeze())
    }

    /// Widen validated `f32` CHW bytes directly into a NumPy v1.0 `<f8` `.npy` payload,
    /// preserving optional continuous `0.0..=255.0` alpha mask values when `return_mask` is `true`.
    pub(crate) fn encode_npy_f64_with_alpha_mask(
        &self,
        alpha_mask: Option<&[f32]>,
        return_mask: bool,
    ) -> Result<Bytes, TilerError> {
        if self.scalar_bytes != 4 {
            return Err(TilerError::BadRequest(format!(
                "cannot encode {}-byte RawChw as widened f64 NPY",
                self.scalar_bytes
            )));
        }
        let bands = self.shape.bands;
        let height = self.shape.height;
        let width = self.shape.width;
        let n_px = self
            .shape
            .pixels()
            .ok_or_else(|| TilerError::BadRequest("CHW raster pixel count overflow".into()))?;
        let data_bytes = self
            .shape
            .byte_len(8)
            .ok_or_else(|| TilerError::BadRequest("CHW f64 raster byte length overflow".into()))?;
        let planes = bands + usize::from(return_mask);
        let mask_bytes = if return_mask {
            n_px.checked_mul(8)
                .ok_or_else(|| TilerError::BadRequest("CHW f64 mask byte length overflow".into()))?
        } else {
            0
        };
        let hdr = cogzilla_kernel::encode_npy_header("<f8", &[planes, height, width]);
        let total_bytes = hdr
            .len()
            .checked_add(data_bytes)
            .and_then(|n| n.checked_add(mask_bytes))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| {
                TilerError::BadRequest("CHW f64 NPY allocation exceeds addressable memory".into())
            })?;
        let mut out = BytesMut::with_capacity(total_bytes);
        out.put_slice(&hdr);
        for &chunk in self.bytes.as_chunks::<4>().0 {
            out.put_slice(&f64::from(f32::from_le_bytes(chunk)).to_le_bytes());
        }
        if return_mask {
            let plane_bytes = n_px * 4;
            let valid_le = 255.0f64.to_le_bytes();
            let zero_le = 0.0f64.to_le_bytes();
            for px in 0..n_px {
                let px_off = px * 4;
                let mut any_valid = false;
                for b in 0..bands {
                    let off = b * plane_bytes + px_off;
                    let v = f32::from_le_bytes([
                        self.bytes[off],
                        self.bytes[off + 1],
                        self.bytes[off + 2],
                        self.bytes[off + 3],
                    ]);
                    if v.is_finite() {
                        any_valid = true;
                        break;
                    }
                }
                if !any_valid {
                    out.put_slice(&zero_le);
                } else if let Some(alpha) = alpha_mask {
                    let a = alpha.get(px).copied().unwrap_or(0.0);
                    let clamped = if a.is_finite() && a > 0.0 {
                        a.clamp(0.0, 255.0)
                    } else {
                        0.0
                    };
                    out.put_slice(&f64::from(clamped).to_le_bytes());
                } else {
                    out.put_slice(&valid_le);
                }
            }
        }
        Ok(out.freeze())
    }

    pub(crate) fn into_bytes(self) -> Bytes {
        self.bytes
    }
}

/// Single contiguous `(C, H, W)` typed allocation for homogeneous multi-band reads,
/// guaranteeing zero-copy handoff to `cogzilla-py` (`PyArray3`, `__dlpack__`; #859)
/// and SafeTensors (#858).
#[derive(Clone)]
pub enum RasterPlanes {
    Bool(Vec<u8>),
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F16(Vec<half::f16>),
    F32(AlignedF32Slab),
    F64(Vec<f64>),
    /// Interleaved `(re, im)` `complex64` contiguous `(C, H, W)` slab for zero-copy `numpy.complex64` / DLPack (#859).
    ComplexF32(Vec<[f32; 2]>),
    /// Interleaved `(re, im)` `complex128` contiguous `(C, H, W)` slab for zero-copy `numpy.complex128` (#859).
    ComplexF64(Vec<[f64; 2]>),
}

impl RasterPlanes {
    pub fn sample_type(&self) -> SampleType {
        match self {
            Self::Bool(_) => SampleType::Bool,
            Self::U8(_) => SampleType::Uint8,
            Self::I8(_) => SampleType::Int8,
            Self::U16(_) => SampleType::Uint16,
            Self::I16(_) => SampleType::Int16,
            Self::U32(_) => SampleType::Uint32,
            Self::I32(_) => SampleType::Int32,
            Self::U64(_) => SampleType::Uint64,
            Self::I64(_) => SampleType::Int64,
            Self::F16(_) => SampleType::Float16,
            Self::F32(_) => SampleType::Float32,
            Self::F64(_) => SampleType::Float64,
            Self::ComplexF32(_) => SampleType::CFloat32,
            Self::ComplexF64(_) => SampleType::CFloat64,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Bool(v) | Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::F16(v) => v.len(),
            Self::F32(s) => s.len(),
            Self::F64(v) => v.len(),
            Self::ComplexF32(v) => v.len(),
            Self::ComplexF64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// View the contiguous native-endian byte representation of all stored samples.
    pub fn as_raw_bytes(&self) -> &[u8] {
        use cogzilla_raster::slab::pod_slice_as_bytes;
        use half::slice::HalfFloatSliceExt;
        match self {
            Self::Bool(v) | Self::U8(v) => v.as_slice(),
            Self::I8(v) => pod_slice_as_bytes(v),
            Self::U16(v) => pod_slice_as_bytes(v),
            Self::I16(v) => pod_slice_as_bytes(v),
            Self::U32(v) => pod_slice_as_bytes(v),
            Self::I32(v) => pod_slice_as_bytes(v),
            Self::U64(v) => pod_slice_as_bytes(v),
            Self::I64(v) => pod_slice_as_bytes(v),
            Self::F16(v) => pod_slice_as_bytes(v.reinterpret_cast()),
            Self::F32(s) => pod_slice_as_bytes(s.as_slice()),
            Self::F64(v) => pod_slice_as_bytes(v),
            Self::ComplexF32(v) => pod_slice_as_bytes(v),
            Self::ComplexF64(v) => pod_slice_as_bytes(v),
        }
    }

    /// View the mutable contiguous native-endian byte representation of all stored samples.
    pub fn as_mut_raw_bytes(&mut self) -> &mut [u8] {
        use cogzilla_raster::slab::pod_slice_as_bytes_mut;
        use half::slice::HalfFloatSliceExt;
        match self {
            Self::Bool(v) | Self::U8(v) => v.as_mut_slice(),
            Self::I8(v) => pod_slice_as_bytes_mut(v),
            Self::U16(v) => pod_slice_as_bytes_mut(v),
            Self::I16(v) => pod_slice_as_bytes_mut(v),
            Self::U32(v) => pod_slice_as_bytes_mut(v),
            Self::I32(v) => pod_slice_as_bytes_mut(v),
            Self::U64(v) => pod_slice_as_bytes_mut(v),
            Self::I64(v) => pod_slice_as_bytes_mut(v),
            Self::F16(v) => pod_slice_as_bytes_mut(v.reinterpret_cast_mut()),
            Self::F32(s) => pod_slice_as_bytes_mut(s.as_mut_slice()),
            Self::F64(v) => pod_slice_as_bytes_mut(v),
            Self::ComplexF32(v) => pod_slice_as_bytes_mut(v),
            Self::ComplexF64(v) => pod_slice_as_bytes_mut(v),
        }
    }

    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            Self::F32(s) => Some(s.as_slice()),
            _ => None,
        }
    }

    pub fn as_f64_slice(&self) -> Option<&[f64]> {
        match self {
            Self::F64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_u8_slice(&self) -> Option<&[u8]> {
        match self {
            Self::Bool(v) | Self::U8(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_i8_slice(&self) -> Option<&[i8]> {
        match self {
            Self::I8(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_u16_slice(&self) -> Option<&[u16]> {
        match self {
            Self::U16(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_i16_slice(&self) -> Option<&[i16]> {
        match self {
            Self::I16(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_u32_slice(&self) -> Option<&[u32]> {
        match self {
            Self::U32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_i32_slice(&self) -> Option<&[i32]> {
        match self {
            Self::I32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_u64_slice(&self) -> Option<&[u64]> {
        match self {
            Self::U64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_i64_slice(&self) -> Option<&[i64]> {
        match self {
            Self::I64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_f16_slice(&self) -> Option<&[half::f16]> {
        match self {
            Self::F16(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_complex_f32_slice(&self) -> Option<&[[f32; 2]]> {
        match self {
            Self::ComplexF32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_complex_f64_slice(&self) -> Option<&[[f64; 2]]> {
        match self {
            Self::ComplexF64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Zero-copy borrowed typed view of band `band` across all stored sample types.
    pub fn band_slice(&self, band: usize, pixels: usize) -> Option<BandSlice<'_>> {
        let start = band.checked_mul(pixels)?;
        let end = start.checked_add(pixels)?;
        if end > self.len() {
            return None;
        }
        Some(match self {
            Self::Bool(v) => BandSlice::Bool(&v[start..end]),
            Self::U8(v) => BandSlice::U8(&v[start..end]),
            Self::I8(v) => BandSlice::I8(&v[start..end]),
            Self::U16(v) => BandSlice::U16(&v[start..end]),
            Self::I16(v) => BandSlice::I16(&v[start..end]),
            Self::U32(v) => BandSlice::U32(&v[start..end]),
            Self::I32(v) => BandSlice::I32(&v[start..end]),
            Self::U64(v) => BandSlice::U64(&v[start..end]),
            Self::I64(v) => BandSlice::I64(&v[start..end]),
            Self::F16(v) => BandSlice::F16(&v[start..end]),
            Self::F32(s) => BandSlice::F32(&s.as_slice()[start..end]),
            Self::F64(v) => BandSlice::F64(&v[start..end]),
            Self::ComplexF32(v) => BandSlice::ComplexF32(&v[start..end]),
            Self::ComplexF64(v) => BandSlice::ComplexF64(&v[start..end]),
        })
    }

    /// Zero-copy `Cow::Borrowed` view of band `band` when storage is `F32`, or an owned converted
    /// `Vec<f32>` otherwise.
    pub fn band_as_f32(&self, band: usize, pixels: usize) -> Option<Cow<'_, [f32]>> {
        if let Some(slice) = self.band_f32_slice(band, pixels) {
            return Some(Cow::Borrowed(slice));
        }
        self.band_to_f32(band, pixels).map(Cow::Owned)
    }

    /// Zero-copy `Cow::Borrowed` view of band `band` when storage is `F64`, or an owned converted
    /// `Vec<f64>` otherwise.
    pub fn band_as_f64(&self, band: usize, pixels: usize) -> Option<Cow<'_, [f64]>> {
        if let Some(slice) = self.band_f64_slice(band, pixels) {
            return Some(Cow::Borrowed(slice));
        }
        self.band_to_f64(band, pixels).map(Cow::Owned)
    }

    /// Copy a single band's slice `[band * pixels .. (band + 1) * pixels]` as `Vec<f32>`.
    pub fn band_to_f32(&self, band: usize, pixels: usize) -> Option<Vec<f32>> {
        let start = band.checked_mul(pixels)?;
        let end = start.checked_add(pixels)?;
        if end > self.len() {
            return None;
        }
        Some(match self {
            Self::Bool(v) => v[start..end]
                .iter()
                .map(|&x| if x != 0 { 1.0 } else { 0.0 })
                .collect(),
            Self::U8(v) => v[start..end].iter().map(|&x| x as f32).collect(),
            Self::I8(v) => v[start..end].iter().map(|&x| x as f32).collect(),
            Self::U16(v) => v[start..end].iter().map(|&x| x as f32).collect(),
            Self::I16(v) => v[start..end].iter().map(|&x| x as f32).collect(),
            Self::U32(v) => v[start..end].iter().map(|&x| x as f32).collect(),
            Self::I32(v) => v[start..end].iter().map(|&x| x as f32).collect(),
            Self::U64(v) => v[start..end].iter().map(|&x| x as f32).collect(),
            Self::I64(v) => v[start..end].iter().map(|&x| x as f32).collect(),
            Self::F16(v) => v[start..end].iter().map(|&x| x.to_f32()).collect(),
            Self::F32(s) => s.as_slice()[start..end].to_vec(),
            Self::F64(v) => v[start..end].iter().map(|&x| x as f32).collect(),
            Self::ComplexF32(v) => v[start..end].iter().map(|&[r, i]| r.hypot(i)).collect(),
            Self::ComplexF64(v) => v[start..end]
                .iter()
                .map(|&[r, i]| r.hypot(i) as f32)
                .collect(),
        })
    }

    /// Copy a single band's slice `[band * pixels .. (band + 1) * pixels]` as `Vec<f64>`,
    /// preserving full 64-bit floating-point and 32-bit integer precision without `f32` round-trip.
    pub fn band_to_f64(&self, band: usize, pixels: usize) -> Option<Vec<f64>> {
        let start = band.checked_mul(pixels)?;
        let end = start.checked_add(pixels)?;
        if end > self.len() {
            return None;
        }
        Some(match self {
            Self::Bool(v) => v[start..end]
                .iter()
                .map(|&x| if x != 0 { 1.0 } else { 0.0 })
                .collect(),
            Self::U8(v) => v[start..end].iter().map(|&x| f64::from(x)).collect(),
            Self::I8(v) => v[start..end].iter().map(|&x| f64::from(x)).collect(),
            Self::U16(v) => v[start..end].iter().map(|&x| f64::from(x)).collect(),
            Self::I16(v) => v[start..end].iter().map(|&x| f64::from(x)).collect(),
            Self::U32(v) => v[start..end].iter().map(|&x| f64::from(x)).collect(),
            Self::I32(v) => v[start..end].iter().map(|&x| f64::from(x)).collect(),
            Self::U64(v) => v[start..end].iter().map(|&x| x as f64).collect(),
            Self::I64(v) => v[start..end].iter().map(|&x| x as f64).collect(),
            Self::F16(v) => v[start..end]
                .iter()
                .map(|&x| f64::from(x.to_f32()))
                .collect(),
            Self::F32(s) => s.as_slice()[start..end]
                .iter()
                .map(|&x| f64::from(x))
                .collect(),
            Self::F64(v) => v[start..end].to_vec(),
            Self::ComplexF32(v) => v[start..end]
                .iter()
                .map(|&[r, i]| f64::from(r).hypot(f64::from(i)))
                .collect(),
            Self::ComplexF64(v) => v[start..end].iter().map(|&[r, i]| r.hypot(i)).collect(),
        })
    }

    /// Zero-copy `&[f32]` view of band `band` when the underlying storage is `F32`.
    pub fn band_f32_slice(&self, band: usize, pixels: usize) -> Option<&[f32]> {
        let Self::F32(s) = self else {
            return None;
        };
        let start = band.checked_mul(pixels)?;
        let end = start.checked_add(pixels)?;
        s.as_slice().get(start..end)
    }

    /// Zero-copy `&[f64]` view of band `band` when the underlying storage is `F64`.
    pub fn band_f64_slice(&self, band: usize, pixels: usize) -> Option<&[f64]> {
        let Self::F64(v) = self else {
            return None;
        };
        let start = band.checked_mul(pixels)?;
        let end = start.checked_add(pixels)?;
        v.get(start..end)
    }

    /// Zero-copy `&[u8]` view of band `band` when the underlying storage is `U8` or `Bool`.
    pub fn band_u8_slice(&self, band: usize, pixels: usize) -> Option<&[u8]> {
        let (Self::U8(v) | Self::Bool(v)) = self else {
            return None;
        };
        let start = band.checked_mul(pixels)?;
        let end = start.checked_add(pixels)?;
        v.get(start..end)
    }

    /// Zero-copy `&[u16]` view of band `band` when the underlying storage is `U16`.
    pub fn band_u16_slice(&self, band: usize, pixels: usize) -> Option<&[u16]> {
        let Self::U16(v) = self else {
            return None;
        };
        let start = band.checked_mul(pixels)?;
        let end = start.checked_add(pixels)?;
        v.get(start..end)
    }

    /// Append up to `count` samples as little-endian bytes into `out` (`Bool` normalized to `0`/`1`).
    pub fn write_le_bytes(&self, out: &mut bytes::BytesMut, count: usize) {
        let n = count.min(self.len());
        if let Self::Bool(v) = self {
            out.reserve(n);
            for &b in &v[..n] {
                out.extend_from_slice(&[u8::from(b != 0)]);
            }
            return;
        }
        let st = self.sample_type();
        let nbytes = n * st.bytes_per_sample();
        let start = out.len();
        out.extend_from_slice(&self.as_raw_bytes()[..nbytes]);
        #[cfg(target_endian = "big")]
        {
            let cb = st.component_bytes();
            if cb > 1 {
                for chunk in out[start..].chunks_exact_mut(cb) {
                    chunk.reverse();
                }
            }
        }
        #[cfg(target_endian = "little")]
        let _ = start;
    }

    /// Construct [`RasterPlanes`] from tightly-packed little-endian `raw` bytes for `sample_type`.
    pub fn from_le_bytes(
        raw: &[u8],
        sample_type: SampleType,
        expected_samples: usize,
    ) -> Result<Self, crate::TilerError> {
        let expected_bytes = expected_samples
            .checked_mul(sample_type.bytes_per_sample())
            .ok_or_else(|| {
                crate::TilerError::BadRequest("raster buffer byte size overflow".into())
            })?;
        if raw.len() != expected_bytes {
            return Err(crate::TilerError::BadRequest(format!(
                "buffer byte length mismatch: expected {expected_bytes} bytes for {expected_samples} {sample_type:?} samples, got {}",
                raw.len()
            )));
        }
        let mut planes = match sample_type {
            SampleType::Bool => Self::Bool(vec![0u8; expected_samples]),
            SampleType::Uint8 => Self::U8(vec![0u8; expected_samples]),
            SampleType::Int8 => Self::I8(vec![0i8; expected_samples]),
            SampleType::Uint16 => Self::U16(vec![0u16; expected_samples]),
            SampleType::Int16 => Self::I16(vec![0i16; expected_samples]),
            SampleType::Uint32 => Self::U32(vec![0u32; expected_samples]),
            SampleType::Int32 => Self::I32(vec![0i32; expected_samples]),
            SampleType::Uint64 => Self::U64(vec![0u64; expected_samples]),
            SampleType::Int64 => Self::I64(vec![0i64; expected_samples]),
            SampleType::Float16 => Self::F16(vec![half::f16::ZERO; expected_samples]),
            SampleType::Float32 => Self::F32(AlignedF32Slab::new_uninit(expected_samples)),
            SampleType::Float64 => Self::F64(vec![0.0f64; expected_samples]),
            SampleType::CFloat32 => Self::ComplexF32(vec![[0.0f32; 2]; expected_samples]),
            SampleType::CFloat64 => Self::ComplexF64(vec![[0.0f64; 2]; expected_samples]),
            other => {
                return Err(crate::TilerError::BadRequest(format!(
                    "unsupported RasterPlanes dtype {other:?}"
                )));
            }
        };
        planes.as_mut_raw_bytes().copy_from_slice(raw);
        #[cfg(target_endian = "big")]
        {
            let cb = sample_type.component_bytes();
            if cb > 1 {
                for chunk in planes.as_mut_raw_bytes().chunks_exact_mut(cb) {
                    chunk.reverse();
                }
            }
        }
        Ok(planes)
    }

    /// Construct a contiguous `(C, H, W)` `RasterPlanes::F32` slab from planar `f32` slices.
    pub fn from_f32_planes(planes: &[&[f32]]) -> Self {
        let total: usize = planes.iter().map(|p| p.len()).sum();
        let mut slab = AlignedF32Slab::new_uninit(total);
        let dst = slab.as_mut_slice();
        let mut off = 0usize;
        for p in planes {
            dst[off..off + p.len()].copy_from_slice(p);
            off += p.len();
        }
        Self::F32(slab)
    }
}

impl std::fmt::Debug for RasterPlanes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RasterPlanes")
            .field("sample_type", &self.sample_type())
            .field("len", &self.len())
            .finish()
    }
}

/// Zero-copy borrowed typed view of a single band `(H * W)` from a [`RasterBuffer`].
#[derive(Debug, Clone, Copy)]
pub enum BandSlice<'a> {
    Bool(&'a [u8]),
    U8(&'a [u8]),
    I8(&'a [i8]),
    U16(&'a [u16]),
    I16(&'a [i16]),
    U32(&'a [u32]),
    I32(&'a [i32]),
    U64(&'a [u64]),
    I64(&'a [i64]),
    F16(&'a [half::f16]),
    F32(&'a [f32]),
    F64(&'a [f64]),
    ComplexF32(&'a [[f32; 2]]),
    ComplexF64(&'a [[f64; 2]]),
    ComplexF32Planar { re: &'a [f32], im: &'a [f32] },
    ComplexF64Planar { re: &'a [f64], im: &'a [f64] },
}

impl<'a> BandSlice<'a> {
    pub fn sample_type(&self) -> SampleType {
        match self {
            Self::Bool(_) => SampleType::Bool,
            Self::U8(_) => SampleType::Uint8,
            Self::I8(_) => SampleType::Int8,
            Self::U16(_) => SampleType::Uint16,
            Self::I16(_) => SampleType::Int16,
            Self::U32(_) => SampleType::Uint32,
            Self::I32(_) => SampleType::Int32,
            Self::U64(_) => SampleType::Uint64,
            Self::I64(_) => SampleType::Int64,
            Self::F16(_) => SampleType::Float16,
            Self::F32(_) => SampleType::Float32,
            Self::F64(_) => SampleType::Float64,
            Self::ComplexF32(_) | Self::ComplexF32Planar { .. } => SampleType::CFloat32,
            Self::ComplexF64(_) | Self::ComplexF64Planar { .. } => SampleType::CFloat64,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Bool(s) | Self::U8(s) => s.len(),
            Self::I8(s) => s.len(),
            Self::U16(s) => s.len(),
            Self::I16(s) => s.len(),
            Self::U32(s) => s.len(),
            Self::I32(s) => s.len(),
            Self::U64(s) => s.len(),
            Self::I64(s) => s.len(),
            Self::F16(s) => s.len(),
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
            Self::ComplexF32(s) => s.len(),
            Self::ComplexF64(s) => s.len(),
            Self::ComplexF32Planar { re, .. } => re.len(),
            Self::ComplexF64Planar { re, .. } => re.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Per-band `(H, W)` buffer used when bands have heterogeneous dtypes or Complex SAR (`re`, `im`) pairs (#829).
pub enum BandBuffer {
    Scalar(RasterPlanes),
    /// Paired planar `(re, im)` `f32` planes for Complex SAR (`CInt16`, `CFloat32`; #829).
    ComplexF32 {
        re: AlignedF32Slab,
        im: AlignedF32Slab,
    },
    /// Paired planar `(re, im)` `f64` planes for wide Complex SAR (`CInt32`, `CFloat64`; #829).
    ComplexF64 {
        re: Vec<f64>,
        im: Vec<f64>,
    },
}

impl std::fmt::Debug for BandBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Scalar(p) => f.debug_tuple("Scalar").field(p).finish(),
            Self::ComplexF32 { re, .. } => f
                .debug_struct("ComplexF32")
                .field("len", &re.len())
                .finish(),
            Self::ComplexF64 { re, .. } => f
                .debug_struct("ComplexF64")
                .field("len", &re.len())
                .finish(),
        }
    }
}

impl BandBuffer {
    /// Zero-copy borrowed typed view of this band's samples.
    pub fn band_slice(&self, pixels: usize) -> Option<BandSlice<'_>> {
        match self {
            Self::Scalar(p) => p.band_slice(0, pixels),
            Self::ComplexF32 { re, im } => Some(BandSlice::ComplexF32Planar {
                re: re.as_slice().get(..pixels)?,
                im: im.as_slice().get(..pixels)?,
            }),
            Self::ComplexF64 { re, im } => Some(BandSlice::ComplexF64Planar {
                re: re.get(..pixels)?,
                im: im.get(..pixels)?,
            }),
        }
    }

    /// Zero-copy `Cow::Borrowed` view when backed by `F32`, or owned `f32` magnitudes otherwise.
    pub fn as_f32_magnitude(&self) -> Cow<'_, [f32]> {
        match self {
            Self::Scalar(RasterPlanes::F32(s)) => Cow::Borrowed(s.as_slice()),
            _ => Cow::Owned(self.to_f32_magnitude()),
        }
    }

    /// Zero-copy `Cow::Borrowed` view when backed by `F64`, or owned `f64` magnitudes otherwise.
    pub fn as_f64_magnitude(&self) -> Cow<'_, [f64]> {
        match self {
            Self::Scalar(RasterPlanes::F64(v)) => Cow::Borrowed(v.as_slice()),
            _ => Cow::Owned(self.to_f64_magnitude()),
        }
    }

    pub fn to_f32_magnitude(&self) -> Vec<f32> {
        match self {
            Self::Scalar(p) => p.band_to_f32(0, p.len()).unwrap_or_default(),
            Self::ComplexF32 { re, im } => re
                .as_slice()
                .iter()
                .zip(im.as_slice().iter())
                .map(|(&r, &i)| r.hypot(i))
                .collect(),
            Self::ComplexF64 { re, im } => re
                .iter()
                .zip(im.iter())
                .map(|(&r, &i)| r.hypot(i) as f32)
                .collect(),
        }
    }
    pub fn to_f64_magnitude(&self) -> Vec<f64> {
        match self {
            Self::Scalar(p) => p.band_to_f64(0, p.len()).unwrap_or_default(),
            Self::ComplexF32 { re, im } => re
                .as_slice()
                .iter()
                .zip(im.as_slice().iter())
                .map(|(&r, &i)| f64::from(r).hypot(f64::from(i)))
                .collect(),
            Self::ComplexF64 { re, im } => re
                .iter()
                .zip(im.iter())
                .map(|(&r, &i)| r.hypot(i))
                .collect(),
        }
    }
}

/// Storage backing a [`RasterBuffer`]: single contiguous `(C, H, W)` allocation when homogeneous,
/// or per-band buffers when mixed dtypes / Complex SAR planes are present.
#[derive(Debug)]
pub enum RasterStorage {
    /// Default for homogeneous `C >= 1` scalar reads: one contiguous `C * H * W` allocation
    /// with `band_slice(c)` views.
    ContiguousChw { bands: usize, data: RasterPlanes },
    /// Used for mixed-dtype multi-asset reads or Complex SAR `(re, im)` planes.
    Heterogeneous(Vec<BandBuffer>),
}

impl RasterStorage {
    pub fn bands(&self) -> usize {
        match self {
            Self::ContiguousChw { bands, .. } => *bands,
            Self::Heterogeneous(v) => v.len(),
        }
    }

    pub fn is_contiguous_chw(&self) -> bool {
        matches!(self, Self::ContiguousChw { .. })
    }

    pub fn contiguous_f32(&self) -> Option<&[f32]> {
        match self {
            Self::ContiguousChw {
                data: RasterPlanes::F32(slab),
                ..
            } => Some(slab.as_slice()),
            _ => None,
        }
    }

    pub fn contiguous_f64(&self) -> Option<&[f64]> {
        match self {
            Self::ContiguousChw {
                data: RasterPlanes::F64(v),
                ..
            } => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn band_slice(&self, band: usize, pixels: usize) -> Option<BandSlice<'_>> {
        match self {
            Self::ContiguousChw { data, .. } => data.band_slice(band, pixels),
            Self::Heterogeneous(v) => v.get(band)?.band_slice(pixels),
        }
    }

    pub fn band_f32_slice(&self, band: usize, pixels: usize) -> Option<&[f32]> {
        match self {
            Self::ContiguousChw { data, .. } => data.band_f32_slice(band, pixels),
            Self::Heterogeneous(v) => match v.get(band)? {
                BandBuffer::Scalar(p) => p.band_f32_slice(0, pixels),
                _ => None,
            },
        }
    }

    pub fn band_f64_slice(&self, band: usize, pixels: usize) -> Option<&[f64]> {
        match self {
            Self::ContiguousChw { data, .. } => data.band_f64_slice(band, pixels),
            Self::Heterogeneous(v) => match v.get(band)? {
                BandBuffer::Scalar(p) => p.band_f64_slice(0, pixels),
                _ => None,
            },
        }
    }

    pub fn band_u8_slice(&self, band: usize, pixels: usize) -> Option<&[u8]> {
        match self {
            Self::ContiguousChw { data, .. } => data.band_u8_slice(band, pixels),
            Self::Heterogeneous(v) => match v.get(band)? {
                BandBuffer::Scalar(p) => p.band_u8_slice(0, pixels),
                _ => None,
            },
        }
    }

    pub fn band_u16_slice(&self, band: usize, pixels: usize) -> Option<&[u16]> {
        match self {
            Self::ContiguousChw { data, .. } => data.band_u16_slice(band, pixels),
            Self::Heterogeneous(v) => match v.get(band)? {
                BandBuffer::Scalar(p) => p.band_u16_slice(0, pixels),
                _ => None,
            },
        }
    }

    pub fn band_as_f32(&self, band: usize, pixels: usize) -> Option<Cow<'_, [f32]>> {
        match self {
            Self::ContiguousChw { data, .. } => data.band_as_f32(band, pixels),
            Self::Heterogeneous(v) => {
                let buf = v.get(band)?;
                if let BandBuffer::Scalar(p) = buf {
                    return p.band_as_f32(0, pixels);
                }
                Some(buf.as_f32_magnitude())
            }
        }
    }

    pub fn band_as_f64(&self, band: usize, pixels: usize) -> Option<Cow<'_, [f64]>> {
        match self {
            Self::ContiguousChw { data, .. } => data.band_as_f64(band, pixels),
            Self::Heterogeneous(v) => {
                let buf = v.get(band)?;
                if let BandBuffer::Scalar(p) = buf {
                    return p.band_as_f64(0, pixels);
                }
                Some(buf.as_f64_magnitude())
            }
        }
    }

    pub fn band_to_f32(&self, band: usize, pixels: usize) -> Option<Vec<f32>> {
        match self {
            Self::ContiguousChw { data, .. } => data.band_to_f32(band, pixels),
            Self::Heterogeneous(v) => Some(v.get(band)?.to_f32_magnitude()),
        }
    }

    pub fn band_to_f64(&self, band: usize, pixels: usize) -> Option<Vec<f64>> {
        match self {
            Self::ContiguousChw { data, .. } => data.band_to_f64(band, pixels),
            Self::Heterogeneous(v) => Some(v.get(band)?.to_f64_magnitude()),
        }
    }
}

/// Pixel validity mask aligned to a [`RasterBuffer`]'s `(H, W)` grid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RasterMask {
    AllValid,
    AlphaU8(Vec<u8>),
}

impl RasterMask {
    pub fn is_all_valid(&self) -> bool {
        match self {
            Self::AllValid => true,
            Self::AlphaU8(a) => a.iter().all(|&v| v == 255),
        }
    }

    pub fn as_alpha_slice(&self) -> Option<&[u8]> {
        match self {
            Self::AllValid => None,
            Self::AlphaU8(v) => Some(v.as_slice()),
        }
    }

    pub fn to_alpha_vec(&self, pixels: usize) -> Vec<u8> {
        match self {
            Self::AllValid => vec![255u8; pixels],
            Self::AlphaU8(v) => v.clone(),
        }
    }
}

/// Per-band descriptive and radiometric metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct BandMeta {
    pub name: String,
    pub source_sample_type: SampleType,
    pub nodata: Option<f64>,
    pub scale: f64,
    pub offset: f64,
    pub description: Option<String>,
    pub wavelength: Option<f64>,
    pub colorinterp: Option<String>,
}

impl Default for BandMeta {
    fn default() -> Self {
        Self {
            name: String::new(),
            source_sample_type: SampleType::Float32,
            nodata: None,
            scale: 1.0,
            offset: 0.0,
            description: None,
            wavelength: None,
            colorinterp: None,
        }
    }
}

/// Contiguous typed `(C, H, W)` raster cube aligned to a [`GeoBox`].
#[derive(Debug)]
pub struct RasterBuffer {
    pub(crate) geobox: GeoBox,
    pub(crate) storage: RasterStorage,
    pub(crate) mask: RasterMask,
    pub(crate) band_meta: Vec<BandMeta>,
}

impl RasterBuffer {
    /// Construct a validated [`RasterBuffer`], checking grid geometry, `(C, H, W)` storage
    /// length, mask length, and band-metadata alignment.
    pub fn try_new(
        geobox: GeoBox,
        storage: RasterStorage,
        mask: RasterMask,
        band_meta: Vec<BandMeta>,
    ) -> Result<Self, TilerError> {
        let buf = Self {
            geobox,
            storage,
            mask,
            band_meta,
        };
        buf.validate()?;
        Ok(buf)
    }

    /// Validate that grid geometry, storage length, mask length, and band metadata are mutually
    /// consistent.
    pub fn validate(&self) -> Result<(), TilerError> {
        let grid = crate::plan::grid::ValidatedGrid::try_new(&self.geobox)?;
        let pixels = grid.pixel_count();
        let bands = self.storage.bands();
        let shape = ChwShape::new(bands, grid.height() as usize, grid.width() as usize);
        let expected_samples = shape.samples().ok_or_else(|| {
            TilerError::BadRequest(format!(
                "RasterBuffer shape {}x{}x{} overflows usize",
                bands,
                grid.height(),
                grid.width()
            ))
        })?;
        let actual_samples = match &self.storage {
            RasterStorage::ContiguousChw { data, .. } => data.len(),
            RasterStorage::Heterogeneous(planes) => {
                for (i, p) in planes.iter().enumerate() {
                    let ok = match p {
                        BandBuffer::Scalar(s) => s.len() == pixels,
                        BandBuffer::ComplexF32 { re, im } => {
                            re.len() == pixels && im.len() == pixels
                        }
                        BandBuffer::ComplexF64 { re, im } => {
                            re.len() == pixels && im.len() == pixels
                        }
                    };
                    if !ok {
                        return Err(TilerError::BadRequest(format!(
                            "RasterBuffer band {i} length mismatch: expected {pixels} samples for {}x{}",
                            grid.width(),
                            grid.height(),
                        )));
                    }
                }
                expected_samples
            }
        };
        if actual_samples != expected_samples {
            return Err(TilerError::BadRequest(format!(
                "RasterBuffer storage length mismatch: expected {expected_samples} samples for {}x{}x{}, got {actual_samples}",
                bands,
                grid.height(),
                grid.width()
            )));
        }
        match &self.mask {
            RasterMask::AllValid => {}
            RasterMask::AlphaU8(alpha) => {
                if alpha.len() != pixels {
                    return Err(TilerError::BadRequest(format!(
                        "RasterBuffer AlphaU8 mask length mismatch: expected {pixels}, got {}",
                        alpha.len()
                    )));
                }
            }
        }
        if !self.band_meta.is_empty() && self.band_meta.len() != bands {
            return Err(TilerError::BadRequest(format!(
                "RasterBuffer band_meta length ({}) does not match band count ({bands})",
                self.band_meta.len()
            )));
        }
        Ok(())
    }

    /// Grid this buffer is aligned to.
    pub fn geobox(&self) -> &GeoBox {
        &self.geobox
    }

    pub fn storage(&self) -> &RasterStorage {
        &self.storage
    }

    pub fn mask(&self) -> &RasterMask {
        &self.mask
    }

    /// Per-band metadata (empty when unknown).
    pub fn band_meta(&self) -> &[BandMeta] {
        &self.band_meta
    }

    /// Mutable per-band metadata; the slice cannot change length so the band-count invariant holds.
    pub fn band_meta_mut(&mut self) -> &mut [BandMeta] {
        &mut self.band_meta
    }

    /// Consume the buffer into `(geobox, storage, mask, band_meta)` for zero-copy handoff
    /// (FFI, NumPy, DLPack). Re-validate via [`RasterBuffer::try_new`] when reassembling.
    pub fn into_parts(self) -> (GeoBox, RasterStorage, RasterMask, Vec<BandMeta>) {
        (self.geobox, self.storage, self.mask, self.band_meta)
    }

    pub fn width(&self) -> usize {
        self.geobox.width as usize
    }

    pub fn height(&self) -> usize {
        self.geobox.height as usize
    }

    pub fn pixels(&self) -> usize {
        self.width().saturating_mul(self.height())
    }

    pub fn bands(&self) -> usize {
        self.storage.bands()
    }

    pub fn is_contiguous_chw(&self) -> bool {
        self.storage.is_contiguous_chw()
    }

    /// Zero-copy view of all `(C, H, W)` samples when backed by contiguous `F32` storage.
    pub fn contiguous_f32(&self) -> Option<&[f32]> {
        self.storage.contiguous_f32()
    }

    /// Zero-copy view of all `(C, H, W)` samples when backed by contiguous `F64` storage.
    pub fn contiguous_f64(&self) -> Option<&[f64]> {
        self.storage.contiguous_f64()
    }

    /// Zero-copy borrowed typed view of band `band` across all stored dtypes.
    pub fn band_slice(&self, band: usize) -> Option<BandSlice<'_>> {
        self.storage.band_slice(band, self.pixels())
    }

    /// Zero-copy `&[f32]` view of band `band` when backed by `F32`.
    pub fn band_f32_slice(&self, band: usize) -> Option<&[f32]> {
        self.storage.band_f32_slice(band, self.pixels())
    }

    /// Zero-copy `&[f64]` view of band `band` when backed by `F64`.
    pub fn band_f64_slice(&self, band: usize) -> Option<&[f64]> {
        self.storage.band_f64_slice(band, self.pixels())
    }

    /// Zero-copy `&[u8]` view of band `band` when backed by `U8` or `Bool`.
    pub fn band_u8_slice(&self, band: usize) -> Option<&[u8]> {
        self.storage.band_u8_slice(band, self.pixels())
    }

    /// Zero-copy `&[u16]` view of band `band` when backed by `U16`.
    pub fn band_u16_slice(&self, band: usize) -> Option<&[u16]> {
        self.storage.band_u16_slice(band, self.pixels())
    }

    /// Zero-copy `Cow::Borrowed` view of band `band` when backed by `F32`, or an owned converted
    /// `Vec<f32>` otherwise.
    pub fn band_as_f32(&self, band: usize) -> Option<Cow<'_, [f32]>> {
        self.storage.band_as_f32(band, self.pixels())
    }

    /// Zero-copy `Cow::Borrowed` view of band `band` when backed by `F64`, or an owned converted
    /// `Vec<f64>` otherwise.
    pub fn band_as_f64(&self, band: usize) -> Option<Cow<'_, [f64]>> {
        self.storage.band_as_f64(band, self.pixels())
    }

    pub fn band_to_f32(&self, band: usize) -> Option<Vec<f32>> {
        self.storage.band_to_f32(band, self.pixels())
    }

    /// Nodata sentinel shared by every band in `meta`, or `None` when any band lacks one or
    /// bands disagree (NaN sentinels compare equal to each other).
    pub fn shared_nodata_for_meta(meta: &[BandMeta]) -> Option<f64> {
        let first = meta.first()?.nodata?;
        meta.iter()
            .all(|m| {
                m.nodata
                    .is_some_and(|nd| nd == first || (nd.is_nan() && first.is_nan()))
            })
            .then_some(first)
    }

    /// Nodata sentinel shared by every band, or `None` when any band lacks one or bands disagree
    /// (NaN sentinels compare equal to each other).
    pub fn shared_nodata(&self) -> Option<f64> {
        Self::shared_nodata_for_meta(&self.band_meta)
    }

    /// Band labels in array order, defaulting to `b1`, `b2`, ... when metadata is absent or empty.
    pub fn band_names_or_default(&self) -> Vec<String> {
        if self.band_meta.is_empty() {
            (1..=self.bands()).map(|i| format!("b{i}")).collect()
        } else {
            self.band_meta
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    if m.name.is_empty() {
                        format!("b{}", i + 1)
                    } else {
                        m.name.clone()
                    }
                })
                .collect()
        }
    }

    /// Whether exporting this buffer as GeoTIFF requires a 1-bit internal validity mask rather
    /// than relying solely on a global `GDAL_NODATA` tag: true when any pixel is masked OR when
    /// any valid sample in any band collides with the emitted global nodata tag (band 0's nodata).
    pub fn needs_internal_geotiff_mask(&self) -> bool {
        if !self.mask.is_all_valid() {
            return true;
        }
        let Some(nd) = self.band_meta.first().and_then(|m| m.nodata) else {
            return false;
        };
        if !nd.is_finite() {
            return false;
        }
        let pixels = self.pixels();
        for b in 0..self.bands() {
            let Some(slice) = self.band_slice(b) else {
                continue;
            };
            let collides = match slice {
                BandSlice::F32(s) => {
                    let nd32 = nd as f32;
                    nd32.is_finite()
                        && s.iter().take(pixels).any(|&v| {
                            v.is_finite()
                                && (v - nd32).abs() <= 2.0 * f32::EPSILON * (v + nd32).abs()
                        })
                }
                BandSlice::F64(s) => s.iter().take(pixels).any(|&v| v == nd),
                BandSlice::U8(s) => {
                    nd.fract() == 0.0
                        && nd >= 0.0
                        && nd <= f64::from(u8::MAX)
                        && s.iter().take(pixels).any(|&v| v == nd as u8)
                }
                BandSlice::I8(s) => {
                    nd.fract() == 0.0
                        && nd >= f64::from(i8::MIN)
                        && nd <= f64::from(i8::MAX)
                        && s.iter().take(pixels).any(|&v| v == nd as i8)
                }
                BandSlice::U16(s) => {
                    nd.fract() == 0.0
                        && nd >= 0.0
                        && nd <= f64::from(u16::MAX)
                        && s.iter().take(pixels).any(|&v| v == nd as u16)
                }
                BandSlice::I16(s) => {
                    nd.fract() == 0.0
                        && nd >= f64::from(i16::MIN)
                        && nd <= f64::from(i16::MAX)
                        && s.iter().take(pixels).any(|&v| v == nd as i16)
                }
                BandSlice::U32(s) => {
                    nd.fract() == 0.0
                        && nd >= 0.0
                        && nd <= f64::from(u32::MAX)
                        && s.iter().take(pixels).any(|&v| v == nd as u32)
                }
                BandSlice::I32(s) => {
                    nd.fract() == 0.0
                        && nd >= f64::from(i32::MIN)
                        && nd <= f64::from(i32::MAX)
                        && s.iter().take(pixels).any(|&v| v == nd as i32)
                }
                _ => self
                    .band_as_f64(b)
                    .is_some_and(|s| s.iter().take(pixels).any(|&v| v == nd)),
            };
            if collides {
                return true;
            }
        }
        false
    }

    /// Reconcile per-band nodata metadata after crop/resample (`unscale` clears packed nodata in
    /// favor of `NaN` when masked; an explicit `nodata_override` updates band metadata).
    pub fn reconcile_crop_nodata(&mut self, nodata_override: Option<f64>, unscale: bool) {
        let has_masked = !self.mask.is_all_valid();
        for meta in &mut self.band_meta {
            if unscale {
                meta.nodata = has_masked.then_some(f64::NAN);
            } else if let Some(ov) = nodata_override {
                meta.nodata = Some(ov);
            }
        }
    }

    /// Convert a resampled `RasterBuffer` to `target` [`SampleType`].
    ///
    /// Integer targets fill masked or non-finite pixels with each band's clamped nodata sentinel
    /// (or `0`); floating-point targets (`Float32`, `Float64`) preserve sample values verbatim
    /// alongside the buffer's validity mask.
    pub fn retype_to_sample_type(self, target: SampleType) -> Result<Self, TilerError> {
        if let RasterStorage::ContiguousChw { ref data, .. } = self.storage
            && data.sample_type() == target
        {
            return Ok(self);
        }

        let bands = self.bands();
        let pixels = self.pixels();
        let total = bands.checked_mul(pixels).ok_or_else(|| {
            TilerError::BadRequest("raster sample count overflow during retype".into())
        })?;
        let alpha = self.mask.as_alpha_slice();

        macro_rules! convert_int {
            ($ty:ty, $variant:ident) => {{
                let mut out = Vec::with_capacity(total);
                for b in 0..bands {
                    let Some(plane) = self.band_to_f64(b) else {
                        return Err(TilerError::BadRequest(format!(
                            "cannot retype band {b} to {target:?}"
                        )));
                    };
                    let nd = self
                        .band_meta
                        .get(b)
                        .and_then(|m| m.nodata)
                        .filter(|v| v.is_finite())
                        .map(|v| v.round().clamp(<$ty>::MIN as f64, <$ty>::MAX as f64) as $ty)
                        .unwrap_or(0 as $ty);
                    for (i, &v) in plane.iter().take(pixels).enumerate() {
                        let invalid = !v.is_finite() || alpha.is_some_and(|a| a[i] == 0);
                        if invalid {
                            out.push(nd);
                        } else {
                            out.push(v.round().clamp(<$ty>::MIN as f64, <$ty>::MAX as f64) as $ty);
                        }
                    }
                }
                RasterPlanes::$variant(out)
            }};
        }

        let planes = match target {
            SampleType::Uint8 => convert_int!(u8, U8),
            SampleType::Int8 => convert_int!(i8, I8),
            SampleType::Uint16 => convert_int!(u16, U16),
            SampleType::Int16 => convert_int!(i16, I16),
            SampleType::Uint32 => convert_int!(u32, U32),
            SampleType::Int32 => convert_int!(i32, I32),
            SampleType::Float32 => {
                let mut out = AlignedF32Slab::filled(total, 0.0);
                let dst = out.as_mut_slice();
                for b in 0..bands {
                    let Some(plane) = self.band_as_f32(b) else {
                        return Err(TilerError::BadRequest(format!(
                            "cannot retype band {b} to {target:?}"
                        )));
                    };
                    let n = pixels.min(plane.len());
                    dst[b * pixels..b * pixels + n].copy_from_slice(&plane[..n]);
                }
                RasterPlanes::F32(out)
            }
            SampleType::Float64 => {
                let mut out = Vec::with_capacity(total);
                for b in 0..bands {
                    let Some(plane) = self.band_as_f64(b) else {
                        return Err(TilerError::BadRequest(format!(
                            "cannot retype band {b} to {target:?}"
                        )));
                    };
                    out.extend_from_slice(&plane[..pixels.min(plane.len())]);
                }
                RasterPlanes::F64(out)
            }
            other => {
                return Err(TilerError::BadRequest(format!(
                    "retyping RasterBuffer to {other:?} is not supported"
                )));
            }
        };

        let (geobox, _, mask, band_meta) = self.into_parts();
        Self::try_new(
            geobox,
            RasterStorage::ContiguousChw {
                bands,
                data: planes,
            },
            mask,
            band_meta,
        )
    }

    pub fn band_to_f64(&self, band: usize) -> Option<Vec<f64>> {
        self.storage.band_to_f64(band, self.pixels())
    }
}

#[cfg(test)]
mod tests;
