//! Contiguous `(C, H, W)` typed raster cube (`RasterBuffer`) aligned to a [`GeoBox`].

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
        let out_bytes = self.shape.byte_len(8).ok_or_else(|| {
            TilerError::BadRequest("CHW f64 raster byte length overflow".into())
        })?;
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
        let n_px = self.shape.pixels().ok_or_else(|| {
            TilerError::BadRequest("CHW raster pixel count overflow".into())
        })?;
        let data_bytes = self.shape.byte_len(8).ok_or_else(|| {
            TilerError::BadRequest("CHW f64 raster byte length overflow".into())
        })?;
        let planes = bands + usize::from(return_mask);
        let mask_bytes = if return_mask {
            n_px.checked_mul(8).ok_or_else(|| {
                TilerError::BadRequest("CHW f64 mask byte length overflow".into())
            })?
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

    pub fn as_u8_slice(&self) -> Option<&[u8]> {
        match self {
            Self::Bool(v) | Self::U8(v) => Some(v.as_slice()),
            _ => None,
        }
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
            Self::F16(v) => v[start..end].iter().map(|&x| f64::from(x.to_f32())).collect(),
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
            .ok_or_else(|| crate::TilerError::BadRequest("raster buffer byte size overflow".into()))?;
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

    pub fn band_f32_slice(&self, band: usize, pixels: usize) -> Option<&[f32]> {
        match self {
            Self::ContiguousChw { data, .. } => data.band_f32_slice(band, pixels),
            Self::Heterogeneous(v) => match v.get(band)? {
                BandBuffer::Scalar(p) => p.band_f32_slice(0, pixels),
                _ => None,
            },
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

    pub fn band_f32_slice(&self, band: usize) -> Option<&[f32]> {
        self.storage.band_f32_slice(band, self.pixels())
    }

    pub fn band_to_f32(&self, band: usize) -> Option<Vec<f32>> {
        self.storage.band_to_f32(band, self.pixels())
    }

    pub fn band_to_f64(&self, band: usize) -> Option<Vec<f64>> {
        self.storage.band_to_f64(band, self.pixels())
    }
}

#[cfg(test)]
mod tests;
