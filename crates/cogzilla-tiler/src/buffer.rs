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
    pub geobox: GeoBox,
    pub storage: RasterStorage,
    pub mask: RasterMask,
    pub band_meta: Vec<BandMeta>,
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
mod tests {
    use super::*;
    use cogzilla_proj::CrsModel;

    fn slab(vals: &[f32]) -> AlignedF32Slab {
        let mut s = AlignedF32Slab::new_uninit(vals.len());
        s.as_mut_slice().copy_from_slice(vals);
        s
    }

    #[test]
    fn raster_planes_sample_type_len_empty_and_slice_views() {
        let cases: Vec<(RasterPlanes, SampleType, usize, bool, bool)> = vec![
            (RasterPlanes::Bool(vec![0, 1, 2]), SampleType::Bool, 3, false, true),
            (RasterPlanes::U8(vec![10, 20]), SampleType::Uint8, 2, false, true),
            (RasterPlanes::I8(vec![-5, 5]), SampleType::Int8, 2, false, false),
            (RasterPlanes::U16(vec![100]), SampleType::Uint16, 1, false, false),
            (RasterPlanes::I16(vec![-100]), SampleType::Int16, 1, false, false),
            (RasterPlanes::U32(vec![1000]), SampleType::Uint32, 1, false, false),
            (RasterPlanes::I32(vec![-1000]), SampleType::Int32, 1, false, false),
            (RasterPlanes::U64(vec![10_000]), SampleType::Uint64, 1, false, false),
            (RasterPlanes::I64(vec![-10_000]), SampleType::Int64, 1, false, false),
            (
                RasterPlanes::F16(vec![half::f16::from_f32(1.5)]),
                SampleType::Float16,
                1,
                false,
                false,
            ),
            (RasterPlanes::F32(slab(&[1.0, 2.0])), SampleType::Float32, 2, true, false),
            (RasterPlanes::F64(vec![3.5]), SampleType::Float64, 1, false, false),
            (
                RasterPlanes::ComplexF32(vec![[3.0, 4.0]]),
                SampleType::CFloat32,
                1,
                false,
                false,
            ),
            (
                RasterPlanes::ComplexF64(vec![[5.0, 12.0]]),
                SampleType::CFloat64,
                1,
                false,
                false,
            ),
        ];

        for (planes, expected_ty, expected_len, expect_f32, expect_u8) in cases {
            assert_eq!(planes.sample_type(), expected_ty);
            assert_eq!(planes.len(), expected_len);
            assert!(!planes.is_empty());
            assert_eq!(planes.as_f32_slice().is_some(), expect_f32);
            assert_eq!(planes.as_u8_slice().is_some(), expect_u8);
            let dbg = format!("{planes:?}");
            assert!(dbg.contains("RasterPlanes"));
            assert!(dbg.contains(&format!("len: {expected_len}")));
        }

        let empty = RasterPlanes::U8(Vec::new());
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
    }

    #[test]
    fn raster_planes_band_to_f32_converts_all_variants_and_checks_bounds() {
        assert_eq!(
            RasterPlanes::Bool(vec![0, 1, 7, 0]).band_to_f32(1, 2),
            Some(vec![1.0, 0.0])
        );
        assert_eq!(
            RasterPlanes::U8(vec![1, 2, 3, 4]).band_to_f32(1, 2),
            Some(vec![3.0, 4.0])
        );
        assert_eq!(
            RasterPlanes::I8(vec![-2, 4]).band_to_f32(0, 2),
            Some(vec![-2.0, 4.0])
        );
        assert_eq!(
            RasterPlanes::U16(vec![500, 600]).band_to_f32(0, 2),
            Some(vec![500.0, 600.0])
        );
        assert_eq!(
            RasterPlanes::I16(vec![-500, 600]).band_to_f32(0, 2),
            Some(vec![-500.0, 600.0])
        );
        assert_eq!(
            RasterPlanes::U32(vec![12, 34]).band_to_f32(0, 2),
            Some(vec![12.0, 34.0])
        );
        assert_eq!(
            RasterPlanes::I32(vec![-12, 34]).band_to_f32(0, 2),
            Some(vec![-12.0, 34.0])
        );
        assert_eq!(
            RasterPlanes::U64(vec![100, 200]).band_to_f32(0, 2),
            Some(vec![100.0, 200.0])
        );
        assert_eq!(
            RasterPlanes::I64(vec![-100, 200]).band_to_f32(0, 2),
            Some(vec![-100.0, 200.0])
        );
        assert_eq!(
            RasterPlanes::F16(vec![half::f16::from_f32(2.5), half::f16::from_f32(-0.5)])
                .band_to_f32(0, 2),
            Some(vec![2.5, -0.5])
        );
        assert_eq!(
            RasterPlanes::F32(slab(&[1.25, 2.5, 3.75, 4.0])).band_to_f32(1, 2),
            Some(vec![3.75, 4.0])
        );
        assert_eq!(
            RasterPlanes::F64(vec![-1.5, 2.25]).band_to_f32(0, 2),
            Some(vec![-1.5, 2.25])
        );
        assert_eq!(
            RasterPlanes::ComplexF32(vec![[3.0, 4.0], [0.0, 0.0]]).band_to_f32(0, 2),
            Some(vec![5.0, 0.0])
        );
        assert_eq!(
            RasterPlanes::ComplexF64(vec![[5.0, 12.0], [8.0, 15.0]]).band_to_f32(0, 2),
            Some(vec![13.0, 17.0])
        );

        // Out-of-bounds and arithmetic overflow return None.
        let p = RasterPlanes::U8(vec![1, 2, 3, 4]);
        assert_eq!(p.band_to_f32(2, 2), None);
        assert_eq!(p.band_to_f32(0, 5), None);
        assert_eq!(p.band_to_f32(usize::MAX, 2), None);
    }

    #[test]
    fn raster_planes_from_f32_planes_and_zero_copy_band_slice() {
        let b0 = [1.0f32, 2.0, 3.0];
        let b1 = [4.0f32, 5.0, 6.0];
        let packed = RasterPlanes::from_f32_planes(&[&b0, &b1]);
        assert_eq!(packed.len(), 6);
        assert_eq!(packed.as_f32_slice(), Some(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0][..]));
        assert_eq!(packed.band_f32_slice(0, 3), Some(&b0[..]));
        assert_eq!(packed.band_f32_slice(1, 3), Some(&b1[..]));
        assert_eq!(packed.band_f32_slice(2, 3), None);
        assert_eq!(packed.band_f32_slice(usize::MAX, 3), None);

        let non_f32 = RasterPlanes::U8(vec![1, 2, 3]);
        assert_eq!(non_f32.band_f32_slice(0, 3), None);

        let empty = RasterPlanes::from_f32_planes(&[]);
        assert!(empty.is_empty());
        assert_eq!(empty.as_f32_slice(), Some(&[][..]));
    }

    #[test]
    fn band_buffer_magnitude_and_debug_formatting() {
        let scalar = BandBuffer::Scalar(RasterPlanes::I16(vec![-3, 4]));
        assert_eq!(scalar.to_f32_magnitude(), vec![-3.0, 4.0]);
        assert!(format!("{scalar:?}").contains("Scalar"));

        let c32 = BandBuffer::ComplexF32 {
            re: slab(&[3.0, 6.0]),
            im: slab(&[4.0, 8.0]),
        };
        assert_eq!(c32.to_f32_magnitude(), vec![5.0, 10.0]);
        assert!(format!("{c32:?}").contains("ComplexF32"));

        let c64 = BandBuffer::ComplexF64 {
            re: vec![5.0, 0.0],
            im: vec![12.0, -7.0],
        };
        assert_eq!(c64.to_f32_magnitude(), vec![13.0, 7.0]);
        assert!(format!("{c64:?}").contains("ComplexF64"));
    }

    #[test]
    fn raster_storage_contiguous_and_heterogeneous_accessors() {
        let contig = RasterStorage::ContiguousChw {
            bands: 2,
            data: RasterPlanes::from_f32_planes(&[&[1.0, 2.0], &[3.0, 4.0]]),
        };
        assert_eq!(contig.bands(), 2);
        assert!(contig.is_contiguous_chw());
        assert_eq!(contig.contiguous_f32(), Some(&[1.0, 2.0, 3.0, 4.0][..]));
        assert_eq!(contig.band_f32_slice(0, 2), Some(&[1.0, 2.0][..]));
        assert_eq!(contig.band_f32_slice(1, 2), Some(&[3.0, 4.0][..]));
        assert_eq!(contig.band_to_f32(1, 2), Some(vec![3.0, 4.0]));
        assert_eq!(contig.band_to_f32(2, 2), None);

        let hetero = RasterStorage::Heterogeneous(vec![
            BandBuffer::Scalar(RasterPlanes::F32(slab(&[10.0, 20.0]))),
            BandBuffer::Scalar(RasterPlanes::U8(vec![5, 6])),
            BandBuffer::ComplexF32 {
                re: slab(&[3.0, 0.0]),
                im: slab(&[4.0, 9.0]),
            },
        ]);
        assert_eq!(hetero.bands(), 3);
        assert!(!hetero.is_contiguous_chw());
        assert_eq!(hetero.contiguous_f32(), None);
        assert_eq!(hetero.band_f32_slice(0, 2), Some(&[10.0, 20.0][..]));
        assert_eq!(hetero.band_f32_slice(1, 2), None);
        assert_eq!(hetero.band_f32_slice(2, 2), None);
        assert_eq!(hetero.band_f32_slice(3, 2), None);
        assert_eq!(hetero.band_to_f32(0, 2), Some(vec![10.0, 20.0]));
        assert_eq!(hetero.band_to_f32(1, 2), Some(vec![5.0, 6.0]));
        assert_eq!(hetero.band_to_f32(2, 2), Some(vec![5.0, 9.0]));
        assert_eq!(hetero.band_to_f32(3, 2), None);
    }

    #[test]
    fn raster_mask_validity_and_alpha_helpers() {
        let all_valid = RasterMask::AllValid;
        assert!(all_valid.is_all_valid());
        assert_eq!(all_valid.as_alpha_slice(), None);
        assert_eq!(all_valid.to_alpha_vec(4), vec![255, 255, 255, 255]);

        let opaque = RasterMask::AlphaU8(vec![255, 255, 255]);
        assert!(opaque.is_all_valid());
        assert_eq!(opaque.as_alpha_slice(), Some(&[255, 255, 255][..]));
        assert_eq!(opaque.to_alpha_vec(3), vec![255, 255, 255]);

        let partial = RasterMask::AlphaU8(vec![255, 0, 255]);
        assert!(!partial.is_all_valid());
        assert_eq!(partial.as_alpha_slice(), Some(&[255, 0, 255][..]));
        assert_eq!(partial.to_alpha_vec(3), vec![255, 0, 255]);
    }

    #[test]
    fn band_meta_default_and_raster_buffer_dimensions() {
        let meta = BandMeta::default();
        assert_eq!(meta.name, "");
        assert_eq!(meta.source_sample_type, SampleType::Float32);
        assert_eq!(meta.nodata, None);
        assert_eq!(meta.scale, 1.0);
        assert_eq!(meta.offset, 0.0);
        assert_eq!(meta.description, None);
        assert_eq!(meta.wavelength, None);
        assert_eq!(meta.colorinterp, None);

        let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 2.0], CrsModel::Geographic, 4, 2).unwrap();
        let buf = RasterBuffer {
            geobox,
            storage: RasterStorage::ContiguousChw {
                bands: 2,
                data: RasterPlanes::from_f32_planes(&[
                    &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                    &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
                ]),
            },
            mask: RasterMask::AllValid,
            band_meta: vec![meta.clone(), meta],
        };
        assert_eq!(buf.width(), 4);
        assert_eq!(buf.height(), 2);
        assert_eq!(buf.pixels(), 8);
        assert_eq!(buf.bands(), 2);
        assert!(buf.is_contiguous_chw());
        assert_eq!(
            buf.band_f32_slice(0),
            Some(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0][..])
        );
        assert_eq!(
            buf.band_to_f32(1),
            Some(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
        );
        assert_eq!(buf.band_f32_slice(2), None);
    }

    #[test]
    fn chw_shape_and_raw_chw_validate_and_widen() {
        let shape = ChwShape::new(2, 2, 3);
        assert_eq!(shape.pixels(), Some(6));
        assert_eq!(shape.samples(), Some(12));
        assert_eq!(shape.byte_len(4), Some(48));
        assert_eq!(shape.byte_len(8), Some(96));
        assert_eq!(shape.validate_byte_len(8, 96).unwrap(), 96);
        assert!(shape.validate_byte_len(8, 48).is_err());

        // Overflow must return None / Err rather than wrapping.
        let huge = ChwShape::new(usize::MAX, 2, 2);
        assert_eq!(huge.byte_len(8), None);
        assert!(huge.validate_byte_len(8, 0).is_err());

        let f32_vals: Vec<f32> = (1..=12).map(|v| v as f32 + 0.25).collect();
        let raw_f32 = Bytes::from_iter(f32_vals.iter().flat_map(|v| v.to_le_bytes()));
        let chw = RawChw::from_f32_bytes(shape, raw_f32).unwrap();
        let widened = chw.widen_f32_to_f64().unwrap();
        assert_eq!(widened.scalar_bytes, 8);
        assert_eq!(widened.bytes.len(), 96);
        let decoded: Vec<f64> = widened
            .bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect();
        let expected: Vec<f64> = f32_vals.iter().map(|&v| f64::from(v)).collect();
        assert_eq!(decoded, expected);

        // Continuous alpha mask preserved in widened <f8 NPY
        let alpha = [255.0f32, 128.0, 64.0, 0.0, 200.0, 10.0];
        let npy = chw
            .encode_npy_f64_with_alpha_mask(Some(&alpha), true)
            .unwrap();
        assert!(npy.starts_with(b"\x93NUMPY"));
        let hdr_len = u16::from_le_bytes([npy[8], npy[9]]) as usize;
        let hdr = std::str::from_utf8(&npy[10..10 + hdr_len]).unwrap();
        assert!(hdr.contains("<f8"), "expected <f8 header, got: {hdr}");
        assert!(hdr.contains("(3, 2, 3)"), "expected (3, 2, 3), got: {hdr}");
        let body = &npy[10 + hdr_len..];
        assert_eq!(body.len(), 3 * 6 * 8);
        let mask_vals: Vec<f64> = body[12 * 8..]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect();
        assert_eq!(mask_vals, vec![255.0, 128.0, 64.0, 0.0, 200.0, 10.0]);
    }

    #[test]
    fn band_to_f64_preserves_f64_precision_bit_exact() {
        let precise = 1.0_f64 + 2.0_f64.powi(-40);
        let planes = RasterPlanes::F64(vec![precise, -precise]);
        let got = planes.band_to_f64(0, 2).unwrap();
        assert_eq!(got[0].to_bits(), precise.to_bits());
        assert_eq!(got[1].to_bits(), (-precise).to_bits());
    }
}
