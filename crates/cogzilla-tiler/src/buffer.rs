//! Contiguous `(C, H, W)` typed raster cube (`RasterBuffer`) aligned to a [`GeoBox`].

use cogzilla_codec::AlignedF32Slab;
use cogzilla_raster::SampleType;
use cogzilla_tms::GeoBox;

/// Single contiguous `(C, H, W)` typed allocation for homogeneous multi-band reads,
/// guaranteeing zero-copy handoff to `cogzilla-py` (`PyArray3`, `__dlpack__`; #859)
/// and SafeTensors (#858).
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

    /// Zero-copy `&[f32]` view of band `band` when the underlying storage is `F32`.
    pub fn band_f32_slice(&self, band: usize, pixels: usize) -> Option<&[f32]> {
        let Self::F32(s) = self else {
            return None;
        };
        let start = band.checked_mul(pixels)?;
        let end = start.checked_add(pixels)?;
        s.as_slice().get(start..end)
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
}
