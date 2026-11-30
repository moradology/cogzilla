//! Format-agnostic block layout and compression vocabulary for tile/strip decoding and encoding.

use cogzilla_raster::SampleType;

/// Byte order of multibyte raster samples (`II` little-endian vs `MM` big-endian).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ByteOrder {
    Little,
    Big,
}

/// Raster block compression scheme (TIFF Tag 259).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Compression {
    #[default]
    None,
    Lzw,
    Jpeg,
    Deflate,
    PackBits,
    Zstd,
    Webp,
    Jxl,
    Lerc,
    LercDeflate,
    LercZstd,
}

impl Compression {
    /// TIFF Tag 259 (`Compression`) numeric code.
    #[inline]
    pub const fn tiff_code(self) -> u16 {
        match self {
            Self::None => 1,
            Self::Lzw => 5,
            Self::Jpeg => 7,
            Self::Deflate => 8,
            Self::PackBits => 32773,
            Self::Lerc | Self::LercDeflate | Self::LercZstd => 34887,
            Self::Zstd => 50000,
            Self::Webp => 50001,
            Self::Jxl => 50002,
        }
    }
}

/// Mathematical predictor applied before compression / undone after decompression (TIFF Tag 317).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Predictor {
    #[default]
    None,
    HorizontalInt,
    FloatingPoint,
}

impl Predictor {
    /// TIFF Tag 317 (`Predictor`) numeric code (`1`, `2`, or `3`).
    #[inline]
    pub const fn tiff_code(self) -> u16 {
        match self {
            Self::None => 1,
            Self::HorizontalInt => 2,
            Self::FloatingPoint => 3,
        }
    }
}

/// Sample storage order within a raster block (TIFF Tag 284).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlanarConfig {
    /// Pixel-interleaved: `[b0, b1, b2, ...]` per pixel (TIFF value 1).
    Chunky,
    /// Band-separate: separate tile plane per band (TIFF value 2).
    Planar,
}

/// Self-contained block layout parameters read by [`crate::decode_tile`] and its row-bounded
/// variants. Built once per IFD at parse time and borrowed with zero per-block copies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockLayout {
    pub tile_width: u32,
    pub tile_height: u32,
    pub sample_type: SampleType,
    pub samples_per_pixel: u16,
    pub planar_config: PlanarConfig,
    pub compression: Compression,
    pub predictor: Predictor,
    pub byte_order: ByteOrder,
    /// `PhotometricInterpretation` tag (262): 1=MinIsBlack, 2=RGB, 6=YCbCr, etc.
    pub photometric: u16,
    /// `ExtraSamples` tag (338): 1=AssociatedAlpha, 2=UnassociatedAlpha.
    pub extra_samples: Vec<u16>,
    /// Shared JPEG quantization/Huffman tables from tag 347 (`JPEGTables`).
    pub jpeg_tables: Option<Box<[u8]>>,
    /// True if this block comes from a strip-organized layout rather than tiled.
    pub is_stripped: bool,
}

/// Self-contained block layout parameters for an internal transparency mask block
/// (`NewSubfileType & 4 != 0`), borrowed by [`crate::decode_mask_tile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskBlockLayout {
    pub tile_width: u32,
    pub tile_height: u32,
    pub bits_per_sample: u16,
    pub compression: Compression,
    pub predictor: Predictor,
}
