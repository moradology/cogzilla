//! TIFF, GeoTIFF, and GDAL tag IDs and TIFF field type constants.
//!
//! Exposed publicly so downstream crates (such as GeoTIFF writers, inspectors, and embedders)
//! can reference standard tag and field-type IDs by name instead of magic numbers.

// ---------------------------------------------------------------------------
// Baseline & Extension TIFF Tag IDs
// ---------------------------------------------------------------------------

/// `NewSubfileType` (tag 254): bitmask identifying reduced-resolution overviews (bit 0),
/// multi-page images (bit 1), and transparency masks (bit 2).
pub const TAG_NEW_SUBFILE_TYPE: u16 = 254;
/// `ImageWidth` (tag 256): number of columns in the image.
pub const TAG_IMAGE_WIDTH: u16 = 256;
/// `ImageLength` (tag 257): number of rows in the image.
pub const TAG_IMAGE_LENGTH: u16 = 257;
/// `BitsPerSample` (tag 258): number of bits per component.
pub const TAG_BITS_PER_SAMPLE: u16 = 258;
/// `Compression` (tag 259): compression scheme used on the image data.
pub const TAG_COMPRESSION: u16 = 259;
/// `PhotometricInterpretation` (tag 262): color space of the image data.
pub const TAG_PHOTOMETRIC: u16 = 262;
/// `StripOffsets` (tag 273): byte offset of each strip.
pub const TAG_STRIP_OFFSETS: u16 = 273;
/// `SamplesPerPixel` (tag 277): number of components per pixel.
pub const TAG_SAMPLES_PER_PIXEL: u16 = 277;
/// `RowsPerStrip` (tag 278): number of rows per strip.
pub const TAG_ROWS_PER_STRIP: u16 = 278;
/// `StripByteCounts` (tag 279): compressed byte count of each strip.
pub const TAG_STRIP_BYTE_COUNTS: u16 = 279;
/// `PlanarConfiguration` (tag 284): chunky (1) vs planar (2) storage.
pub const TAG_PLANAR_CONFIG: u16 = 284;
/// `Predictor` (tag 317): mathematical operator applied before encoding.
pub const TAG_PREDICTOR: u16 = 317;
/// `ColorMap` (tag 320): RGB palette lookup table.
pub const TAG_COLOR_MAP: u16 = 320;
/// `TileWidth` (tag 322): tile width in pixels.
pub const TAG_TILE_WIDTH: u16 = 322;
/// `TileLength` (tag 323): tile height in pixels.
pub const TAG_TILE_LENGTH: u16 = 323;
/// `TileOffsets` (tag 324): byte offset of each tile.
pub const TAG_TILE_OFFSETS: u16 = 324;
/// `TileByteCounts` (tag 325): compressed byte count of each tile.
pub const TAG_TILE_BYTE_COUNTS: u16 = 325;
/// `ExtraSamples` (tag 338): description of extra components (e.g., alpha).
pub const TAG_EXTRA_SAMPLES: u16 = 338;
/// `SampleFormat` (tag 339): how to interpret each data sample (uint, int, float, complex).
pub const TAG_SAMPLE_FORMAT: u16 = 339;
/// `JPEGTables` (tag 347): shared JPEG quantization/Huffman tables.
pub const TAG_JPEG_TABLES: u16 = 347;
/// `YCbCrCoefficients` (tag 529): `[LumaRed, LumaGreen, LumaBlue]` transformation coefficients.
pub const TAG_YCBCR_COEFFICIENTS: u16 = 529;
/// `YCbCrSubSampling` (tag 530): horizontal and vertical chroma subsampling factors `[horiz, vert]`.
pub const TAG_YCBCR_SUBSAMPLING: u16 = 530;
/// `ReferenceBlackWhite` (tag 532): 6 rationals `[refBlackY, refWhiteY, refBlackCb, refWhiteCb, refBlackCr, refWhiteCr]`.
pub const TAG_REFERENCE_BLACK_WHITE: u16 = 532;

// ---------------------------------------------------------------------------
// GeoTIFF, GDAL, LERC & RPC Tag IDs
// ---------------------------------------------------------------------------

/// `ModelPixelScaleTag` (tag 33550): `(ScaleX, ScaleY, ScaleZ)` pixel scale in model units.
pub const TAG_MODEL_PIXEL_SCALE: u16 = 33550;
/// `ModelTiepointTag` (tag 33922): `(I, J, K, X, Y, Z)` raster-to-model tiepoints / GCPs.
pub const TAG_MODEL_TIEPOINT: u16 = 33922;
/// `ModelTransformationTag` (tag 34264): 4x4 affine transformation matrix.
pub const TAG_MODEL_TRANSFORMATION: u16 = 34264;
/// `GeoKeyDirectoryTag` (tag 34735): GeoTIFF GeoKey directory entries.
pub const TAG_GEO_KEY_DIRECTORY: u16 = 34735;
/// `GeoDoubleParamsTag` (tag 34736): double-precision parameter values referenced by GeoKeys.
pub const TAG_GEO_DOUBLE_PARAMS: u16 = 34736;
/// `GeoAsciiParamsTag` (tag 34737): ASCII parameter values referenced by GeoKeys.
pub const TAG_GEO_ASCII_PARAMS: u16 = 34737;
/// `GDAL_METADATA` (tag 42112): XML metadata items (scale, offset, descriptions, RPC, etc.).
/// `SubIFDs` (tag 330): offsets of child IFDs (PROJ GTG subgrids, #789).
pub const TAG_SUB_IFDS: u16 = 330;
pub const TAG_GDAL_METADATA: u16 = 42112;
/// `GDAL_NODATA` (tag 42113): ASCII representation of the nodata value.
pub const TAG_GDAL_NODATA: u16 = 42113;
/// `LercParameters` (tag 50674): LERC version and additional compression code (Deflate/Zstd).
pub const TAG_LERC_PARAMETERS: u16 = 50674;
/// `RPCCoefficientTag` (tag 50844): 92 double-precision RPC00B sensor model coefficients.
pub const TAG_RPC_COEFFICIENT: u16 = 50844;

// ---------------------------------------------------------------------------
// TIFF & BigTIFF Field Types
// ---------------------------------------------------------------------------

/// 8-bit unsigned integer (`BYTE`, type 1).
pub const TYPE_BYTE: u16 = 1;
/// 8-bit byte containing a 7-bit ASCII code (`ASCII`, type 2).
pub const TYPE_ASCII: u16 = 2;
/// 16-bit unsigned integer (`SHORT`, type 3).
pub const TYPE_SHORT: u16 = 3;
/// 32-bit unsigned integer (`LONG`, type 4).
pub const TYPE_LONG: u16 = 4;
/// Two `LONG`s representing a fraction (`RATIONAL`, type 5).
pub const TYPE_RATIONAL: u16 = 5;
/// 8-bit signed integer (`SBYTE`, type 6).
pub const TYPE_SBYTE: u16 = 6;
/// 8-bit opaque byte (`UNDEFINED`, type 7).
pub const TYPE_UNDEFINED: u16 = 7;
/// 16-bit signed integer (`SSHORT`, type 8).
pub const TYPE_SSHORT: u16 = 8;
/// 32-bit signed integer (`SLONG`, type 9).
pub const TYPE_SLONG: u16 = 9;
/// Two `SLONG`s representing a signed fraction (`SRATIONAL`, type 10).
pub const TYPE_SRATIONAL: u16 = 10;
/// 32-bit IEEE floating point (`FLOAT`, type 11).
pub const TYPE_FLOAT: u16 = 11;
/// 64-bit IEEE floating point (`DOUBLE`, type 12).
pub const TYPE_DOUBLE: u16 = 12;
/// 32-bit unsigned IFD offset (`IFD`, type 13).
pub const TYPE_IFD: u16 = 13;
/// BigTIFF 64-bit unsigned integer (`LONG8`, type 16).
pub const TYPE_LONG8: u16 = 16;
/// BigTIFF 64-bit signed integer (`SLONG8`, type 17).
pub const TYPE_SLONG8: u16 = 17;
/// BigTIFF 64-bit unsigned IFD offset (`IFD8`, type 18).
pub const TYPE_IFD8: u16 = 18;
