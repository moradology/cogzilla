use cogzilla_raster::{Affine2D, SampleType};

use crate::gdal_meta::{extract_gdal_rpc_items, parse_gdal_metadata};
use crate::tags::*;
use crate::types::{
    BlockLayout, ByteOrder, CogIndex, Compression, GeoKeys, Georef, IfdMeta, MaskBlockLayout, MaskIfdMeta,
    PlanarConfig, Predictor, TiffError, photometric_name,
};

// Defensive parser caps against hostile BigTIFF/TIFF overflows and OOMs
const MAX_IFD_ENTRIES: u64 = 65_536;
const MAX_TAG_ARRAY_BYTES: u64 = 32 * 1024 * 1024;
const MAX_COG_METADATA_BYTES: usize = 64 * 1024 * 1024;
const MAX_JPEG_TABLES_BYTES: usize = 64 * 1024;
const MAX_SAMPLES_PER_PIXEL: u16 = 1024;

#[inline(always)]
fn type_size(ty: u16) -> Option<u64> {
    match ty {
        TYPE_BYTE | TYPE_ASCII | TYPE_SBYTE | TYPE_UNDEFINED => Some(1),
        TYPE_SHORT | TYPE_SSHORT => Some(2),
        TYPE_LONG | TYPE_SLONG | TYPE_FLOAT | TYPE_IFD => Some(4),
        TYPE_RATIONAL | TYPE_SRATIONAL | TYPE_DOUBLE | TYPE_LONG8 | TYPE_SLONG8 | TYPE_IFD8 => {
            Some(8)
        }
        _ => None,
    }
}

#[inline(always)]
fn is_recognized_tag(tag: u16) -> bool {
    matches!(
        tag,
        TAG_NEW_SUBFILE_TYPE
            | TAG_IMAGE_WIDTH
            | TAG_IMAGE_LENGTH
            | TAG_BITS_PER_SAMPLE
            | TAG_COMPRESSION
            | TAG_PHOTOMETRIC
            | TAG_STRIP_OFFSETS
            | TAG_SAMPLES_PER_PIXEL
            | TAG_ROWS_PER_STRIP
            | TAG_STRIP_BYTE_COUNTS
            | TAG_PLANAR_CONFIG
            | TAG_PREDICTOR
            | TAG_COLOR_MAP
            | TAG_TILE_WIDTH
            | TAG_TILE_LENGTH
            | TAG_TILE_OFFSETS
            | TAG_TILE_BYTE_COUNTS
            | TAG_EXTRA_SAMPLES
            | TAG_SAMPLE_FORMAT
            | TAG_JPEG_TABLES
            | TAG_YCBCR_COEFFICIENTS
            | TAG_YCBCR_SUBSAMPLING
            | TAG_REFERENCE_BLACK_WHITE
            | TAG_MODEL_PIXEL_SCALE
            | TAG_MODEL_TIEPOINT
            | TAG_MODEL_TRANSFORMATION
            | TAG_GEO_KEY_DIRECTORY
            | TAG_GEO_DOUBLE_PARAMS
            | TAG_GEO_ASCII_PARAMS
            | TAG_GDAL_METADATA
            | TAG_GDAL_NODATA
            | TAG_LERC_PARAMETERS
            | TAG_RPC_COEFFICIENT
    )
}

#[derive(Clone, Copy)]
enum Backing<'a> {
    Contiguous(&'a [u8]),
    Sparse(&'a [(u64, Vec<u8>)]),
}

impl<'a> Backing<'a> {
    #[inline(always)]
    fn need(&self, offset: u64, len: u64) -> Result<&'a [u8], TiffError> {
        let end = offset
            .checked_add(len)
            .ok_or(TiffError::Corrupt("offset overflow"))?;
        match *self {
            Self::Contiguous(buf) => {
                if end > buf.len() as u64 {
                    return Err(TiffError::NeedMoreBytes {
                        required: end,
                        available: buf.len() as u64,
                    });
                }
                Ok(&buf[offset as usize..end as usize])
            }
            Self::Sparse(chunks) => {
                for (base, data) in chunks {
                    let chunk_end = base.saturating_add(data.len() as u64);
                    if offset >= *base && end <= chunk_end {
                        let s = (offset - *base) as usize;
                        let e = (end - *base) as usize;
                        return Ok(&data[s..e]);
                    }
                }
                Err(TiffError::NeedRange { offset, end })
            }
        }
    }
}

struct Reader<'a> {
    backing: Backing<'a>,
    bo: ByteOrder,
}

impl<'a> Reader<'a> {
    #[inline(always)]
    fn need(&self, offset: u64, len: u64) -> Result<&'a [u8], TiffError> {
        self.backing.need(offset, len)
    }

    #[inline(always)]
    fn u16_at(&self, offset: u64) -> Result<u16, TiffError> {
        let b = self.need(offset, 2)?;
        let arr = [b[0], b[1]];
        Ok(match self.bo {
            ByteOrder::Little => u16::from_le_bytes(arr),
            ByteOrder::Big => u16::from_be_bytes(arr),
        })
    }

    #[inline(always)]
    fn u32_at(&self, offset: u64) -> Result<u32, TiffError> {
        let b = self.need(offset, 4)?;
        let arr = [b[0], b[1], b[2], b[3]];
        Ok(match self.bo {
            ByteOrder::Little => u32::from_le_bytes(arr),
            ByteOrder::Big => u32::from_be_bytes(arr),
        })
    }

    #[inline(always)]
    fn u64_at(&self, offset: u64) -> Result<u64, TiffError> {
        let b = self.need(offset, 8)?;
        let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
        Ok(match self.bo {
            ByteOrder::Little => u64::from_le_bytes(arr),
            ByteOrder::Big => u64::from_be_bytes(arr),
        })
    }
}

#[inline]
fn decode_chunks<const N: usize, T>(
    bytes: &[u8],
    bo: ByteOrder,
    from_le: fn([u8; N]) -> T,
    from_be: fn([u8; N]) -> T,
    out: &mut Vec<T>,
) {
    let f = match bo {
        ByteOrder::Little => from_le,
        ByteOrder::Big => from_be,
    };
    out.extend(bytes.as_chunks::<N>().0.iter().copied().map(f));
}

/// Scalar element types that can be decoded from a TIFF tag array via [`TagEntry::read_typed_vec`].
trait TiffScalar: Sized {
    fn wire_size(ty: u16) -> Result<u64, TiffError>;
    fn decode_slice(
        ty: u16,
        bo: ByteOrder,
        bytes: &[u8],
        out: &mut Vec<Self>,
    ) -> Result<(), TiffError>;
}

impl TiffScalar for u16 {
    fn wire_size(ty: u16) -> Result<u64, TiffError> {
        match ty {
            TYPE_SHORT => Ok(2),
            _ => Err(TiffError::Corrupt("expected SHORT array")),
        }
    }

    fn decode_slice(
        _ty: u16,
        bo: ByteOrder,
        bytes: &[u8],
        out: &mut Vec<Self>,
    ) -> Result<(), TiffError> {
        decode_chunks(bytes, bo, u16::from_le_bytes, u16::from_be_bytes, out);
        Ok(())
    }
}

impl TiffScalar for u32 {
    fn wire_size(ty: u16) -> Result<u64, TiffError> {
        match ty {
            TYPE_SHORT => Ok(2),
            TYPE_LONG | TYPE_IFD => Ok(4),
            TYPE_LONG8 | TYPE_IFD8 => Ok(8),
            _ => Err(TiffError::Corrupt("unexpected byte count array type")),
        }
    }

    fn decode_slice(
        ty: u16,
        bo: ByteOrder,
        bytes: &[u8],
        out: &mut Vec<Self>,
    ) -> Result<(), TiffError> {
        match ty {
            TYPE_SHORT => decode_chunks(
                bytes,
                bo,
                |b| u16::from_le_bytes(b) as u32,
                |b| u16::from_be_bytes(b) as u32,
                out,
            ),
            TYPE_LONG | TYPE_IFD => {
                decode_chunks(bytes, bo, u32::from_le_bytes, u32::from_be_bytes, out);
            }
            TYPE_LONG8 | TYPE_IFD8 => {
                for &arr in bytes.as_chunks::<8>().0 {
                    let v = match bo {
                        ByteOrder::Little => u64::from_le_bytes(arr),
                        ByteOrder::Big => u64::from_be_bytes(arr),
                    };
                    out.push(
                        u32::try_from(v)
                            .map_err(|_| TiffError::Corrupt("tile byte count exceeds u32"))?,
                    );
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}

impl TiffScalar for u64 {
    fn wire_size(ty: u16) -> Result<u64, TiffError> {
        match ty {
            TYPE_SHORT => Ok(2),
            TYPE_LONG | TYPE_IFD => Ok(4),
            TYPE_LONG8 | TYPE_IFD8 => Ok(8),
            _ => Err(TiffError::Corrupt("unexpected integer array type")),
        }
    }

    fn decode_slice(
        ty: u16,
        bo: ByteOrder,
        bytes: &[u8],
        out: &mut Vec<Self>,
    ) -> Result<(), TiffError> {
        match ty {
            TYPE_SHORT => decode_chunks(
                bytes,
                bo,
                |b| u16::from_le_bytes(b) as u64,
                |b| u16::from_be_bytes(b) as u64,
                out,
            ),
            TYPE_LONG | TYPE_IFD => decode_chunks(
                bytes,
                bo,
                |b| u32::from_le_bytes(b) as u64,
                |b| u32::from_be_bytes(b) as u64,
                out,
            ),
            TYPE_LONG8 | TYPE_IFD8 => {
                decode_chunks(bytes, bo, u64::from_le_bytes, u64::from_be_bytes, out);
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}

impl TiffScalar for f64 {
    fn wire_size(ty: u16) -> Result<u64, TiffError> {
        match ty {
            TYPE_DOUBLE => Ok(8),
            _ => Err(TiffError::Corrupt("expected DOUBLE array")),
        }
    }

    fn decode_slice(
        _ty: u16,
        bo: ByteOrder,
        bytes: &[u8],
        out: &mut Vec<Self>,
    ) -> Result<(), TiffError> {
        decode_chunks(bytes, bo, f64::from_le_bytes, f64::from_be_bytes, out);
        Ok(())
    }
}

struct TagEntry {
    tag: u16,
    ty: u16,
    count: u64,
    /// Byte offset in file where the tag values reside (either inline inside IFD or out-of-line).
    value_offset: u64,
}

impl TagEntry {
    fn read_u64_scalar(&self, r: &Reader<'_>) -> Result<u64, TiffError> {
        if self.count == 0 {
            return Err(TiffError::Corrupt("empty scalar integer tag"));
        }
        match self.ty {
            TYPE_SHORT => Ok(r.u16_at(self.value_offset)? as u64),
            TYPE_LONG | TYPE_IFD => Ok(r.u32_at(self.value_offset)? as u64),
            TYPE_LONG8 | TYPE_IFD8 => r.u64_at(self.value_offset),
            _ => Err(TiffError::Corrupt("unexpected scalar integer tag type")),
        }
    }

    fn read_typed_vec<T: TiffScalar>(&self, r: &Reader<'_>) -> Result<Vec<T>, TiffError> {
        let wire_sz = T::wire_size(self.ty)?;
        let wire_bytes = self
            .count
            .checked_mul(wire_sz)
            .filter(|&b| b <= MAX_TAG_ARRAY_BYTES)
            .ok_or(TiffError::Corrupt("TIFF array size overflow"))?;
        let out_elem_sz = std::mem::size_of::<T>() as u64;
        if self
            .count
            .checked_mul(out_elem_sz)
            .is_none_or(|b| b > MAX_TAG_ARRAY_BYTES)
        {
            return Err(TiffError::Corrupt("TIFF array output size overflow"));
        }
        let bytes = r.need(self.value_offset, wire_bytes)?;
        let mut out = Vec::with_capacity(self.count as usize);
        T::decode_slice(self.ty, r.bo, bytes, &mut out)?;
        Ok(out)
    }

    fn read_ascii(&self, r: &Reader<'_>) -> Result<String, TiffError> {
        if !matches!(self.ty, TYPE_ASCII | TYPE_BYTE | TYPE_UNDEFINED) {
            return Err(TiffError::Corrupt(
                "unexpected TIFF field type for ASCII tag",
            ));
        }
        if self.count > MAX_TAG_ARRAY_BYTES {
            return Err(TiffError::Corrupt("ASCII tag exceeds max size"));
        }
        let bytes = r.need(self.value_offset, self.count)?;
        let trimmed = bytes.split(|&b| b == 0).next().unwrap_or(bytes);
        Ok(String::from_utf8_lossy(trimmed).trim().to_string())
    }

    fn read_bytes(&self, r: &Reader<'_>) -> Result<Box<[u8]>, TiffError> {
        if self.count > MAX_TAG_ARRAY_BYTES {
            return Err(TiffError::Corrupt("byte tag exceeds max size"));
        }
        let bytes = r.need(self.value_offset, self.count)?;
        Ok(bytes.to_vec().into_boxed_slice())
    }

    fn read_rationals(&self, r: &Reader<'_>) -> Result<Vec<(u32, u32)>, TiffError> {
        if self.ty != TYPE_RATIONAL {
            return Err(TiffError::Corrupt(
                "unexpected TIFF field type for RATIONAL tag",
            ));
        }
        let total = self
            .count
            .checked_mul(8)
            .ok_or(TiffError::Corrupt("RATIONAL tag byte count overflow"))?;
        if total > MAX_TAG_ARRAY_BYTES {
            return Err(TiffError::Corrupt("RATIONAL tag exceeds max size"));
        }
        let bytes = r.need(self.value_offset, total)?;
        let mut out = Vec::with_capacity(self.count as usize);
        for chunk in bytes.chunks_exact(8) {
            let num_bytes = [chunk[0], chunk[1], chunk[2], chunk[3]];
            let den_bytes = [chunk[4], chunk[5], chunk[6], chunk[7]];
            let (num, den) = match r.bo {
                ByteOrder::Little => (u32::from_le_bytes(num_bytes), u32::from_le_bytes(den_bytes)),
                ByteOrder::Big => (u32::from_be_bytes(num_bytes), u32::from_be_bytes(den_bytes)),
            };
            out.push((num, den));
        }
        Ok(out)
    }
}

fn parse_geo_keys(
    raw_keys: &[u16],
    double_params: &[f64],
    ascii_params: Option<&[u8]>,
) -> GeoKeys {
    let mut gk = GeoKeys::default();
    if raw_keys.len() < 4 {
        return gk;
    }
    let num_keys = raw_keys[3] as usize;
    for i in 0..num_keys {
        let base = 4 + i * 4;
        if base + 3 >= raw_keys.len() {
            break;
        }
        let key_id = raw_keys[base];
        let tiff_tag_loc = raw_keys[base + 1];
        let count = raw_keys[base + 2];
        let val_or_offset = raw_keys[base + 3];

        let get_double = || -> Option<f64> {
            if tiff_tag_loc == TAG_GEO_DOUBLE_PARAMS {
                double_params.get(val_or_offset as usize).copied()
            } else {
                None
            }
        };

        let get_ascii = || -> Option<String> {
            if tiff_tag_loc == TAG_GEO_ASCII_PARAMS {
                let bytes = ascii_params?;
                let start = val_or_offset as usize;
                let end = start.checked_add(count as usize)?;
                let slice = bytes.get(start..end)?;
                let up_to_nul = slice.split(|&b| b == 0).next().unwrap_or(slice);
                let text = String::from_utf8_lossy(up_to_nul);
                let trimmed = text.trim_end_matches('|').trim();
                (!trimmed.is_empty()).then(|| trimmed.to_string())
            } else {
                None
            }
        };

        match key_id {
            1024 if tiff_tag_loc == 0 => gk.model_type = Some(val_or_offset),
            1025 if tiff_tag_loc == 0 => gk.raster_type = Some(val_or_offset),
            1026 => gk.gt_citation = get_ascii(),
            2048 if tiff_tag_loc == 0 => gk.geographic_type = Some(val_or_offset),
            2050 if tiff_tag_loc == 0 => gk.geodetic_datum = Some(val_or_offset),
            2051 if tiff_tag_loc == 0 => gk.prime_meridian = Some(val_or_offset),
            2054 if tiff_tag_loc == 0 => gk.geog_angular_units = Some(val_or_offset),
            2056 if tiff_tag_loc == 0 => gk.ellipsoid = Some(val_or_offset),
            2057 => gk.semi_major_axis = get_double(),
            2058 => gk.semi_minor_axis = get_double(),
            2059 => gk.inv_flattening = get_double(),
            2061 => gk.prime_meridian_long = get_double(),
            3072 if tiff_tag_loc == 0 => gk.projected_cs_type = Some(val_or_offset),
            3073 => gk.pcs_citation = get_ascii(),
            3074 if tiff_tag_loc == 0 => gk.projection_code = Some(val_or_offset),
            3075 if tiff_tag_loc == 0 => gk.proj_coord_trans = Some(val_or_offset),
            3076 if tiff_tag_loc == 0 => gk.proj_linear_units = Some(val_or_offset),
            3078 => gk.std_parallel_1 = get_double(),
            3079 => gk.std_parallel_2 = get_double(),
            3080 => gk.nat_origin_long = get_double(),
            3081 => gk.nat_origin_lat = get_double(),
            3082 => gk.false_easting = get_double(),
            3083 => gk.false_northing = get_double(),
            3084 => gk.false_origin_long = get_double(),
            3085 => gk.false_origin_lat = get_double(),
            3086 => gk.false_origin_easting = get_double(),
            3087 => gk.false_origin_northing = get_double(),
            3088 => gk.center_long = get_double(),
            3089 => gk.center_lat = get_double(),
            3090 => gk.center_easting = get_double(),
            3091 => gk.center_northing = get_double(),
            3092 => gk.scale_at_nat_origin = get_double(),
            3093 => gk.scale_at_center = get_double(),
            3094 => gk.azimuth_angle = get_double(),
            3095 => gk.straight_vert_pole_long = get_double(),
            3096 => gk.rectified_grid_angle = get_double(),
            4096 if tiff_tag_loc == 0 => gk.vertical_type = Some(val_or_offset),
            4099 if tiff_tag_loc == 0 => gk.vertical_units = Some(val_or_offset),
            _ => {}
        }
    }
    gk
}

fn parse_ifd_entries(
    r: &Reader<'_>,
    ifd_offset: u64,
    is_bigtiff: bool,
) -> Result<(Vec<TagEntry>, u64), TiffError> {
    let (num_entries, entries_start, entry_size, inline_limit) = if is_bigtiff {
        let n = r.u64_at(ifd_offset)?;
        (n, ifd_offset + 8, 20u64, 8u64)
    } else {
        let n = r.u16_at(ifd_offset)? as u64;
        (n, ifd_offset + 2, 12u64, 4u64)
    };

    if num_entries > MAX_IFD_ENTRIES {
        return Err(TiffError::Corrupt("IFD entry count exceeds limit"));
    }
    let entries_bytes = num_entries
        .checked_mul(entry_size)
        .ok_or(TiffError::Corrupt("IFD entries byte size overflow"))?;
    let next_ifd_pos = entries_start
        .checked_add(entries_bytes)
        .ok_or(TiffError::Corrupt("IFD offset overflow"))?;
    let next_ifd_size = if is_bigtiff { 8u64 } else { 4u64 };
    let total_ifd_bytes = next_ifd_pos
        .checked_sub(ifd_offset)
        .and_then(|d| d.checked_add(next_ifd_size))
        .ok_or(TiffError::Corrupt("IFD size overflow"))?;
    let _ = r.need(ifd_offset, total_ifd_bytes)?;

    let mut entries = Vec::with_capacity(num_entries as usize);
    for i in 0..num_entries {
        let off = entries_start + i * entry_size;
        let tag = r.u16_at(off)?;
        let ty = r.u16_at(off + 2)?;
        let (count, val_field_off) = if is_bigtiff {
            (r.u64_at(off + 4)?, off + 12)
        } else {
            (r.u32_at(off + 4)? as u64, off + 8)
        };
        let total_bytes = type_size(ty).unwrap_or(0).saturating_mul(count);
        let value_offset = if total_bytes <= inline_limit {
            val_field_off
        } else if is_bigtiff {
            r.u64_at(val_field_off)?
        } else {
            r.u32_at(val_field_off)? as u64
        };
        entries.push(TagEntry {
            tag,
            ty,
            count,
            value_offset,
        });
    }

    let next_ifd = if is_bigtiff {
        r.u64_at(next_ifd_pos)?
    } else {
        r.u32_at(next_ifd_pos)? as u64
    };

    Ok((entries, next_ifd))
}

/// Parse a TIFF/BigTIFF header, all overview IFDs, GeoKeys, and tile offset tables
/// from a prefix slice (e.g., `mmap` slice or in-memory buffer).
///
/// If an IFD or tag array lies beyond `bytes.len()`, returns `Err(TiffError::NeedMoreBytes { required, .. })`.
pub fn parse_cog(bytes: &[u8]) -> Result<CogIndex, TiffError> {
    if bytes.len() < 8 {
        return Err(TiffError::NeedMoreBytes {
            required: 16,
            available: bytes.len() as u64,
        });
    }
    parse_cog_with_backing(Backing::Contiguous(bytes))
}

/// Read the original GDAL_NODATA text when rewriting a TIFF without changing dtype.
#[cfg(feature = "writer")]
pub(crate) fn read_nodata_tag(bytes: &[u8], index: &CogIndex) -> Result<Option<String>, TiffError> {
    let reader = Reader { backing: Backing::Contiguous(bytes), bo: index.byte_order };
    let (entries, _) = parse_ifd_entries(&reader, index.main_ifd_offset, index.is_bigtiff)?;
    entries.iter().find(|entry| entry.tag == TAG_GDAL_NODATA)
        .map(|entry| entry.read_ascii(&reader)).transpose()
}

/// Parse a TIFF/BigTIFF from a set of sparse `(file_offset, bytes)` chunks (e.g. non-COG remote
/// GeoTIFFs whose IFDs live near the end of the file).
///
/// Returns `Err(TiffError::NeedRange { offset, end })` whenever a needed IFD or out-of-line tag
/// array is not covered by any chunk in `chunks`, allowing the caller to jump directly to `offset`
/// with a bounded HTTP Range request instead of reading the intervening pixel data.
/// Result of a multi-range sans-IO sparse TIFF/BigTIFF parse pass.
///
/// Unlike [`parse_cog_sparse`] (which stops at the first missing byte range),
/// [`parse_cog_sparse_batch`] walks every currently-resident IFD directory and collects ALL
/// currently-knowable missing out-of-line tag ranges (plus the next nonresident IFD head) in one
/// pass so remote callers can fetch them in a single parallel/coalesced HTTP wave.
#[derive(Debug)]
pub enum SparseParseResult {
    Complete(Box<CogIndex>),
    NeedsRanges(Vec<(u64, u64)>),
}

/// Multi-range sans-IO sparse TIFF/BigTIFF parser.
pub fn parse_cog_sparse_batch(chunks: &[(u64, Vec<u8>)]) -> Result<SparseParseResult, TiffError> {
    parse_cog_inner(Backing::Sparse(chunks), true)
}

pub fn parse_cog_sparse(chunks: &[(u64, Vec<u8>)]) -> Result<CogIndex, TiffError> {
    parse_cog_with_backing(Backing::Sparse(chunks))
}

struct TiffHeader<'a> {
    reader: Reader<'a>,
    is_bigtiff: bool,
    first_ifd: u64,
}

fn parse_tiff_header(backing: Backing<'_>) -> Result<TiffHeader<'_>, TiffError> {
    let hdr = backing.need(0, 8)?;
    let bo = match &hdr[0..2] {
        b"II" => ByteOrder::Little,
        b"MM" => ByteOrder::Big,
        _ => return Err(TiffError::InvalidHeader),
    };
    let reader = Reader { backing, bo };
    let magic = reader.u16_at(2)?;
    let (is_bigtiff, first_ifd) = match magic {
        42 => (false, reader.u32_at(4)? as u64),
        43 => {
            let offset_size = reader.u16_at(4)?;
            let zero = reader.u16_at(6)?;
            if offset_size != 8 || zero != 0 {
                return Err(TiffError::InvalidHeader);
            }
            (true, reader.u64_at(8)?)
        }
        _ => return Err(TiffError::InvalidHeader),
    };
    Ok(TiffHeader {
        reader,
        is_bigtiff,
        first_ifd,
    })
}

enum ParsedNodata {
    Absent,
    Integer(i128),
    NegativeZero,
    Float(f64),
    Raw(String),
}

/// Cross-IFD state accumulated while walking the TIFF IFD chain.
struct CogParseState {
    ifds: Vec<IfdMeta>,
    ifd_offsets: Vec<u64>,
    mask_ifds: Vec<MaskIfdMeta>,
    geo_keys: GeoKeys,
    nodata: ParsedNodata,
    gdal_metadata_xml: Option<String>,
    color_map: Option<Vec<[u8; 4]>>,
    base_grid: Option<(Affine2D, (u32, u32))>,
    base_gcp_poly: Option<crate::gcp::GcpPoly>,
    georef: Georef,
    rpc: Option<Box<crate::rpc::RpcCoeffs>>,
    total_meta_bytes: usize,
    parsed_tag_bytes: usize,
}

impl CogParseState {
    fn new() -> Self {
        Self {
            ifds: Vec::with_capacity(8),
            ifd_offsets: Vec::with_capacity(8),
            mask_ifds: Vec::new(),
            geo_keys: GeoKeys::default(),
            nodata: ParsedNodata::Absent,
            gdal_metadata_xml: None,
            color_map: None,
            base_grid: None,
            base_gcp_poly: None,
            georef: Georef::Affine,
            rpc: None,
            total_meta_bytes: 0,
            parsed_tag_bytes: 0,
        }
    }

    fn charge_tag(&mut self, count: u64, out_elem_bytes: usize) -> Result<(), TiffError> {
        let bytes = usize::try_from(count)
            .ok()
            .and_then(|n| n.checked_mul(out_elem_bytes))
            .ok_or(TiffError::Corrupt("TIFF tag array size overflow"))?;
        self.parsed_tag_bytes = self.parsed_tag_bytes.saturating_add(bytes);
        if self.parsed_tag_bytes > MAX_COG_METADATA_BYTES {
            return Err(TiffError::Corrupt(
                "cumulative TIFF tag parsing exceeds 64 MiB limit",
            ));
        }
        Ok(())
    }

    fn charge_meta_bytes(&mut self, bytes: usize) -> Result<(), TiffError> {
        self.total_meta_bytes = self.total_meta_bytes.saturating_add(bytes);
        if self.total_meta_bytes > MAX_COG_METADATA_BYTES {
            return Err(TiffError::Corrupt(
                "cumulative TIFF IFD metadata exceeds 64 MiB limit",
            ));
        }
        Ok(())
    }
}

/// GeoTIFF georeferencing tags decoded from a single IFD (only populated on the first image IFD).
#[derive(Default)]
struct RawIfdGeoref {
    rpc_present: bool,
    pixel_scale: Option<Vec<f64>>,
    tiepoint: Option<Vec<f64>>,
    model_transform: Option<Vec<f64>>,
    raw_geo_keys: Option<Vec<u16>>,
    double_params: Vec<f64>,
    ascii_params: Option<Box<[u8]>>,
}

/// All raw tag values decoded from a single IFD before validation and layout resolution.
struct RawIfdTags {
    rpc_tag_doubles: Option<Vec<f64>>,
    subfile_type: u32,
    width: u32,
    height: u32,
    tile_width: u32,
    tile_height: u32,
    samples_per_pixel: u16,
    planar_config: PlanarConfig,
    compression: Compression,
    lerc_additional: u32,
    predictor: Predictor,
    photometric: u16,
    ycbcr_subsampling: Option<[u16; 2]>,
    ycbcr_coefficients: Option<[(u32, u32); 3]>,
    reference_black_white: Option<[(u32, u32); 6]>,
    ycbcr_tags_invalid: bool,
    extra_samples: Vec<u16>,
    jpeg_tables: Option<Box<[u8]>>,
    bits_per_sample: Option<Vec<u16>>,
    sample_format: Option<Vec<u16>>,
    tile_offsets: Option<Box<[u64]>>,
    tile_byte_counts: Option<Box<[u32]>>,
    strip_offsets: Option<Box<[u64]>>,
    strip_byte_counts: Option<Box<[u32]>>,
    rows_per_strip: u32,
    georef: RawIfdGeoref,
    color_map: Option<Vec<[u8; 4]>>,
    gdal_metadata_xml: Option<String>,
    nodata: ParsedNodata,
}

impl Default for RawIfdTags {
    fn default() -> Self {
        Self {
            rpc_tag_doubles: None,
            subfile_type: 0,
            width: 0,
            height: 0,
            tile_width: 0,
            tile_height: 0,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            lerc_additional: 0,
            predictor: Predictor::None,
            photometric: 1,
            ycbcr_subsampling: None,
            ycbcr_coefficients: None,
            reference_black_white: None,
            ycbcr_tags_invalid: false,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            bits_per_sample: None,
            sample_format: None,
            tile_offsets: None,
            tile_byte_counts: None,
            strip_offsets: None,
            strip_byte_counts: None,
            rows_per_strip: 0,
            georef: RawIfdGeoref::default(),
            color_map: None,
            gdal_metadata_xml: None,
            nodata: ParsedNodata::Absent,
        }
    }
}

/// Parse a `GDAL_NODATA` ASCII tag string using GDAL / C `strtod` leading-numeric-prefix
/// semantics.
///
/// - Truncates at the first embedded NUL byte and skips leading whitespace.
/// - Accepts optional leading `+` or `-`.
/// - Recognizes case-insensitive `nan`, `inf`, and `infinity` prefixes (provided the
///   immediately following byte is not ASCII alphabetic, so words like `"info"` are not
///   misread as infinity).
/// - Otherwise scans the longest leading decimal floating-point prefix
///   `[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?` (rolling back an incomplete exponent with
///   no digits, matching C `strtod`).
/// - Returns `None` when the string is empty or has no numeric prefix (e.g. `"none"`).
pub fn parse_gdal_nodata(raw: &str) -> Option<f64> {
    let trimmed = raw.split('\0').next().unwrap_or(raw).trim_start();
    if trimmed.is_empty() {
        return None;
    }

    let bytes = trimmed.as_bytes();
    let (neg, sign_len) = match bytes[0] {
        b'-' => (true, 1usize),
        b'+' => (false, 1usize),
        _ => (false, 0usize),
    };
    let rbytes = &bytes[sign_len..];
    if rbytes.is_empty() {
        return None;
    }

    let starts_keyword = |kw: &[u8]| -> bool {
        rbytes
            .get(..kw.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(kw))
            && rbytes
                .get(kw.len())
                .is_none_or(|b| !b.is_ascii_alphabetic())
    };

    if starts_keyword(b"nan") {
        return Some(f64::NAN);
    }
    if starts_keyword(b"infinity") || starts_keyword(b"inf") {
        return Some(if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }

    let mut i = 0usize;
    let mut has_digits = false;

    while i < rbytes.len() && rbytes[i].is_ascii_digit() {
        has_digits = true;
        i += 1;
    }
    if i < rbytes.len() && rbytes[i] == b'.' {
        i += 1;
        while i < rbytes.len() && rbytes[i].is_ascii_digit() {
            has_digits = true;
            i += 1;
        }
    }
    if !has_digits {
        return None;
    }

    if i < rbytes.len() && matches!(rbytes[i], b'e' | b'E') {
        let mut j = i + 1;
        if j < rbytes.len() && matches!(rbytes[j], b'+' | b'-') {
            j += 1;
        }
        let exp_digits_start = j;
        while j < rbytes.len() && rbytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > exp_digits_start {
            i = j;
        }
    }

    trimmed[..sign_len + i].parse::<f64>().ok()
}

#[inline]
fn to_u32(v: u64) -> Result<u32, TiffError> {
    u32::try_from(v).map_err(|_| TiffError::Corrupt("IFD integer tag exceeds u32::MAX"))
}

#[inline]
fn to_u16(v: u64) -> Result<u16, TiffError> {
    u16::try_from(v).map_err(|_| TiffError::Corrupt("IFD integer tag exceeds u16::MAX"))
}

fn decode_ifd_tags(
    r: &Reader<'_>,
    entries: &[TagEntry],
    state: &mut CogParseState,
    is_first_image_ifd: bool,
    mut missing: Option<&mut Vec<(u64, u64)>>,
) -> Result<RawIfdTags, TiffError> {
    let mut raw = RawIfdTags::default();
    let mut has_tile_offsets = false;
    let mut has_tile_counts = false;
    let mut has_strip_offsets = false;
    let mut has_strip_counts = false;

    macro_rules! try_read {
        ($expr:expr) => {
            match $expr {
                Ok(v) => v,
                Err(TiffError::NeedRange { offset, end }) => {
                    if let Some(ref mut m) = missing {
                        m.push((offset, end));
                        continue;
                    }
                    return Err(TiffError::NeedRange { offset, end });
                }
                Err(e) => return Err(e),
            }
        };
    }

    // Reject duplicate array/metadata tags within the same IFD (disallowed by TIFF 6.0 §2,
    // prevents transient CPU & allocation amplification from repeated value_offset=0 reads).
    let mut seen_tags: Vec<u16> = Vec::with_capacity(entries.len().min(32));
    for entry in entries {
        if is_recognized_tag(entry.tag) {
            if seen_tags.contains(&entry.tag) {
                return Err(TiffError::Corrupt("duplicate TIFF tag in IFD"));
            }
            seen_tags.push(entry.tag);
        }
        match entry.tag {
            TAG_NEW_SUBFILE_TYPE => raw.subfile_type = to_u32(try_read!(entry.read_u64_scalar(r)))?,
            TAG_IMAGE_WIDTH => raw.width = to_u32(try_read!(entry.read_u64_scalar(r)))?,
            TAG_IMAGE_LENGTH => raw.height = to_u32(try_read!(entry.read_u64_scalar(r)))?,
            TAG_BITS_PER_SAMPLE => {
                state.charge_tag(entry.count, 2)?;
                raw.bits_per_sample = Some(try_read!(entry.read_typed_vec::<u16>(r)));
            }
            TAG_COMPRESSION => {
                let code = to_u16(try_read!(entry.read_u64_scalar(r)))?;
                raw.compression = match code {
                    1 => Compression::None,
                    5 => Compression::Lzw,
                    7 => Compression::Jpeg,
                    8 | 32946 => Compression::Deflate,
                    32773 => Compression::PackBits,
                    34887 => Compression::Lerc,
                    50000 => Compression::Zstd,
                    50001 => Compression::Webp,
                    50002 | 52546 => Compression::Jxl,
                    other => return Err(TiffError::UnsupportedCompression(other)),
                };
            }
            TAG_PHOTOMETRIC => raw.photometric = to_u16(try_read!(entry.read_u64_scalar(r)))?,
            TAG_YCBCR_COEFFICIENTS => {
                if entry.ty == TYPE_RATIONAL && entry.count == 3 {
                    let vals = try_read!(entry.read_rationals(r));
                    raw.ycbcr_coefficients = Some([vals[0], vals[1], vals[2]]);
                } else {
                    raw.ycbcr_tags_invalid = true;
                }
            }
            TAG_YCBCR_SUBSAMPLING if entry.count == 2 => {
                let vals = try_read!(entry.read_typed_vec::<u16>(r));
                if vals.len() == 2 {
                    raw.ycbcr_subsampling = Some([vals[0], vals[1]]);
                }
            }
            TAG_REFERENCE_BLACK_WHITE => {
                if entry.ty == TYPE_RATIONAL && entry.count == 6 {
                    let vals = try_read!(entry.read_rationals(r));
                    raw.reference_black_white =
                        Some([vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]]);
                } else {
                    raw.ycbcr_tags_invalid = true;
                }
            }
            TAG_COLOR_MAP
                if is_first_image_ifd
                    && state.color_map.is_none()
                    && raw.color_map.is_none()
                    && entry.count > 0
                    && entry.count % 3 == 0
                    && entry.count <= 3 * 65_536 =>
            {
                state.charge_tag(entry.count, 2)?;
                let vals = try_read!(entry.read_typed_vec::<u16>(r));
                let n = vals.len() / 3;
                let mut lut = Vec::with_capacity(n);
                for i in 0..n {
                    let r_c = (vals[i] >> 8) as u8;
                    let g_c = (vals[n + i] >> 8) as u8;
                    let b_c = (vals[2 * n + i] >> 8) as u8;
                    lut.push([r_c, g_c, b_c, 255]);
                }
                if !lut.is_empty() {
                    raw.color_map = Some(lut);
                }
            }
            TAG_STRIP_OFFSETS => {
                has_strip_offsets = true;
                state.charge_tag(entry.count, 8)?;
                raw.strip_offsets = Some(try_read!(entry.read_typed_vec::<u64>(r)).into_boxed_slice());
            }
            TAG_SAMPLES_PER_PIXEL => {
                raw.samples_per_pixel = to_u16(try_read!(entry.read_u64_scalar(r)))?;
            }
            TAG_ROWS_PER_STRIP => {
                raw.rows_per_strip = try_read!(entry.read_u64_scalar(r)).min(u32::MAX as u64) as u32;
            }
            TAG_STRIP_BYTE_COUNTS => {
                has_strip_counts = true;
                state.charge_tag(entry.count, 4)?;
                raw.strip_byte_counts =
                    Some(try_read!(entry.read_typed_vec::<u32>(r)).into_boxed_slice());
            }
            TAG_PLANAR_CONFIG => {
                raw.planar_config = match try_read!(entry.read_u64_scalar(r)) {
                    1 => PlanarConfig::Chunky,
                    2 => PlanarConfig::Planar,
                    _ => return Err(TiffError::Corrupt("invalid PlanarConfiguration")),
                };
            }
            TAG_PREDICTOR => {
                let code = to_u16(try_read!(entry.read_u64_scalar(r)))?;
                raw.predictor = match code {
                    1 => Predictor::None,
                    2 => Predictor::HorizontalInt,
                    3 => Predictor::FloatingPoint,
                    other => return Err(TiffError::UnsupportedPredictor(other)),
                };
            }
            TAG_TILE_WIDTH => raw.tile_width = to_u32(try_read!(entry.read_u64_scalar(r)))?,
            TAG_TILE_LENGTH => raw.tile_height = to_u32(try_read!(entry.read_u64_scalar(r)))?,
            TAG_TILE_OFFSETS => {
                has_tile_offsets = true;
                state.charge_tag(entry.count, 8)?;
                raw.tile_offsets = Some(try_read!(entry.read_typed_vec::<u64>(r)).into_boxed_slice());
            }
            TAG_TILE_BYTE_COUNTS => {
                has_tile_counts = true;
                state.charge_tag(entry.count, 4)?;
                raw.tile_byte_counts =
                    Some(try_read!(entry.read_typed_vec::<u32>(r)).into_boxed_slice());
            }
            TAG_EXTRA_SAMPLES => {
                state.charge_tag(entry.count, 2)?;
                raw.extra_samples = try_read!(entry.read_typed_vec::<u16>(r));
            }
            TAG_SAMPLE_FORMAT => {
                state.charge_tag(entry.count, 2)?;
                raw.sample_format = Some(try_read!(entry.read_typed_vec::<u16>(r)));
            }
            TAG_JPEG_TABLES => {
                if !matches!(entry.ty, TYPE_UNDEFINED | TYPE_BYTE)
                    || entry.count > MAX_JPEG_TABLES_BYTES as u64
                {
                    return Err(TiffError::Corrupt("JPEGTables exceeds 64 KiB limit"));
                }
                state.charge_tag(entry.count, 1)?;
                raw.jpeg_tables = Some(try_read!(entry.read_bytes(r)));
            }
            TAG_LERC_PARAMETERS if entry.count >= 2 && entry.count <= 16 => {
                state.charge_tag(entry.count, 8)?;
                match entry.read_typed_vec::<u64>(r) {
                    Ok(vals) => {
                        if vals.len() >= 2 {
                            raw.lerc_additional = vals[1] as u32;
                        }
                    }
                    Err(TiffError::NeedRange { offset, end }) => {
                        if let Some(ref mut m) = missing {
                            m.push((offset, end));
                        } else {
                            return Err(TiffError::NeedRange { offset, end });
                        }
                    }
                    Err(e @ TiffError::NeedMoreBytes { .. }) => return Err(e),
                    Err(_) => {}
                }
            }
            TAG_RPC_COEFFICIENT if is_first_image_ifd => {
                raw.georef.rpc_present = true;
                if entry.ty == TYPE_DOUBLE && entry.count == 92 {
                    state.charge_tag(entry.count, 8)?;
                    raw.rpc_tag_doubles = Some(try_read!(entry.read_typed_vec::<f64>(r)));
                }
            }
            TAG_MODEL_PIXEL_SCALE if is_first_image_ifd => {
                state.charge_tag(entry.count, 8)?;
                raw.georef.pixel_scale = Some(try_read!(entry.read_typed_vec::<f64>(r)));
            }
            TAG_MODEL_TIEPOINT if is_first_image_ifd => {
                state.charge_tag(entry.count, 8)?;
                raw.georef.tiepoint = Some(try_read!(entry.read_typed_vec::<f64>(r)));
            }
            TAG_MODEL_TRANSFORMATION if is_first_image_ifd => {
                state.charge_tag(entry.count, 8)?;
                raw.georef.model_transform = Some(try_read!(entry.read_typed_vec::<f64>(r)));
            }
            TAG_GEO_KEY_DIRECTORY if is_first_image_ifd => {
                state.charge_tag(entry.count, 2)?;
                raw.georef.raw_geo_keys = Some(try_read!(entry.read_typed_vec::<u16>(r)));
            }
            TAG_GEO_DOUBLE_PARAMS if is_first_image_ifd => {
                state.charge_tag(entry.count, 8)?;
                raw.georef.double_params = try_read!(entry.read_typed_vec::<f64>(r));
            }
            TAG_GEO_ASCII_PARAMS if is_first_image_ifd => {
                if entry.ty != TYPE_ASCII {
                    return Err(TiffError::Corrupt(
                        "unexpected TIFF field type for GeoAsciiParamsTag",
                    ));
                }
                state.charge_tag(entry.count, 1)?;
                raw.georef.ascii_params = Some(try_read!(entry.read_bytes(r)));
            }
            TAG_GDAL_METADATA if is_first_image_ifd => {
                state.charge_tag(entry.count, 1)?;
                raw.gdal_metadata_xml = Some(try_read!(entry.read_ascii(r)));
            }
            TAG_GDAL_NODATA if is_first_image_ifd => {
                state.charge_tag(entry.count, 1)?;
                let s = try_read!(entry.read_ascii(r));
                let clean = s.split('\0').next().unwrap_or("").trim();
                raw.nodata = if let Ok(v) = clean.parse::<i128>()
                    && (i128::from(i64::MIN)..=i128::from(u64::MAX)).contains(&v)
                {
                    // Integer zero loses the sign and would acquire an unsigned view.
                    if v == 0 && clean.starts_with('-') {
                        ParsedNodata::NegativeZero
                    } else {
                        ParsedNodata::Integer(v)
                    }
                } else if let Some(v) = parse_gdal_nodata(&s) {
                    ParsedNodata::Float(v)
                } else if s.is_empty() {
                    ParsedNodata::Absent
                } else {
                    ParsedNodata::Raw(s)
                };
            }
            _ => {}
        }
    }
    if missing.is_some() && is_first_image_ifd && (raw.subfile_type & 4) == 0 {
        let has_data =
            (has_tile_offsets && has_tile_counts) || (has_strip_offsets && has_strip_counts);
        if raw.width == 0 || raw.height == 0 || !has_data {
            return Err(TiffError::Corrupt(
                "IFD 0 missing required image dimensions or tile/strip tables",
            ));
        }
    }
    Ok(raw)
}

struct RawBlockTables {
    width: u32,
    height: u32,
    tile_width: u32,
    tile_height: u32,
    rows_per_strip: u32,
    tile_offsets: Option<Box<[u64]>>,
    tile_byte_counts: Option<Box<[u32]>>,
    strip_offsets: Option<Box<[u64]>>,
    strip_byte_counts: Option<Box<[u32]>>,
}

struct ResolvedBlockTable {
    tile_width: u32,
    tile_height: u32,
    tiles_across: u32,
    tiles_down: u32,
    is_stripped: bool,
    offsets: Box<[u64]>,
    byte_counts: Box<[u32]>,
}

fn resolve_ifd_block_table(
    raw: RawBlockTables,
    planes: u64,
    short_tiled_err: &'static str,
    short_stripped_err: &'static str,
) -> Result<Option<ResolvedBlockTable>, TiffError> {
    let (tile_width, tile_height, is_stripped, offsets, byte_counts, short_err) =
        if raw.tile_width > 0 && raw.tile_height > 0 {
            let (Some(offs), Some(cnts)) = (raw.tile_offsets, raw.tile_byte_counts) else {
                return Ok(None);
            };
            (raw.tile_width, raw.tile_height, false, offs, cnts, short_tiled_err)
        } else if raw.width > 0
            && raw.height > 0
            && let (Some(offs), Some(cnts)) = (raw.strip_offsets, raw.strip_byte_counts)
        {
            let rps = if raw.rows_per_strip == 0 || raw.rows_per_strip > raw.height {
                raw.height
            } else {
                raw.rows_per_strip
            };
            (raw.width, rps, true, offs, cnts, short_stripped_err)
        } else {
            return Ok(None);
        };

    let tiles_across = raw.width.div_ceil(tile_width);
    let tiles_down = raw.height.div_ceil(tile_height);
    let expected = (tiles_across as u64)
        .checked_mul(tiles_down as u64)
        .and_then(|n| n.checked_mul(planes))
        .ok_or(TiffError::Corrupt("tile grid count overflow"))?;
    if (offsets.len() as u64) < expected || (byte_counts.len() as u64) < expected {
        return Err(TiffError::Corrupt(short_err));
    }
    let exp = expected as usize;
    let offsets = if offsets.len() > exp { offsets[..exp].into() } else { offsets };
    let byte_counts = if byte_counts.len() > exp { byte_counts[..exp].into() } else { byte_counts };
    Ok(Some(ResolvedBlockTable {
        tile_width,
        tile_height,
        tiles_across,
        tiles_down,
        is_stripped,
        offsets,
        byte_counts,
    }))
}

/// Capture internal transparency mask IFDs (bit 2 of `NewSubfileType == 4`),
/// supporting both tiled and stripped mask IFDs.
fn try_build_mask_ifd(
    raw: RawIfdTags,
    state: &mut CogParseState,
) -> Result<Option<MaskIfdMeta>, TiffError> {
    let mask_bps = raw
        .bits_per_sample
        .as_deref()
        .and_then(|v| v.first().copied())
        .unwrap_or(1);
    if mask_bps != 1 && mask_bps != 8 {
        return Ok(None);
    }
    let mask_sample_type = if mask_bps == 1 {
        SampleType::Uint1
    } else {
        SampleType::Uint8
    };
    if !raw.predictor.is_supported_for(mask_sample_type) {
        return Err(TiffError::UnsupportedPredictorForSampleType {
            predictor: raw.predictor.tiff_code(),
            predictor_name: raw.predictor.name(),
            sample_type: cogzilla_codec::sample_type_label(mask_sample_type),
        });
    }

    let Some(ResolvedBlockTable {
        tile_width,
        tile_height,
        tiles_across: ta,
        tiles_down: td,
        is_stripped,
        offsets: offs,
        byte_counts: cnts,
    }) = resolve_ifd_block_table(
        RawBlockTables {
            width: raw.width,
            height: raw.height,
            tile_width: raw.tile_width,
            tile_height: raw.tile_height,
            rows_per_strip: raw.rows_per_strip,
            tile_offsets: raw.tile_offsets,
            tile_byte_counts: raw.tile_byte_counts,
            strip_offsets: raw.strip_offsets,
            strip_byte_counts: raw.strip_byte_counts,
        },
        1,
        "mask IFD tile offset/byte-count table shorter than tile grid",
        "mask IFD strip offset/byte-count table shorter than strip count",
    )?
    else {
        return Ok(None);
    };
    let bytes = offs
        .len()
        .saturating_mul(8)
        .saturating_add(cnts.len().saturating_mul(4));
    state.charge_meta_bytes(bytes)?;
    Ok(Some(MaskIfdMeta {
        width: raw.width,
        height: raw.height,
        tile_width,
        tile_height,
        tiles_across: ta,
        tiles_down: td,
        bits_per_sample: mask_bps,
        compression: raw.compression,
        predictor: raw.predictor,
        is_stripped,
        layout: MaskBlockLayout {
            tile_width,
            tile_height,
            bits_per_sample: mask_bps,
            compression: raw.compression,
            predictor: raw.predictor,
        },
        tile_offsets: offs,
        tile_byte_counts: cnts,
    }))
}

fn resolve_sample_type(
    bits_per_sample: Option<&[u16]>,
    sample_format: Option<&[u16]>,
) -> Result<SampleType, TiffError> {
    let uniform = |slice: Option<&[u16]>, default: u16, msg: &'static str| match slice {
        Some(v) if !v.is_empty() => {
            if v.iter().any(|&x| x != v[0]) {
                return Err(TiffError::Corrupt(msg));
            }
            Ok(v[0])
        }
        _ => Ok(default),
    };
    let bps = uniform(
        bits_per_sample,
        0,
        "heterogeneous BitsPerSample across bands is not supported",
    )?;
    let fmt = uniform(
        sample_format,
        1,
        "heterogeneous SampleFormat across bands is not supported",
    )?;
    match (fmt, bps) {
        (1, 1) => Ok(SampleType::Uint1),
        (1, 4) => Ok(SampleType::Uint4),
        (1, 8) => Ok(SampleType::Uint8),
        (2, 8) => Ok(SampleType::Int8),
        (1, 12) => Ok(SampleType::Uint12),
        (1, 16) => Ok(SampleType::Uint16),
        (2, 16) => Ok(SampleType::Int16),
        (1, 32) => Ok(SampleType::Uint32),
        (2, 32) => Ok(SampleType::Int32),
        (1, 64) => Ok(SampleType::Uint64),
        (2, 64) => Ok(SampleType::Int64),
        (3, 16) => Ok(SampleType::Float16),
        (3, 32) => Ok(SampleType::Float32),
        (3, 64) => Ok(SampleType::Float64),
        (5, 32) => Ok(SampleType::CInt16),
        (5, 64) => Ok(SampleType::CInt32),
        (6, 64) => Ok(SampleType::CFloat32),
        (6, 128) => Ok(SampleType::CFloat64),
        _ => Err(TiffError::UnsupportedSampleFormat {
            format: fmt,
            bits: bps,
        }),
    }
}

/// Resolve GeoKeys, pixel-to-CRS affine transform, inverse affine, and optional GCP polynomial
/// for the current image IFD (both full-resolution IFD 0 and overview IFDs).
fn extract_ifd_georef(
    state: &mut CogParseState,
    georef: RawIfdGeoref,
    width: u32,
    height: u32,
) -> Result<(Affine2D, Affine2D, Option<Box<crate::gcp::GcpPoly>>), TiffError> {
    let (pixel_to_crs, gcp_poly) = if state.ifds.is_empty() {
        if let Some(rk) = georef.raw_geo_keys {
            state.geo_keys = parse_geo_keys(&rk, &georef.double_params, georef.ascii_params.as_deref());
        }
        let (aff, poly) = if let Some(m) = georef.model_transform {
            if m.len() < 16 {
                return Err(TiffError::MissingGeoTransform);
            }
            let mut c = m[3];
            let mut f = m[7];
            // PixelIsPoint (GTRasterTypeGeoKey == 2) shifts origin by half pixel along both axes
            if state.geo_keys.raster_type == Some(2) {
                c -= 0.5 * (m[0] + m[1]);
                f -= 0.5 * (m[4] + m[5]);
            }
            (
                Affine2D {
                    a: m[0],
                    b: m[1],
                    c,
                    d: m[4],
                    e: m[5],
                    f,
                },
                None,
            )
        } else if let (Some(ps), Some(tp)) =
            (georef.pixel_scale.as_ref(), georef.tiepoint.as_ref())
            && ps.len() >= 2
            && ps[0].is_finite()
            && ps[1].is_finite()
            && ps[0] != 0.0
            && ps[1] != 0.0
            && tp.len() >= 6
        {
            let sx = ps[0];
            let sy = -ps[1];
            let mut c = tp[3] - tp[0] * sx;
            let mut f = tp[4] - tp[1] * sy;
            // PixelIsPoint (GTRasterTypeGeoKey == 2) shifts origin by half pixel
            if state.geo_keys.raster_type == Some(2) {
                c -= 0.5 * sx;
                f -= 0.5 * sy;
            }
            (
                Affine2D {
                    a: sx,
                    b: 0.0,
                    c,
                    d: 0.0,
                    e: sy,
                    f,
                },
                None,
            )
        } else if let Some(tp) = georef.tiepoint.as_ref()
            && tp.len() >= 18
        {
            let fit = crate::gcp::fit_gcps(tp, state.geo_keys.raster_type == Some(2))
                .ok_or(TiffError::Corrupt("degenerate or collinear GCPs"))?;
            state.georef = Georef::Gcp {
                residual_px: fit.residual_px,
            };
            (fit.affine, fit.poly)
        } else if let Some(tp) = georef.tiepoint.as_ref()
            && tp.len() >= 12
        {
            return Err(TiffError::UnsupportedGcpGeoreferencing(tp.len() / 6));
        } else if let Some(ref rpc_coeffs) = state.rpc
            && let Some(aff) = rpc_coeffs.nominal_tangent_affine()
        {
            // RPC00B-only TIFF: valid georeferencing via WGS84 rational polynomial model,
            // with nominal degrees-per-pixel tangent affine for IFD overview selection.
            state.georef = Georef::RpcOnly;
            (aff, None)
        } else {
            // Ungeoreferenced TIFF (U3) or degenerate/zero-scale RPC: allow pixel-space
            // metadata, preview, and statistics while returning 400 on geographic routes.
            state.georef = Georef::None {
                rpc_unusable: georef.rpc_present,
            };
            state.rpc = None;
            (
                Affine2D {
                    a: 1.0,
                    b: 0.0,
                    c: 0.0,
                    d: 0.0,
                    e: 1.0,
                    f: 0.0,
                },
                None,
            )
        };
        state.base_grid = Some((aff, (width, height)));
        state.base_gcp_poly = poly.clone();
        (aff, poly.map(Box::new))
    } else {
        let (base, (bw, bh)) = state.base_grid.ok_or(TiffError::MissingGeoTransform)?;
        let scale_x = (bw as f64) / (width as f64);
        let scale_y = (bh as f64) / (height as f64);
        let aff = Affine2D {
            a: base.a * scale_x,
            b: base.b * scale_y,
            c: base.c,
            d: base.d * scale_x,
            e: base.e * scale_y,
            f: base.f,
        };
        let poly = state
            .base_gcp_poly
            .as_ref()
            .map(|p| Box::new(p.scaled_for_overview(scale_x, scale_y)));
        (aff, poly)
    };

    let crs_to_pixel = pixel_to_crs
        .invert()
        .ok_or(TiffError::Corrupt("singular GeoTransform affine"))?;
    Ok((pixel_to_crs, crs_to_pixel, gcp_poly))
}

fn finalize_single_ifd(
    byte_order: ByteOrder,
    current_ifd_offset: u64,
    mut raw: RawIfdTags,
    state: &mut CogParseState,
) -> Result<(), TiffError> {

    // Capture internal transparency mask IFDs (bit 2 of NewSubfileType == 4).
    if (raw.subfile_type & 4) != 0 {
        if let Some(mask) = try_build_mask_ifd(raw, state)? {
            state.mask_ifds.push(mask);
        }
        return Ok(());
    }

    // After the primary full-resolution image (IFD 0), only IFDs with the reduced-resolution
    // bit set (`NewSubfileType & 1 != 0`, matching GDAL's rule) are overviews. Additional
    // full-resolution pages (e.g. `NewSubfileType` absent/0 or page bit 2 in multi-page TIFFs
    // or `APPEND_SUBDATASET=YES` GeoTIFFs) are separate pages and must be ignored.
    if !state.ifds.is_empty() && (raw.subfile_type & 1) == 0 {
        return Ok(());
    }

    // Refuse photometric interpretations that the renderer does not convert (e.g. CIELab,
    // ICCLab, ITULab, CFA, LogL, LogLuv, CMYK) rather than serving raw color-space channels
    // mislabelled as RGB/gray. Mask IFDs (`NewSubfileType & 4 != 0`) return above so
    // `Photometric = 4` (TransparencyMask) on mask IFDs remains supported.
    if !matches!(raw.photometric, 0 | 1 | 2 | 3 | 6) {
        return Err(TiffError::UnsupportedPhotometric {
            code: raw.photometric,
            name: photometric_name(raw.photometric),
        });
    }

    // Only commit first-image-IFD metadata after mask IFDs have been skipped.
    if state.ifds.is_empty() {
        if state.color_map.is_none() {
            state.color_map = raw.color_map;
        }
        if state.gdal_metadata_xml.is_none() {
            state.gdal_metadata_xml = raw.gdal_metadata_xml;
        }
        state.nodata = raw.nodata;
        let (xml_items, pixel_is_area) = state
            .gdal_metadata_xml
            .as_deref()
            .map(extract_gdal_rpc_items)
            .unwrap_or_default();
        raw.georef.rpc_present |= !xml_items.is_empty();
        state.rpc = raw
            .rpc_tag_doubles
            .as_deref()
            .and_then(|vals| crate::rpc::parse_rpc_tag_50844(vals, pixel_is_area))
            .or_else(|| {
                (!xml_items.is_empty()).then(|| {
                    let refs: Vec<(&str, &str)> = xml_items
                        .iter()
                        .map(|(k, v)| (k.as_str(), v.as_str()))
                        .collect();
                    crate::rpc::parse_rpc_gdal_metadata_items(&refs, pixel_is_area)
                })?
            })
            .map(Box::new);
    }

    let sample_type = resolve_sample_type(
        raw.bits_per_sample.as_deref(),
        raw.sample_format.as_deref(),
    )?;

    if !raw.predictor.is_supported_for(sample_type) {
        return Err(TiffError::UnsupportedPredictorForSampleType {
            predictor: raw.predictor.tiff_code(),
            predictor_name: raw.predictor.name(),
            sample_type: cogzilla_codec::sample_type_label(sample_type),
        });
    }

    // GDAL exposes <=8-bit 1-band unsigned integer TIFFs with Photometric=MinIsWhite
    // (tag 262 = 0) and no explicit ColorMap as an inverted grayscale palette
    // (0 = white, max = black). Restricting to <=8-bit keeps the palette <=256 entries
    // (zero HashMap allocation per tile and bounded metadata size); Uint12/Uint16
    // MinIsWhite TIFFs keep `color_map = None` (preserving raw numeric reads) so
    // downstream renderers can invert grayscale values when displaying them.
    if state.ifds.is_empty()
        && raw.photometric == 0
        && raw.samples_per_pixel == 1
        && state.color_map.is_none()
    {
        let max_val: Option<usize> = match sample_type {
            SampleType::Uint1 => Some(1),
            SampleType::Uint4 => Some(15),
            SampleType::Uint8 => Some(255),
            _ => None,
        };
        if let Some(max_v) = max_val {
            let mut lut = Vec::with_capacity(max_v + 1);
            for i in 0..=max_v {
                let g = (((max_v - i) * 255) / max_v) as u8;
                lut.push([g, g, g, 255]);
            }
            state.color_map = Some(lut);
        }
    }

    if raw.width == 0
        || raw.height == 0
        || raw.samples_per_pixel == 0
        || raw.samples_per_pixel > MAX_SAMPLES_PER_PIXEL
        || raw.width > i32::MAX as u32
        || raw.height > i32::MAX as u32
    {
        return Err(TiffError::Corrupt(
            "IFD has invalid width, height, or samples_per_pixel",
        ));
    }

    // Ignore reduced-resolution IFDs that are not strictly smaller than IFD 0 or that
    // disagree with IFD 0's band count or sample type, so a later IFD can never replace
    // IFD 0 or mismatch the primary image's pixel layout.
    if let Some(main) = state.ifds.first() {
        let is_smaller = raw.width <= main.width
            && raw.height <= main.height
            && (raw.width < main.width || raw.height < main.height);
        if !is_smaller
            || raw.samples_per_pixel != main.samples_per_pixel
            || sample_type != main.sample_type
        {
            return Ok(());
        }
    }

    let planes: u64 = match raw.planar_config {
        PlanarConfig::Chunky => 1,
        PlanarConfig::Planar => raw.samples_per_pixel as u64,
    };
    let ResolvedBlockTable {
        tile_width,
        tile_height,
        tiles_across,
        tiles_down,
        is_stripped,
        offsets: tile_offsets,
        byte_counts: tile_byte_counts,
    } = resolve_ifd_block_table(
        RawBlockTables {
            width: raw.width,
            height: raw.height,
            tile_width: raw.tile_width,
            tile_height: raw.tile_height,
            rows_per_strip: raw.rows_per_strip,
            tile_offsets: raw.tile_offsets,
            tile_byte_counts: raw.tile_byte_counts,
            strip_offsets: raw.strip_offsets,
            strip_byte_counts: raw.strip_byte_counts,
        },
        planes,
        "truncated tile/strip offset or byte-count table",
        "truncated tile/strip offset or byte-count table",
    )?
    .ok_or(TiffError::NotTiled)?;
    if raw.extra_samples.len() > raw.samples_per_pixel as usize {
        return Err(TiffError::Corrupt("ExtraSamples exceeds SamplesPerPixel"));
    }
    let compression = match (raw.compression, raw.lerc_additional) {
        (Compression::Lerc, 1) => Compression::LercDeflate,
        (Compression::Lerc, 2) => Compression::LercZstd,
        (c, _) => c,
    };
    let ycbcr = if raw.photometric == 6 && compression != Compression::Jpeg {
        // Per TIFF 6.0 Section 21, omitted YCbCrSubSampling defaults to [2, 2].
        // Non-JPEG YCbCr decoding converts 1x1 subsampled 8-bit chunky >=3-band samples to RGB
        // using tags 529 (YCbCrCoefficients) and 532 (ReferenceBlackWhite) (defaulting to
        // ITU-R BT.601 full-range when omitted); reject unsupported subsampling, layout,
        // compression, or malformed YCbCr tag values rather than silently serving wrong pixels.
        let subsampling = raw.ycbcr_subsampling.unwrap_or([2, 2]);
        let supported_compression = matches!(
            compression,
            Compression::None
                | Compression::Deflate
                | Compression::Lzw
                | Compression::Zstd
                | Compression::PackBits
        );
        if subsampling != [1, 1]
            || !supported_compression
            || sample_type != SampleType::Uint8
            || raw.planar_config != PlanarConfig::Chunky
            || raw.samples_per_pixel < 3
            || raw.ycbcr_tags_invalid
        {
            return Err(TiffError::UnsupportedPhotometric {
                code: raw.photometric,
                name: photometric_name(raw.photometric),
            });
        }
        if raw.ycbcr_coefficients.is_some() || raw.reference_black_white.is_some() {
            let coeffs = raw
                .ycbcr_coefficients
                .unwrap_or(cogzilla_codec::YCbCrParams::DEFAULT_COEFFICIENTS);
            let rbw = raw
                .reference_black_white
                .unwrap_or(cogzilla_codec::YCbCrParams::DEFAULT_REFERENCE_BLACK_WHITE);
            let coeffs_ok = coeffs.iter().all(|&(_, den)| den > 0) && {
                let lr = f64::from(coeffs[0].0) / f64::from(coeffs[0].1);
                let lg = f64::from(coeffs[1].0) / f64::from(coeffs[1].1);
                let lb = f64::from(coeffs[2].0) / f64::from(coeffs[2].1);
                lr.is_finite() && lg.is_finite() && lb.is_finite() && lg > 0.0
            };
            let rbw_ok = rbw.iter().all(|&(_, den)| den > 0) && {
                let v = |i: usize| f64::from(rbw[i].0) / f64::from(rbw[i].1);
                (0..6).all(|i| v(i).is_finite())
                    && v(1) > v(0)
                    && v(3) > v(2)
                    && v(5) > v(4)
            };
            if !coeffs_ok || !rbw_ok {
                return Err(TiffError::UnsupportedPhotometric {
                    code: raw.photometric,
                    name: photometric_name(raw.photometric),
                });
            }
            Some(cogzilla_codec::YCbCrParams {
                coefficients: coeffs,
                reference_black_white: rbw,
            })
        } else {
            None
        }
    } else {
        None
    };
    let jpeg_tables = if compression == Compression::Jpeg {
        if let Some(ref jt) = raw.jpeg_tables
            && jt.len() > MAX_JPEG_TABLES_BYTES
        {
            return Err(TiffError::Corrupt("JPEGTables exceeds 64 KiB limit"));
        }
        raw.jpeg_tables
    } else {
        None
    };
    let (pixel_to_crs, crs_to_pixel, gcp_poly) =
        extract_ifd_georef(state, raw.georef, raw.width, raw.height)?;

    let layout = BlockLayout {
        tile_width,
        tile_height,
        sample_type,
        samples_per_pixel: raw.samples_per_pixel,
        planar_config: raw.planar_config,
        compression,
        predictor: raw.predictor,
        byte_order,
        photometric: raw.photometric,
        extra_samples: raw.extra_samples.clone(),
        jpeg_tables: jpeg_tables.clone(),
        is_stripped,
        ycbcr,
    };
    let ifd = IfdMeta {
        width: raw.width,
        height: raw.height,
        tile_width,
        tile_height,
        tiles_across,
        tiles_down,
        sample_type,
        samples_per_pixel: raw.samples_per_pixel,
        planar_config: raw.planar_config,
        compression,
        predictor: raw.predictor,
        photometric: raw.photometric,
        extra_samples: raw.extra_samples,
        jpeg_tables,
        mask_ifd: None,
        is_stripped,
        layout,
        pixel_to_crs,
        crs_to_pixel,
        gcp_poly,
        tile_offsets,
        tile_byte_counts,
    };
    state.charge_meta_bytes(ifd.retained_meta_bytes())?;
    state.ifd_offsets.push(current_ifd_offset);
    state.ifds.push(ifd);
    Ok(())
}

fn finalize_cog_index(
    byte_order: ByteOrder,
    is_bigtiff: bool,
    main_ifd_offset: u64,
    state: CogParseState,
) -> Result<CogIndex, TiffError> {
    if state.ifds.is_empty() {
        return Err(TiffError::Corrupt("no valid float32 image IFDs found"));
    }

    // Sort overview IFDs from highest resolution (smallest pixel size) to coarsest,
    // keeping IFD 0 pinned as the full-resolution base image and `ifd_offsets` 1:1 aligned.
    let mut paired: Vec<(IfdMeta, u64)> = state.ifds.into_iter().zip(state.ifd_offsets).collect();
    if paired.len() > 1 {
        paired[1..].sort_by(|(a, _), (b, _)| {
            let ra = a.pixel_resolution().0;
            let rb = b.pixel_resolution().0;
            ra.partial_cmp(&rb).unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    let (mut ifds, ifd_offsets): (Vec<IfdMeta>, Vec<u64>) = paired.into_iter().unzip();

    // Attach internal transparency mask IFDs to matching image IFDs by (width, height)
    for m in state.mask_ifds {
        if let Some(target) = ifds
            .iter_mut()
            .find(|i| i.width == m.width && i.height == m.height && i.mask_ifd.is_none())
        {
            target.mask_ifd = Some(Box::new(m));
        }
    }

    let n_bands = ifds[0].samples_per_pixel as usize;
    let mut scales_f64 = vec![1.0f64; n_bands];
    let mut offsets_f64 = vec![0.0f64; n_bands];
    let mut band_metadata: Vec<Vec<(String, String)>> = vec![Vec::new(); n_bands];
    let mut band_descriptions: Vec<String> = vec![String::new(); n_bands];
    if let Some(xml) = &state.gdal_metadata_xml {
        parse_gdal_metadata(
            xml,
            &mut scales_f64,
            &mut offsets_f64,
            &mut band_metadata,
            &mut band_descriptions,
        );
    }
    let scales: Vec<f32> = scales_f64.iter().map(|&v| v as f32).collect();
    let offsets: Vec<f32> = offsets_f64.iter().map(|&v| v as f32).collect();

    let (nodata_f64, nodata_i64, nodata_u64, nodata_raw) = match state.nodata {
        ParsedNodata::Absent => (None, None, None, None),
        ParsedNodata::Integer(v) => (Some(v as f64), i64::try_from(v).ok(), u64::try_from(v).ok(), None),
        ParsedNodata::Float(v) => (Some(v), None, None, None),
        ParsedNodata::NegativeZero => (Some(-0.0), Some(0), None, None),
        ParsedNodata::Raw(s) => (None, None, None, Some(s)),
    };

    Ok(CogIndex {
        byte_order,
        is_bigtiff,
        georef: state.georef,
        rpc: state.rpc,
        main_ifd_offset,
        ifd_offsets,
        nodata: nodata_f64.map(|v| v as f32),
        nodata_f64,
        nodata_i64,
        nodata_u64,
        nodata_raw,
        scales,
        offsets,
        scales_f64,
        offsets_f64,
        band_metadata,
        band_descriptions,
        color_map: state.color_map,
        geo_keys: state.geo_keys,
        ifds: ifds.into(),
    })
}

fn parse_cog_inner(
    backing: Backing<'_>,
    collect_missing: bool,
) -> Result<SparseParseResult, TiffError> {
    let TiffHeader {
        reader,
        is_bigtiff,
        first_ifd,
    } = match parse_tiff_header(backing) {
        Ok(h) => h,
        Err(TiffError::NeedRange { offset, end }) if collect_missing => {
            return Ok(SparseParseResult::NeedsRanges(vec![(offset, end)]));
        }
        Err(e) => return Err(e),
    };

    let mut state = CogParseState::new();
    // Guard against cyclic IFD chains and runaway IFD counts.
    let mut visited_ifds: Vec<u64> = Vec::with_capacity(16);
    let mut next_ifd = first_ifd;
    let mut missing: Option<Vec<(u64, u64)>> = collect_missing.then(Vec::new);
    let mut is_first_image_ifd = true;

    while next_ifd != 0 {
        if visited_ifds.contains(&next_ifd) {
            return Err(TiffError::Corrupt("cyclic IFD chain"));
        }
        if visited_ifds.len() >= 64 {
            return Err(TiffError::Corrupt("IFD chain exceeds 64 entries"));
        }
        visited_ifds.push(next_ifd);
        let current_ifd_offset = next_ifd;
        let (entries, following) = match parse_ifd_entries(&reader, next_ifd, is_bigtiff) {
            Ok(pair) => pair,
            Err(TiffError::NeedRange { offset, end }) => {
                if let Some(ref mut m) = missing {
                    m.push((offset, end));
                    break;
                }
                return Err(TiffError::NeedRange { offset, end });
            }
            Err(e) => return Err(e),
        };
        next_ifd = following;

        let raw = decode_ifd_tags(
            &reader,
            &entries,
            &mut state,
            is_first_image_ifd,
            missing.as_mut(),
        )?;
        let is_mask = (raw.subfile_type & 4) != 0;
        if missing.as_ref().is_none_or(Vec::is_empty) {
            finalize_single_ifd(reader.bo, current_ifd_offset, raw, &mut state)?;
        }
        if !is_mask {
            is_first_image_ifd = false;
        }
    }

    if let Some(mut m) = missing
        && !m.is_empty()
    {
        m.sort_unstable();
        m.dedup();
        return Ok(SparseParseResult::NeedsRanges(m));
    }

    Ok(SparseParseResult::Complete(Box::new(finalize_cog_index(
        reader.bo,
        is_bigtiff,
        first_ifd,
        state,
    )?)))
}

fn parse_cog_with_backing(backing: Backing<'_>) -> Result<CogIndex, TiffError> {
    match parse_cog_inner(backing, false)? {
        SparseParseResult::Complete(idx) => Ok(*idx),
        SparseParseResult::NeedsRanges(_) => unreachable!("collect_missing=false never returns NeedsRanges"),
    }
}

pub mod gtg;

#[cfg(test)]
mod tests;
