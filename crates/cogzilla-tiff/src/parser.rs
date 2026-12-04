use cogzilla_raster::{Affine2D, SampleType};

use crate::gdal_meta::{extract_gdal_rpc_items, parse_gdal_metadata};
use crate::tags::*;
use crate::types::{
    BlockLayout, ByteOrder, CogIndex, Compression, GeoKeys, IfdMeta, MaskBlockLayout, MaskIfdMeta,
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
    let backing = Backing::Sparse(chunks);
    let TiffHeader {
        reader,
        is_bigtiff,
        first_ifd,
    } = match parse_tiff_header(backing) {
        Ok(h) => h,
        Err(TiffError::NeedRange { offset, end }) => {
            return Ok(SparseParseResult::NeedsRanges(vec![(offset, end)]));
        }
        Err(e) => return Err(e),
    };

    let mut visited_ifds: Vec<u64> = Vec::with_capacity(16);
    let mut next_ifd = first_ifd;
    let mut missing: Vec<(u64, u64)> = Vec::new();
    let mut is_first_image_ifd = true;
    let mut parsed_tag_bytes = 0usize;

    while next_ifd != 0 {
        if visited_ifds.contains(&next_ifd) {
            return Err(TiffError::Corrupt("cyclic IFD chain"));
        }
        if visited_ifds.len() >= 64 {
            return Err(TiffError::Corrupt("IFD chain exceeds 64 entries"));
        }
        visited_ifds.push(next_ifd);
        let (entries, following) = match parse_ifd_entries(&reader, next_ifd, is_bigtiff) {
            Ok(pair) => pair,
            Err(TiffError::NeedRange { offset, end }) => {
                missing.push((offset, end));
                break;
            }
            Err(e) => return Err(e),
        };
        let is_mask = collect_missing_ifd_tag_ranges(
            &reader,
            &entries,
            is_first_image_ifd,
            &mut parsed_tag_bytes,
            &mut missing,
        )?;
        if !is_mask {
            is_first_image_ifd = false;
        }
        next_ifd = following;
    }

    if !missing.is_empty() {
        missing.sort_unstable();
        missing.dedup();
        return Ok(SparseParseResult::NeedsRanges(missing));
    }

    // All resident IFD bodies and recognized out-of-line tag arrays are present; materialize once.
    match parse_cog_with_backing(backing) {
        Ok(idx) => Ok(SparseParseResult::Complete(Box::new(idx))),
        Err(TiffError::NeedRange { offset, end }) => {
            Ok(SparseParseResult::NeedsRanges(vec![(offset, end)]))
        }
        Err(e) => Err(e),
    }
}

/// Probe all recognized tags in `entries`, enforcing the same pre-fetch structural validation as
/// `decode_ifd_tags` (duplicate recognized tags, scalar/array types, byte/count caps, supported
/// compression/planar/predictor codes, and IFD-0-only geo/metadata/ColorMap/RPC tags) BEFORE
/// queuing any out-of-line range fetch. Returns `Ok(true)` if the IFD is a mask IFD
/// (`NewSubfileType & 4 != 0`).
fn collect_missing_ifd_tag_ranges(
    r: &Reader<'_>,
    entries: &[TagEntry],
    is_first_image_ifd: bool,
    parsed_tag_bytes: &mut usize,
    missing: &mut Vec<(u64, u64)>,
) -> Result<bool, TiffError> {
    let mut seen_tags: Vec<u16> = Vec::with_capacity(entries.len().min(32));
    let mut is_mask = false;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut has_tile_offsets = false;
    let mut has_tile_counts = false;
    let mut has_strip_offsets = false;
    let mut has_strip_counts = false;

    let mut probe_typed_array = |entry: &TagEntry,
                                 wire_sz: u64,
                                 out_elem_sz: u64,
                                 missing: &mut Vec<(u64, u64)>|
     -> Result<(), TiffError> {
        let out_bytes = entry
            .count
            .checked_mul(out_elem_sz)
            .and_then(|b| usize::try_from(b).ok())
            .ok_or(TiffError::Corrupt("TIFF metadata tag budget exceeded"))?;
        let next = parsed_tag_bytes
            .checked_add(out_bytes)
            .ok_or(TiffError::Corrupt("TIFF metadata tag budget exceeded"))?;
        if next > MAX_COG_METADATA_BYTES {
            return Err(TiffError::Corrupt(
                "cumulative TIFF tag parsing exceeds 64 MiB limit",
            ));
        }
        *parsed_tag_bytes = next;
        let wire_bytes = entry
            .count
            .checked_mul(wire_sz)
            .filter(|&b| b <= MAX_TAG_ARRAY_BYTES)
            .ok_or(TiffError::Corrupt("TIFF array size overflow"))?;
        if (out_bytes as u64) > MAX_TAG_ARRAY_BYTES {
            return Err(TiffError::Corrupt("TIFF array output size overflow"));
        }
        if wire_bytes > 0
            && let Err(TiffError::NeedRange { offset, end }) = r.need(entry.value_offset, wire_bytes)
        {
            missing.push((offset, end));
        }
        Ok(())
    };

    for entry in entries {
        if is_recognized_tag(entry.tag) {
            if seen_tags.contains(&entry.tag) {
                return Err(TiffError::Corrupt("duplicate TIFF tag in IFD"));
            }
            seen_tags.push(entry.tag);
        }
        match entry.tag {
            TAG_NEW_SUBFILE_TYPE
            | TAG_IMAGE_WIDTH
            | TAG_IMAGE_LENGTH
            | TAG_COMPRESSION
            | TAG_PHOTOMETRIC
            | TAG_SAMPLES_PER_PIXEL
            | TAG_ROWS_PER_STRIP
            | TAG_PLANAR_CONFIG
            | TAG_PREDICTOR
            | TAG_TILE_WIDTH
            | TAG_TILE_LENGTH => match entry.read_u64_scalar(r) {
                Ok(val) => match entry.tag {
                    TAG_NEW_SUBFILE_TYPE => {
                        let sub = to_u32(val)?;
                        is_mask = (sub & 4) != 0;
                    }
                    TAG_IMAGE_WIDTH => width = to_u32(val)?,
                    TAG_IMAGE_LENGTH => height = to_u32(val)?,
                    TAG_COMPRESSION => {
                        let code = to_u16(val)?;
                        if !matches!(
                            code,
                            1 | 5 | 7 | 8 | 32946 | 32773 | 34887 | 50000 | 50001 | 50002 | 52546
                        ) {
                            return Err(TiffError::UnsupportedCompression(code));
                        }
                    }
                    TAG_PLANAR_CONFIG => {
                        if !matches!(val, 1 | 2) {
                            return Err(TiffError::Corrupt("invalid PlanarConfiguration"));
                        }
                    }
                    TAG_PREDICTOR => {
                        let code = to_u16(val)?;
                        if !matches!(code, 1..=3) {
                            return Err(TiffError::UnsupportedPredictor(code));
                        }
                    }
                    _ => {}
                },
                Err(TiffError::NeedRange { offset, end }) => missing.push((offset, end)),
                Err(e) => return Err(e),
            },
            TAG_BITS_PER_SAMPLE | TAG_EXTRA_SAMPLES | TAG_SAMPLE_FORMAT => {
                let wire_sz = u16::wire_size(entry.ty)?;
                probe_typed_array(entry, wire_sz, 2, missing)?;
            }
            TAG_TILE_OFFSETS => {
                has_tile_offsets = true;
                let wire_sz = u64::wire_size(entry.ty)?;
                probe_typed_array(entry, wire_sz, 8, missing)?;
            }
            TAG_STRIP_OFFSETS => {
                has_strip_offsets = true;
                let wire_sz = u64::wire_size(entry.ty)?;
                probe_typed_array(entry, wire_sz, 8, missing)?;
            }
            TAG_TILE_BYTE_COUNTS => {
                has_tile_counts = true;
                let wire_sz = u32::wire_size(entry.ty)?;
                probe_typed_array(entry, wire_sz, 4, missing)?;
            }
            TAG_STRIP_BYTE_COUNTS => {
                has_strip_counts = true;
                let wire_sz = u32::wire_size(entry.ty)?;
                probe_typed_array(entry, wire_sz, 4, missing)?;
            }
            TAG_JPEG_TABLES => {
                if !matches!(entry.ty, TYPE_UNDEFINED | TYPE_BYTE)
                    || entry.count > MAX_JPEG_TABLES_BYTES as u64
                {
                    return Err(TiffError::Corrupt("JPEGTables exceeds 64 KiB limit"));
                }
                if entry.count > 0
                    && let Err(TiffError::NeedRange { offset, end }) =
                        r.need(entry.value_offset, entry.count)
                {
                    missing.push((offset, end));
                }
            }
            TAG_YCBCR_COEFFICIENTS if entry.ty == TYPE_RATIONAL && entry.count == 3 => {
                probe_typed_array(entry, 8, 8, missing)?;
            }
            TAG_REFERENCE_BLACK_WHITE if entry.ty == TYPE_RATIONAL && entry.count == 6 => {
                probe_typed_array(entry, 8, 8, missing)?;
            }
            TAG_LERC_PARAMETERS if entry.count >= 2 && entry.count <= 16 => {
                if let Ok(wire_sz) = u64::wire_size(entry.ty) {
                    let _ = probe_typed_array(entry, wire_sz, 8, missing);
                }
            }
            TAG_COLOR_MAP
                if is_first_image_ifd
                    && entry.count > 0
                    && entry.count % 3 == 0
                    && entry.count <= 3 * 65_536 =>
            {
                let wire_sz = u16::wire_size(entry.ty)?;
                probe_typed_array(entry, wire_sz, 2, missing)?;
            }
            TAG_RPC_COEFFICIENT if is_first_image_ifd => {
                if entry.ty == TYPE_DOUBLE && entry.count == 92 {
                    probe_typed_array(entry, 8, 8, missing)?;
                }
            }
            TAG_MODEL_PIXEL_SCALE
            | TAG_MODEL_TIEPOINT
            | TAG_MODEL_TRANSFORMATION
            | TAG_GEO_DOUBLE_PARAMS
                if is_first_image_ifd =>
            {
                let wire_sz = f64::wire_size(entry.ty)?;
                probe_typed_array(entry, wire_sz, 8, missing)?;
            }
            TAG_GEO_KEY_DIRECTORY if is_first_image_ifd => {
                let wire_sz = u16::wire_size(entry.ty)?;
                probe_typed_array(entry, wire_sz, 2, missing)?;
            }
            TAG_GEO_ASCII_PARAMS if is_first_image_ifd => {
                if entry.ty != TYPE_ASCII {
                    return Err(TiffError::Corrupt(
                        "unexpected TIFF field type for GeoAsciiParamsTag",
                    ));
                }
                if entry.count > MAX_TAG_ARRAY_BYTES {
                    return Err(TiffError::Corrupt("GeoAsciiParamsTag exceeds max size"));
                }
                if entry.count > 0
                    && let Err(TiffError::NeedRange { offset, end }) =
                        r.need(entry.value_offset, entry.count)
                {
                    missing.push((offset, end));
                }
            }
            TAG_GDAL_METADATA | TAG_GDAL_NODATA if is_first_image_ifd => {
                if !matches!(entry.ty, TYPE_ASCII | TYPE_BYTE | TYPE_UNDEFINED) {
                    return Err(TiffError::Corrupt(
                        "unexpected TIFF field type for ASCII tag",
                    ));
                }
                if entry.count > MAX_TAG_ARRAY_BYTES {
                    return Err(TiffError::Corrupt("ASCII tag exceeds max size"));
                }
                if entry.count > 0
                    && let Err(TiffError::NeedRange { offset, end }) =
                        r.need(entry.value_offset, entry.count)
                {
                    missing.push((offset, end));
                }
            }
            _ => {}
        }
    }
    if is_first_image_ifd && !is_mask {
        let has_data = (has_tile_offsets && has_tile_counts) || (has_strip_offsets && has_strip_counts);
        if width == 0 || height == 0 || !has_data {
            return Err(TiffError::Corrupt(
                "IFD 0 missing required image dimensions or tile/strip tables",
            ));
        }
    }
    Ok(is_mask)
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

/// Cross-IFD state accumulated while walking the TIFF IFD chain.
struct CogParseState {
    ifds: Vec<IfdMeta>,
    ifd_offsets: Vec<u64>,
    mask_ifds: Vec<MaskIfdMeta>,
    geo_keys: GeoKeys,
    nodata: Option<f32>,
    nodata_f64: Option<f64>,
    nodata_i64: Option<i64>,
    nodata_u64: Option<u64>,
    nodata_raw: Option<String>,
    gdal_metadata_xml: Option<String>,
    color_map: Option<Vec<[u8; 4]>>,
    base_affine: Option<Affine2D>,
    base_dims: Option<(u32, u32)>,
    base_gcp_poly: Option<crate::gcp::GcpPoly>,
    is_georeferenced: bool,
    has_geo_transform: bool,
    has_rpc: bool,
    rpc: Option<Box<crate::rpc::RpcCoeffs>>,
    rpc_tag_doubles: Option<Vec<f64>>,
    gcp_residual_px: Option<f64>,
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
            nodata: None,
            nodata_f64: None,
            nodata_i64: None,
            nodata_u64: None,
            nodata_raw: None,
            gdal_metadata_xml: None,
            color_map: None,
            base_affine: None,
            base_dims: None,
            base_gcp_poly: None,
            is_georeferenced: true,
            has_geo_transform: true,
            has_rpc: false,
            rpc: None,
            rpc_tag_doubles: None,
            gcp_residual_px: None,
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
    pixel_scale: Option<Vec<f64>>,
    tiepoint: Option<Vec<f64>>,
    model_transform: Option<Vec<f64>>,
    raw_geo_keys: Option<Vec<u16>>,
    double_params: Vec<f64>,
    ascii_params: Option<Box<[u8]>>,
}

/// All raw tag values decoded from a single IFD before validation and layout resolution.
struct RawIfdTags {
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
    nodata: Option<f32>,
    nodata_f64: Option<f64>,
    nodata_i64: Option<i64>,
    nodata_u64: Option<u64>,
    nodata_raw: Option<String>,
}

impl Default for RawIfdTags {
    fn default() -> Self {
        Self {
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
            nodata: None,
            nodata_f64: None,
            nodata_i64: None,
            nodata_u64: None,
            nodata_raw: None,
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
) -> Result<RawIfdTags, TiffError> {
    let mut raw = RawIfdTags::default();
    let is_first_image_ifd = state.ifds.is_empty();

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
            TAG_NEW_SUBFILE_TYPE => raw.subfile_type = to_u32(entry.read_u64_scalar(r)?)?,
            TAG_IMAGE_WIDTH => raw.width = to_u32(entry.read_u64_scalar(r)?)?,
            TAG_IMAGE_LENGTH => raw.height = to_u32(entry.read_u64_scalar(r)?)?,
            TAG_BITS_PER_SAMPLE => {
                state.charge_tag(entry.count, 2)?;
                raw.bits_per_sample = Some(entry.read_typed_vec::<u16>(r)?);
            }
            TAG_COMPRESSION => {
                let code = to_u16(entry.read_u64_scalar(r)?)?;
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
            TAG_PHOTOMETRIC => raw.photometric = to_u16(entry.read_u64_scalar(r)?)?,
            TAG_YCBCR_COEFFICIENTS => {
                if entry.ty == TYPE_RATIONAL && entry.count == 3 {
                    let vals = entry.read_rationals(r)?;
                    raw.ycbcr_coefficients = Some([vals[0], vals[1], vals[2]]);
                } else {
                    raw.ycbcr_tags_invalid = true;
                }
            }
            TAG_YCBCR_SUBSAMPLING if entry.count == 2 => {
                let vals = entry.read_typed_vec::<u16>(r)?;
                if vals.len() == 2 {
                    raw.ycbcr_subsampling = Some([vals[0], vals[1]]);
                }
            }
            TAG_REFERENCE_BLACK_WHITE => {
                if entry.ty == TYPE_RATIONAL && entry.count == 6 {
                    let vals = entry.read_rationals(r)?;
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
                let vals = entry.read_typed_vec::<u16>(r)?;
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
                state.charge_tag(entry.count, 8)?;
                raw.strip_offsets = Some(entry.read_typed_vec::<u64>(r)?.into_boxed_slice());
            }
            TAG_SAMPLES_PER_PIXEL => raw.samples_per_pixel = to_u16(entry.read_u64_scalar(r)?)?,
            TAG_ROWS_PER_STRIP => {
                raw.rows_per_strip = entry.read_u64_scalar(r)?.min(u32::MAX as u64) as u32;
            }
            TAG_STRIP_BYTE_COUNTS => {
                state.charge_tag(entry.count, 4)?;
                raw.strip_byte_counts = Some(entry.read_typed_vec::<u32>(r)?.into_boxed_slice());
            }
            TAG_PLANAR_CONFIG => {
                raw.planar_config = match entry.read_u64_scalar(r)? {
                    1 => PlanarConfig::Chunky,
                    2 => PlanarConfig::Planar,
                    _ => return Err(TiffError::Corrupt("invalid PlanarConfiguration")),
                };
            }
            TAG_PREDICTOR => {
                let code = to_u16(entry.read_u64_scalar(r)?)?;
                raw.predictor = match code {
                    1 => Predictor::None,
                    2 => Predictor::HorizontalInt,
                    3 => Predictor::FloatingPoint,
                    other => return Err(TiffError::UnsupportedPredictor(other)),
                };
            }
            TAG_TILE_WIDTH => raw.tile_width = to_u32(entry.read_u64_scalar(r)?)?,
            TAG_TILE_LENGTH => raw.tile_height = to_u32(entry.read_u64_scalar(r)?)?,
            TAG_TILE_OFFSETS => {
                state.charge_tag(entry.count, 8)?;
                raw.tile_offsets = Some(entry.read_typed_vec::<u64>(r)?.into_boxed_slice());
            }
            TAG_TILE_BYTE_COUNTS => {
                state.charge_tag(entry.count, 4)?;
                raw.tile_byte_counts = Some(entry.read_typed_vec::<u32>(r)?.into_boxed_slice());
            }
            TAG_EXTRA_SAMPLES => {
                state.charge_tag(entry.count, 2)?;
                raw.extra_samples = entry.read_typed_vec::<u16>(r)?;
            }
            TAG_SAMPLE_FORMAT => {
                state.charge_tag(entry.count, 2)?;
                raw.sample_format = Some(entry.read_typed_vec::<u16>(r)?);
            }
            TAG_JPEG_TABLES => {
                if !matches!(entry.ty, TYPE_UNDEFINED | TYPE_BYTE)
                    || entry.count > MAX_JPEG_TABLES_BYTES as u64
                {
                    return Err(TiffError::Corrupt("JPEGTables exceeds 64 KiB limit"));
                }
                state.charge_tag(entry.count, 1)?;
                raw.jpeg_tables = Some(entry.read_bytes(r)?);
            }
            TAG_LERC_PARAMETERS if entry.count >= 2 && entry.count <= 16 => {
                state.charge_tag(entry.count, 8)?;
                match entry.read_typed_vec::<u64>(r) {
                    Ok(vals) => {
                        if vals.len() >= 2 {
                            raw.lerc_additional = vals[1] as u32;
                        }
                    }
                    Err(e @ (TiffError::NeedRange { .. } | TiffError::NeedMoreBytes { .. })) => {
                        return Err(e);
                    }
                    Err(_) => {}
                }
            }
            TAG_RPC_COEFFICIENT if is_first_image_ifd => {
                state.has_rpc = true;
                if entry.ty == TYPE_DOUBLE && entry.count == 92 {
                    state.charge_tag(entry.count, 8)?;
                    state.rpc_tag_doubles = Some(entry.read_typed_vec::<f64>(r)?);
                }
            }
            TAG_MODEL_PIXEL_SCALE if is_first_image_ifd => {
                state.charge_tag(entry.count, 8)?;
                raw.georef.pixel_scale = Some(entry.read_typed_vec::<f64>(r)?);
            }
            TAG_MODEL_TIEPOINT if is_first_image_ifd => {
                state.charge_tag(entry.count, 8)?;
                raw.georef.tiepoint = Some(entry.read_typed_vec::<f64>(r)?);
            }
            TAG_MODEL_TRANSFORMATION if is_first_image_ifd => {
                state.charge_tag(entry.count, 8)?;
                raw.georef.model_transform = Some(entry.read_typed_vec::<f64>(r)?);
            }
            TAG_GEO_KEY_DIRECTORY if is_first_image_ifd => {
                state.charge_tag(entry.count, 2)?;
                raw.georef.raw_geo_keys = Some(entry.read_typed_vec::<u16>(r)?);
            }
            TAG_GEO_DOUBLE_PARAMS if is_first_image_ifd => {
                state.charge_tag(entry.count, 8)?;
                raw.georef.double_params = entry.read_typed_vec::<f64>(r)?;
            }
            TAG_GEO_ASCII_PARAMS if is_first_image_ifd => {
                if entry.ty != TYPE_ASCII {
                    return Err(TiffError::Corrupt(
                        "unexpected TIFF field type for GeoAsciiParamsTag",
                    ));
                }
                state.charge_tag(entry.count, 1)?;
                raw.georef.ascii_params = Some(entry.read_bytes(r)?);
            }
            TAG_GDAL_METADATA if is_first_image_ifd => {
                state.charge_tag(entry.count, 1)?;
                raw.gdal_metadata_xml = Some(entry.read_ascii(r)?);
            }
            TAG_GDAL_NODATA if is_first_image_ifd => {
                state.charge_tag(entry.count, 1)?;
                let s = entry.read_ascii(r)?;
                let clean = s.split('\0').next().unwrap_or("").trim();
                if let Ok(v) = clean.parse::<i64>() {
                    raw.nodata_i64 = Some(v);
                }
                if let Ok(v) = clean.parse::<u64>() {
                    raw.nodata_u64 = Some(v);
                }
                if let Some(v) = parse_gdal_nodata(&s) {
                    raw.nodata = Some(v as f32);
                    raw.nodata_f64 = Some(v);
                } else if !s.is_empty() {
                    raw.nodata_raw = Some(s);
                }
            }
            _ => {}
        }
    }
    Ok(raw)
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

    if raw.tile_width > 0 && raw.tile_height > 0 {
        if let (Some(offs), Some(cnts)) = (raw.tile_offsets, raw.tile_byte_counts) {
            let ta = raw.width.div_ceil(raw.tile_width);
            let td = raw.height.div_ceil(raw.tile_height);
            let exp = (ta as usize).saturating_mul(td as usize);
            if offs.len() < exp || cnts.len() < exp {
                return Err(TiffError::Corrupt(
                    "mask IFD tile offset/byte-count table shorter than tile grid",
                ));
            }
            let offs: Box<[u64]> = if offs.len() > exp { offs[..exp].into() } else { offs };
            let cnts: Box<[u32]> = if cnts.len() > exp { cnts[..exp].into() } else { cnts };
            let bytes = offs
                .len()
                .saturating_mul(8)
                .saturating_add(cnts.len().saturating_mul(4));
            state.charge_meta_bytes(bytes)?;
            return Ok(Some(MaskIfdMeta {
                width: raw.width,
                height: raw.height,
                tile_width: raw.tile_width,
                tile_height: raw.tile_height,
                tiles_across: ta,
                tiles_down: td,
                bits_per_sample: mask_bps,
                compression: raw.compression,
                predictor: raw.predictor,
                is_stripped: false,
                layout: MaskBlockLayout {
                    tile_width: raw.tile_width,
                    tile_height: raw.tile_height,
                    bits_per_sample: mask_bps,
                    compression: raw.compression,
                    predictor: raw.predictor,
                },
                tile_offsets: offs,
                tile_byte_counts: cnts,
            }));
        }
    } else if let (Some(offs), Some(cnts)) = (raw.strip_offsets, raw.strip_byte_counts) {
        let rps = if raw.rows_per_strip == 0 {
            raw.height
        } else {
            raw.rows_per_strip
        }
        .clamp(1, raw.height.max(1));
        if raw.width > 0 && raw.height > 0 {
            let td = raw.height.div_ceil(rps);
            let exp = td as usize;
            if offs.len() < exp || cnts.len() < exp {
                return Err(TiffError::Corrupt(
                    "mask IFD strip offset/byte-count table shorter than strip count",
                ));
            }
            let offs: Box<[u64]> = if offs.len() > exp { offs[..exp].into() } else { offs };
            let cnts: Box<[u32]> = if cnts.len() > exp { cnts[..exp].into() } else { cnts };
            let bytes = offs
                .len()
                .saturating_mul(8)
                .saturating_add(cnts.len().saturating_mul(4));
            state.charge_meta_bytes(bytes)?;
            return Ok(Some(MaskIfdMeta {
                width: raw.width,
                height: raw.height,
                tile_width: raw.width,
                tile_height: rps,
                tiles_across: 1,
                tiles_down: td,
                bits_per_sample: mask_bps,
                compression: raw.compression,
                predictor: raw.predictor,
                is_stripped: true,
                layout: MaskBlockLayout {
                    tile_width: raw.width,
                    tile_height: rps,
                    bits_per_sample: mask_bps,
                    compression: raw.compression,
                    predictor: raw.predictor,
                },
                tile_offsets: offs,
                tile_byte_counts: cnts,
            }));
        }
    }
    Ok(None)
}

fn resolve_sample_type(
    bits_per_sample: Option<&[u16]>,
    sample_format: Option<&[u16]>,
) -> Result<SampleType, TiffError> {
    let bps = match bits_per_sample {
        Some(v) if !v.is_empty() => {
            if v.iter().any(|&x| x != v[0]) {
                return Err(TiffError::Corrupt(
                    "heterogeneous BitsPerSample across bands is not supported",
                ));
            }
            v[0]
        }
        _ => 0,
    };
    let fmt = match sample_format {
        Some(v) if !v.is_empty() => {
            if v.iter().any(|&x| x != v[0]) {
                return Err(TiffError::Corrupt(
                    "heterogeneous SampleFormat across bands is not supported",
                ));
            }
            v[0]
        }
        _ => 1,
    };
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
            state.gcp_residual_px = Some(fit.residual_px);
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
            state.has_geo_transform = false;
            state.is_georeferenced = true;
            (aff, None)
        } else {
            // Ungeoreferenced TIFF (U3) or degenerate/zero-scale RPC: allow pixel-space
            // metadata, preview, and statistics while returning 400 on geographic routes.
            state.has_geo_transform = false;
            state.is_georeferenced = false;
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
        state.base_affine = Some(aff);
        state.base_dims = Some((width, height));
        state.base_gcp_poly = poly.clone();
        (aff, poly.map(Box::new))
    } else {
        let base = state.base_affine.ok_or(TiffError::MissingGeoTransform)?;
        let (bw, bh) = state.base_dims.ok_or(TiffError::MissingGeoTransform)?;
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

fn parse_single_ifd(
    r: &Reader<'_>,
    current_ifd_offset: u64,
    entries: &[TagEntry],
    state: &mut CogParseState,
) -> Result<(), TiffError> {
    let raw = decode_ifd_tags(r, entries, state)?;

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
        if state.nodata.is_none() {
            state.nodata = raw.nodata;
        }
        if state.nodata_f64.is_none() {
            state.nodata_f64 = raw.nodata_f64;
        }
        if state.nodata_i64.is_none() {
            state.nodata_i64 = raw.nodata_i64;
        }
        if state.nodata_u64.is_none() {
            state.nodata_u64 = raw.nodata_u64;
        }
        if state.nodata_raw.is_none() {
            state.nodata_raw = raw.nodata_raw;
        }
        if state.rpc.is_none() {
            let (xml_items, pixel_is_area) = state
                .gdal_metadata_xml
                .as_deref()
                .map(extract_gdal_rpc_items)
                .unwrap_or_default();
            if !xml_items.is_empty() {
                state.has_rpc = true;
            }
            let parsed = state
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
                });
            if let Some(rpc_coeffs) = parsed {
                state.rpc = Some(Box::new(rpc_coeffs));
            }
        }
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

    let (tile_width, tile_height, tile_offsets, tile_byte_counts, is_stripped) =
        if raw.tile_width > 0 && raw.tile_height > 0 {
            let to = raw.tile_offsets.ok_or(TiffError::NotTiled)?;
            let tbc = raw.tile_byte_counts.ok_or(TiffError::NotTiled)?;
            (raw.tile_width, raw.tile_height, to, tbc, false)
        } else if let (Some(so), Some(sbc)) = (raw.strip_offsets, raw.strip_byte_counts) {
            let rps = if raw.rows_per_strip == 0 || raw.rows_per_strip > raw.height {
                raw.height
            } else {
                raw.rows_per_strip
            };
            (raw.width, rps, so, sbc, true)
        } else {
            return Err(TiffError::NotTiled);
        };

    let tiles_across = raw.width.div_ceil(tile_width);
    let tiles_down = raw.height.div_ceil(tile_height);
    let planes: u64 = match raw.planar_config {
        PlanarConfig::Chunky => 1,
        PlanarConfig::Planar => raw.samples_per_pixel as u64,
    };
    let expected_tiles = (tiles_across as u64)
        .checked_mul(tiles_down as u64)
        .and_then(|n| n.checked_mul(planes))
        .ok_or(TiffError::Corrupt("tile grid count overflow"))?;
    if (tile_offsets.len() as u64) < expected_tiles
        || (tile_byte_counts.len() as u64) < expected_tiles
    {
        return Err(TiffError::Corrupt(
            "truncated tile/strip offset or byte-count table",
        ));
    }
    let expected_usize = expected_tiles as usize;
    let tile_offsets: Box<[u64]> = if tile_offsets.len() > expected_usize {
        tile_offsets[..expected_usize].into()
    } else {
        tile_offsets
    };
    let tile_byte_counts: Box<[u32]> = if tile_byte_counts.len() > expected_usize {
        tile_byte_counts[..expected_usize].into()
    } else {
        tile_byte_counts
    };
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
        byte_order: r.bo,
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

    Ok(CogIndex {
        byte_order,
        is_bigtiff,
        is_georeferenced: state.is_georeferenced,
        has_geo_transform: state.has_geo_transform,
        has_rpc: state.has_rpc,
        rpc: state.rpc,
        main_ifd_offset,
        ifd_offsets,
        gcp_residual_px: state.gcp_residual_px,
        nodata: state.nodata,
        nodata_f64: state.nodata_f64,
        nodata_i64: state.nodata_i64,
        nodata_u64: state.nodata_u64,
        nodata_raw: state.nodata_raw,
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

fn parse_cog_with_backing(backing: Backing<'_>) -> Result<CogIndex, TiffError> {
    let TiffHeader {
        reader,
        is_bigtiff,
        first_ifd,
    } = parse_tiff_header(backing)?;

    let mut state = CogParseState::new();
    // Guard against cyclic IFD chains and runaway IFD counts.
    let mut visited_ifds: Vec<u64> = Vec::with_capacity(16);
    let mut next_ifd = first_ifd;

    while next_ifd != 0 {
        if visited_ifds.contains(&next_ifd) {
            return Err(TiffError::Corrupt("cyclic IFD chain"));
        }
        if visited_ifds.len() >= 64 {
            return Err(TiffError::Corrupt("IFD chain exceeds 64 entries"));
        }
        visited_ifds.push(next_ifd);
        let current_ifd_offset = next_ifd;
        let (entries, following) = parse_ifd_entries(&reader, next_ifd, is_bigtiff)?;
        next_ifd = following;

        parse_single_ifd(&reader, current_ifd_offset, &entries, &mut state)?;
    }

    finalize_cog_index(reader.bo, is_bigtiff, first_ifd, state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hostile_bigtiff_num_entries_overflow_is_rejected_cleanly() {
        // 32-byte BigTIFF header pointing to IFD at offset 16 with num_entries = 1 << 62
        // (formerly wrapped `num_entries * 20 == 0` in release and aborted in Vec::with_capacity).
        let mut buf = Vec::with_capacity(32);
        buf.extend_from_slice(b"II"); // little-endian
        buf.extend_from_slice(&43u16.to_le_bytes()); // BigTIFF
        buf.extend_from_slice(&8u16.to_le_bytes()); // offset byte size
        buf.extend_from_slice(&0u16.to_le_bytes()); // reserved
        buf.extend_from_slice(&16u64.to_le_bytes()); // first IFD offset
        buf.extend_from_slice(&(1u64 << 62).to_le_bytes()); // overflowing num_entries
        buf.extend_from_slice(&0u64.to_le_bytes()); // next IFD
        let err = parse_cog(&buf).unwrap_err();
        assert!(matches!(err, TiffError::Corrupt(_)), "got {err:?}");
    }

    #[test]
    fn hostile_integer_array_type_and_amplification_are_rejected_before_alloc() {
        // Classic TIFF with a single IFD entry: TAG_TILE_OFFSETS (324) with ty=TYPE_BYTE (1)
        // and count=33_554_432 (formerly allocated 256 MiB before rejecting TYPE_BYTE).
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // 1 entry
        buf.extend_from_slice(&TAG_TILE_OFFSETS.to_le_bytes());
        buf.extend_from_slice(&TYPE_BYTE.to_le_bytes());
        buf.extend_from_slice(&33_554_432u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD
        let err = parse_cog(&buf).unwrap_err();
        assert!(matches!(err, TiffError::Corrupt(_)), "got {err:?}");

        // Same header with ty=TYPE_SHORT (3) and count=8_000_000: wire=16 MiB, output u64=64 MiB
        // (> 32 MiB cap), must be rejected before reading or allocating.
        buf[12..14].copy_from_slice(&TYPE_SHORT.to_le_bytes());
        buf[14..18].copy_from_slice(&8_000_000u32.to_le_bytes());
        let err2 = parse_cog(&buf).unwrap_err();
        assert!(matches!(err2, TiffError::Corrupt(_)), "got {err2:?}");
    }

    #[test]
    fn hostile_duplicate_ifd_tags_are_rejected_immediately() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes()); // 2 duplicate TAG_TILE_OFFSETS entries
        for _ in 0..2 {
            buf.extend_from_slice(&TAG_TILE_OFFSETS.to_le_bytes());
            buf.extend_from_slice(&TYPE_LONG.to_le_bytes());
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        let err = parse_cog(&buf).unwrap_err();
        assert!(
            matches!(err, TiffError::Corrupt("duplicate TIFF tag in IFD")),
            "got {err:?}"
        );
    }

    #[test]
    fn unknown_field_type_on_ascii_tag_is_rejected_without_range_fetch() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // 1 entry
        buf.extend_from_slice(&TAG_GDAL_NODATA.to_le_bytes());
        buf.extend_from_slice(&99u16.to_le_bytes()); // unknown TIFF field type
        buf.extend_from_slice(&33_554_432u32.to_le_bytes()); // 32 MiB count
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        let err = parse_cog(&buf).unwrap_err();
        assert!(
            matches!(
                err,
                TiffError::Corrupt("unexpected TIFF field type for ASCII tag")
            ),
            "expected Corrupt(unexpected TIFF field type for ASCII tag), got {err:?}"
        );
    }

    #[test]
    fn duplicate_lerc_parameters_rejected() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        for _ in 0..2 {
            buf.extend_from_slice(&TAG_LERC_PARAMETERS.to_le_bytes());
            buf.extend_from_slice(&TYPE_LONG.to_le_bytes());
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        let err = parse_cog(&buf).unwrap_err();
        assert!(
            matches!(err, TiffError::Corrupt("duplicate TIFF tag in IFD")),
            "got {err:?}"
        );
    }

    #[test]
    fn miniswhite_synthesizes_inverted_grayscale_palette() {
        // Minimal classic LE TIFF with Photometric=0 (MinIsWhite), 1-band uint8, 1 strip.
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        let entries: &[(u16, u16, u32, u32)] = &[
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 4),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 8),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 0),
            (TAG_STRIP_OFFSETS, TYPE_LONG, 1, 200),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
            (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 4),
            (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, 16),
        ];
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for &(tag, typ, cnt, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
        let cog = parse_cog(&buf).expect("parse MinIsWhite TIFF");
        let pal = cog
            .color_map
            .expect("MinIsWhite should synthesize inverted palette");
        assert_eq!(pal.len(), 256);
        assert_eq!(pal[0], [255, 255, 255, 255]);
        assert_eq!(pal[1], [254, 254, 254, 255]);
        assert_eq!(pal[255], [0, 0, 0, 255]);
    }

    #[test]
    fn miniswhite_uint16_preserves_photometric_without_synthesizing_palette() {
        // Minimal classic LE TIFF with Photometric=0 (MinIsWhite), 1-band uint16, 1 strip.
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        let entries: &[(u16, u16, u32, u32)] = &[
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 2),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 2),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 16),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 0),
            (TAG_STRIP_OFFSETS, TYPE_LONG, 1, 200),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
            (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 2),
            (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, 8),
        ];
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for &(tag, typ, cnt, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
        let cog = parse_cog(&buf).expect("parse 16-bit MinIsWhite TIFF");
        assert_eq!(cog.full_res().photometric, 0);
        assert_eq!(cog.full_res().sample_type, SampleType::Uint16);
        assert!(
            cog.color_map.is_none(),
            "16-bit MinIsWhite must not synthesize a 65,536-entry ColorMap"
        );
    }

    #[test]
    fn jxl_compression_tags_map_to_jxl_and_50000_stays_zstd() {
        for (code, expected) in [
            (50000u16, Compression::Zstd),
            (50001u16, Compression::Webp),
            (50002u16, Compression::Jxl),
            (52546u16, Compression::Jxl),
        ] {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"II");
            buf.extend_from_slice(&42u16.to_le_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes());
            let entries: &[(u16, u16, u32, u32)] = &[
                (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4),
                (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 4),
                (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 8),
                (TAG_COMPRESSION, TYPE_SHORT, 1, code as u32),
                (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
                (TAG_STRIP_OFFSETS, TYPE_LONG, 1, 200),
                (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
                (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 4),
                (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, 16),
            ];
            buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            for &(tag, typ, cnt, val) in entries {
                buf.extend_from_slice(&tag.to_le_bytes());
                buf.extend_from_slice(&typ.to_le_bytes());
                buf.extend_from_slice(&cnt.to_le_bytes());
                buf.extend_from_slice(&val.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes());
            let cog = parse_cog(&buf).expect("parse compression TIFF");
            assert_eq!(cog.full_res().compression, expected, "code={code}");
        }
    }

    #[test]
    fn parses_rpc_tag_50844_and_gdal_metadata_rpc_domain() {
        // Build minimal LE TIFF with Tag 50844 (92 f64s) and no GeoTransform
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        let num_entries = 10u16;
        let data_off = (8 + 2 + num_entries as usize * 12 + 4) as u32;
        let rpc_off = data_off;
        let pixel_off = data_off + 92 * 8;
        let entries: &[(u16, u16, u32, u32)] = &[
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 64),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 64),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 8),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
            (TAG_STRIP_OFFSETS, TYPE_LONG, 1, pixel_off),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
            (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 64),
            (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, 64 * 64),
            (TAG_RPC_COEFFICIENT, TYPE_DOUBLE, 92, rpc_off),
        ];
        buf.extend_from_slice(&num_entries.to_le_bytes());
        for &(tag, typ, cnt, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        let mut rpc_vals = [0.0f64; 92];
        rpc_vals[2] = 32.0; // LINE_OFF
        rpc_vals[3] = 32.0; // SAMP_OFF
        rpc_vals[4] = 37.75; // LAT_OFF
        rpc_vals[5] = -122.25; // LONG_OFF
        rpc_vals[6] = 100.0; // HEIGHT_OFF
        rpc_vals[7] = 32.0; // LINE_SCALE
        rpc_vals[8] = 32.0; // SAMP_SCALE
        rpc_vals[9] = 0.01; // LAT_SCALE
        rpc_vals[10] = 0.01; // LONG_SCALE
        rpc_vals[11] = 100.0; // HEIGHT_SCALE
        rpc_vals[12 + 2] = -1.0; // LINE_NUM_COEFF[2] = -P
        rpc_vals[32] = 1.0; // LINE_DEN_COEFF[0] = 1
        rpc_vals[52 + 1] = 1.0; // SAMP_NUM_COEFF[1] = +L
        rpc_vals[72] = 1.0; // SAMP_DEN_COEFF[0] = 1
        for v in rpc_vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&vec![1u8; 64 * 64]);
        let cog = parse_cog(&buf).expect("parse RPC tag 50844 TIFF");
        assert!(cog.is_georeferenced);
        assert!(!cog.has_geo_transform);
        assert!(cog.has_rpc);
        assert!(cog.rpc.is_some());
        let (rx, ry) = cog.full_res().pixel_resolution();
        assert!((rx - 0.01 / 32.0).abs() < 1e-10);
        assert!((ry - 0.01 / 32.0).abs() < 1e-10);

        // Now test Tag 42112 GDAL_METADATA domain="RPC" without Tag 50844
        let xml = concat!(
            "<GDALMetadata>",
            "<Item name=\"LINE_OFF\" domain=\"RPC\">32</Item>",
            "<Item name=\"SAMP_OFF\" domain=\"RPC\">32</Item>",
            "<Item name=\"LAT_OFF\" domain=\"RPC\">37.75</Item>",
            "<Item name=\"LONG_OFF\" domain=\"RPC\">-122.25</Item>",
            "<Item name=\"HEIGHT_OFF\" domain=\"RPC\">100</Item>",
            "<Item name=\"LINE_SCALE\" domain=\"RPC\">32</Item>",
            "<Item name=\"SAMP_SCALE\" domain=\"RPC\">32</Item>",
            "<Item name=\"LAT_SCALE\" domain=\"RPC\">0.01</Item>",
            "<Item name=\"LONG_SCALE\" domain=\"RPC\">0.01</Item>",
            "<Item name=\"HEIGHT_SCALE\" domain=\"RPC\">100</Item>",
            "<Item name=\"LINE_NUM_COEFF\" domain=\"RPC\">0 0 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0</Item>",
            "<Item name=\"LINE_DEN_COEFF\" domain=\"RPC\">1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0</Item>",
            "<Item name=\"SAMP_NUM_COEFF\" domain=\"RPC\">0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0</Item>",
            "<Item name=\"SAMP_DEN_COEFF\" domain=\"RPC\">1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0</Item>",
            "</GDALMetadata>\0"
        );
        let mut buf2 = Vec::new();
        buf2.extend_from_slice(b"II");
        buf2.extend_from_slice(&42u16.to_le_bytes());
        buf2.extend_from_slice(&8u32.to_le_bytes());
        let data_off2 = (8 + 2 + 10 * 12 + 4) as u32;
        let xml_off = data_off2;
        let pixel_off2 = xml_off + xml.len() as u32;
        let entries2: &[(u16, u16, u32, u32)] = &[
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 64),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 64),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 8),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
            (TAG_STRIP_OFFSETS, TYPE_LONG, 1, pixel_off2),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
            (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 64),
            (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, 64 * 64),
            (TAG_GDAL_METADATA, TYPE_ASCII, xml.len() as u32, xml_off),
        ];
        buf2.extend_from_slice(&10u16.to_le_bytes());
        for &(tag, typ, cnt, val) in entries2 {
            buf2.extend_from_slice(&tag.to_le_bytes());
            buf2.extend_from_slice(&typ.to_le_bytes());
            buf2.extend_from_slice(&cnt.to_le_bytes());
            buf2.extend_from_slice(&val.to_le_bytes());
        }
        buf2.extend_from_slice(&0u32.to_le_bytes());
        buf2.extend_from_slice(xml.as_bytes());
        buf2.extend_from_slice(&vec![1u8; 64 * 64]);
        let cog2 = parse_cog(&buf2).expect("parse GDAL_METADATA RPC TIFF");
        assert!(cog2.is_georeferenced);
        assert!(cog2.rpc.is_some());
    }

    #[test]
    fn parse_geo_keys_extracts_omerc_double_params() {
        let raw_keys: [u16; 4 + 4 * 4] = [
            1, 1, 0, 4, // header, 4 keys
            3075, 0, 1, 3, // CT_ObliqueMercator
            3093, TAG_GEO_DOUBLE_PARAMS, 1, 0, // scale_at_center
            3094, TAG_GEO_DOUBLE_PARAMS, 1, 1, // azimuth_angle
            3096, TAG_GEO_DOUBLE_PARAMS, 1, 2, // rectified_grid_angle
        ];
        let doubles = [0.99984, 323.025_796_466_666_66, 323.130_102_361_111_1];
        let gk = parse_geo_keys(&raw_keys, &doubles, None);
        assert_eq!(gk.proj_coord_trans, Some(3));
        assert_eq!(gk.scale_at_center, Some(0.99984));
        assert_eq!(gk.azimuth_angle, Some(323.025_796_466_666_66));
        assert_eq!(gk.rectified_grid_angle, Some(323.130_102_361_111_1));
    }

    #[test]
    fn parse_geo_keys_extracts_gdal_esri_54009_pe_string() {
        // Exact GeoKeyDirectory, GeoDoubleParams, and GeoAsciiParams written by GDAL for ESRI:54009.
        let ascii = concat!(
            "World_Mollweide|",
            "GCS Name = WGS 84|Primem = Greenwich||",
            r#"ESRI PE String = PROJCS["World_Mollweide",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Mollweide"],PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",0.0],UNIT["Meter",1.0]]|"#,
            "\0"
        );
        let raw_keys: [u16; 4 + 12 * 4] = [
            1, 1, 0, 12,
            1024, 0, 1, 32767,
            1025, 0, 1, 1,
            1026, TAG_GEO_ASCII_PARAMS, 16, 0,
            2048, 0, 1, 32767,
            2049, TAG_GEO_ASCII_PARAMS, 38, 16,
            2050, 0, 1, 6326,
            2054, 0, 1, 9102,
            2057, TAG_GEO_DOUBLE_PARAMS, 1, 1,
            2059, TAG_GEO_DOUBLE_PARAMS, 1, 0,
            2061, TAG_GEO_DOUBLE_PARAMS, 1, 2,
            3073, TAG_GEO_ASCII_PARAMS, 328, 54,
            3076, 0, 1, 9001,
        ];
        let doubles = [298.257_223_563, 6_378_137.0, 0.0];
        let gk = parse_geo_keys(&raw_keys, &doubles, Some(ascii.as_bytes()));
        assert_eq!(gk.model_type, Some(32767));
        assert_eq!(gk.gt_citation.as_deref(), Some("World_Mollweide"));
        assert_eq!(gk.projected_cs_type, None);
        assert_eq!(gk.proj_coord_trans, None);
        assert_eq!(gk.proj_linear_units, Some(9001));
        let pcs = gk.pcs_citation.as_deref().expect("PCSCitationGeoKey missing");
        assert!(pcs.starts_with(r#"ESRI PE String = PROJCS["World_Mollweide""#));
        assert!(pcs.ends_with(r#"UNIT["Meter",1.0]]"#));
    }

    #[test]
    fn parse_geo_keys_extracts_gdal_geostationary_goes_and_meteosat_pe_strings() {
        for (label, pe) in [
            (
                "GOES-16",
                r#"ESRI PE String = PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",-75],PARAMETER["satellite_height",35786023],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1],EXTENSION["PROJ4","+proj=geos +h=35786023 +lon_0=-75 +sweep=x +datum=WGS84 +units=m +no_defs"]]"#,
            ),
            (
                "Meteosat",
                r#"ESRI PE String = PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",0],PARAMETER["satellite_height",35785831],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1],EXTENSION["PROJ4","+proj=geos +h=35785831 +lon_0=0 +sweep=y +datum=WGS84 +units=m +no_defs"]]"#,
            ),
        ] {
            let ascii = format!("{pe}|\0");
            let raw_keys: [u16; 4 + 5 * 4] = [
                1, 1, 0, 5,
                1024, 0, 1, 32767,
                1025, 0, 1, 1,
                2048, 0, 1, 4326,
                3073, TAG_GEO_ASCII_PARAMS, (pe.len() + 1) as u16, 0,
                3076, 0, 1, 9001,
            ];
            let gk = parse_geo_keys(&raw_keys, &[], Some(ascii.as_bytes()));
            assert_eq!(gk.model_type, Some(32767), "{label}");
            assert_eq!(gk.projected_cs_type, None, "{label}");
            assert_eq!(gk.proj_coord_trans, None, "{label}");
            assert_eq!(gk.proj_linear_units, Some(9001), "{label}");
            assert_eq!(gk.pcs_citation.as_deref(), Some(pe), "{label}");
        }
    }

    #[test]
    fn parse_cog_reads_gdal_esri_54009_geo_ascii_params_tag() {
        let ascii = concat!(
            "World_Mollweide|",
            "GCS Name = WGS 84|Primem = Greenwich||",
            r#"ESRI PE String = PROJCS["World_Mollweide",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Mollweide"],PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",0.0],UNIT["Meter",1.0]]|"#,
            "\0"
        );
        let raw_keys: [u16; 4 + 12 * 4] = [
            1, 1, 0, 12,
            1024, 0, 1, 32767,
            1025, 0, 1, 1,
            1026, TAG_GEO_ASCII_PARAMS, 16, 0,
            2048, 0, 1, 32767,
            2049, TAG_GEO_ASCII_PARAMS, 38, 16,
            2050, 0, 1, 6326,
            2054, 0, 1, 9102,
            2057, TAG_GEO_DOUBLE_PARAMS, 1, 1,
            2059, TAG_GEO_DOUBLE_PARAMS, 1, 0,
            2061, TAG_GEO_DOUBLE_PARAMS, 1, 2,
            3073, TAG_GEO_ASCII_PARAMS, 328, 54,
            3076, 0, 1, 9001,
        ];
        let doubles = [298.257_223_563_f64, 6_378_137.0, 0.0];
        let pixel_scale = [500_000.0_f64, 500_000.0, 0.0];
        let tiepoint = [0.0_f64, 0.0, 0.0, -1_000_000.0, 1_000_000.0, 0.0];

        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());

        let n_entries: u16 = 16;
        let ifd_end = 8 + 2 + (n_entries as usize) * 12 + 4;
        let mut extra = Vec::new();

        let tile_off = (ifd_end + extra.len()) as u32;
        extra.extend(std::iter::repeat_n(0u8, 16));

        let ps_off = (ifd_end + extra.len()) as u32;
        for v in pixel_scale {
            extra.extend_from_slice(&v.to_le_bytes());
        }
        let tp_off = (ifd_end + extra.len()) as u32;
        for v in tiepoint {
            extra.extend_from_slice(&v.to_le_bytes());
        }
        let gk_off = (ifd_end + extra.len()) as u32;
        for v in raw_keys {
            extra.extend_from_slice(&v.to_le_bytes());
        }
        let gd_off = (ifd_end + extra.len()) as u32;
        for v in doubles {
            extra.extend_from_slice(&v.to_le_bytes());
        }
        let ga_off = (ifd_end + extra.len()) as u32;
        extra.extend_from_slice(ascii.as_bytes());

        let mut entries: Vec<(u16, u16, u32, u32)> = vec![
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 4),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 8),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
            (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
            (TAG_TILE_WIDTH, TYPE_LONG, 1, 4),
            (TAG_TILE_LENGTH, TYPE_LONG, 1, 4),
            (TAG_TILE_OFFSETS, TYPE_LONG, 1, tile_off),
            (TAG_TILE_BYTE_COUNTS, TYPE_LONG, 1, 16),
            (TAG_MODEL_PIXEL_SCALE, TYPE_DOUBLE, 3, ps_off),
            (TAG_MODEL_TIEPOINT, TYPE_DOUBLE, 6, tp_off),
            (TAG_GEO_KEY_DIRECTORY, TYPE_SHORT, raw_keys.len() as u32, gk_off),
            (TAG_GEO_DOUBLE_PARAMS, TYPE_DOUBLE, doubles.len() as u32, gd_off),
            (TAG_GEO_ASCII_PARAMS, TYPE_ASCII, ascii.len() as u32, ga_off),
        ];
        entries.sort_by_key(|e| e.0);
        assert_eq!(entries.len(), n_entries as usize);

        buf.extend_from_slice(&n_entries.to_le_bytes());
        for (tag, ty, cnt, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&extra);

        let cog = parse_cog(&buf).expect("GDAL ESRI:54009 GeoTIFF should parse");
        assert_eq!(cog.epsg(), None);
        assert_eq!(cog.geo_keys.gt_citation.as_deref(), Some("World_Mollweide"));
        let pcs = cog
            .geo_keys
            .pcs_citation
            .as_deref()
            .expect("PCSCitationGeoKey should be extracted from GeoAsciiParamsTag");
        assert!(pcs.contains(r#"PROJECTION["Mollweide"]"#));

        // Interior NUL must truncate the GeoKey slice before any trailing payload.
        let nul_ascii = b"World\0|ESRI PE String = PROJCS[...]|";
        let nul_keys: [u16; 4 + 4] = [
            1, 1, 0, 1,
            3073, TAG_GEO_ASCII_PARAMS, nul_ascii.len() as u16, 0,
        ];
        let gk_nul = parse_geo_keys(&nul_keys, &[], Some(nul_ascii));
        assert_eq!(gk_nul.pcs_citation.as_deref(), Some("World"));

        // Non-ASCII field type (TYPE_BYTE) on GeoAsciiParamsTag (34737) must be rejected.
        let mut bad_buf = buf.clone();
        // Locate TAG_GEO_ASCII_PARAMS (34737 = 0x87B1) in the IFD and mutate its type to TYPE_BYTE (1).
        for chunk in bad_buf[10..10 + (n_entries as usize) * 12].chunks_exact_mut(12) {
            if u16::from_le_bytes([chunk[0], chunk[1]]) == TAG_GEO_ASCII_PARAMS {
                chunk[2..4].copy_from_slice(&TYPE_BYTE.to_le_bytes());
            }
        }
        assert!(parse_cog(&bad_buf).is_err());
    }

    #[test]
    fn read_typed_vec_handles_le_be_and_width_conversions() {
        // Test LE & BE for u16, u32 (from SHORT/LONG/LONG8), u64 (from SHORT/LONG/LONG8), and f64
        for bo in [ByteOrder::Little, ByteOrder::Big] {
            let mut raw = Vec::new();
            let push_u16 = |b: &mut Vec<u8>, v: u16| match bo {
                ByteOrder::Little => b.extend_from_slice(&v.to_le_bytes()),
                ByteOrder::Big => b.extend_from_slice(&v.to_be_bytes()),
            };
            let push_u32 = |b: &mut Vec<u8>, v: u32| match bo {
                ByteOrder::Little => b.extend_from_slice(&v.to_le_bytes()),
                ByteOrder::Big => b.extend_from_slice(&v.to_be_bytes()),
            };
            let push_u64 = |b: &mut Vec<u8>, v: u64| match bo {
                ByteOrder::Little => b.extend_from_slice(&v.to_le_bytes()),
                ByteOrder::Big => b.extend_from_slice(&v.to_be_bytes()),
            };
            let push_f64 = |b: &mut Vec<u8>, v: f64| match bo {
                ByteOrder::Little => b.extend_from_slice(&v.to_le_bytes()),
                ByteOrder::Big => b.extend_from_slice(&v.to_be_bytes()),
            };

            let off_u16 = raw.len() as u64;
            push_u16(&mut raw, 7);
            push_u16(&mut raw, 42);

            let off_u32 = raw.len() as u64;
            push_u32(&mut raw, 100_000);
            push_u32(&mut raw, 200_000);

            let off_u64 = raw.len() as u64;
            push_u64(&mut raw, 500);
            push_u64(&mut raw, u32::MAX as u64 + 1);

            let off_f64 = raw.len() as u64;
            push_f64(&mut raw, 1.5);
            push_f64(&mut raw, -2.25);

            let r = Reader {
                backing: Backing::Contiguous(&raw),
                bo,
            };

            let e_u16 = TagEntry {
                tag: TAG_BITS_PER_SAMPLE,
                ty: TYPE_SHORT,
                count: 2,
                value_offset: off_u16,
            };
            assert_eq!(e_u16.read_typed_vec::<u16>(&r).unwrap(), vec![7, 42]);
            assert_eq!(e_u16.read_typed_vec::<u32>(&r).unwrap(), vec![7, 42]);
            assert_eq!(e_u16.read_typed_vec::<u64>(&r).unwrap(), vec![7, 42]);

            let e_u32 = TagEntry {
                tag: TAG_TILE_OFFSETS,
                ty: TYPE_LONG,
                count: 2,
                value_offset: off_u32,
            };
            assert_eq!(
                e_u32.read_typed_vec::<u32>(&r).unwrap(),
                vec![100_000, 200_000]
            );
            assert_eq!(
                e_u32.read_typed_vec::<u64>(&r).unwrap(),
                vec![100_000, 200_000]
            );

            let e_u64 = TagEntry {
                tag: TAG_TILE_BYTE_COUNTS,
                ty: TYPE_LONG8,
                count: 2,
                value_offset: off_u64,
            };
            assert_eq!(
                e_u64.read_typed_vec::<u64>(&r).unwrap(),
                vec![500, u32::MAX as u64 + 1]
            );
            assert!(matches!(
                e_u64.read_typed_vec::<u32>(&r),
                Err(TiffError::Corrupt("tile byte count exceeds u32"))
            ));

            let e_f64 = TagEntry {
                tag: TAG_MODEL_PIXEL_SCALE,
                ty: TYPE_DOUBLE,
                count: 2,
                value_offset: off_f64,
            };
            assert_eq!(e_f64.read_typed_vec::<f64>(&r).unwrap(), vec![1.5, -2.25]);
        }
    }

    #[test]
    fn parse_gdal_nodata_matches_gdal_atof_semantics() {
        // Leading numeric prefixes (including decimal comma and hex-like 0x07)
        assert_eq!(parse_gdal_nodata("7,0"), Some(7.0));
        assert_eq!(parse_gdal_nodata("0x07"), Some(0.0));
        assert_eq!(parse_gdal_nodata("7 "), Some(7.0));
        assert_eq!(parse_gdal_nodata("  7"), Some(7.0));
        assert_eq!(parse_gdal_nodata("7e0"), Some(7.0));
        assert_eq!(parse_gdal_nodata("+7"), Some(7.0));
        assert_eq!(parse_gdal_nodata("-9999"), Some(-9999.0));
        assert_eq!(parse_gdal_nodata(".5"), Some(0.5));
        assert_eq!(parse_gdal_nodata("7."), Some(7.0));
        assert_eq!(parse_gdal_nodata("7e"), Some(7.0));
        assert_eq!(parse_gdal_nodata("7e+"), Some(7.0));
        assert_eq!(parse_gdal_nodata("7e+2px"), Some(700.0));
        assert_eq!(parse_gdal_nodata("7\0garbage"), Some(7.0));
        assert_eq!(parse_gdal_nodata("  -3.5,extra"), Some(-3.5));

        // NaN and Inf forms (case-insensitive)
        assert!(parse_gdal_nodata("nan").unwrap().is_nan());
        assert!(parse_gdal_nodata("NaN").unwrap().is_nan());
        assert!(parse_gdal_nodata("-nan").unwrap().is_nan());
        assert!(parse_gdal_nodata("+NaN").unwrap().is_nan());
        assert!(parse_gdal_nodata("nan(0)").unwrap().is_nan());
        assert_eq!(parse_gdal_nodata("inf"), Some(f64::INFINITY));
        assert_eq!(parse_gdal_nodata("+inf"), Some(f64::INFINITY));
        assert_eq!(parse_gdal_nodata("-inf"), Some(f64::NEG_INFINITY));
        assert_eq!(parse_gdal_nodata("Infinity"), Some(f64::INFINITY));
        assert_eq!(parse_gdal_nodata("-INFINITY"), Some(f64::NEG_INFINITY));

        // No numeric prefix -> None (including non-ASCII UTF-8 safety)
        assert_eq!(parse_gdal_nodata("none"), None);
        assert_eq!(parse_gdal_nodata("invalid"), None);
        assert_eq!(parse_gdal_nodata("info"), None);
        assert_eq!(parse_gdal_nodata("nanny"), None);
        assert_eq!(parse_gdal_nodata(""), None);
        assert_eq!(parse_gdal_nodata("   "), None);
        assert_eq!(parse_gdal_nodata("+"), None);
        assert_eq!(parse_gdal_nodata("-"), None);
        assert_eq!(parse_gdal_nodata("."), None);
        assert_eq!(parse_gdal_nodata("aaé"), None);
        assert_eq!(parse_gdal_nodata("ééé"), None);
    }

    fn build_minimal_tiff_with_tags(photometric: u16, gdal_nodata: Option<&str>) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());

        let has_nodata = gdal_nodata.is_some();
        let has_ycbcr_subsampling = photometric == 6;
        let spp: u16 = if matches!(photometric, 2 | 6 | 8..=10) {
            3
        } else {
            1
        };
        let n_entries: u16 = 12 + u16::from(has_nodata) + u16::from(has_ycbcr_subsampling);
        let ifd_end = 8 + 2 + (n_entries as usize) * 12 + 4;

        let mut extra = Vec::new();
        let bps_val = if spp == 1 {
            8u32
        } else {
            let off = (ifd_end + extra.len()) as u32;
            for _ in 0..spp {
                extra.extend_from_slice(&8u16.to_le_bytes());
            }
            off
        };
        let tile_data_off = (ifd_end + extra.len()) as u32;
        let tile_bytes = 4 * 4 * (spp as usize);
        extra.extend(std::iter::repeat_n(0u8, tile_bytes));

        let nodata_entry = gdal_nodata.map(|s| {
            let mut bytes = s.as_bytes().to_vec();
            bytes.push(0);
            let count = bytes.len() as u32;
            let val = if count <= 4 {
                let mut inline = [0u8; 4];
                inline[..bytes.len()].copy_from_slice(&bytes);
                u32::from_le_bytes(inline)
            } else {
                let off = (ifd_end + extra.len()) as u32;
                extra.extend_from_slice(&bytes);
                off
            };
            (TAG_GDAL_NODATA, TYPE_ASCII, count, val)
        });

        let mut entries: Vec<(u16, u16, u32, u32)> = vec![
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 4),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, spp as u32, bps_val),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, photometric as u32),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, spp as u32),
            (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
            (TAG_TILE_WIDTH, TYPE_LONG, 1, 4),
            (TAG_TILE_LENGTH, TYPE_LONG, 1, 4),
            (TAG_TILE_OFFSETS, TYPE_LONG, 1, tile_data_off),
            (TAG_TILE_BYTE_COUNTS, TYPE_LONG, 1, tile_bytes as u32),
            (TAG_SAMPLE_FORMAT, TYPE_SHORT, 1, 1),
        ];
        if has_ycbcr_subsampling {
            // [1, 1] as two little-endian u16 values packed inline into the 4-byte value field.
            entries.push((TAG_YCBCR_SUBSAMPLING, TYPE_SHORT, 2, 0x0001_0001));
        }
        if let Some(ne) = nodata_entry {
            entries.push(ne);
        }
        entries.sort_by_key(|e| e.0);

        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ty, count, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&extra);
        buf
    }

    #[test]
    fn parse_cog_gdal_nodata_variants_and_unparseable_raw() {
        let idx_comma = parse_cog(&build_minimal_tiff_with_tags(1, Some("7,0"))).unwrap();
        assert_eq!(idx_comma.nodata_f64, Some(7.0));
        assert_eq!(idx_comma.nodata_raw, None);

        let idx_hex = parse_cog(&build_minimal_tiff_with_tags(1, Some("0x07"))).unwrap();
        assert_eq!(idx_hex.nodata_f64, Some(0.0));
        assert_eq!(idx_hex.nodata_raw, None);

        let idx_sci = parse_cog(&build_minimal_tiff_with_tags(1, Some("7e0"))).unwrap();
        assert_eq!(idx_sci.nodata_f64, Some(7.0));
        assert_eq!(idx_sci.nodata_raw, None);

        let idx_nan = parse_cog(&build_minimal_tiff_with_tags(1, Some("-NaN"))).unwrap();
        assert!(idx_nan.nodata_f64.unwrap().is_nan());
        assert_eq!(idx_nan.nodata_raw, None);

        let idx_inf = parse_cog(&build_minimal_tiff_with_tags(1, Some("-inf"))).unwrap();
        assert_eq!(idx_inf.nodata_f64, Some(f64::NEG_INFINITY));
        assert_eq!(idx_inf.nodata_raw, None);

        let idx_none = parse_cog(&build_minimal_tiff_with_tags(1, Some("none"))).unwrap();
        assert_eq!(idx_none.nodata_f64, None);
        assert_eq!(idx_none.nodata, None);
        assert_eq!(idx_none.nodata_raw.as_deref(), Some("none"));

        let idx_empty = parse_cog(&build_minimal_tiff_with_tags(1, Some(""))).unwrap();
        assert_eq!(idx_empty.nodata_f64, None);
        assert_eq!(idx_empty.nodata_raw, None);

        let idx_u64 = parse_cog(&build_minimal_tiff_with_tags(1, Some("9007199254740993"))).unwrap();
        assert_eq!(idx_u64.nodata_i64, Some(9_007_199_254_740_993));
        assert_eq!(idx_u64.nodata_u64, Some(9_007_199_254_740_993));

        let idx_neg_i64 = parse_cog(&build_minimal_tiff_with_tags(1, Some("-9007199254740993"))).unwrap();
        assert_eq!(idx_neg_i64.nodata_i64, Some(-9_007_199_254_740_993));
        assert_eq!(idx_neg_i64.nodata_u64, None);

        let idx_u64_max = parse_cog(&build_minimal_tiff_with_tags(1, Some("18446744073709551614"))).unwrap();
        assert_eq!(idx_u64_max.nodata_i64, None);
        assert_eq!(idx_u64_max.nodata_u64, Some(u64::MAX - 1));
    }

    #[test]
    fn parse_cog_rejects_unsupported_photometric_interpretations() {
        for (code, expected_name) in [
            (4, "TransparencyMask"),
            (5, "CMYK"),
            (8, "CIELab"),
            (9, "ICCLab"),
            (10, "ITULab"),
            (32803, "CFA"),
            (32844, "LogL"),
            (32845, "LogLuv"),
            (999, "Unknown"),
        ] {
            let tiff = build_minimal_tiff_with_tags(code, None);
            let err = parse_cog(&tiff).unwrap_err();
            match err {
                TiffError::UnsupportedPhotometric {
                    code: got_code,
                    name,
                } => {
                    assert_eq!(got_code, code);
                    assert_eq!(name, expected_name);
                    assert!(err.to_string().contains(expected_name));
                }
                other => panic!("expected UnsupportedPhotometric for {code}, got {other:?}"),
            }
        }

        // Supported photometric interpretations continue to parse cleanly.
        for code in [0u16, 1, 2, 3, 6] {
            let tiff = build_minimal_tiff_with_tags(code, None);
            let idx = parse_cog(&tiff).unwrap_or_else(|e| {
                panic!("expected supported photometric {code} to parse, got {e:?}")
            });
            assert_eq!(idx.full_res().photometric, code);
        }
    }

    struct TestPageSpec {
        width: u32,
        height: u32,
        subfile_type: Option<u32>,
        spp: u16,
        bps: u16,
        sample_format: u16,
        photometric: u16,
        fill_byte: u8,
    }

    fn build_multipage_tiff(pages: &[TestPageSpec]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // patched to first IFD

        let mut prev_next_ifd_pos: Option<usize> = None;

        for (idx, p) in pages.iter().enumerate() {
            if buf.len() % 2 == 1 {
                buf.push(0);
            }
            let bytes_per_sample = (p.bps as usize) / 8;
            let pixel_bytes = (p.width as usize)
                * (p.height as usize)
                * (p.spp as usize)
                * bytes_per_sample;
            let data_off = buf.len() as u32;
            buf.extend(std::iter::repeat_n(p.fill_byte, pixel_bytes));

            let bps_val = if p.spp == 1 {
                p.bps as u32
            } else {
                let off = buf.len() as u32;
                for _ in 0..p.spp {
                    buf.extend_from_slice(&p.bps.to_le_bytes());
                }
                off
            };
            let sf_val = if p.spp == 1 {
                p.sample_format as u32
            } else {
                let off = buf.len() as u32;
                for _ in 0..p.spp {
                    buf.extend_from_slice(&p.sample_format.to_le_bytes());
                }
                off
            };

            let mut entries: Vec<(u16, u16, u32, u32)> = vec![
                (TAG_IMAGE_WIDTH, TYPE_LONG, 1, p.width),
                (TAG_IMAGE_LENGTH, TYPE_LONG, 1, p.height),
                (TAG_BITS_PER_SAMPLE, TYPE_SHORT, p.spp as u32, bps_val),
                (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
                (TAG_PHOTOMETRIC, TYPE_SHORT, 1, p.photometric as u32),
                (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, p.spp as u32),
                (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
                (TAG_TILE_WIDTH, TYPE_LONG, 1, p.width),
                (TAG_TILE_LENGTH, TYPE_LONG, 1, p.height),
                (TAG_TILE_OFFSETS, TYPE_LONG, 1, data_off),
                (TAG_TILE_BYTE_COUNTS, TYPE_LONG, 1, pixel_bytes as u32),
                (TAG_SAMPLE_FORMAT, TYPE_SHORT, p.spp as u32, sf_val),
            ];
            if let Some(st) = p.subfile_type {
                entries.push((TAG_NEW_SUBFILE_TYPE, TYPE_LONG, 1, st));
            }
            entries.sort_by_key(|e| e.0);

            if buf.len() % 2 == 1 {
                buf.push(0);
            }
            let ifd_off = buf.len() as u32;
            if idx == 0 {
                buf[4..8].copy_from_slice(&ifd_off.to_le_bytes());
            } else if let Some(pos) = prev_next_ifd_pos {
                buf[pos..pos + 4].copy_from_slice(&ifd_off.to_le_bytes());
            }

            buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            for (tag, ty, count, val) in entries {
                buf.extend_from_slice(&tag.to_le_bytes());
                buf.extend_from_slice(&ty.to_le_bytes());
                buf.extend_from_slice(&count.to_le_bytes());
                buf.extend_from_slice(&val.to_le_bytes());
            }
            prev_next_ifd_pos = Some(buf.len());
            buf.extend_from_slice(&0u32.to_le_bytes());
        }

        buf
    }

    fn u8_page(width: u32, height: u32, subfile_type: Option<u32>, fill_byte: u8) -> TestPageSpec {
        TestPageSpec {
            width,
            height,
            subfile_type,
            spp: 1,
            bps: 8,
            sample_format: 1,
            photometric: 1,
            fill_byte,
        }
    }

    #[test]
    fn multipage_tiff_ignores_non_overview_pages_and_keeps_ifd0_pinned() {
        // 1. Explicit NewSubfileType = 0 on smaller second page -> 0 overviews.
        let tiff_explicit_zero = build_multipage_tiff(&[
            u8_page(256, 256, Some(0), 100),
            u8_page(64, 64, Some(0), 200),
        ]);
        let idx = parse_cog(&tiff_explicit_zero).unwrap();
        assert_eq!(idx.ifds.len(), 1);
        assert_eq!((idx.full_res().width, idx.full_res().height), (256, 256));

        // 2. Omitted NewSubfileType (default 0, e.g. GDAL APPEND_SUBDATASET=YES / tifffile)
        //    on a smaller second page -> 0 overviews.
        let tiff_absent_smaller = build_multipage_tiff(&[
            u8_page(256, 256, None, 100),
            u8_page(64, 64, None, 200),
        ]);
        let idx = parse_cog(&tiff_absent_smaller).unwrap();
        assert_eq!(idx.ifds.len(), 1);
        assert_eq!((idx.full_res().width, idx.full_res().height), (256, 256));

        // 3. Larger second page (omitted NewSubfileType) must never replace IFD 0.
        let tiff_absent_larger = build_multipage_tiff(&[
            u8_page(256, 256, None, 100),
            u8_page(512, 512, None, 200),
        ]);
        let idx = parse_cog(&tiff_absent_larger).unwrap();
        assert_eq!(idx.ifds.len(), 1);
        assert_eq!((idx.full_res().width, idx.full_res().height), (256, 256));

        // 4. Page bit (NewSubfileType = 2) and mismatched band count / sample type / aspect ratio
        //    without reduced-resolution bit -> all ignored.
        let tiff_misc_pages = build_multipage_tiff(&[
            u8_page(256, 256, None, 100),
            u8_page(64, 64, Some(2), 200),
            TestPageSpec {
                width: 64,
                height: 64,
                subfile_type: None,
                spp: 3,
                bps: 8,
                sample_format: 1,
                photometric: 2,
                fill_byte: 200,
            },
            TestPageSpec {
                width: 64,
                height: 64,
                subfile_type: None,
                spp: 1,
                bps: 16,
                sample_format: 1,
                photometric: 1,
                fill_byte: 200,
            },
            u8_page(128, 32, None, 200),
        ]);
        let idx = parse_cog(&tiff_misc_pages).unwrap();
        assert_eq!(idx.ifds.len(), 1);
        assert_eq!((idx.full_res().width, idx.full_res().height), (256, 256));
    }

    #[test]
    fn multipage_tiff_accepts_valid_reduced_resolution_overviews_and_masks() {
        // Positive control: true reduced-resolution overviews (NewSubfileType = 1) are accepted
        // and sorted coarsest-last, while unrelated pages (NewSubfileType = 0) are ignored, and
        // both full-res (NewSubfileType = 4) and overview (NewSubfileType = 5) masks attach.
        let tiff = build_multipage_tiff(&[
            u8_page(256, 256, None, 100),
            TestPageSpec {
                width: 256,
                height: 256,
                subfile_type: Some(4),
                spp: 1,
                bps: 8,
                sample_format: 1,
                photometric: 4,
                fill_byte: 255,
            },
            u8_page(64, 64, Some(0), 200), // separate page -> ignored
            u8_page(64, 64, Some(1), 175), // coarser overview
            u8_page(128, 128, Some(1), 150), // finer overview (out of order -> sorted after IFD 0)
            TestPageSpec {
                width: 128,
                height: 128,
                subfile_type: Some(5),
                spp: 1,
                bps: 8,
                sample_format: 1,
                photometric: 4,
                fill_byte: 255,
            },
        ]);
        let idx = parse_cog(&tiff).unwrap();
        assert_eq!(idx.ifds.len(), 3);
        assert_eq!((idx.ifds[0].width, idx.ifds[0].height), (256, 256));
        assert_eq!((idx.ifds[1].width, idx.ifds[1].height), (128, 128));
        assert_eq!((idx.ifds[2].width, idx.ifds[2].height), (64, 64));
        assert!(idx.ifds[0].mask_ifd.is_some());
        assert!(idx.ifds[1].mask_ifd.is_some());
        assert!(idx.ifds[2].mask_ifd.is_none());

        // Malformed NewSubfileType = 1 IFDs (larger/equal dims, mismatched bands or sample type)
        // are ignored and never replace IFD 0.
        let tiff_bad_ovrs = build_multipage_tiff(&[
            u8_page(256, 256, None, 100),
            u8_page(512, 512, Some(1), 200),
            u8_page(256, 256, Some(1), 200),
            TestPageSpec {
                width: 64,
                height: 64,
                subfile_type: Some(1),
                spp: 3,
                bps: 8,
                sample_format: 1,
                photometric: 2,
                fill_byte: 200,
            },
            TestPageSpec {
                width: 64,
                height: 64,
                subfile_type: Some(1),
                spp: 1,
                bps: 16,
                sample_format: 1,
                photometric: 1,
                fill_byte: 200,
            },
        ]);
        let idx = parse_cog(&tiff_bad_ovrs).unwrap();
        assert_eq!(idx.ifds.len(), 1);
        assert_eq!((idx.full_res().width, idx.full_res().height), (256, 256));
    }

    fn build_minimal_predictor_tiff(
        bps: u16,
        sample_format: u16,
        predictor: u16,
        subfile_type: Option<u32>,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // patched to IFD offset

        let tile_off = buf.len() as u32;
        buf.extend_from_slice(&[0u8; 64]);

        let scale_off = buf.len() as u32;
        for v in [1.0f64, 1.0, 0.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let tie_off = buf.len() as u32;
        for v in [0.0f64, 0.0, 0.0, 0.0, 16.0, 0.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let mut entries: Vec<(u16, u16, u32, u32)> = vec![
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 16),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 16),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, u32::from(bps)),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 8), // Deflate
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
            (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
            (TAG_PREDICTOR, TYPE_SHORT, 1, u32::from(predictor)),
            (TAG_TILE_WIDTH, TYPE_LONG, 1, 16),
            (TAG_TILE_LENGTH, TYPE_LONG, 1, 16),
            (TAG_TILE_OFFSETS, TYPE_LONG, 1, tile_off),
            (TAG_TILE_BYTE_COUNTS, TYPE_LONG, 1, 64),
            (TAG_SAMPLE_FORMAT, TYPE_SHORT, 1, u32::from(sample_format)),
            (TAG_MODEL_PIXEL_SCALE, TYPE_DOUBLE, 3, scale_off),
            (TAG_MODEL_TIEPOINT, TYPE_DOUBLE, 6, tie_off),
        ];
        if let Some(st) = subfile_type {
            entries.push((TAG_NEW_SUBFILE_TYPE, TYPE_LONG, 1, st));
        }
        entries.sort_by_key(|e| e.0);

        let ifd_off = buf.len() as u32;
        buf[4..8].copy_from_slice(&ifd_off.to_le_bytes());
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ty, cnt, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf
    }

    #[test]
    fn parse_cog_rejects_unsupported_predictor_for_sample_type() {
        // Unknown predictor codes fail with UnsupportedPredictor.
        for bad_pred in [0u16, 4, 99] {
            let tiff = build_minimal_predictor_tiff(8, 1, bad_pred, None);
            assert!(
                matches!(parse_cog(&tiff), Err(TiffError::UnsupportedPredictor(c)) if c == bad_pred),
                "expected UnsupportedPredictor({bad_pred})"
            );
        }

        // Predictor 3 (floating-point) on integer & complex-int sample types is rejected on open.
        for (bps, fmt, expected_type) in [
            (1u16, 1u16, "uint1"),
            (4, 1, "uint4"),
            (8, 1, "uint8"),
            (8, 2, "int8"),
            (12, 1, "uint12"),
            (16, 1, "uint16"),
            (16, 2, "int16"),
            (32, 1, "uint32"),
            (32, 2, "int32"),
            (64, 1, "uint64"),
            (64, 2, "int64"),
            (32, 5, "cint16"),
            (64, 5, "cint32"),
        ] {
            let tiff = build_minimal_predictor_tiff(bps, fmt, 3, None);
            let err = parse_cog(&tiff).unwrap_err();
            match &err {
                TiffError::UnsupportedPredictorForSampleType {
                    predictor,
                    sample_type,
                    ..
                } => {
                    assert_eq!(*predictor, 3);
                    assert!(
                        sample_type.contains(expected_type),
                        "expected {expected_type} in {sample_type}"
                    );
                }
                other => panic!(
                    "expected UnsupportedPredictorForSampleType for pred=3 bps={bps} fmt={fmt}, got {other:?}"
                ),
            }
            let msg = err.to_string();
            assert!(
                msg.contains("predictor 3") && msg.contains(expected_type),
                "error message must name both predictor and sample type: {msg}"
            );
        }

        // Predictor 2 (horizontal differencing) on 1-, 4-, and 12-bit samples is rejected on open.
        for (bps, expected_bits) in [(1u16, "1-bit"), (4, "4-bit"), (12, "12-bit")] {
            let tiff = build_minimal_predictor_tiff(bps, 1, 2, None);
            let err = parse_cog(&tiff).unwrap_err();
            match &err {
                TiffError::UnsupportedPredictorForSampleType {
                    predictor,
                    sample_type,
                    ..
                } => {
                    assert_eq!(*predictor, 2);
                    assert!(
                        sample_type.contains(expected_bits),
                        "expected {expected_bits} in {sample_type}"
                    );
                }
                other => panic!(
                    "expected UnsupportedPredictorForSampleType for pred=2 bps={bps}, got {other:?}"
                ),
            }
            let msg = err.to_string();
            assert!(
                msg.contains("predictor 2") && msg.contains(expected_bits),
                "error message must name both predictor and bit depth: {msg}"
            );
        }

        // Mask IFDs also validate predictor against 1-bit / 8-bit sample types.
        for (mask_bps, pred, expected_bits) in [
            (1u16, 2u16, "1-bit"),
            (1, 3, "1-bit"),
            (8, 3, "uint8"),
        ] {
            let tiff = build_minimal_predictor_tiff(mask_bps, 1, pred, Some(4));
            let err = parse_cog(&tiff).unwrap_err();
            assert!(
                matches!(
                    err,
                    TiffError::UnsupportedPredictorForSampleType { predictor, .. }
                        if predictor == pred
                ) && err.to_string().contains(expected_bits),
                "expected mask IFD pred={pred} bps={mask_bps} rejection, got {err:?}"
            );
        }

        // Valid combinations continue to parse cleanly.
        for (bps, fmt, pred) in [
            (1u16, 1u16, 1u16),
            (4, 1, 1),
            (12, 1, 1),
            (8, 1, 2),
            (16, 1, 2),
            (32, 2, 2),
            (64, 2, 2),
            (16, 3, 2),
            (16, 3, 3),
            (32, 3, 2),
            (32, 3, 3),
            (64, 3, 2),
            (64, 3, 3),
            (64, 6, 3),
            (128, 6, 3),
        ] {
            let tiff = build_minimal_predictor_tiff(bps, fmt, pred, None);
            let idx = parse_cog(&tiff).unwrap_or_else(|e| {
                panic!("expected valid pred={pred} bps={bps} fmt={fmt} to parse, got {e:?}")
            });
            assert_eq!(idx.full_res().predictor.tiff_code(), pred);
        }
    }

    #[test]
    fn parse_cog_rejects_truncated_header_invalid_magic_and_unsupported_compression() {
        // Truncated headers -> NeedMoreBytes
        for truncated in [
            &[][..],
            b"II",
            b"II\x2a\x00",
            b"II\x2a\x00\x08\x00\x00",
            b"II\x2b\x00\x08\x00\x00\x00\x10\x00", // truncated BigTIFF (10 < 16 bytes)
        ] {
            let err = parse_cog(truncated).unwrap_err();
            assert!(
                matches!(err, TiffError::NeedMoreBytes { .. }),
                "expected NeedMoreBytes for len={}, got {err:?}",
                truncated.len()
            );
        }

        // Invalid byte order, magic, or BigTIFF header fields -> InvalidHeader
        let bad_headers: &[&[u8]] = &[
            b"XX\x2a\x00\x08\x00\x00\x00",                                       // bad byte order
            b"II\x63\x00\x08\x00\x00\x00",                                       // bad LE magic (99)
            b"MM\x00\x2c\x00\x00\x00\x08",                                       // bad BE magic (44)
            b"II\x2b\x00\x04\x00\x00\x00\x10\x00\x00\x00\x00\x00\x00\x00",       // BigTIFF offset_size != 8
            b"II\x2b\x00\x08\x00\x01\x00\x10\x00\x00\x00\x00\x00\x00\x00",       // BigTIFF reserved != 0
        ];
        for hdr in bad_headers {
            let err = parse_cog(hdr).unwrap_err();
            assert!(
                matches!(err, TiffError::InvalidHeader),
                "expected InvalidHeader for {hdr:?}, got {err:?}"
            );
        }

        // Unsupported compression codes -> UnsupportedCompression(code)
        for bad_comp in [6u16, 32771, 999] {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"II");
            buf.extend_from_slice(&42u16.to_le_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes());
            let entries: &[(u16, u16, u32, u32)] = &[
                (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4),
                (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 4),
                (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 8),
                (TAG_COMPRESSION, TYPE_SHORT, 1, u32::from(bad_comp)),
                (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
                (TAG_STRIP_OFFSETS, TYPE_LONG, 1, 200),
                (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
                (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 4),
                (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, 16),
            ];
            buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            for &(tag, typ, cnt, val) in entries {
                buf.extend_from_slice(&tag.to_le_bytes());
                buf.extend_from_slice(&typ.to_le_bytes());
                buf.extend_from_slice(&cnt.to_le_bytes());
                buf.extend_from_slice(&val.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes());
            let err = parse_cog(&buf).unwrap_err();
            assert!(
                matches!(err, TiffError::UnsupportedCompression(c) if c == bad_comp),
                "expected UnsupportedCompression({bad_comp}), got {err:?}"
            );
        }
    }

    #[test]
    fn parse_cog_big_endian_classic_and_bigtiff_decode_blocks() {
        use cogzilla_raster::{BandIndex, SampleValue};

        // 1. Classic Big-Endian ("MM") 4x2 Uint16 stripped TIFF with GDAL_NODATA = "0"
        let u16_pixels: [u16; 8] = [100, 0, 300, 400, 500, 600, 700, 0];
        let mut be_classic = Vec::new();
        be_classic.extend_from_slice(b"MM");
        be_classic.extend_from_slice(&42u16.to_be_bytes());
        be_classic.extend_from_slice(&8u32.to_be_bytes());
        let num_entries: u16 = 11;
        let pixel_off = (8 + 2 + usize::from(num_entries) * 12 + 4) as u32;
        let nodata_inline = u32::from_be_bytes([b'0', 0, 0, 0]);
        let entries: &[(u16, u16, u32, u32)] = &[
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 2),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 16 << 16),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1 << 16),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1 << 16),
            (TAG_STRIP_OFFSETS, TYPE_LONG, 1, pixel_off),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1 << 16),
            (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 2),
            (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, (u16_pixels.len() * 2) as u32),
            (TAG_SAMPLE_FORMAT, TYPE_SHORT, 1, 1 << 16),
            (TAG_GDAL_NODATA, TYPE_ASCII, 2, nodata_inline),
        ];
        be_classic.extend_from_slice(&num_entries.to_be_bytes());
        for &(tag, typ, cnt, val) in entries {
            be_classic.extend_from_slice(&tag.to_be_bytes());
            be_classic.extend_from_slice(&typ.to_be_bytes());
            be_classic.extend_from_slice(&cnt.to_be_bytes());
            be_classic.extend_from_slice(&val.to_be_bytes());
        }
        be_classic.extend_from_slice(&0u32.to_be_bytes()); // next IFD = 0
        for px in u16_pixels {
            be_classic.extend_from_slice(&px.to_be_bytes());
        }

        let idx = parse_cog(&be_classic).expect("parse BE classic TIFF");
        assert_eq!(idx.byte_order, ByteOrder::Big);
        assert!(!idx.is_bigtiff);
        assert_eq!(idx.typed_nodata(SampleType::Uint16), Some(SampleValue::U16(0)));
        let blk = idx
            .block(0, (0, 0), BandIndex::new(1).unwrap())
            .unwrap()
            .expect("populated strip");
        let band = blk.decode_from_slice(&be_classic).unwrap();
        assert_eq!(band.len(), 8);
        for (i, &want) in u16_pixels.iter().enumerate() {
            let s = band.sample(i).unwrap();
            assert_eq!(s.value, SampleValue::U16(want));
            assert_eq!(s.valid, want != 0);
        }

        // 2. Big-Endian ("MM") BigTIFF (magic=43) 4x2 Float32 stripped TIFF with GDAL_NODATA = "-9999"
        let f32_pixels: [f32; 8] = [1.5, -9999.0, 2.25, -0.5, 42.0, 0.0, -9999.0, 100.75];
        let mut be_big = Vec::new();
        be_big.extend_from_slice(b"MM");
        be_big.extend_from_slice(&43u16.to_be_bytes());
        be_big.extend_from_slice(&8u16.to_be_bytes()); // offset byte size
        be_big.extend_from_slice(&0u16.to_be_bytes()); // reserved
        be_big.extend_from_slice(&16u64.to_be_bytes()); // first IFD offset
        let big_entries_count: u64 = 11;
        let big_pixel_off = 16 + 8 + big_entries_count * 20 + 8;
        let nodata_big = u64::from_be_bytes([b'-', b'9', b'9', b'9', b'9', 0, 0, 0]);
        let big_entries: &[(u16, u16, u64, u64)] = &[
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4u64 << 32),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 2u64 << 32),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 32u64 << 48),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1u64 << 48),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1u64 << 48),
            (TAG_STRIP_OFFSETS, TYPE_LONG8, 1, big_pixel_off),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1u64 << 48),
            (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 2u64 << 32),
            (TAG_STRIP_BYTE_COUNTS, TYPE_LONG8, 1, (f32_pixels.len() * 4) as u64),
            (TAG_SAMPLE_FORMAT, TYPE_SHORT, 1, 3u64 << 48),
            (TAG_GDAL_NODATA, TYPE_ASCII, 6, nodata_big),
        ];
        be_big.extend_from_slice(&big_entries_count.to_be_bytes());
        for &(tag, typ, cnt, val) in big_entries {
            be_big.extend_from_slice(&tag.to_be_bytes());
            be_big.extend_from_slice(&typ.to_be_bytes());
            be_big.extend_from_slice(&cnt.to_be_bytes());
            be_big.extend_from_slice(&val.to_be_bytes());
        }
        be_big.extend_from_slice(&0u64.to_be_bytes()); // next IFD = 0
        for px in f32_pixels {
            be_big.extend_from_slice(&px.to_be_bytes());
        }

        let big_idx = parse_cog(&be_big).expect("parse BE BigTIFF");
        assert_eq!(big_idx.byte_order, ByteOrder::Big);
        assert!(big_idx.is_bigtiff);
        assert_eq!(
            big_idx.typed_nodata(SampleType::Float32),
            Some(SampleValue::F32(-9999.0))
        );
        let big_blk = big_idx
            .block(0, (0, 0), BandIndex::new(1).unwrap())
            .unwrap()
            .expect("populated BigTIFF strip");
        let big_band = big_blk.decode_from_slice(&be_big).unwrap();
        assert_eq!(big_band.sample_type(), SampleType::Float32);
        for (i, &want) in f32_pixels.iter().enumerate() {
            let s = big_band.sample(i).unwrap();
            assert_eq!(s.value, SampleValue::F32(want));
            assert_eq!(s.valid, want != -9999.0);
        }
    }

    #[test]
    fn uncompressed_ycbcr_1x1_decodes_bt601_and_rejects_unsupported_subsampling_1698() {
        use cogzilla_raster::{BandIndex, SampleValue};

        fn build_ycbcr_tiff(
            compression: u16,
            subsampling: Option<[u16; 2]>,
            pixels: &[u8],
        ) -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"II");
            buf.extend_from_slice(&42u16.to_le_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes());

            let n_entries: u16 = 12 + u16::from(subsampling.is_some());
            let ifd_end = 8 + 2 + (n_entries as usize) * 12 + 4;
            let mut extra = Vec::new();
            let bps_off = (ifd_end + extra.len()) as u32;
            extra.extend_from_slice(&8u16.to_le_bytes());
            extra.extend_from_slice(&8u16.to_le_bytes());
            extra.extend_from_slice(&8u16.to_le_bytes());
            let tile_off = (ifd_end + extra.len()) as u32;
            extra.extend_from_slice(pixels);

            let mut entries: Vec<(u16, u16, u32, u32)> = vec![
                (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 2),
                (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 1),
                (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 3, bps_off),
                (TAG_COMPRESSION, TYPE_SHORT, 1, compression as u32),
                (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 6), // YCbCr
                (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 3),
                (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
                (TAG_TILE_WIDTH, TYPE_LONG, 1, 2),
                (TAG_TILE_LENGTH, TYPE_LONG, 1, 1),
                (TAG_TILE_OFFSETS, TYPE_LONG, 1, tile_off),
                (TAG_TILE_BYTE_COUNTS, TYPE_LONG, 1, pixels.len() as u32),
                (TAG_SAMPLE_FORMAT, TYPE_SHORT, 1, 1),
            ];
            if let Some([h, v]) = subsampling {
                let packed = u32::from_le_bytes([
                    h as u8,
                    (h >> 8) as u8,
                    v as u8,
                    (v >> 8) as u8,
                ]);
                entries.push((TAG_YCBCR_SUBSAMPLING, TYPE_SHORT, 2, packed));
            }
            entries.sort_by_key(|e| e.0);
            buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            for (tag, typ, cnt, val) in entries {
                buf.extend_from_slice(&tag.to_le_bytes());
                buf.extend_from_slice(&typ.to_le_bytes());
                buf.extend_from_slice(&cnt.to_le_bytes());
                buf.extend_from_slice(&val.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&extra);
            buf
        }

        // 1. 1x1 uncompressed YCbCr:
        //    Pixel 0: neutral chroma Y=100, Cb=128, Cr=128 -> R=100, G=100, B=100
        //    Pixel 1: red-ish Y=76, Cb=85, Cr=255 -> R=254, G=0, B=0 (ITU-R BT.601 / libtiff)
        let ycbcr_pixels = [100u8, 128, 128, 76, 85, 255];
        let tiff_1x1 = build_ycbcr_tiff(1, Some([1, 1]), &ycbcr_pixels);
        let idx = parse_cog(&tiff_1x1).expect("1x1 uncompressed YCbCr must parse");
        assert_eq!(idx.full_res().photometric, 6);

        let r = idx
            .block(0, (0, 0), BandIndex::new(1).unwrap())
            .unwrap()
            .unwrap()
            .decode_from_slice(&tiff_1x1)
            .unwrap();
        let g = idx
            .block(0, (0, 0), BandIndex::new(2).unwrap())
            .unwrap()
            .unwrap()
            .decode_from_slice(&tiff_1x1)
            .unwrap();
        let b = idx
            .block(0, (0, 0), BandIndex::new(3).unwrap())
            .unwrap()
            .unwrap()
            .decode_from_slice(&tiff_1x1)
            .unwrap();

        // Neutral chroma pixel 0 -> R=G=B=Y=100 (NOT raw [100, 128, 128]!)
        assert_eq!(r.sample(0).unwrap().value, SampleValue::U8(100));
        assert_eq!(g.sample(0).unwrap().value, SampleValue::U8(100));
        assert_eq!(b.sample(0).unwrap().value, SampleValue::U8(100));

        // Chromatic pixel 1 -> R=254, G=0, B=0
        assert_eq!(r.sample(1).unwrap().value, SampleValue::U8(254));
        assert_eq!(g.sample(1).unwrap().value, SampleValue::U8(0));
        assert_eq!(b.sample(1).unwrap().value, SampleValue::U8(0));

        // 2. Uncompressed YCbCr with explicit 2x2 subsampling OR omitted tag (default [2, 2]) is rejected.
        let tiff_2x2 = build_ycbcr_tiff(1, Some([2, 2]), &ycbcr_pixels);
        assert!(matches!(
            parse_cog(&tiff_2x2),
            Err(TiffError::UnsupportedPhotometric { code: 6, .. })
        ));
        let tiff_default = build_ycbcr_tiff(1, None, &ycbcr_pixels);
        assert!(matches!(
            parse_cog(&tiff_default),
            Err(TiffError::UnsupportedPhotometric { code: 6, .. })
        ));

        // 3. JPEG YCbCr with omitted/2x2 subsampling continues to parse cleanly.
        let tiff_jpeg = build_ycbcr_tiff(7, Some([2, 2]), &ycbcr_pixels);
        let idx_jpeg = parse_cog(&tiff_jpeg).expect("JPEG YCbCr with 2x2 subsampling must parse");
        assert_eq!(idx_jpeg.full_res().compression, Compression::Jpeg);
        assert_eq!(idx_jpeg.full_res().photometric, 6);
    }

    #[test]
    fn uncompressed_ycbcr_1x1_respects_reference_black_white_and_coefficients_1698() {
        use cogzilla_raster::{BandIndex, SampleValue};

        fn build_ycbcr_with_tags(
            pixels: &[u8],
            coeffs: Option<[(u32, u32); 3]>,
            rbw: Option<[(u32, u32); 6]>,
        ) -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"II");
            buf.extend_from_slice(&42u16.to_le_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes());

            let n_entries: u16 =
                13 + u16::from(coeffs.is_some()) + u16::from(rbw.is_some());
            let ifd_end = 8 + 2 + (n_entries as usize) * 12 + 4;
            let mut extra = Vec::new();
            let bps_off = (ifd_end + extra.len()) as u32;
            for _ in 0..3 {
                extra.extend_from_slice(&8u16.to_le_bytes());
            }
            let tile_off = (ifd_end + extra.len()) as u32;
            extra.extend_from_slice(pixels);

            let coeffs_off = coeffs.map(|c| {
                let off = (ifd_end + extra.len()) as u32;
                for (num, den) in c {
                    extra.extend_from_slice(&num.to_le_bytes());
                    extra.extend_from_slice(&den.to_le_bytes());
                }
                off
            });
            let rbw_off = rbw.map(|r| {
                let off = (ifd_end + extra.len()) as u32;
                for (num, den) in r {
                    extra.extend_from_slice(&num.to_le_bytes());
                    extra.extend_from_slice(&den.to_le_bytes());
                }
                off
            });

            let mut entries: Vec<(u16, u16, u32, u32)> = vec![
                (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 2),
                (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 1),
                (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 3, bps_off),
                (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
                (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 6),
                (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 3),
                (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
                (TAG_TILE_WIDTH, TYPE_LONG, 1, 2),
                (TAG_TILE_LENGTH, TYPE_LONG, 1, 1),
                (TAG_TILE_OFFSETS, TYPE_LONG, 1, tile_off),
                (TAG_TILE_BYTE_COUNTS, TYPE_LONG, 1, pixels.len() as u32),
                (TAG_SAMPLE_FORMAT, TYPE_SHORT, 1, 1),
                (TAG_YCBCR_SUBSAMPLING, TYPE_SHORT, 2, 0x0001_0001),
            ];
            if let Some(off) = coeffs_off {
                entries.push((TAG_YCBCR_COEFFICIENTS, TYPE_RATIONAL, 3, off));
            }
            if let Some(off) = rbw_off {
                entries.push((TAG_REFERENCE_BLACK_WHITE, TYPE_RATIONAL, 6, off));
            }
            entries.sort_by_key(|e| e.0);
            buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            for (tag, typ, cnt, val) in entries {
                buf.extend_from_slice(&tag.to_le_bytes());
                buf.extend_from_slice(&typ.to_le_bytes());
                buf.extend_from_slice(&cnt.to_le_bytes());
                buf.extend_from_slice(&val.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&extra);
            buf
        }

        // Studio-swing ReferenceBlackWhite = [16, 235, 128, 240, 128, 240]:
        // Pixel 0: [16, 128, 128] -> RGB [0, 0, 0]
        // Pixel 1: [235, 128, 128] -> RGB [255, 255, 255]
        let studio_rbw = [(16, 1), (235, 1), (128, 1), (240, 1), (128, 1), (240, 1)];
        let tiff = build_ycbcr_with_tags(&[16, 128, 128, 235, 128, 128], None, Some(studio_rbw));
        let idx = parse_cog(&tiff).expect("parse studio-swing YCbCr");
        let r = idx
            .block(0, (0, 0), BandIndex::new(1).unwrap())
            .unwrap()
            .unwrap()
            .decode_from_slice(&tiff)
            .unwrap();
        let g = idx
            .block(0, (0, 0), BandIndex::new(2).unwrap())
            .unwrap()
            .unwrap()
            .decode_from_slice(&tiff)
            .unwrap();
        let b = idx
            .block(0, (0, 0), BandIndex::new(3).unwrap())
            .unwrap()
            .unwrap()
            .decode_from_slice(&tiff)
            .unwrap();
        assert_eq!(r.sample(0).unwrap().value, SampleValue::U8(0));
        assert_eq!(g.sample(0).unwrap().value, SampleValue::U8(0));
        assert_eq!(b.sample(0).unwrap().value, SampleValue::U8(0));
        assert_eq!(r.sample(1).unwrap().value, SampleValue::U8(255));
        assert_eq!(g.sample(1).unwrap().value, SampleValue::U8(255));
        assert_eq!(b.sample(1).unwrap().value, SampleValue::U8(255));

        // Degenerate ReferenceBlackWhite (refWhite <= refBlack) is cleanly rejected.
        let bad_rbw = [(16, 1), (16, 1), (128, 1), (240, 1), (128, 1), (240, 1)];
        let bad_tiff = build_ycbcr_with_tags(&[16, 128, 128, 235, 128, 128], None, Some(bad_rbw));
        assert!(matches!(
            parse_cog(&bad_tiff),
            Err(TiffError::UnsupportedPhotometric { code: 6, .. })
        ));
    }

    #[test]
    fn abbreviated_jpeg_tables_retained_bytes_match_metadata_budget_accounting_1698() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());

        let fake_tables = vec![0xABu8; 4096];
        let n_entries: u16 = 13;
        let ifd_end = 8 + 2 + (n_entries as usize) * 12 + 4;
        let mut extra = Vec::new();

        let bps_off = (ifd_end + extra.len()) as u32;
        for _ in 0..4 {
            extra.extend_from_slice(&8u16.to_le_bytes());
        }
        let tables_off = (ifd_end + extra.len()) as u32;
        extra.extend_from_slice(&fake_tables);
        let tile_off = (ifd_end + extra.len()) as u32;
        extra.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xD9]);

        let mut entries: Vec<(u16, u16, u32, u32)> = vec![
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 16),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 16),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 4, bps_off),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 7), // JPEG
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 2), // RGB
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 4),
            (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
            (TAG_TILE_WIDTH, TYPE_LONG, 1, 16),
            (TAG_TILE_LENGTH, TYPE_LONG, 1, 16),
            (TAG_TILE_OFFSETS, TYPE_LONG, 1, tile_off),
            (TAG_TILE_BYTE_COUNTS, TYPE_LONG, 1, 4),
            (TAG_EXTRA_SAMPLES, TYPE_SHORT, 1, 2),
            (TAG_JPEG_TABLES, TYPE_UNDEFINED, fake_tables.len() as u32, tables_off),
        ];
        entries.sort_by_key(|e| e.0);
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, typ, cnt, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&extra);

        let idx = parse_cog(&buf).expect("parse abbreviated JPEG TIFF");
        let ifd = idx.full_res();
        let expected_retained = std::mem::size_of::<u64>() // 1 tile offset
            + std::mem::size_of::<u32>() // 1 tile byte count
            + 2 * std::mem::size_of::<u16>() // extra_samples in IfdMeta + BlockLayout
            + 2 * fake_tables.len(); // jpeg_tables in IfdMeta + BlockLayout
        assert_eq!(ifd.retained_meta_bytes(), expected_retained);
        assert_eq!(ifd.jpeg_tables.as_deref(), Some(fake_tables.as_slice()));
        assert_eq!(ifd.layout.jpeg_tables.as_deref(), Some(fake_tables.as_slice()));

        // Seed CogParseState's metadata budget so one JPEG-table copy would fit, but retaining the
        // second copy in BlockLayout crosses MAX_COG_METADATA_BYTES and fails cleanly.
        let reader = Reader {
            backing: Backing::Contiguous(&buf),
            bo: ByteOrder::Little,
        };
        let (parsed_entries, _next_ifd) =
            parse_ifd_entries(&reader, 8, false).expect("parse IFD entries");
        let mut exact_state = CogParseState::new();
        exact_state.total_meta_bytes = MAX_COG_METADATA_BYTES - expected_retained;
        parse_single_ifd(&reader, 8, &parsed_entries, &mut exact_state)
            .expect("exact retained_meta_bytes budget should succeed");

        let mut over_state = CogParseState::new();
        over_state.total_meta_bytes =
            MAX_COG_METADATA_BYTES - (expected_retained - fake_tables.len());
        let err = parse_single_ifd(&reader, 8, &parsed_entries, &mut over_state)
            .expect_err("retaining the second JPEG-table copy must cross the metadata budget");
        assert!(
            matches!(err, TiffError::Corrupt(msg) if msg.contains("64 MiB limit")),
            "expected metadata-budget error, got {err:?}"
        );
    }
}
