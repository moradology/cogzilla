use cogzilla_raster::{Affine2D, SampleType};
use crate::types::{
    ByteOrder, CogIndex, Compression, GeoKeys, GtgIfdMeta, GtgIndex, IfdMeta, MaskIfdMeta,
    PlanarConfig, Predictor, TiffError,
};

// Defensive parser caps against hostile BigTIFF/TIFF overflows and OOMs
const MAX_IFD_ENTRIES: u64 = 65_536;
const MAX_TAG_ARRAY_BYTES: u64 = 32 * 1024 * 1024;
const MAX_COG_METADATA_BYTES: usize = 64 * 1024 * 1024;
const MAX_JPEG_TABLES_BYTES: usize = 64 * 1024;

// TIFF Tag IDs
const TAG_NEW_SUBFILE_TYPE: u16 = 254;
const TAG_IMAGE_WIDTH: u16 = 256;
const TAG_IMAGE_LENGTH: u16 = 257;
const TAG_BITS_PER_SAMPLE: u16 = 258;
const TAG_COMPRESSION: u16 = 259;
const TAG_PHOTOMETRIC: u16 = 262;
const TAG_STRIP_OFFSETS: u16 = 273;
const TAG_SAMPLES_PER_PIXEL: u16 = 277;
const TAG_ROWS_PER_STRIP: u16 = 278;
const TAG_STRIP_BYTE_COUNTS: u16 = 279;
const TAG_PLANAR_CONFIG: u16 = 284;
const TAG_PREDICTOR: u16 = 317;
const TAG_COLOR_MAP: u16 = 320;
const TAG_TILE_WIDTH: u16 = 322;
const TAG_TILE_LENGTH: u16 = 323;
const TAG_TILE_OFFSETS: u16 = 324;
const TAG_TILE_BYTE_COUNTS: u16 = 325;
const TAG_SUB_IFDS: u16 = 330;
const TAG_EXTRA_SAMPLES: u16 = 338;
const TAG_SAMPLE_FORMAT: u16 = 339;
const TAG_JPEG_TABLES: u16 = 347;
const TAG_LERC_PARAMETERS: u16 = 50674;
const TAG_RPC_COEFFICIENT: u16 = 50844;
const TAG_MODEL_PIXEL_SCALE: u16 = 33550;
const TAG_MODEL_TIEPOINT: u16 = 33922;
const TAG_MODEL_TRANSFORMATION: u16 = 34264;
const TAG_GEO_KEY_DIRECTORY: u16 = 34735;
const TAG_GEO_DOUBLE_PARAMS: u16 = 34736;
const TAG_GDAL_METADATA: u16 = 42112;
const TAG_GDAL_NODATA: u16 = 42113;

// TIFF Field Types
const TYPE_BYTE: u16 = 1;
const TYPE_ASCII: u16 = 2;
const TYPE_SHORT: u16 = 3;
const TYPE_LONG: u16 = 4;
const TYPE_RATIONAL: u16 = 5;
const TYPE_SBYTE: u16 = 6;
const TYPE_UNDEFINED: u16 = 7;
const TYPE_SSHORT: u16 = 8;
const TYPE_SLONG: u16 = 9;
const TYPE_SRATIONAL: u16 = 10;
const TYPE_FLOAT: u16 = 11;
const TYPE_DOUBLE: u16 = 12;
const TYPE_IFD: u16 = 13;
const TYPE_LONG8: u16 = 16;
const TYPE_SLONG8: u16 = 17;
const TYPE_IFD8: u16 = 18;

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

    fn read_u16_vec(&self, r: &Reader<'_>) -> Result<Vec<u16>, TiffError> {
        if self.ty != TYPE_SHORT {
            return Err(TiffError::Corrupt("expected SHORT array"));
        }
        let total = self
            .count
            .checked_mul(2)
            .filter(|&b| b <= MAX_TAG_ARRAY_BYTES)
            .ok_or(TiffError::Corrupt("SHORT array size overflow"))?;
        let n = self.count as usize;
        let bytes = r.need(self.value_offset, total)?;
        let mut out = Vec::with_capacity(n);
        match r.bo {
            ByteOrder::Little => {
                for ch in bytes.chunks_exact(2) {
                    out.push(u16::from_le_bytes([ch[0], ch[1]]));
                }
            }
            ByteOrder::Big => {
                for ch in bytes.chunks_exact(2) {
                    out.push(u16::from_be_bytes([ch[0], ch[1]]));
                }
            }
        }
        Ok(out)
    }

    fn read_u64_vec(&self, r: &Reader<'_>) -> Result<Box<[u64]>, TiffError> {
        let elem_sz = match self.ty {
            TYPE_SHORT => 2u64,
            TYPE_LONG | TYPE_IFD => 4u64,
            TYPE_LONG8 | TYPE_IFD8 => 8u64,
            _ => return Err(TiffError::Corrupt("unexpected integer array type")),
        };
        let total = self
            .count
            .checked_mul(elem_sz)
            .filter(|&b| b <= MAX_TAG_ARRAY_BYTES)
            .ok_or(TiffError::Corrupt("integer array size overflow"))?;
        let out_bytes = self
            .count
            .checked_mul(8)
            .filter(|&b| b <= MAX_TAG_ARRAY_BYTES)
            .ok_or(TiffError::Corrupt("integer array output size overflow"))?;
        let _ = out_bytes;
        let n = self.count as usize;
        let bytes = r.need(self.value_offset, total)?;
        let mut out = Vec::with_capacity(n);
        match (self.ty, r.bo) {
            (TYPE_SHORT, ByteOrder::Little) => {
                for ch in bytes.chunks_exact(2) {
                    out.push(u16::from_le_bytes([ch[0], ch[1]]) as u64);
                }
            }
            (TYPE_SHORT, ByteOrder::Big) => {
                for ch in bytes.chunks_exact(2) {
                    out.push(u16::from_be_bytes([ch[0], ch[1]]) as u64);
                }
            }
            (TYPE_LONG | TYPE_IFD, ByteOrder::Little) => {
                for ch in bytes.chunks_exact(4) {
                    out.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as u64);
                }
            }
            (TYPE_LONG | TYPE_IFD, ByteOrder::Big) => {
                for ch in bytes.chunks_exact(4) {
                    out.push(u32::from_be_bytes([ch[0], ch[1], ch[2], ch[3]]) as u64);
                }
            }
            (TYPE_LONG8 | TYPE_IFD8, ByteOrder::Little) => {
                for ch in bytes.chunks_exact(8) {
                    out.push(u64::from_le_bytes(ch.try_into().unwrap()));
                }
            }
            (TYPE_LONG8 | TYPE_IFD8, ByteOrder::Big) => {
                for ch in bytes.chunks_exact(8) {
                    out.push(u64::from_be_bytes(ch.try_into().unwrap()));
                }
            }
            _ => unreachable!(),
        }
        Ok(out.into_boxed_slice())
    }

    fn read_u32_vec(&self, r: &Reader<'_>) -> Result<Box<[u32]>, TiffError> {
        let elem_sz = match self.ty {
            TYPE_SHORT => 2u64,
            TYPE_LONG | TYPE_IFD => 4u64,
            TYPE_LONG8 | TYPE_IFD8 => 8u64,
            _ => return Err(TiffError::Corrupt("unexpected byte count array type")),
        };
        let total = self
            .count
            .checked_mul(elem_sz)
            .filter(|&b| b <= MAX_TAG_ARRAY_BYTES)
            .ok_or(TiffError::Corrupt("byte count array size overflow"))?;
        let out_bytes = self
            .count
            .checked_mul(4)
            .filter(|&b| b <= MAX_TAG_ARRAY_BYTES)
            .ok_or(TiffError::Corrupt("byte count array output size overflow"))?;
        let _ = out_bytes;
        let n = self.count as usize;
        let bytes = r.need(self.value_offset, total)?;
        let mut out = Vec::with_capacity(n);
        match (self.ty, r.bo) {
            (TYPE_SHORT, ByteOrder::Little) => {
                for ch in bytes.chunks_exact(2) {
                    out.push(u16::from_le_bytes([ch[0], ch[1]]) as u32);
                }
            }
            (TYPE_SHORT, ByteOrder::Big) => {
                for ch in bytes.chunks_exact(2) {
                    out.push(u16::from_be_bytes([ch[0], ch[1]]) as u32);
                }
            }
            (TYPE_LONG | TYPE_IFD, ByteOrder::Little) => {
                for ch in bytes.chunks_exact(4) {
                    out.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
            }
            (TYPE_LONG | TYPE_IFD, ByteOrder::Big) => {
                for ch in bytes.chunks_exact(4) {
                    out.push(u32::from_be_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
            }
            (TYPE_LONG8 | TYPE_IFD8, bo) => {
                for ch in bytes.chunks_exact(8) {
                    let arr: [u8; 8] = ch.try_into().unwrap();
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
        Ok(out.into_boxed_slice())
    }

    fn read_f64_vec(&self, r: &Reader<'_>) -> Result<Vec<f64>, TiffError> {
        if self.ty != TYPE_DOUBLE {
            return Err(TiffError::Corrupt("expected DOUBLE array"));
        }
        let total = self
            .count
            .checked_mul(8)
            .filter(|&b| b <= MAX_TAG_ARRAY_BYTES)
            .ok_or(TiffError::Corrupt("DOUBLE array size overflow"))?;
        let n = self.count as usize;
        let bytes = r.need(self.value_offset, total)?;
        let mut out = Vec::with_capacity(n);
        match r.bo {
            ByteOrder::Little => {
                for ch in bytes.chunks_exact(8) {
                    out.push(f64::from_le_bytes(ch.try_into().unwrap()));
                }
            }
            ByteOrder::Big => {
                for ch in bytes.chunks_exact(8) {
                    out.push(f64::from_be_bytes(ch.try_into().unwrap()));
                }
            }
        }
        Ok(out)
    }

    fn read_ascii(&self, r: &Reader<'_>) -> Result<String, TiffError> {
        if !matches!(self.ty, TYPE_ASCII | TYPE_BYTE | TYPE_UNDEFINED) {
            return Err(TiffError::Corrupt("unexpected TIFF field type for ASCII tag"));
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
}

fn parse_geo_keys(raw_keys: &[u16], double_params: &[f64]) -> GeoKeys {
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
        let _count = raw_keys[base + 2];
        let val_or_offset = raw_keys[base + 3];

        let get_double = || -> Option<f64> {
            if tiff_tag_loc == TAG_GEO_DOUBLE_PARAMS {
                double_params.get(val_or_offset as usize).copied()
            } else {
                None
            }
        };

        match key_id {
            1024 if tiff_tag_loc == 0 => gk.model_type = Some(val_or_offset),
            1025 if tiff_tag_loc == 0 => gk.raster_type = Some(val_or_offset),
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
            3095 => gk.straight_vert_pole_long = get_double(),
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
pub fn parse_cog_sparse(chunks: &[(u64, Vec<u8>)]) -> Result<CogIndex, TiffError> {
    parse_cog_with_backing(Backing::Sparse(chunks))
}

/// Parse a PROJ GeoTIFF Deformation / Geodetic Translation Grid (GTG) from a contiguous slice,
/// preserving `next_ifd` chains, `SubIFDs` (tag 330) parent/child hierarchy, per-IFD GeoKeys,
/// per-IFD geotransforms, and dataset-level `GDAL_METADATA` without overview-sorting IFDs.
pub fn parse_gtg_tiff(bytes: &[u8]) -> Result<GtgIndex, TiffError> {
    if bytes.len() < 8 {
        return Err(TiffError::NeedMoreBytes {
            required: 16,
            available: bytes.len() as u64,
        });
    }
    parse_gtg_tiff_with_backing(Backing::Contiguous(bytes))
}

/// Parse a PROJ GTG GeoTIFF from sparse `(file_offset, bytes)` chunks, returning
/// `Err(TiffError::NeedRange { offset, end })` whenever a needed IFD, `SubIFDs` array, or
/// out-of-line tag array is not yet covered.
pub fn parse_gtg_tiff_sparse(chunks: &[(u64, Vec<u8>)]) -> Result<GtgIndex, TiffError> {
    parse_gtg_tiff_with_backing(Backing::Sparse(chunks))
}

fn parse_tiff_header(backing: &Backing<'_>) -> Result<(ByteOrder, bool, u64), TiffError> {
    let hdr = backing.need(0, 8)?;
    let bo = match &hdr[0..2] {
        b"II" => ByteOrder::Little,
        b"MM" => ByteOrder::Big,
        _ => return Err(TiffError::InvalidHeader),
    };
    let r = Reader {
        backing: match *backing {
            Backing::Contiguous(b) => Backing::Contiguous(b),
            Backing::Sparse(s) => Backing::Sparse(s),
        },
        bo,
    };
    let magic = r.u16_at(2)?;
    let (is_bigtiff, first_ifd) = match magic {
        42 => (false, r.u32_at(4)? as u64),
        43 => {
            let offset_size = r.u16_at(4)?;
            let zero = r.u16_at(6)?;
            if offset_size != 8 || zero != 0 {
                return Err(TiffError::InvalidHeader);
            }
            (true, r.u64_at(8)?)
        }
        _ => return Err(TiffError::InvalidHeader),
    };
    Ok((bo, is_bigtiff, first_ifd))
}

struct ParsedIfdTags {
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
    extra_samples: Vec<u16>,
    jpeg_tables: Option<Box<[u8]>>,
    bits_per_sample: Option<Vec<u16>>,
    sample_format: Option<Vec<u16>>,
    tile_offsets: Option<Box<[u64]>>,
    tile_byte_counts: Option<Box<[u32]>>,
    strip_offsets: Option<Box<[u64]>>,
    strip_byte_counts: Option<Box<[u32]>>,
    rows_per_strip: u32,
    sub_ifds: Option<Box<[u64]>>,
    has_rpc: bool,
    pixel_scale: Option<Vec<f64>>,
    tiepoint: Option<Vec<f64>>,
    model_transform: Option<Vec<f64>>,
    raw_geo_keys: Option<Vec<u16>>,
    double_params: Vec<f64>,
    color_map: Option<Vec<[u8; 4]>>,
    gdal_metadata_xml: Option<String>,
    nodata: Option<f32>,
    nodata_f64: Option<f64>,
}

fn read_ifd_tags(
    r: &Reader<'_>,
    entries: &[TagEntry],
    read_georef: bool,
    read_first_ifd_extras: bool,
    read_sub_ifds: bool,
    parsed_tag_bytes: &mut usize,
) -> Result<ParsedIfdTags, TiffError> {
    let mut out = ParsedIfdTags {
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
        extra_samples: Vec::new(),
        jpeg_tables: None,
        bits_per_sample: None,
        sample_format: None,
        tile_offsets: None,
        tile_byte_counts: None,
        strip_offsets: None,
        strip_byte_counts: None,
        rows_per_strip: 0,
        sub_ifds: None,
        has_rpc: false,
        pixel_scale: None,
        tiepoint: None,
        model_transform: None,
        raw_geo_keys: None,
        double_params: Vec::new(),
        color_map: None,
        gdal_metadata_xml: None,
        nodata: None,
        nodata_f64: None,
    };

    let to_u32 = |v: u64| -> Result<u32, TiffError> {
        u32::try_from(v).map_err(|_| TiffError::Corrupt("IFD integer tag exceeds u32::MAX"))
    };
    let to_u16 = |v: u64| -> Result<u16, TiffError> {
        u16::try_from(v).map_err(|_| TiffError::Corrupt("IFD integer tag exceeds u16::MAX"))
    };

    let mut charge_tag = |count: u64, out_elem_bytes: usize| -> Result<(), TiffError> {
        let bytes = usize::try_from(count)
            .ok()
            .and_then(|n| n.checked_mul(out_elem_bytes))
            .ok_or(TiffError::Corrupt("TIFF tag array size overflow"))?;
        *parsed_tag_bytes = parsed_tag_bytes.saturating_add(bytes);
        if *parsed_tag_bytes > MAX_COG_METADATA_BYTES {
            return Err(TiffError::Corrupt(
                "cumulative TIFF tag parsing exceeds 64 MiB limit",
            ));
        }
        Ok(())
    };

    // Reject duplicate array/metadata tags within the same IFD (disallowed by TIFF 6.0 §2,
    // prevents transient CPU & allocation amplification from repeated value_offset=0 reads).
    let mut seen_tags: Vec<u16> = Vec::with_capacity(entries.len().min(32));
    for entry in entries {
        let is_recognized = matches!(
            entry.tag,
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
                | TAG_SUB_IFDS
                | TAG_EXTRA_SAMPLES
                | TAG_SAMPLE_FORMAT
                | TAG_JPEG_TABLES
                | TAG_MODEL_PIXEL_SCALE
                | TAG_MODEL_TIEPOINT
                | TAG_MODEL_TRANSFORMATION
                | TAG_GEO_KEY_DIRECTORY
                | TAG_GEO_DOUBLE_PARAMS
                | TAG_GDAL_METADATA
                | TAG_GDAL_NODATA
                | TAG_LERC_PARAMETERS
        );
        if is_recognized {
            if seen_tags.contains(&entry.tag) {
                return Err(TiffError::Corrupt("duplicate TIFF tag in IFD"));
            }
            seen_tags.push(entry.tag);
        }
        match entry.tag {
            TAG_NEW_SUBFILE_TYPE => out.subfile_type = to_u32(entry.read_u64_scalar(r)?)?,
            TAG_IMAGE_WIDTH => out.width = to_u32(entry.read_u64_scalar(r)?)?,
            TAG_IMAGE_LENGTH => out.height = to_u32(entry.read_u64_scalar(r)?)?,
            TAG_BITS_PER_SAMPLE => {
                charge_tag(entry.count, 2)?;
                out.bits_per_sample = Some(entry.read_u16_vec(r)?);
            }
            TAG_COMPRESSION => {
                let code = to_u16(entry.read_u64_scalar(r)?)?;
                out.compression = match code {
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
            TAG_PHOTOMETRIC => out.photometric = to_u16(entry.read_u64_scalar(r)?)?,
            TAG_COLOR_MAP
                if read_first_ifd_extras
                    && out.color_map.is_none()
                    && entry.count > 0
                    && entry.count % 3 == 0
                    && entry.count <= 3 * 65_536 =>
            {
                charge_tag(entry.count, 2)?;
                let vals = entry.read_u16_vec(r)?;
                let n = vals.len() / 3;
                let mut lut = Vec::with_capacity(n);
                for i in 0..n {
                    let r_c = (vals[i] >> 8) as u8;
                    let g_c = (vals[n + i] >> 8) as u8;
                    let b_c = (vals[2 * n + i] >> 8) as u8;
                    lut.push([r_c, g_c, b_c, 255]);
                }
                if !lut.is_empty() {
                    out.color_map = Some(lut);
                }
            }
            TAG_STRIP_OFFSETS => {
                charge_tag(entry.count, 8)?;
                out.strip_offsets = Some(entry.read_u64_vec(r)?);
            }
            TAG_SAMPLES_PER_PIXEL => out.samples_per_pixel = to_u16(entry.read_u64_scalar(r)?)?,
            TAG_ROWS_PER_STRIP => {
                out.rows_per_strip = entry.read_u64_scalar(r)?.min(u32::MAX as u64) as u32;
            }
            TAG_STRIP_BYTE_COUNTS => {
                charge_tag(entry.count, 4)?;
                out.strip_byte_counts = Some(entry.read_u32_vec(r)?);
            }
            TAG_PLANAR_CONFIG => {
                out.planar_config = match entry.read_u64_scalar(r)? {
                    1 => PlanarConfig::Chunky,
                    2 => PlanarConfig::Planar,
                    _ => return Err(TiffError::Corrupt("invalid PlanarConfiguration")),
                };
            }
            TAG_PREDICTOR => {
                let code = to_u16(entry.read_u64_scalar(r)?)?;
                out.predictor = match code {
                    1 => Predictor::None,
                    2 => Predictor::HorizontalInt,
                    3 => Predictor::FloatingPoint,
                    other => return Err(TiffError::UnsupportedPredictor(other)),
                };
            }
            TAG_TILE_WIDTH => out.tile_width = to_u32(entry.read_u64_scalar(r)?)?,
            TAG_TILE_LENGTH => out.tile_height = to_u32(entry.read_u64_scalar(r)?)?,
            TAG_TILE_OFFSETS => {
                charge_tag(entry.count, 8)?;
                out.tile_offsets = Some(entry.read_u64_vec(r)?);
            }
            TAG_TILE_BYTE_COUNTS => {
                charge_tag(entry.count, 4)?;
                out.tile_byte_counts = Some(entry.read_u32_vec(r)?);
            }
            TAG_SUB_IFDS if read_sub_ifds && entry.count > 0 => {
                charge_tag(entry.count, 8)?;
                out.sub_ifds = Some(entry.read_u64_vec(r)?);
            }
            TAG_EXTRA_SAMPLES => {
                charge_tag(entry.count, 2)?;
                out.extra_samples = entry.read_u16_vec(r)?;
            }
            TAG_SAMPLE_FORMAT => {
                charge_tag(entry.count, 2)?;
                out.sample_format = Some(entry.read_u16_vec(r)?);
            }
            TAG_JPEG_TABLES => {
                if !matches!(entry.ty, TYPE_UNDEFINED | TYPE_BYTE)
                    || entry.count > MAX_JPEG_TABLES_BYTES as u64
                {
                    return Err(TiffError::Corrupt("JPEGTables exceeds 64 KiB limit"));
                }
                charge_tag(entry.count, 1)?;
                out.jpeg_tables = Some(entry.read_bytes(r)?);
            }
            TAG_LERC_PARAMETERS if entry.count >= 2 && entry.count <= 16 => {
                charge_tag(entry.count, 8)?;
                match entry.read_u64_vec(r) {
                    Ok(vals) => {
                        if vals.len() >= 2 {
                            out.lerc_additional = vals[1] as u32;
                        }
                    }
                    Err(e @ (TiffError::NeedRange { .. } | TiffError::NeedMoreBytes { .. })) => {
                        return Err(e);
                    }
                    Err(_) => {}
                }
            }
            TAG_RPC_COEFFICIENT if read_first_ifd_extras => {
                out.has_rpc = true;
            }
            TAG_MODEL_PIXEL_SCALE if read_georef => {
                charge_tag(entry.count, 8)?;
                out.pixel_scale = Some(entry.read_f64_vec(r)?);
            }
            TAG_MODEL_TIEPOINT if read_georef => {
                charge_tag(entry.count, 8)?;
                out.tiepoint = Some(entry.read_f64_vec(r)?);
            }
            TAG_MODEL_TRANSFORMATION if read_georef => {
                charge_tag(entry.count, 8)?;
                out.model_transform = Some(entry.read_f64_vec(r)?);
            }
            TAG_GEO_KEY_DIRECTORY if read_georef => {
                charge_tag(entry.count, 2)?;
                out.raw_geo_keys = Some(entry.read_u16_vec(r)?);
            }
            TAG_GEO_DOUBLE_PARAMS if read_georef => {
                charge_tag(entry.count, 8)?;
                out.double_params = entry.read_f64_vec(r)?;
            }
            TAG_GDAL_METADATA if read_georef => {
                charge_tag(entry.count, 1)?;
                out.gdal_metadata_xml = Some(entry.read_ascii(r)?);
            }
            TAG_GDAL_NODATA if read_georef => {
                charge_tag(entry.count, 1)?;
                let s = entry.read_ascii(r)?;
                if s.eq_ignore_ascii_case("nan") {
                    out.nodata = Some(f32::NAN);
                    out.nodata_f64 = Some(f64::NAN);
                } else if let Ok(v) = s.parse::<f64>() {
                    out.nodata = Some(v as f32);
                    out.nodata_f64 = Some(v);
                }
            }
            _ => {}
        }
    }
    Ok(out)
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
        _ => Err(TiffError::UnsupportedSampleFormat { format: fmt, bits: bps }),
    }
}

fn build_ifd_meta_layout(
    tags: ParsedIfdTags,
    pixel_to_crs: Affine2D,
    gcp_poly: Option<Box<crate::gcp::GcpPoly>>,
    total_meta_bytes: &mut usize,
) -> Result<IfdMeta, TiffError> {
    let sample_type = resolve_sample_type(
        tags.bits_per_sample.as_deref(),
        tags.sample_format.as_deref(),
    )?;
    const MAX_SAMPLES_PER_PIXEL: u16 = 1024;
    if tags.width == 0
        || tags.height == 0
        || tags.samples_per_pixel == 0
        || tags.samples_per_pixel > MAX_SAMPLES_PER_PIXEL
        || tags.width > i32::MAX as u32
        || tags.height > i32::MAX as u32
    {
        return Err(TiffError::Corrupt(
            "IFD has invalid width, height, or samples_per_pixel",
        ));
    }

    let (tile_width, tile_height, tile_offsets, tile_byte_counts, is_stripped) =
        if tags.tile_width > 0 && tags.tile_height > 0 {
            let to = tags.tile_offsets.ok_or(TiffError::NotTiled)?;
            let tbc = tags.tile_byte_counts.ok_or(TiffError::NotTiled)?;
            (tags.tile_width, tags.tile_height, to, tbc, false)
        } else if let (Some(so), Some(sbc)) = (tags.strip_offsets, tags.strip_byte_counts) {
            let rps = if tags.rows_per_strip == 0 || tags.rows_per_strip > tags.height {
                tags.height
            } else {
                tags.rows_per_strip
            };
            (tags.width, rps, so, sbc, true)
        } else {
            return Err(TiffError::NotTiled);
        };

    let tiles_across = tags.width.div_ceil(tile_width);
    let tiles_down = tags.height.div_ceil(tile_height);
    let planes: u64 = match tags.planar_config {
        PlanarConfig::Chunky => 1,
        PlanarConfig::Planar => tags.samples_per_pixel as u64,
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
    if tags.extra_samples.len() > tags.samples_per_pixel as usize {
        return Err(TiffError::Corrupt("ExtraSamples exceeds SamplesPerPixel"));
    }
    let compression = match (tags.compression, tags.lerc_additional) {
        (Compression::Lerc, 1) => Compression::LercDeflate,
        (Compression::Lerc, 2) => Compression::LercZstd,
        (c, _) => c,
    };
    let jpeg_tables = if compression == Compression::Jpeg {
        if let Some(ref jt) = tags.jpeg_tables
            && jt.len() > MAX_JPEG_TABLES_BYTES
        {
            return Err(TiffError::Corrupt("JPEGTables exceeds 64 KiB limit"));
        }
        tags.jpeg_tables
    } else {
        None
    };
    let ifd_meta_bytes = tile_offsets
        .len()
        .saturating_mul(std::mem::size_of::<u64>())
        .saturating_add(tile_byte_counts.len().saturating_mul(std::mem::size_of::<u32>()))
        .saturating_add(tags.extra_samples.len().saturating_mul(std::mem::size_of::<u16>()))
        .saturating_add(jpeg_tables.as_ref().map_or(0, |b| b.len()));
    *total_meta_bytes = total_meta_bytes.saturating_add(ifd_meta_bytes);
    if *total_meta_bytes > MAX_COG_METADATA_BYTES {
        return Err(TiffError::Corrupt(
            "cumulative TIFF IFD metadata exceeds 64 MiB limit",
        ));
    }

    let crs_to_pixel = pixel_to_crs
        .invert()
        .ok_or(TiffError::Corrupt("singular GeoTransform affine"))?;

    Ok(IfdMeta {
        width: tags.width,
        height: tags.height,
        tile_width,
        tile_height,
        tiles_across,
        tiles_down,
        sample_type,
        samples_per_pixel: tags.samples_per_pixel,
        planar_config: tags.planar_config,
        compression,
        predictor: tags.predictor,
        photometric: tags.photometric,
        extra_samples: tags.extra_samples,
        jpeg_tables,
        mask_ifd: None,
        is_stripped,
        pixel_to_crs,
        crs_to_pixel,
        gcp_poly,
        tile_offsets,
        tile_byte_counts,
    })
}

fn compute_geotransform(
    model_transform: Option<&[f64]>,
    pixel_scale: Option<&[f64]>,
    tiepoint: Option<&[f64]>,
    is_pixel_is_point: bool,
    allow_ungeoref: bool,
) -> Result<(Affine2D, Option<crate::gcp::GcpPoly>, Option<f64>, bool), TiffError> {
    if let Some(m) = model_transform {
        if m.len() < 16 {
            return Err(TiffError::MissingGeoTransform);
        }
        let mut c = m[3];
        let mut f = m[7];
        // PixelIsPoint (GTRasterTypeGeoKey == 2) shifts origin by half pixel along both axes
        if is_pixel_is_point {
            c -= 0.5 * (m[0] + m[1]);
            f -= 0.5 * (m[4] + m[5]);
        }
        return Ok((
            Affine2D {
                a: m[0],
                b: m[1],
                c,
                d: m[4],
                e: m[5],
                f,
            },
            None,
            None,
            true,
        ));
    }
    if let (Some(ps), Some(tp)) = (pixel_scale, tiepoint)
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
        if is_pixel_is_point {
            c -= 0.5 * sx;
            f -= 0.5 * sy;
        }
        return Ok((
            Affine2D {
                a: sx,
                b: 0.0,
                c,
                d: 0.0,
                e: sy,
                f,
            },
            None,
            None,
            true,
        ));
    }
    if let Some(tp) = tiepoint
        && tp.len() >= 18
    {
        let fit = crate::gcp::fit_gcps(tp, is_pixel_is_point)
            .ok_or(TiffError::Corrupt("degenerate or collinear GCPs"))?;
        return Ok((fit.affine, fit.poly, Some(fit.residual_px), true));
    }
    if let Some(tp) = tiepoint
        && tp.len() >= 12
    {
        return Err(TiffError::UnsupportedGcpGeoreferencing(tp.len() / 6));
    }
    if !allow_ungeoref {
        return Err(TiffError::MissingGeoTransform);
    }
    Ok((
        Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: 1.0,
            f: 0.0,
        },
        None,
        None,
        false,
    ))
}

fn parse_cog_with_backing(backing: Backing<'_>) -> Result<CogIndex, TiffError> {
    let (bo, is_bigtiff, mut next_ifd) = parse_tiff_header(&backing)?;
    let r = Reader { backing, bo };

    let main_ifd_offset = next_ifd;
    let mut ifds: Vec<IfdMeta> = Vec::with_capacity(8);
    let mut ifd_offsets: Vec<u64> = Vec::with_capacity(8);
    let mut mask_ifds: Vec<MaskIfdMeta> = Vec::new();
    let mut geo_keys = GeoKeys::default();
    let mut nodata: Option<f32> = None;
    let mut nodata_f64: Option<f64> = None;
    let mut gdal_metadata_xml: Option<String> = None;
    let mut color_map: Option<Vec<[u8; 4]>> = None;
    let mut base_affine: Option<Affine2D> = None;
    let mut base_dims: Option<(u32, u32)> = None;
    let mut base_gcp_poly: Option<crate::gcp::GcpPoly> = None;
    let mut is_georeferenced = true;
    let mut has_rpc = false;
    let mut gcp_residual_px: Option<f64> = None;

    let mut total_meta_bytes: usize = 0;
    let mut parsed_tag_bytes: usize = 0;
    let mut visited_ifds: Vec<u64> = Vec::with_capacity(16);
    while next_ifd != 0 {
        if visited_ifds.contains(&next_ifd) {
            return Err(TiffError::Corrupt("cyclic IFD chain"));
        }
        if visited_ifds.len() >= 64 {
            return Err(TiffError::Corrupt("IFD chain exceeds 64 entries"));
        }
        visited_ifds.push(next_ifd);
        let current_ifd_offset = next_ifd;
        let (entries, following) = parse_ifd_entries(&r, next_ifd, is_bigtiff)?;
        next_ifd = following;

        let mut tags = read_ifd_tags(
            &r,
            &entries,
            ifds.is_empty(),
            ifds.is_empty(),
            false,
            &mut parsed_tag_bytes,
        )?;

        // Capture internal transparency mask IFDs (bit 2 of NewSubfileType == 4),
        // supporting both tiled and stripped mask IFDs.
        if (tags.subfile_type & 4) != 0 {
            let mask_bps = tags
                .bits_per_sample
                .as_deref()
                .and_then(|v| v.first().copied())
                .unwrap_or(1);
            if mask_bps == 1 || mask_bps == 8 {
                if tags.tile_width > 0 && tags.tile_height > 0 {
                    if let (Some(offs), Some(cnts)) = (tags.tile_offsets, tags.tile_byte_counts) {
                        let ta = tags.width.div_ceil(tags.tile_width);
                        let td = tags.height.div_ceil(tags.tile_height);
                        let exp = (ta as usize).saturating_mul(td as usize);
                        if offs.len() < exp || cnts.len() < exp {
                            return Err(TiffError::Corrupt(
                                "mask IFD tile offset/byte-count table shorter than tile grid",
                            ));
                        }
                        let offs: Box<[u64]> = if offs.len() > exp { offs[..exp].into() } else { offs };
                        let cnts: Box<[u32]> = if cnts.len() > exp { cnts[..exp].into() } else { cnts };
                        total_meta_bytes = total_meta_bytes
                            .saturating_add(offs.len().saturating_mul(8))
                            .saturating_add(cnts.len().saturating_mul(4));
                        if total_meta_bytes > MAX_COG_METADATA_BYTES {
                            return Err(TiffError::Corrupt(
                                "cumulative TIFF IFD metadata exceeds 64 MiB limit",
                            ));
                        }
                        mask_ifds.push(MaskIfdMeta {
                            width: tags.width,
                            height: tags.height,
                            tile_width: tags.tile_width,
                            tile_height: tags.tile_height,
                            tiles_across: ta,
                            tiles_down: td,
                            bits_per_sample: mask_bps,
                            compression: tags.compression,
                            predictor: tags.predictor,
                            is_stripped: false,
                            tile_offsets: offs,
                            tile_byte_counts: cnts,
                        });
                    }
                } else if let (Some(offs), Some(cnts)) = (tags.strip_offsets, tags.strip_byte_counts) {
                    let rps = if tags.rows_per_strip == 0 {
                        tags.height
                    } else {
                        tags.rows_per_strip
                    }
                    .clamp(1, tags.height.max(1));
                    if tags.width > 0 && tags.height > 0 {
                        let td = tags.height.div_ceil(rps);
                        let exp = td as usize;
                        if offs.len() < exp || cnts.len() < exp {
                            return Err(TiffError::Corrupt(
                                "mask IFD strip offset/byte-count table shorter than strip count",
                            ));
                        }
                        let offs: Box<[u64]> = if offs.len() > exp { offs[..exp].into() } else { offs };
                        let cnts: Box<[u32]> = if cnts.len() > exp { cnts[..exp].into() } else { cnts };
                        total_meta_bytes = total_meta_bytes
                            .saturating_add(offs.len().saturating_mul(8))
                            .saturating_add(cnts.len().saturating_mul(4));
                        if total_meta_bytes > MAX_COG_METADATA_BYTES {
                            return Err(TiffError::Corrupt(
                                "cumulative TIFF IFD metadata exceeds 64 MiB limit",
                            ));
                        }
                        mask_ifds.push(MaskIfdMeta {
                            width: tags.width,
                            height: tags.height,
                            tile_width: tags.width,
                            tile_height: rps,
                            tiles_across: 1,
                            tiles_down: td,
                            bits_per_sample: mask_bps,
                            compression: tags.compression,
                            predictor: tags.predictor,
                            is_stripped: true,
                            tile_offsets: offs,
                            tile_byte_counts: cnts,
                        });
                    }
                }
            }
            continue;
        }

        // Only commit first-image-IFD metadata after mask IFDs have been skipped.
        if ifds.is_empty() {
            if tags.has_rpc {
                has_rpc = true;
            }
            if color_map.is_none() {
                color_map = tags.color_map.take();
            }
            if gdal_metadata_xml.is_none() {
                gdal_metadata_xml = tags.gdal_metadata_xml.take();
            }
            if nodata.is_none() {
                nodata = tags.nodata;
            }
            if nodata_f64.is_none() {
                nodata_f64 = tags.nodata_f64;
            }
        }

        let sample_type = resolve_sample_type(
            tags.bits_per_sample.as_deref(),
            tags.sample_format.as_deref(),
        )?;

        // GDAL exposes <=8-bit 1-band unsigned integer TIFFs with Photometric=MinIsWhite
        // (tag 262 = 0) and no explicit ColorMap as an inverted grayscale palette
        // (0 = white, max = black). Restricting to <=8-bit keeps the palette <=256 entries
        // (zero HashMap allocation per tile and no /cog/info JSON blowup).
        if ifds.is_empty() && tags.photometric == 0 && tags.samples_per_pixel == 1 && color_map.is_none() {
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
                color_map = Some(lut);
            }
        }

        let (pixel_to_crs, gcp_poly) = if ifds.is_empty() {
            if let Some(rk) = tags.raw_geo_keys.take() {
                geo_keys = parse_geo_keys(&rk, &tags.double_params);
            }
            let (aff, poly, res_px, is_georef) = compute_geotransform(
                tags.model_transform.as_deref(),
                tags.pixel_scale.as_deref(),
                tags.tiepoint.as_deref(),
                geo_keys.raster_type == Some(2),
                true,
            )?;
            if !is_georef {
                is_georeferenced = false;
            }
            if let Some(rpx) = res_px {
                gcp_residual_px = Some(rpx);
            }
            base_affine = Some(aff);
            base_dims = Some((tags.width, tags.height));
            base_gcp_poly = poly.clone();
            (aff, poly.map(Box::new))
        } else {
            let base = base_affine.ok_or(TiffError::MissingGeoTransform)?;
            let (bw, bh) = base_dims.unwrap();
            let scale_x = (bw as f64) / (tags.width as f64);
            let scale_y = (bh as f64) / (tags.height as f64);
            let aff = Affine2D {
                a: base.a * scale_x,
                b: base.b * scale_y,
                c: base.c,
                d: base.d * scale_x,
                e: base.e * scale_y,
                f: base.f,
            };
            let poly = base_gcp_poly
                .as_ref()
                .map(|p| Box::new(p.scaled_for_overview(scale_x, scale_y)));
            (aff, poly)
        };

        let ifd_meta = build_ifd_meta_layout(tags, pixel_to_crs, gcp_poly, &mut total_meta_bytes)?;
        ifd_offsets.push(current_ifd_offset);
        ifds.push(ifd_meta);
    }

    if ifds.is_empty() {
        return Err(TiffError::Corrupt("no valid float32 image IFDs found"));
    }

    // Sort IFDs from highest resolution (smallest pixel size) to coarsest overview,
    // keeping `ifd_offsets` 1:1 aligned with `ifds`.
    let mut paired: Vec<(IfdMeta, u64)> = ifds.into_iter().zip(ifd_offsets).collect();
    paired.sort_by(|(a, _), (b, _)| {
        let ra = a.pixel_resolution().0;
        let rb = b.pixel_resolution().0;
        ra.partial_cmp(&rb).unwrap_or(std::cmp::Ordering::Equal)
    });
    let (mut ifds, ifd_offsets): (Vec<IfdMeta>, Vec<u64>) = paired.into_iter().unzip();

    // Attach internal transparency mask IFDs to matching image IFDs by (width, height)
    for m in mask_ifds {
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
    let mut dataset_metadata: Vec<(String, String)> = Vec::new();
    if let Some(xml) = &gdal_metadata_xml {
        parse_gdal_metadata(
            xml,
            &mut scales_f64,
            &mut offsets_f64,
            &mut band_metadata,
            &mut band_descriptions,
            &mut dataset_metadata,
        );
    }
    let scales: Vec<f32> = scales_f64.iter().map(|&v| v as f32).collect();
    let offsets: Vec<f32> = offsets_f64.iter().map(|&v| v as f32).collect();

    Ok(CogIndex {
        byte_order: bo,
        is_bigtiff,
        is_georeferenced,
        has_rpc,
        main_ifd_offset,
        ifd_offsets,
        gcp_residual_px,
        nodata,
        nodata_f64,
        scales,
        offsets,
        scales_f64,
        offsets_f64,
        band_metadata,
        band_descriptions,
        dataset_metadata,
        color_map,
        geo_keys,
        ifds: ifds.into(),
    })
}

fn parse_gtg_tiff_with_backing(backing: Backing<'_>) -> Result<GtgIndex, TiffError> {
    let (bo, is_bigtiff, first_ifd) = parse_tiff_header(&backing)?;
    let r = Reader { backing, bo };
    let main_ifd_offset = first_ifd;

    let mut ifds: Vec<IfdMeta> = Vec::with_capacity(8);
    let mut ifd_offsets: Vec<u64> = Vec::with_capacity(8);
    let mut subgrids: Vec<GtgIfdMeta> = Vec::with_capacity(8);

    let mut total_meta_bytes: usize = 0;
    let mut parsed_tag_bytes: usize = 0;
    let mut visited_ifds: Vec<u64> = Vec::with_capacity(16);

    // Explicit DFS stack of (ifd_offset, parent_subgrid_index) so child SubIFDs appear right
    // after their parent and sibling next_ifd chains remain intact.
    let mut stack: Vec<(u64, Option<usize>)> = Vec::new();
    if first_ifd != 0 {
        stack.push((first_ifd, None));
    }

    while let Some((current_ifd_offset, parent_index)) = stack.pop() {
        if current_ifd_offset == 0 {
            continue;
        }
        if visited_ifds.contains(&current_ifd_offset) {
            return Err(TiffError::Corrupt("cyclic IFD chain"));
        }
        if visited_ifds.len() >= 4096 {
            return Err(TiffError::Corrupt("GTG IFD count exceeds 4096 limit"));
        }
        visited_ifds.push(current_ifd_offset);

        let (entries, following) = parse_ifd_entries(&r, current_ifd_offset, is_bigtiff)?;
        let mut tags = read_ifd_tags(&r, &entries, true, false, true, &mut parsed_tag_bytes)?;

        if following != 0 {
            stack.push((following, parent_index));
        }

        // Skip internal mask IFDs (NewSubfileType & 4).
        if (tags.subfile_type & 4) != 0 {
            continue;
        }

        let sub_ifds = tags.sub_ifds.take();

        let inherited_gk = parent_index
            .map(|p| &subgrids[p].geo_keys)
            .or_else(|| subgrids.first().map(|s| &s.geo_keys));
        let geo_keys = if let Some(rk) = tags.raw_geo_keys.take() {
            parse_geo_keys(&rk, &tags.double_params)
        } else {
            inherited_gk.cloned().unwrap_or_default()
        };

        let n_bands = tags.samples_per_pixel.max(1) as usize;
        let mut scales_f64 = vec![1.0f64; n_bands];
        let mut offsets_f64 = vec![0.0f64; n_bands];
        let mut band_metadata: Vec<Vec<(String, String)>> = vec![Vec::new(); n_bands];
        let mut band_descriptions: Vec<String> = vec![String::new(); n_bands];
        let mut dataset_metadata: Vec<(String, String)> = Vec::new();
        if let Some(xml) = tags.gdal_metadata_xml.take() {
            parse_gdal_metadata(
                &xml,
                &mut scales_f64,
                &mut offsets_f64,
                &mut band_metadata,
                &mut band_descriptions,
                &mut dataset_metadata,
            );
        }
        // Inherit dataset-level GDAL_METADATA items (e.g. TYPE, positive, AREA_OR_POINT,
        // source_crs, target_crs, interpolation_crs) from parent/root when omitted by child.
        if let Some(parent_meta) = parent_index
            .map(|p| &subgrids[p].dataset_metadata)
            .or_else(|| subgrids.first().map(|s| &s.dataset_metadata))
        {
            for (k, v) in parent_meta {
                if !dataset_metadata.iter().any(|(ek, _)| ek.eq_ignore_ascii_case(k)) {
                    dataset_metadata.push((k.clone(), v.clone()));
                }
            }
        }
        // Inherit band metadata/descriptions from parent/root if a child IFD omitted GDAL_METADATA.
        if let Some(parent_sub) = parent_index
            .map(|p| &subgrids[p])
            .or_else(|| subgrids.first())
        {
            for b in 0..n_bands {
                if band_descriptions[b].is_empty()
                    && let Some(pd) = parent_sub.band_descriptions.get(b)
                {
                    band_descriptions[b] = pd.clone();
                }
                if band_metadata[b].is_empty()
                    && let Some(pm) = parent_sub.band_metadata.get(b)
                {
                    band_metadata[b] = pm.clone();
                }
            }
        }

        let area_or_point_is_point = dataset_metadata
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("AREA_OR_POINT") && v.eq_ignore_ascii_case("Point"));
        let is_pixel_is_point = geo_keys.raster_type == Some(2)
            || (geo_keys.raster_type.is_none() && area_or_point_is_point);

        let (pixel_to_crs, gcp_poly, _, _) = compute_geotransform(
            tags.model_transform.as_deref(),
            tags.pixel_scale.as_deref(),
            tags.tiepoint.as_deref(),
            is_pixel_is_point,
            false,
        )?;

        let nodata = tags.nodata;
        let nodata_f64 = tags.nodata_f64;
        let ifd_meta = build_ifd_meta_layout(
            tags,
            pixel_to_crs,
            gcp_poly.map(Box::new),
            &mut total_meta_bytes,
        )?;

        let my_idx = subgrids.len();
        ifd_offsets.push(current_ifd_offset);
        ifds.push(ifd_meta);
        subgrids.push(GtgIfdMeta {
            ifd_index: my_idx,
            ifd_offset: current_ifd_offset,
            parent_index,
            children: Vec::new(),
            geo_keys,
            nodata,
            nodata_f64,
            scales: scales_f64,
            offsets: offsets_f64,
            band_metadata,
            band_descriptions,
            dataset_metadata,
        });
        if let Some(p) = parent_index {
            subgrids[p].children.push(my_idx);
        }

        if let Some(children) = sub_ifds {
            for &child_off in children.iter().rev() {
                if child_off != 0 {
                    stack.push((child_off, Some(my_idx)));
                }
            }
        }
    }

    if subgrids.is_empty() {
        return Err(TiffError::Corrupt("no valid GTG image IFDs found"));
    }

    let root = &subgrids[0];
    let scales: Vec<f32> = root.scales.iter().map(|&v| v as f32).collect();
    let offsets: Vec<f32> = root.offsets.iter().map(|&v| v as f32).collect();
    let cog_index = CogIndex {
        byte_order: bo,
        is_bigtiff,
        is_georeferenced: true,
        has_rpc: false,
        main_ifd_offset,
        ifd_offsets,
        gcp_residual_px: None,
        nodata: root.nodata,
        nodata_f64: root.nodata_f64,
        scales,
        offsets,
        scales_f64: root.scales.clone(),
        offsets_f64: root.offsets.clone(),
        band_metadata: root.band_metadata.clone(),
        band_descriptions: root.band_descriptions.clone(),
        dataset_metadata: root.dataset_metadata.clone(),
        color_map: None,
        geo_keys: root.geo_keys.clone(),
        ifds: ifds.into(),
    };

    Ok(GtgIndex {
        cog_index,
        subgrids,
    })
}

fn find_xml_attr<'a>(attrs: &'a str, key: &str) -> Option<&'a str> {
    let bytes = attrs.as_bytes();
    let key_bytes = key.as_bytes();
    let mut i = 0;
    while i + key_bytes.len() + 2 <= bytes.len() {
        if let Some(rel) = attrs[i..].find(key) {
            let start = i + rel;
            let boundary_ok = start == 0 || bytes[start - 1].is_ascii_whitespace();
            let eq_idx = start + key_bytes.len();
            if boundary_ok
                && bytes.get(eq_idx) == Some(&b'=')
                && let Some(&quote @ (b'"' | b'\'')) = bytes.get(eq_idx + 1)
            {
                let val_start = eq_idx + 2;
                if let Some(end_rel) = attrs[val_start..].find(quote as char) {
                    return Some(&attrs[val_start..val_start + end_rel]);
                }
            }
            i = start + key_bytes.len();
        } else {
            break;
        }
    }
    None
}

/// Lightweight zero-dep extractor for `<Item name="..." sample="0">...</Item>`
/// and dataset-level `<Item name="...">...</Item>` inside TIFF tag 42112 (`GDAL_METADATA`).
fn parse_gdal_metadata(
    xml: &str,
    scales: &mut [f64],
    offsets: &mut [f64],
    band_metadata: &mut [Vec<(String, String)>],
    band_descriptions: &mut [String],
    dataset_metadata: &mut Vec<(String, String)>,
) {
    const MAX_META_ITEMS: usize = 256;
    const MAX_META_VALUE_BYTES: usize = 4096;
    let mut stored_items = 0usize;
    let mut rest = xml;
    while let Some(pos) = rest.find("<Item ") {
        rest = &rest[pos + 6..];
        let Some(tag_end) = rest.find('>') else { break };
        let attrs = &rest[..tag_end];
        rest = &rest[tag_end + 1..];
        // Self-closing `<Item .../>` has no body; do not swallow up to a later `</Item>`!
        if attrs.trim_end().ends_with('/') {
            continue;
        }
        let Some(val_end) = rest.find("</Item>") else { break };
        let val_str = rest[..val_end].trim();
        rest = &rest[val_end + 7..];

        // Ignore items belonging to a non-default GDAL metadata domain (e.g. domain="xml:ESRI").
        if let Some(dom) = find_xml_attr(attrs, "domain")
            && !dom.is_empty()
        {
            continue;
        }

        let Some(name) = find_xml_attr(attrs, "name").filter(|s| !s.is_empty()) else {
            continue;
        };

        let sample_idx = find_xml_attr(attrs, "sample").and_then(|s| s.parse::<usize>().ok());

        let is_scale = name.eq_ignore_ascii_case("SCALE");
        let is_offset = name.eq_ignore_ascii_case("OFFSET");
        if is_scale || is_offset {
            if let Ok(v) = val_str.parse::<f64>()
                && v.is_finite()
                && (!is_scale || v != 0.0)
            {
                match sample_idx {
                    Some(idx) if idx < scales.len() => {
                        if is_scale { scales[idx] = v; } else { offsets[idx] = v; }
                    }
                    None => {
                        if is_scale { scales.fill(v); } else { offsets.fill(v); }
                    }
                    _ => {}
                }
            }
            continue;
        }

        if name.len() > MAX_META_VALUE_BYTES
            || val_str.len() > MAX_META_VALUE_BYTES
            || stored_items >= MAX_META_ITEMS
        {
            continue;
        }
        if name.eq_ignore_ascii_case("DESCRIPTION") {
            match sample_idx {
                Some(idx) if idx < band_descriptions.len() => {
                    band_descriptions[idx] = val_str.to_string();
                }
                None => {
                    const MAX_BROADCAST_DESC_BYTES: usize = 256 * 1024;
                    let mut budget = MAX_BROADCAST_DESC_BYTES;
                    for d in band_descriptions.iter_mut() {
                        if d.is_empty() && budget >= val_str.len() {
                            *d = val_str.to_string();
                            budget -= val_str.len();
                        }
                    }
                    dataset_metadata.push((name.to_string(), val_str.to_string()));
                }
                _ => {}
            }
            stored_items += 1;
        } else if let Some(idx) = sample_idx {
            if idx < band_metadata.len() {
                band_metadata[idx].push((name.to_string(), val_str.to_string()));
                stored_items += 1;
            }
        } else {
            dataset_metadata.push((name.to_string(), val_str.to_string()));
            stored_items += 1;
        }
    }
}

#[cfg(test)]
fn parse_gdal_scale_offset(xml: &str, scales: &mut [f64], offsets: &mut [f64]) {
    let mut meta = vec![Vec::new(); scales.len()];
    let mut desc = vec![String::new(); scales.len()];
    let mut ds_meta = Vec::new();
    parse_gdal_metadata(xml, scales, offsets, &mut meta, &mut desc, &mut ds_meta);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gdal_metadata_handles_self_closing_items_and_non_default_domains() {
        let xml = r#"<GDALMetadata>
            <Item name="DESCRIPTION" sample="0"/>
            <Item name="SCALE" sample="0">0.0001</Item>
            <Item name="OFFSET" sample="0">-0.2</Item>
            <Item name="SCALE" sample="0" domain="xml:ESRI">999.0</Item>
            <Item name="SCALE" sample="1">0.0</Item>
        </GDALMetadata>"#;
        let mut scales = [1.0f64; 2];
        let mut offsets = [0.0f64; 2];
        parse_gdal_scale_offset(xml, &mut scales, &mut offsets);
        assert!((scales[0] - 0.0001).abs() < 1e-7);
        assert!((offsets[0] + 0.2).abs() < 1e-6);
        // Zero scale on band 1 must be ignored (keep default 1.0)
        assert_eq!(scales[1], 1.0);
    }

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
        assert!(matches!(err, TiffError::Corrupt("duplicate TIFF tag in IFD")), "got {err:?}");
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
            matches!(err, TiffError::Corrupt("unexpected TIFF field type for ASCII tag")),
            "expected Corrupt(unexpected TIFF field type for ASCII tag), got {err:?}"
        );
    }

    #[test]
    fn duplicate_lerc_parameters_rejected_and_oversized_gdal_metadata_name_skipped() {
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
        assert!(matches!(err, TiffError::Corrupt("duplicate TIFF tag in IFD")), "got {err:?}");

        let huge_name = "K".repeat(8192);
        let xml = format!(
            r#"<GDALMetadata><Item name="{huge_name}" sample="0">x</Item><Item name="ok" sample="0">y</Item></GDALMetadata>"#
        );
        let mut scales = [1.0f64];
        let mut offsets = [0.0f64];
        let mut meta = vec![Vec::new(); 1];
        let mut desc = vec![String::new(); 1];
        let mut ds_meta = Vec::new();
        parse_gdal_metadata(&xml, &mut scales, &mut offsets, &mut meta, &mut desc, &mut ds_meta);
        assert_eq!(meta[0], vec![("ok".to_string(), "y".to_string())]);
    }

    #[test]
    fn miniswhite_synthesizes_inverted_grayscale_palette() {
        // Minimal classic LE TIFF with Photometric=0 (MinIsWhite), 1-band uint8, 1 strip.
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        let entries: &[(u16, u16, u32, u32)] = &[
            (256, 4, 1, 4),   // ImageWidth = 4
            (257, 4, 1, 4),   // ImageLength = 4
            (258, 3, 1, 8),   // BitsPerSample = 8
            (259, 3, 1, 1),   // Compression = None
            (262, 3, 1, 0),   // Photometric = MinIsWhite
            (273, 4, 1, 200), // StripOffsets
            (277, 3, 1, 1),   // SamplesPerPixel = 1
            (278, 4, 1, 4),   // RowsPerStrip = 4
            (279, 4, 1, 16),  // StripByteCounts = 16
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
        let pal = cog.color_map.expect("MinIsWhite should synthesize inverted palette");
        assert_eq!(pal.len(), 256);
        assert_eq!(pal[0], [255, 255, 255, 255]);
        assert_eq!(pal[1], [254, 254, 254, 255]);
        assert_eq!(pal[255], [0, 0, 0, 255]);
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
                (256, 4, 1, 4),
                (257, 4, 1, 4),
                (258, 3, 1, 8),
                (259, 3, 1, code as u32),
                (262, 3, 1, 1),
                (273, 4, 1, 200),
                (277, 3, 1, 1),
                (278, 4, 1, 4),
                (279, 4, 1, 16),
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
    fn gtg_tiff_parses_sub_ifds_dataset_metadata_and_pixel_is_point() {
        // Build a synthetic classic LE TIFF with:
        // - IFD0 (coarse parent grid 4x4, PixelIsPoint, SubIFDs=[child_ifd], next_ifd=sibling_ifd)
        // - child_ifd (fine refinement patch 4x4, inherits dataset metadata + PixelIsPoint)
        // - sibling_ifd (separate region 4x4, PixelIsArea)
        let mut buf = vec![0u8; 8];
        buf[0..2].copy_from_slice(b"II");
        buf[2..4].copy_from_slice(&42u16.to_le_bytes());

        let push_bytes = |b: &mut Vec<u8>, data: &[u8]| -> u32 {
            let off = b.len() as u32;
            b.extend_from_slice(data);
            if b.len() % 2 == 1 {
                b.push(0);
            }
            off
        };
        let push_f64s = |b: &mut Vec<u8>, vals: &[f64]| -> u32 {
            let mut raw = Vec::with_capacity(vals.len() * 8);
            for &v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            push_bytes(b, &raw)
        };
        let push_u16s = |b: &mut Vec<u8>, vals: &[u16]| -> u32 {
            let mut raw = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            push_bytes(b, &raw)
        };

        let gdal_xml = concat!(
            "<GDALMetadata>",
            "<Item name=\"AREA_OR_POINT\">Point</Item>",
            "<Item name=\"TYPE\">HORIZONTAL_OFFSET</Item>",
            "<Item name=\"positive\">up</Item>",
            "<Item name=\"source_crs\">EPSG:4267</Item>",
            "<Item name=\"target_crs\">EPSG:4269</Item>",
            "<Item name=\"DESCRIPTION\" sample=\"0\">latitude_offset</Item>",
            "<Item name=\"UNIT\" sample=\"0\">arc-second</Item>",
            "<Item name=\"DESCRIPTION\" sample=\"1\">longitude_offset</Item>",
            "<Item name=\"UNIT\" sample=\"1\">arc-second</Item>",
            "</GDALMetadata>\0"
        );
        let xml_off = push_bytes(&mut buf, gdal_xml.as_bytes());
        // Classic TIFF stores <=4-byte tag arrays inline in the value_offset field.
        let bps_inline = u32::from_le_bytes([32, 0, 32, 0]);
        let sf_inline = u32::from_le_bytes([3, 0, 3, 0]);
        let ps0_off = push_f64s(&mut buf, &[1.0, 1.0, 0.0]);
        let tp0_off = push_f64s(&mut buf, &[0.0, 0.0, 0.0, -100.0, 40.0, 0.0]);
        // GeoKeys: 1 key: GTRasterTypeGeoKey (1025) = 2 (PixelIsPoint)
        let gk_point_off = push_u16s(&mut buf, &[1, 1, 0, 1, 1025, 0, 1, 2]);
        // GeoKeys: 1 key: GTRasterTypeGeoKey (1025) = 1 (PixelIsArea)
        let gk_area_off = push_u16s(&mut buf, &[1, 1, 0, 1, 1025, 0, 1, 1]);

        let ps_child_off = push_f64s(&mut buf, &[0.25, 0.25, 0.0]);
        let tp_child_off = push_f64s(&mut buf, &[0.0, 0.0, 0.0, -99.5, 39.5, 0.0]);
        let ps_sib_off = push_f64s(&mut buf, &[0.5, 0.5, 0.0]);
        let tp_sib_off = push_f64s(&mut buf, &[0.0, 0.0, 0.0, -160.0, 22.0, 0.0]);

        let tile_data_off = push_bytes(&mut buf, &[0u8; 4 * 4 * 2 * 4]);

        let write_ifd = |b: &mut Vec<u8>, entries: &[(u16, u16, u32, u32)], next_ifd: u32| -> u32 {
            let off = b.len() as u32;
            b.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            for &(t, ty, c, v) in entries {
                b.extend_from_slice(&t.to_le_bytes());
                b.extend_from_slice(&ty.to_le_bytes());
                b.extend_from_slice(&c.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&next_ifd.to_le_bytes());
            off
        };

        // Write child IFD first so we know its offset
        let child_off = write_ifd(
            &mut buf,
            &[
                (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4),
                (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 4),
                (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 2, bps_inline),
                (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
                (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 2),
                (TAG_TILE_WIDTH, TYPE_LONG, 1, 4),
                (TAG_TILE_LENGTH, TYPE_LONG, 1, 4),
                (TAG_TILE_OFFSETS, TYPE_LONG, 1, tile_data_off),
                (TAG_TILE_BYTE_COUNTS, TYPE_LONG, 1, 128),
                (TAG_SAMPLE_FORMAT, TYPE_SHORT, 2, sf_inline),
                (TAG_MODEL_PIXEL_SCALE, TYPE_DOUBLE, 3, ps_child_off),
                (TAG_MODEL_TIEPOINT, TYPE_DOUBLE, 6, tp_child_off),
            ],
            0,
        );

        let sibling_off = write_ifd(
            &mut buf,
            &[
                (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4),
                (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 4),
                (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 2, bps_inline),
                (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
                (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 2),
                (TAG_TILE_WIDTH, TYPE_LONG, 1, 4),
                (TAG_TILE_LENGTH, TYPE_LONG, 1, 4),
                (TAG_TILE_OFFSETS, TYPE_LONG, 1, tile_data_off),
                (TAG_TILE_BYTE_COUNTS, TYPE_LONG, 1, 128),
                (TAG_SAMPLE_FORMAT, TYPE_SHORT, 2, sf_inline),
                (TAG_MODEL_PIXEL_SCALE, TYPE_DOUBLE, 3, ps_sib_off),
                (TAG_MODEL_TIEPOINT, TYPE_DOUBLE, 6, tp_sib_off),
                (TAG_GEO_KEY_DIRECTORY, TYPE_SHORT, 8, gk_area_off),
            ],
            0,
        );

        let root_off = write_ifd(
            &mut buf,
            &[
                (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4),
                (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 4),
                (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 2, bps_inline),
                (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
                (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 2),
                (TAG_TILE_WIDTH, TYPE_LONG, 1, 4),
                (TAG_TILE_LENGTH, TYPE_LONG, 1, 4),
                (TAG_TILE_OFFSETS, TYPE_LONG, 1, tile_data_off),
                (TAG_TILE_BYTE_COUNTS, TYPE_LONG, 1, 128),
                (TAG_SUB_IFDS, TYPE_IFD, 1, child_off),
                (TAG_SAMPLE_FORMAT, TYPE_SHORT, 2, sf_inline),
                (TAG_MODEL_PIXEL_SCALE, TYPE_DOUBLE, 3, ps0_off),
                (TAG_MODEL_TIEPOINT, TYPE_DOUBLE, 6, tp0_off),
                (TAG_GEO_KEY_DIRECTORY, TYPE_SHORT, 8, gk_point_off),
                (TAG_GDAL_METADATA, TYPE_ASCII, gdal_xml.len() as u32, xml_off),
            ],
            sibling_off,
        );
        buf[4..8].copy_from_slice(&root_off.to_le_bytes());

        let gtg = parse_gtg_tiff(&buf).expect("parse_gtg_tiff");
        assert_eq!(gtg.subgrids.len(), 3);
        assert_eq!(gtg.cog_index.ifds.len(), 3);

        // Root IFD: index 0, has child 1, no parent, PixelIsPoint => node (0.5, 0.5) maps to (-100, 40)
        assert_eq!(gtg.subgrids[0].parent_index, None);
        assert_eq!(gtg.subgrids[0].children, vec![1]);
        assert_eq!(gtg.subgrids[0].band_descriptions, vec!["latitude_offset", "longitude_offset"]);
        assert!(gtg.subgrids[0].dataset_metadata.iter().any(|(k, v)| k == "TYPE" && v == "HORIZONTAL_OFFSET"));
        assert!(gtg.subgrids[0].dataset_metadata.iter().any(|(k, v)| k == "source_crs" && v == "EPSG:4267"));
        let (x0, y0) = gtg.cog_index.ifds[0].pixel_to_crs.forward(0.5, 0.5);
        assert!((x0 - (-100.0)).abs() < 1e-12 && (y0 - 40.0).abs() < 1e-12);

        // Child SubIFD: parent 0, inherits PixelIsPoint => node (0.5, 0.5) maps to (-99.5, 39.5)
        assert_eq!(gtg.subgrids[1].parent_index, Some(0));
        assert_eq!(gtg.subgrids[1].geo_keys.raster_type, Some(2));
        let (xc, yc) = gtg.cog_index.ifds[1].pixel_to_crs.forward(0.5, 0.5);
        assert!((xc - (-99.5)).abs() < 1e-12 && (yc - 39.5).abs() < 1e-12);

        // Sibling IFD: no parent, explicit PixelIsArea => corner (0, 0) maps to (-160, 22), node (0.5, 0.5) maps to (-159.75, 21.75)
        assert_eq!(gtg.subgrids[2].parent_index, None);
        assert_eq!(gtg.subgrids[2].geo_keys.raster_type, Some(1));
        let (xs, ys) = gtg.cog_index.ifds[2].pixel_to_crs.forward(0.0, 0.0);
        assert!((xs - (-160.0)).abs() < 1e-12 && (ys - 22.0).abs() < 1e-12);

        // Sparse parse with incremental NeedRange fetches
        let mut chunks = vec![(0u64, buf[..16].to_vec())];
        let gtg_sparse = loop {
            match parse_gtg_tiff_sparse(&chunks) {
                Ok(g) => break g,
                Err(TiffError::NeedRange { offset, end }) => {
                    let s = offset as usize;
                    let e = (end as usize).min(buf.len());
                    chunks.push((offset, buf[s..e].to_vec()));
                }
                Err(e) => panic!("unexpected sparse error: {e:?}"),
            }
        };
        assert_eq!(gtg_sparse.subgrids.len(), 3);
    }
}
