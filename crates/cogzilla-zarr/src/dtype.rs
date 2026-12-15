use crate::{CodecSpec, SampleType, ZarrError};

/// Byte order of the stored samples. Zarr v3 carries this in the `bytes` codec rather than the
/// dtype, so it is kept beside [`SampleType`] instead of inside it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endianness {
    Little,
    Big,
}

/// String coordinate dtype (used by non-spatial label axes such as forecast members or scenarios).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StringDtype {
    /// NumPy fixed-length byte/ASCII string (`|S<N>`).
    FixedBytes(usize),
    /// NumPy fixed-length UCS-4/UTF-32 string (`<U<N>`, `>U<N>`).
    FixedUtf32 { len: usize, endianness: Endianness },
    /// Variable-length UTF-8 string (`|O` + numcodecs `vlen-utf8`, or Zarr v3 `string`).
    VlenUtf8,
}

impl StringDtype {
    pub fn label(&self) -> String {
        match self {
            StringDtype::FixedBytes(n) => format!("|S{n}"),
            StringDtype::FixedUtf32 { len, endianness } => {
                let prefix = match endianness {
                    Endianness::Little => '<',
                    Endianness::Big => '>',
                };
                format!("{prefix}U{len}")
            }
            StringDtype::VlenUtf8 => "string".to_string(),
        }
    }
}

/// Parse a Zarr v2 dtype string such as `"<f4"`, `">i2"` or `"|u1"`.
pub fn parse_v2_dtype(s: &str) -> Result<(SampleType, Endianness), ZarrError> {
    let mut chars = s.chars();
    let (endian, rest) = match chars.next() {
        Some('<') => (Endianness::Little, chars.as_str()),
        Some('>') => (Endianness::Big, chars.as_str()),
        // `|` means "not applicable" (single-byte types); anything else is an implicit
        // native-order spelling, and every store we care about is little-endian.
        Some('|') | Some('=') => (Endianness::Little, chars.as_str()),
        _ => (Endianness::Little, s),
    };
    let dt = parse_v2_dtype_code(rest, s)?;
    Ok((dt, endian))
}

fn parse_v2_dtype_code(rest: &str, original: &str) -> Result<SampleType, ZarrError> {
    match rest {
        "b1" => Ok(SampleType::Bool),
        "i1" => Ok(SampleType::Int8),
        "i2" => Ok(SampleType::Int16),
        "i4" => Ok(SampleType::Int32),
        "i8" => Ok(SampleType::Int64),
        "u1" => Ok(SampleType::Uint8),
        "u2" => Ok(SampleType::Uint16),
        "u4" => Ok(SampleType::Uint32),
        "u8" => Ok(SampleType::Uint64),
        "f2" => Ok(SampleType::Float16),
        "f4" => Ok(SampleType::Float32),
        "f8" => Ok(SampleType::Float64),
        "c8" => Ok(SampleType::CFloat32),
        "c16" => Ok(SampleType::CFloat64),
        _ => Err(ZarrError::UnsupportedSampleType(original.to_string())),
    }
}

/// Parse either a Zarr v3 dtype name (`"float64"`, `"int16"`) or a NumPy/Zarr v2 typestr
/// (`"<f8"`, `">i2"`, `"|u1"`, `"f4"`), returning the [`SampleType`] and any explicit byte order.
pub fn parse_codec_dtype(s: &str) -> Result<(SampleType, Option<Endianness>), ZarrError> {
    if let Some(dt) = SampleType::from_numpy_name(s) {
        return Ok((dt, None));
    }
    let mut chars = s.chars();
    let (endian, rest) = match chars.next() {
        Some('<') => (Some(Endianness::Little), chars.as_str()),
        Some('>') => (Some(Endianness::Big), chars.as_str()),
        Some('|') | Some('=') => (None, chars.as_str()),
        _ => (None, s),
    };
    let dt = parse_v2_dtype_code(rest, s)?;
    Ok((dt, endian))
}

pub(super) fn parse_v2_string_dtype(
    s: &str,
    codecs: &[CodecSpec],
) -> Result<Option<StringDtype>, ZarrError> {
    let mut chars = s.chars();
    let (endian, rest) = match chars.next() {
        Some('<') => (Endianness::Little, chars.as_str()),
        Some('>') => (Endianness::Big, chars.as_str()),
        Some('|') | Some('=') => (Endianness::Little, chars.as_str()),
        _ => (Endianness::Little, s),
    };
    if let Some(len_str) = rest.strip_prefix('S') {
        let n = len_str
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| ZarrError::UnsupportedSampleType(s.to_string()))?;
        return Ok(Some(StringDtype::FixedBytes(n)));
    }
    if let Some(len_str) = rest.strip_prefix('U') {
        let len = len_str
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| ZarrError::UnsupportedSampleType(s.to_string()))?;
        return Ok(Some(StringDtype::FixedUtf32 {
            len,
            endianness: endian,
        }));
    }
    if rest == "O" {
        let has_vlen_utf8 = codecs.iter().any(|c| c.name == "vlen-utf8");
        if has_vlen_utf8 {
            return Ok(Some(StringDtype::VlenUtf8));
        }
        return Err(ZarrError::UnsupportedSampleType(s.to_string()));
    }
    Ok(None)
}

/// Parse a Zarr v3 `data_type` name such as `"float32"`.
pub fn parse_v3_dtype(s: &str) -> Result<SampleType, ZarrError> {
    SampleType::from_numpy_name(s).ok_or_else(|| ZarrError::UnsupportedSampleType(s.to_string()))
}
