//! Pure-Rust, zero-unsafe SafeTensors (64-byte aligned) and POSIX UStar/PAX `.tar` framing.
//!
//! Designed for zero-copy `mmap` / SIMD ML tensor loading and streaming WebDataset `.tar`
//! output from `cogzilla-ml` (`chip` / `pipe` / `stitch`) without external tar or safetensors
//! dependencies.

use std::collections::BTreeMap;
use std::io::Write;

use cogzilla_tiler::SampleType;
use serde_json::{Map, Value};
use thiserror::Error;

/// Maximum octal file size representable in a standard UStar 12-byte size field (`8 GiB - 1`).
pub const USTAR_MAX_SIZE: u64 = 0o777_7777_7777;

/// Maximum ASCII path length representable directly in a standard UStar 100-byte name field
/// (leaving room for a trailing NUL byte).
pub const USTAR_MAX_NAME_LEN: usize = 99;

/// Error returned by SafeTensors or UStar/PAX tar encoding/decoding.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TensorError {
    #[error("invalid tensor specification: {0}")]
    InvalidSpec(String),
    #[error("invalid SafeTensors payload: {0}")]
    InvalidSafeTensors(String),
    #[error("invalid tar archive: {0}")]
    InvalidTar(String),
    #[error("unsupported SampleType for SafeTensors: {0:?}")]
    UnsupportedSampleType(SampleType),
}

/// Native SafeTensors element data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SafeTensorDtype {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    F32,
    F64,
}

impl SafeTensorDtype {
    /// Canonical SafeTensors JSON `dtype` string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::U16 => "U16",
            Self::I16 => "I16",
            Self::U32 => "U32",
            Self::I32 => "I32",
            Self::U64 => "U64",
            Self::I64 => "I64",
            Self::F16 => "F16",
            Self::F32 => "F32",
            Self::F64 => "F64",
        }
    }

    /// Parse a SafeTensors JSON `dtype` string.
    pub fn from_str_code(s: &str) -> Option<Self> {
        match s {
            "BOOL" => Some(Self::Bool),
            "U8" => Some(Self::U8),
            "I8" => Some(Self::I8),
            "U16" => Some(Self::U16),
            "I16" => Some(Self::I16),
            "U32" => Some(Self::U32),
            "I32" => Some(Self::I32),
            "U64" => Some(Self::U64),
            "I64" => Some(Self::I64),
            "F16" => Some(Self::F16),
            "F32" => Some(Self::F32),
            "F64" => Some(Self::F64),
            _ => None,
        }
    }

    /// Byte width of a single element.
    pub const fn byte_width(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 | Self::F16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    /// Convert to [`SampleType`].
    pub const fn to_sample_type(self) -> SampleType {
        match self {
            Self::Bool => SampleType::Bool,
            Self::U8 => SampleType::Uint8,
            Self::I8 => SampleType::Int8,
            Self::U16 => SampleType::Uint16,
            Self::I16 => SampleType::Int16,
            Self::U32 => SampleType::Uint32,
            Self::I32 => SampleType::Int32,
            Self::U64 => SampleType::Uint64,
            Self::I64 => SampleType::Int64,
            Self::F16 => SampleType::Float16,
            Self::F32 => SampleType::Float32,
            Self::F64 => SampleType::Float64,
        }
    }
}

impl TryFrom<SampleType> for SafeTensorDtype {
    type Error = TensorError;

    fn try_from(st: SampleType) -> Result<Self, Self::Error> {
        match st {
            SampleType::Bool => Ok(Self::Bool),
            SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint8 => Ok(Self::U8),
            SampleType::Int8 => Ok(Self::I8),
            SampleType::Uint12 | SampleType::Uint16 => Ok(Self::U16),
            SampleType::Int16 => Ok(Self::I16),
            SampleType::Uint32 => Ok(Self::U32),
            SampleType::Int32 => Ok(Self::I32),
            SampleType::Uint64 => Ok(Self::U64),
            SampleType::Int64 => Ok(Self::I64),
            SampleType::Float16 => Ok(Self::F16),
            SampleType::Float32 => Ok(Self::F32),
            SampleType::Float64 => Ok(Self::F64),
            other => Err(TensorError::UnsupportedSampleType(other)),
        }
    }
}

/// Borrowed tensor entry for [`encode_safetensors`].
#[derive(Debug, Clone, Copy)]
pub struct TensorEntry<'a> {
    pub name: &'a str,
    pub dtype: SafeTensorDtype,
    pub shape: &'a [usize],
    /// Contiguous little-endian raw bytes matching `shape.iter().product() * dtype.byte_width()`.
    pub data: &'a [u8],
}

/// Zero-copy decoded tensor view returned inside [`DecodedSafeTensors`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedTensor<'a> {
    pub dtype: SafeTensorDtype,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

/// Decoded SafeTensors archive with borrowed tensor payloads.
#[derive(Debug, Clone)]
pub struct DecodedSafeTensors<'a> {
    pub header_len: usize,
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, (SafeTensorDtype, Vec<usize>, &'a [u8])>,
}

/// Encode one or more contiguous little-endian tensors into the SafeTensors wire format:
///
/// `[u64_le header_len][UTF-8 JSON header padded with 0x20][contiguous tensor payloads...]`
///
/// Pads the JSON header with trailing ASCII spaces (`0x20`) so that `(8 + header_len) % 64 == 0`.
/// Because `64 - 8 = 56` is divisible by 8, this satisfies both SafeTensors' `header_len % 8 == 0`
/// invariant and 64-byte SIMD/`mmap` alignment for the first tensor payload start offset.
pub fn encode_safetensors(
    tensors: &[TensorEntry<'_>],
    metadata: &BTreeMap<String, String>,
) -> Result<Vec<u8>, TensorError> {
    let mut header = Map::new();
    if !metadata.is_empty() {
        let mut meta_obj = Map::with_capacity(metadata.len());
        for (k, v) in metadata {
            meta_obj.insert(k.clone(), Value::String(v.clone()));
        }
        header.insert("__metadata__".to_string(), Value::Object(meta_obj));
    }

    let mut offset = 0usize;
    for entry in tensors {
        if entry.name.is_empty() || entry.name == "__metadata__" {
            return Err(TensorError::InvalidSpec(format!(
                "invalid tensor name {:?}",
                entry.name
            )));
        }
        if header.contains_key(entry.name) {
            return Err(TensorError::InvalidSpec(format!(
                "duplicate tensor name {:?}",
                entry.name
            )));
        }
        let mut elems = 1usize;
        for &dim in entry.shape {
            elems = elems.checked_mul(dim).ok_or_else(|| {
                TensorError::InvalidSpec(format!("shape overflow for tensor {:?}", entry.name))
            })?;
        }
        let expected_bytes = elems
            .checked_mul(entry.dtype.byte_width())
            .ok_or_else(|| {
                TensorError::InvalidSpec(format!("byte length overflow for tensor {:?}", entry.name))
            })?;
        if entry.data.len() != expected_bytes {
            return Err(TensorError::InvalidSpec(format!(
                "tensor {:?} byte length {} != expected {} for shape {:?} dtype {}",
                entry.name,
                entry.data.len(),
                expected_bytes,
                entry.shape,
                entry.dtype.as_str()
            )));
        }
        let end = offset.checked_add(expected_bytes).ok_or_else(|| {
            TensorError::InvalidSpec("total SafeTensors payload size overflow".into())
        })?;

        let mut desc = Map::with_capacity(3);
        desc.insert(
            "dtype".to_string(),
            Value::String(entry.dtype.as_str().to_string()),
        );
        desc.insert(
            "shape".to_string(),
            Value::Array(entry.shape.iter().map(|&d| Value::from(d as u64)).collect()),
        );
        desc.insert(
            "data_offsets".to_string(),
            Value::Array(vec![Value::from(offset as u64), Value::from(end as u64)]),
        );
        header.insert(entry.name.to_string(), Value::Object(desc));
        offset = end;
    }

    let mut header_bytes = serde_json::to_vec(&Value::Object(header))
        .map_err(|e| TensorError::InvalidSpec(format!("JSON serialize error: {e}")))?;

    // Align payload start (8 + header_len) to a 64-byte boundary using 0x20 (' ') padding.
    let pad = (64 - ((8 + header_bytes.len()) % 64)) % 64;
    header_bytes.resize(header_bytes.len() + pad, b' ');
    debug_assert_eq!((8 + header_bytes.len()) % 64, 0);
    debug_assert_eq!(header_bytes.len() % 8, 0);

    let total_len = 8usize
        .checked_add(header_bytes.len())
        .and_then(|n| n.checked_add(offset))
        .ok_or_else(|| TensorError::InvalidSpec("SafeTensors output size overflow".into()))?;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for entry in tensors {
        out.extend_from_slice(entry.data);
    }
    Ok(out)
}

/// Decode a SafeTensors buffer into zero-copy tensor byte views and string metadata.
pub fn decode_safetensors(bytes: &[u8]) -> Result<DecodedSafeTensors<'_>, TensorError> {
    let Some((&header_len_bytes, _)) = bytes.split_first_chunk::<8>() else {
        return Err(TensorError::InvalidSafeTensors(
            "buffer shorter than 8-byte header length".into(),
        ));
    };
    let header_len_u64 = u64::from_le_bytes(header_len_bytes);
    let header_len = usize::try_from(header_len_u64)
        .map_err(|_| TensorError::InvalidSafeTensors("header length exceeds usize".into()))?;
    let payload_start = 8usize
        .checked_add(header_len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| {
            TensorError::InvalidSafeTensors(format!(
                "header length {header_len} exceeds buffer size {}",
                bytes.len()
            ))
        })?;
    let header_val: Value = serde_json::from_slice(&bytes[8..payload_start]).map_err(|e| {
        TensorError::InvalidSafeTensors(format!("invalid UTF-8 JSON header: {e}"))
    })?;
    let obj = header_val.as_object().ok_or_else(|| {
        TensorError::InvalidSafeTensors("SafeTensors header must be a JSON object".into())
    })?;

    let payload = &bytes[payload_start..];
    let mut metadata = BTreeMap::new();
    let mut tensors = BTreeMap::new();

    let mut spans = Vec::with_capacity(obj.len());
    let index = |v: &Value| usize::try_from(v.as_u64()?).ok();
    for (key, val) in obj {
        if key == "__metadata__" {
            if let Some(m) = val.as_object() {
                for (mk, mv) in m {
                    if let Some(s) = mv.as_str() {
                        metadata.insert(mk.clone(), s.to_string());
                    }
                }
            }
            continue;
        }
        let desc = val.as_object().ok_or_else(|| {
            TensorError::InvalidSafeTensors(format!("tensor {key:?} entry must be an object"))
        })?;
        let dtype_str = desc
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| TensorError::InvalidSafeTensors(format!("tensor {key:?} missing dtype")))?;
        let dtype = SafeTensorDtype::from_str_code(dtype_str).ok_or_else(|| {
            TensorError::InvalidSafeTensors(format!("unknown SafeTensors dtype {dtype_str:?}"))
        })?;
        let shape_arr = desc
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| TensorError::InvalidSafeTensors(format!("tensor {key:?} missing shape")))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut elems = 1usize;
        for d in shape_arr {
            let dim = index(d).ok_or_else(|| {
                TensorError::InvalidSafeTensors(format!("invalid shape dim in tensor {key:?}"))
            })?;
            elems = elems.checked_mul(dim).ok_or_else(|| {
                TensorError::InvalidSafeTensors(format!("shape overflow in tensor {key:?}"))
            })?;
            shape.push(dim);
        }
        let offsets = desc
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .ok_or_else(|| {
                TensorError::InvalidSafeTensors(format!("tensor {key:?} missing data_offsets"))
            })?;
        let start = index(&offsets[0]).ok_or_else(|| {
            TensorError::InvalidSafeTensors(format!("invalid start offset for {key:?}"))
        })?;
        let end = index(&offsets[1]).ok_or_else(|| {
            TensorError::InvalidSafeTensors(format!("invalid end offset for {key:?}"))
        })?;
        if start > end || end > payload.len() {
            return Err(TensorError::InvalidSafeTensors(format!(
                "tensor {key:?} data_offsets [{start}, {end}] out of payload bounds {}",
                payload.len()
            )));
        }
        let expected_bytes = elems.checked_mul(dtype.byte_width()).ok_or_else(|| {
            TensorError::InvalidSafeTensors(format!("byte length overflow for {key:?}"))
        })?;
        if end - start != expected_bytes {
            return Err(TensorError::InvalidSafeTensors(format!(
                "tensor {key:?} span {} != expected {}",
                end - start,
                expected_bytes
            )));
        }
        spans.push((start, end));
        tensors.insert(key.clone(), (dtype, shape, &payload[start..end]));
    }

    spans.sort_unstable();
    let mut cursor = 0;
    for (start, end) in spans {
        if start != cursor {
            return Err(TensorError::InvalidSafeTensors(format!(
                "expected contiguous payload at {cursor}, found tensor at {start}"
            )));
        }
        cursor = end;
    }
    if cursor != payload.len() {
        return Err(TensorError::InvalidSafeTensors("unclaimed trailing payload".into()));
    }

    Ok(DecodedSafeTensors {
        header_len,
        metadata,
        tensors,
    })
}

/// Convert a slice of `f32` values into contiguous little-endian bytes.
pub fn f32_slice_to_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Convert a slice of `i32` values into contiguous little-endian bytes.
pub fn i32_slice_to_le_bytes(values: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Convert a slice of `u32` values into contiguous little-endian bytes.
pub fn u32_slice_to_le_bytes(values: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Streaming POSIX.1-1988 UStar `.tar` writer with automatic PAX extended header (`typeflag = 'x'`)
/// fallback for paths exceeding 99 ASCII bytes (or non-ASCII UTF-8) and entries exceeding 8 GiB.
///
/// The mandatory 1024-byte zero EOF trailer is emitted **only** when [`TarWriter::finish`] is
/// called cleanly (never on `Drop`), so aborted/errored streams remain unambiguously truncated.
pub struct TarWriter<W: Write> {
    inner: W,
    entries_written: u64,
}

impl<W: Write> std::fmt::Debug for TarWriter<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TarWriter")
            .field("entries_written", &self.entries_written)
            .finish_non_exhaustive()
    }
}

impl<W: Write> TarWriter<W> {
    pub fn new(inner: W) -> Self {
        Self {
            inner,
            entries_written: 0,
        }
    }

    /// Number of regular file entries written so far.
    pub fn entries_written(&self) -> u64 {
        self.entries_written
    }

    /// Write a regular file entry with `name` and `data`, emitting a PAX `'x'` extended header
    /// automatically when `name` exceeds 99 ASCII bytes (or contains non-ASCII UTF-8) or when
    /// `data.len()` exceeds the 8 GiB UStar octal cap.
    pub fn write_entry(&mut self, name: &str, data: &[u8]) -> std::io::Result<()> {
        let size = data.len() as u64;
        let need_pax_path = name.len() > USTAR_MAX_NAME_LEN || !name.is_ascii();
        let need_pax_size = size > USTAR_MAX_SIZE;

        if need_pax_path || need_pax_size {
            let mut pax_payload = Vec::new();
            if need_pax_path {
                append_pax_record(&mut pax_payload, "path", name);
            }
            if need_pax_size {
                append_pax_record(&mut pax_payload, "size", &size.to_string());
            }
            let pax_name = format!("PaxHeaders.0/entry-{}", self.entries_written);
            let pax_hdr = build_ustar_header(&pax_name, pax_payload.len() as u64, b'x');
            self.inner.write_all(&pax_hdr)?;
            self.write_padded(&pax_payload)?;
        }

        let ustar_name = if need_pax_path {
            truncate_ascii_ustar_name(name, self.entries_written)
        } else {
            name.to_string()
        };
        let ustar_size = if need_pax_size { 0 } else { size };
        let hdr = build_ustar_header(&ustar_name, ustar_size, b'0');
        self.inner.write_all(&hdr)?;
        self.write_padded(data)?;
        self.entries_written += 1;
        Ok(())
    }

    /// Flush the stream and write the mandatory 1024-byte zero EOF trailer.
    pub fn finish(mut self) -> std::io::Result<W> {
        let eof = [0u8; 1024];
        self.inner.write_all(&eof)?;
        self.inner.flush()?;
        Ok(self.inner)
    }

    /// Access the underlying writer (e.g. to flush mid-stream for `pipe`).
    pub fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }

    fn write_padded(&mut self, data: &[u8]) -> std::io::Result<()> {
        self.inner.write_all(data)?;
        let rem = data.len() % 512;
        if rem != 0 {
            let pad = [0u8; 512];
            self.inner.write_all(&pad[..512 - rem])?;
        }
        Ok(())
    }
}

/// Format a PAX extended header record `"<len> <key>=<value>\n"` where `<len>` includes its own
/// ASCII digit length.
pub fn append_pax_record(out: &mut Vec<u8>, key: &str, value: &str) {
    // body = " <key>=<value>\n"
    let body_len = 1 + key.len() + 1 + value.len() + 1;
    let mut digits = 1usize;
    loop {
        let total = digits + body_len;
        let actual_digits = total.to_string().len();
        if actual_digits == digits {
            out.extend_from_slice(total.to_string().as_bytes());
            out.push(b' ');
            out.extend_from_slice(key.as_bytes());
            out.push(b'=');
            out.extend_from_slice(value.as_bytes());
            out.push(b'\n');
            break;
        }
        digits = actual_digits;
    }
}

fn truncate_ascii_ustar_name(name: &str, idx: u64) -> String {
    let mut s: String = name
        .chars()
        .filter(|c| c.is_ascii() && *c != '\0')
        .take(80)
        .collect();
    if s.is_empty() {
        s = format!("entry-{idx}");
    }
    s
}

fn build_ustar_header(name: &str, size: u64, typeflag: u8) -> [u8; 512] {
    let mut hdr = [0u8; 512];
    let name_bytes = name.as_bytes();
    let copy_len = name_bytes.len().min(USTAR_MAX_NAME_LEN);
    hdr[..copy_len].copy_from_slice(&name_bytes[..copy_len]);

    // mode: 0000644\0
    hdr[100..108].copy_from_slice(b"0000644\0");
    // uid: 0000000\0
    hdr[108..116].copy_from_slice(b"0000000\0");
    // gid: 0000000\0
    hdr[116..124].copy_from_slice(b"0000000\0");
    // size: 11 octal digits + NUL
    let size_oct = format!("{:011o}\0", size.min(USTAR_MAX_SIZE));
    hdr[124..136].copy_from_slice(size_oct.as_bytes());
    // mtime: 00000000000\0 (deterministic zero mtime)
    hdr[136..148].copy_from_slice(b"00000000000\0");
    // chksum field initialized to spaces for checksum computation
    hdr[148..156].fill(b' ');
    // typeflag
    hdr[156] = typeflag;
    // magic "ustar\0" + version "00"
    hdr[257..263].copy_from_slice(b"ustar\0");
    hdr[263..265].copy_from_slice(b"00");

    let chksum: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
    let chksum_str = format!("{chksum:06o}\0 ");
    hdr[148..156].copy_from_slice(chksum_str.as_bytes());
    hdr
}

/// Parse a UStar/PAX `.tar` byte buffer into `(path, payload)` entries.
pub fn parse_tar_entries(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>, TensorError> {
    let mut pos = 0usize;
    let mut out = Vec::new();
    let mut pax_path: Option<String> = None;
    let mut pax_size: Option<u64> = None;

    while pos + 512 <= bytes.len() {
        let hdr = &bytes[pos..pos + 512];
        pos += 512;

        if hdr.iter().all(|&b| b == 0) {
            break;
        }

        // Validate UStar checksum.
        let stored_chk_str = std::str::from_utf8(&hdr[148..156])
            .map_err(|_| TensorError::InvalidTar("non-UTF-8 tar checksum".into()))?
            .trim_matches(|c: char| c == '\0' || c == ' ');
        let stored_chk = u32::from_str_radix(stored_chk_str, 8)
            .map_err(|_| TensorError::InvalidTar(format!("invalid octal checksum {stored_chk_str:?}")))?;
        let computed_chk: u32 = hdr
            .iter()
            .enumerate()
            .map(|(i, &b)| if (148..156).contains(&i) { u32::from(b' ') } else { u32::from(b) })
            .sum();
        if stored_chk != computed_chk {
            return Err(TensorError::InvalidTar(format!(
                "tar header checksum mismatch: stored {stored_chk} != computed {computed_chk}"
            )));
        }

        let size_str = std::str::from_utf8(&hdr[124..136])
            .map_err(|_| TensorError::InvalidTar("non-UTF-8 tar size".into()))?
            .trim_matches(|c: char| c == '\0' || c == ' ');
        let hdr_size = if size_str.is_empty() {
            0
        } else {
            u64::from_str_radix(size_str, 8)
                .map_err(|_| TensorError::InvalidTar(format!("invalid octal size {size_str:?}")))?
        };
        let typeflag = hdr[156];

        let size = if typeflag == b'x' {
            hdr_size
        } else {
            pax_size.take().unwrap_or(hdr_size)
        };
        let size_usize = usize::try_from(size)
            .map_err(|_| TensorError::InvalidTar("tar entry size overflows usize".into()))?;
        let data_end = pos
            .checked_add(size_usize)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| TensorError::InvalidTar("truncated tar entry payload".into()))?;
        let payload = &bytes[pos..data_end];
        let padded = size_usize.div_ceil(512) * 512;
        pos = pos
            .checked_add(padded)
            .filter(|&p| p <= bytes.len())
            .ok_or_else(|| TensorError::InvalidTar("truncated tar entry padding".into()))?;

        if typeflag == b'x' {
            parse_pax_records(payload, &mut pax_path, &mut pax_size)?;
            continue;
        }

        let name = if let Some(p) = pax_path.take() {
            p
        } else {
            let name_end = hdr[..100].iter().position(|&b| b == 0).unwrap_or(100);
            let base = std::str::from_utf8(&hdr[..name_end])
                .map_err(|_| TensorError::InvalidTar("non-UTF-8 tar name".into()))?;
            let prefix_end = hdr[345..500].iter().position(|&b| b == 0).unwrap_or(155);
            let prefix = std::str::from_utf8(&hdr[345..345 + prefix_end])
                .map_err(|_| TensorError::InvalidTar("non-UTF-8 tar prefix".into()))?;
            if prefix.is_empty() {
                base.to_string()
            } else {
                format!("{prefix}/{base}")
            }
        };

        if typeflag == b'0' || typeflag == 0 {
            out.push((name, payload.to_vec()));
        }
    }

    Ok(out)
}

fn parse_pax_records(
    payload: &[u8],
    pax_path: &mut Option<String>,
    pax_size: &mut Option<u64>,
) -> Result<(), TensorError> {
    let mut pos = 0usize;
    while pos < payload.len() {
        let rest = &payload[pos..];
        let Some(sp) = rest.iter().position(|&b| b == b' ') else {
            return Err(TensorError::InvalidTar("malformed PAX record (no space)".into()));
        };
        let len_str = std::str::from_utf8(&rest[..sp])
            .map_err(|_| TensorError::InvalidTar("non-UTF-8 PAX record length".into()))?;
        let rec_len: usize = len_str
            .parse()
            .map_err(|_| TensorError::InvalidTar(format!("invalid PAX length {len_str:?}")))?;
        if rec_len < sp + 2 || pos + rec_len > payload.len() {
            return Err(TensorError::InvalidTar("PAX record length out of bounds".into()));
        }
        let kv = &payload[pos + sp + 1..pos + rec_len];
        let kv = kv.strip_suffix(b"\n").unwrap_or(kv);
        let kv_str = std::str::from_utf8(kv)
            .map_err(|_| TensorError::InvalidTar("non-UTF-8 PAX key=value".into()))?;
        if let Some((k, v)) = kv_str.split_once('=') {
            match k {
                "path" => *pax_path = Some(v.to_string()),
                "size" => {
                    *pax_size = Some(v.parse().map_err(|_| {
                        TensorError::InvalidTar(format!("invalid PAX size {v:?}"))
                    })?);
                }
                _ => {}
            }
        }
        pos += rec_len;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safetensors_64_byte_alignment_and_roundtrip() {
        let f32_vals = [1.5f32, -2.25, 3.0, 4.5, 5.0, 6.0];
        let mask_vals = [1u8, 1, 0, 1, 1, 1];
        let label_vals = [0i32, 1, 2, 1, 0, 2];

        for meta_len in 0..80 {
            let mut meta = BTreeMap::new();
            if meta_len > 0 {
                meta.insert("crs".into(), "EPSG:32610".into());
                meta.insert("pad_probe".into(), "x".repeat(meta_len));
            }
            let f32_bytes = f32_slice_to_le_bytes(&f32_vals);
            let label_bytes = i32_slice_to_le_bytes(&label_vals);
            let encoded = encode_safetensors(
                &[
                    TensorEntry {
                        name: "data",
                        dtype: SafeTensorDtype::F32,
                        shape: &[1, 2, 3],
                        data: &f32_bytes,
                    },
                    TensorEntry {
                        name: "valid_mask",
                        dtype: SafeTensorDtype::U8,
                        shape: &[2, 3],
                        data: &mask_vals,
                    },
                    TensorEntry {
                        name: "label",
                        dtype: SafeTensorDtype::I32,
                        shape: &[2, 3],
                        data: &label_bytes,
                    },
                ],
                &meta,
            )
            .unwrap();

            let hdr_len = u64::from_le_bytes(encoded[0..8].try_into().unwrap()) as usize;
            assert_eq!((8 + hdr_len) % 64, 0, "payload start must be 64-byte aligned");
            assert_eq!(hdr_len % 8, 0, "header_len must be 8-byte aligned");

            let decoded = decode_safetensors(&encoded).unwrap();
            assert_eq!(decoded.header_len, hdr_len);
            assert_eq!(decoded.metadata, meta);
            let (dt, shp, bytes) = &decoded.tensors["data"];
            assert_eq!(*dt, SafeTensorDtype::F32);
            assert_eq!(*shp, vec![1, 2, 3]);
            assert_eq!(*bytes, f32_bytes.as_slice());
            assert_eq!(decoded.tensors["valid_mask"].2, &mask_vals);
            assert_eq!(decoded.tensors["label"].2, label_bytes.as_slice());
        }
    }

    #[test]
    fn safetensors_supports_all_native_sample_types() {
        let cases = [
            (SampleType::Bool, SafeTensorDtype::Bool, 1usize),
            (SampleType::Uint8, SafeTensorDtype::U8, 1),
            (SampleType::Int8, SafeTensorDtype::I8, 1),
            (SampleType::Uint16, SafeTensorDtype::U16, 2),
            (SampleType::Int16, SafeTensorDtype::I16, 2),
            (SampleType::Uint32, SafeTensorDtype::U32, 4),
            (SampleType::Int32, SafeTensorDtype::I32, 4),
            (SampleType::Uint64, SafeTensorDtype::U64, 8),
            (SampleType::Int64, SafeTensorDtype::I64, 8),
            (SampleType::Float16, SafeTensorDtype::F16, 2),
            (SampleType::Float32, SafeTensorDtype::F32, 4),
            (SampleType::Float64, SafeTensorDtype::F64, 8),
        ];
        for (st, expected_dt, width) in cases {
            let dt = SafeTensorDtype::try_from(st).unwrap();
            assert_eq!(dt, expected_dt);
            assert_eq!(dt.byte_width(), width);
            let data = vec![0xABu8; width * 4];
            let encoded = encode_safetensors(
                &[TensorEntry {
                    name: "x",
                    dtype: dt,
                    shape: &[2, 2],
                    data: &data,
                }],
                &BTreeMap::new(),
            )
            .unwrap();
            let decoded = decode_safetensors(&encoded).unwrap();
            assert_eq!(decoded.tensors["x"].0, expected_dt);
            assert_eq!(decoded.tensors["x"].2, data.as_slice());
        }
    }

    #[test]
    fn tar_ustar_and_pax_long_path_roundtrip() {
        let long_path = format!(
            "dataset/sentinel2_l2a/utm32610/{}/patch_000001.image.safetensors",
            "deep_nested_directory_segment_".repeat(4)
        );
        assert!(long_path.len() > USTAR_MAX_NAME_LEN);

        let mut buf = Vec::new();
        let mut tw = TarWriter::new(&mut buf);
        tw.write_entry("short.json", br#"{"ok":true}"#).unwrap();
        tw.write_entry(&long_path, b"payload-bytes-12345").unwrap();
        tw.finish().unwrap();

        // Mandatory 1024-byte zero EOF trailer
        assert!(buf.len() >= 1024);
        assert!(buf[buf.len() - 1024..].iter().all(|&b| b == 0));

        let entries = parse_tar_entries(&buf).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].0, "short.json");
        assert_eq!(entries[0].1, br#"{"ok":true}"#);
        assert_eq!(entries[1].0, long_path);
        assert_eq!(entries[1].1, b"payload-bytes-12345");
    }

    #[test]
    fn safetensors_spans_must_partition_the_payload_in_offset_order() {
        let decode = |spans: &[(usize, usize)]| {
            let header: BTreeMap<_, _> = spans
                .iter()
                .enumerate()
                .map(|(i, &(a, b))| {
                    (i.to_string(), serde_json::json!({"dtype":"U8","shape":[b-a],"data_offsets":[a,b]}))
                })
                .collect();
            let header = serde_json::to_vec(&header).unwrap();
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.extend([7, 9]);
            decode_safetensors(&bytes).is_ok()
        };
        assert!(!decode(&[(1, 2)])); // leading hole
        assert!(!decode(&[(0, 1)])); // trailing byte
        assert!(!decode(&[(0, 2), (1, 2)])); // overlap
        assert!(decode(&[(1, 2), (0, 1), (1, 1)]));
    }

    #[test]
    fn decode_safetensors_and_parse_tar_reject_malformed_inputs() {
        // Truncated SafeTensors (< 8 bytes)
        assert!(decode_safetensors(&[0u8; 4]).is_err());

        // SafeTensors header length exceeds buffer
        let mut bad_len = vec![0u8; 16];
        bad_len[0..8].copy_from_slice(&1024u64.to_le_bytes());
        assert!(decode_safetensors(&bad_len).is_err());

        // Shape/byte-length mismatch in encode_safetensors
        let err = encode_safetensors(
            &[TensorEntry {
                name: "x",
                dtype: SafeTensorDtype::F32,
                shape: &[2, 2],
                data: &[0u8; 4], // expects 16 bytes
            }],
            &BTreeMap::new(),
        );
        assert!(err.is_err());

        // Corrupt tar header checksum
        let mut buf = Vec::new();
        {
            let mut tw = TarWriter::new(&mut buf);
            tw.write_entry("a.txt", b"hello").unwrap();
            tw.finish().unwrap();
        }
        buf[0] ^= 0xFF; // corrupt name byte without updating checksum
        assert!(parse_tar_entries(&buf).is_err());
    }
}
