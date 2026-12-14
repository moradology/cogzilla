//! Minimal zero-dependency, bounds-checked FlatBuffers table reader.
//!
//! Shared by FlatGeobuf (`cogzilla-zonal`) and Icechunk (`cogzilla-zarr`)
//! decoders so both crates validate vtables, indirect offsets, vectors, and
//! UTF-8 strings through a single safe implementation.

use std::fmt;

/// Error returned when a FlatBuffers payload is truncated, out of bounds, or
/// contains invalid UTF-8.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FbError(String);

impl FbError {
    /// Construct a new FlatBuffers decoding error with a human-readable detail.
    #[must_use]
    pub fn new(detail: impl Into<String>) -> Self {
        Self(detail.into())
    }

    /// Borrow the underlying error detail.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consume the error and return the detail string.
    #[must_use]
    pub fn into_detail(self) -> String {
        self.0
    }
}

impl fmt::Display for FbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for FbError {}

/// Read a fixed-size little-endian byte array at `off`.
pub fn read_le_bytes<const N: usize>(
    buf: &[u8],
    off: usize,
    what: &str,
) -> Result<[u8; N], FbError> {
    buf.get(off..)
        .and_then(|s| s.first_chunk::<N>())
        .copied()
        .ok_or_else(|| FbError::new(format!("FlatBuffers {what} out of bounds")))
}

/// Read a little-endian `u32` at `off`.
pub fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, FbError> {
    Ok(u32::from_le_bytes(read_le_bytes::<4>(buf, off, "u32")?))
}

/// Read a little-endian `u64` at `off`.
pub fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, FbError> {
    Ok(u64::from_le_bytes(read_le_bytes::<8>(buf, off, "u64")?))
}

/// A validated view of a FlatBuffers table inside a byte buffer.
///
/// Field accessors take a 0-based `slot` index (corresponding to vtable byte
/// offset `4 + slot * 2`).
#[derive(Debug, Clone, Copy)]
pub struct FbTable<'a> {
    buf: &'a [u8],
    pos: usize,
    vtable: usize,
    vtable_len: usize,
}

impl<'a> FbTable<'a> {
    /// Open the root table of a FlatBuffers payload.
    pub fn root(buf: &'a [u8]) -> Result<Self, FbError> {
        if buf.len() < 8 {
            return Err(FbError::new(
                "FlatBuffers payload truncated before root offset",
            ));
        }
        let root_off = read_u32_le(buf, 0)? as usize;
        Self::at(buf, root_off)
    }

    /// Open a table located at byte offset `pos`, validating its vtable header.
    pub fn at(buf: &'a [u8], pos: usize) -> Result<Self, FbError> {
        let soff = i32::from_le_bytes(read_le_bytes::<4>(buf, pos, "table offset")?);
        let vtable = (pos as isize)
            .checked_sub(soff as isize)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| FbError::new("FlatBuffers vtable offset out of bounds"))?;
        let vtable_len =
            u16::from_le_bytes(read_le_bytes::<2>(buf, vtable, "vtable header")?) as usize;
        if vtable_len < 4 || vtable.checked_add(vtable_len).is_none_or(|e| e > buf.len()) {
            return Err(FbError::new("FlatBuffers vtable length out of bounds"));
        }
        Ok(Self {
            buf,
            pos,
            vtable,
            vtable_len,
        })
    }

    /// Return the buffer offset of 0-based field `slot`, or `None` if absent.
    pub fn field_pos(&self, slot: usize) -> Result<Option<usize>, FbError> {
        let entry = 4 + slot * 2;
        if entry + 2 > self.vtable_len {
            return Ok(None);
        }
        let voff = u16::from_le_bytes(read_le_bytes::<2>(
            self.buf,
            self.vtable + entry,
            "vtable entry",
        )?) as usize;
        if voff == 0 {
            return Ok(None);
        }
        let p = self
            .pos
            .checked_add(voff)
            .filter(|&p| p < self.buf.len())
            .ok_or_else(|| FbError::new("FlatBuffers field offset out of bounds"))?;
        Ok(Some(p))
    }

    /// Read a `u8` scalar field, returning `default` if absent.
    pub fn get_u8(&self, slot: usize, default: u8) -> Result<u8, FbError> {
        Ok(match self.field_pos(slot)? {
            Some(p) => self.buf[p],
            None => default,
        })
    }

    /// Read a `bool` scalar field, returning `default` if absent.
    pub fn get_bool(&self, slot: usize, default: bool) -> Result<bool, FbError> {
        Ok(self.get_u8(slot, u8::from(default))? != 0)
    }

    /// Read a `u16` scalar field, returning `default` if absent.
    pub fn get_u16(&self, slot: usize, default: u16) -> Result<u16, FbError> {
        match self.field_pos(slot)? {
            Some(p) => Ok(u16::from_le_bytes(read_le_bytes::<2>(self.buf, p, "u16")?)),
            None => Ok(default),
        }
    }

    /// Read an `i32` scalar field, returning `default` if absent.
    pub fn get_i32(&self, slot: usize, default: i32) -> Result<i32, FbError> {
        match self.field_pos(slot)? {
            Some(p) => Ok(i32::from_le_bytes(read_le_bytes::<4>(self.buf, p, "i32")?)),
            None => Ok(default),
        }
    }

    /// Read a `u32` scalar field, returning `default` if absent.
    pub fn get_u32(&self, slot: usize, default: u32) -> Result<u32, FbError> {
        match self.field_pos(slot)? {
            Some(p) => read_u32_le(self.buf, p),
            None => Ok(default),
        }
    }

    /// Read a `u64` scalar field, returning `default` if absent.
    pub fn get_u64(&self, slot: usize, default: u64) -> Result<u64, FbError> {
        match self.field_pos(slot)? {
            Some(p) => read_u64_le(self.buf, p),
            None => Ok(default),
        }
    }

    /// Read an inline fixed-size struct field of `N` bytes, or `None` if absent.
    pub fn get_bytes_inline<const N: usize>(
        &self,
        slot: usize,
    ) -> Result<Option<[u8; N]>, FbError> {
        match self.field_pos(slot)? {
            Some(p) => Ok(Some(read_le_bytes::<N>(self.buf, p, "inline struct")?)),
            None => Ok(None),
        }
    }

    fn follow_uoffset(&self, slot: usize) -> Result<Option<usize>, FbError> {
        let Some(p) = self.field_pos(slot)? else {
            return Ok(None);
        };
        let off = read_u32_le(self.buf, p)? as usize;
        let target = p
            .checked_add(off)
            .filter(|&t| t <= self.buf.len())
            .ok_or_else(|| FbError::new("FlatBuffers indirect offset out of bounds"))?;
        Ok(Some(target))
    }

    fn follow_vec_bytes(
        &self,
        slot: usize,
        elem_size: usize,
        kind: &str,
    ) -> Result<Option<(usize, &'a [u8])>, FbError> {
        let Some(target) = self.follow_uoffset(slot)? else {
            return Ok(None);
        };
        let len = read_u32_le(self.buf, target)? as usize;
        let byte_len = len
            .checked_mul(elem_size)
            .ok_or_else(|| FbError::new(format!("FlatBuffers {kind} overflow")))?;
        let base = target + 4;
        let slice = base
            .checked_add(byte_len)
            .and_then(|end| self.buf.get(base..end))
            .ok_or_else(|| FbError::new(format!("FlatBuffers {kind} payload out of bounds")))?;
        Ok(Some((base, slice)))
    }

    /// Read a borrowed UTF-8 string field, or `None` if absent.
    pub fn get_str(&self, slot: usize) -> Result<Option<&'a str>, FbError> {
        let Some((_, bytes)) = self.follow_vec_bytes(slot, 1, "string")? else {
            return Ok(None);
        };
        std::str::from_utf8(bytes)
            .map(Some)
            .map_err(|e| FbError::new(format!("FlatBuffers string is not valid UTF-8: {e}")))
    }

    /// Read an owned UTF-8 string field, or `None` if absent.
    pub fn get_string(&self, slot: usize) -> Result<Option<String>, FbError> {
        Ok(self.get_str(slot)?.map(str::to_owned))
    }

    /// Read a nested table field, or `None` if absent.
    pub fn get_table(&self, slot: usize) -> Result<Option<Self>, FbError> {
        let Some(target) = self.follow_uoffset(slot)? else {
            return Ok(None);
        };
        Self::at(self.buf, target).map(Some)
    }

    /// Read a byte vector field, or `None` if absent.
    pub fn get_bytes_vec(&self, slot: usize) -> Result<Option<&'a [u8]>, FbError> {
        Ok(self
            .follow_vec_bytes(slot, 1, "byte vector")?
            .map(|(_, s)| s))
    }

    /// Read a vector of `u32` values (empty if absent).
    pub fn get_u32_vec(&self, slot: usize) -> Result<Vec<u32>, FbError> {
        let Some((_, slice)) = self.follow_vec_bytes(slot, 4, "u32 vec")? else {
            return Ok(Vec::new());
        };
        Ok(slice
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect())
    }

    /// Read a vector of `f64` values (empty if absent).
    pub fn get_f64_vec(&self, slot: usize) -> Result<Vec<f64>, FbError> {
        let Some((_, slice)) = self.follow_vec_bytes(slot, 8, "f64 vec")? else {
            return Ok(Vec::new());
        };
        Ok(slice
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(f64::from_le_bytes)
            .collect())
    }

    /// Read a vector of nested tables (empty if absent).
    pub fn get_table_vec(&self, slot: usize) -> Result<Vec<Self>, FbError> {
        let Some((base, elem_slice)) = self.follow_vec_bytes(slot, 4, "table vec")? else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(elem_slice.len() / 4);
        for (i, rel_bytes) in elem_slice.as_chunks::<4>().0.iter().copied().enumerate() {
            let elem_pos = base + i * 4;
            let rel = u32::from_le_bytes(rel_bytes) as usize;
            let tbl_pos = elem_pos
                .checked_add(rel)
                .ok_or_else(|| FbError::new("FlatBuffers element offset overflow"))?;
            out.push(Self::at(self.buf, tbl_pos)?);
        }
        Ok(out)
    }

    /// Read a vector of fixed-size inline structs as byte slices (empty if absent).
    pub fn get_struct_vec_slice(
        &self,
        slot: usize,
        elem_size: usize,
    ) -> Result<Vec<&'a [u8]>, FbError> {
        if elem_size == 0 {
            return Err(FbError::new(
                "FlatBuffers struct elem_size must be non-zero",
            ));
        }
        let Some((_, slice)) = self.follow_vec_bytes(slot, elem_size, "struct vec")? else {
            return Ok(Vec::new());
        };
        Ok(slice.chunks_exact(elem_size).collect())
    }
}

/// Field value for [`FbBuilder::push_table`].
#[derive(Debug, Clone, Copy)]
pub enum FbField<'a> {
    /// Inline `u8` scalar.
    U8(u8),
    /// Inline `u16` scalar.
    U16(u16),
    /// Inline `i32` scalar.
    I32(i32),
    /// Inline `u64` scalar.
    U64(u64),
    /// Arbitrary inline bytes (scalar or fixed-size struct).
    Inline(&'a [u8]),
    /// Indirect `uoffset` targeting a previously pushed table, string, or vector.
    Offset(usize),
}

/// Minimal bottom-up FlatBuffers encoder (bytes written right-to-left and reversed on [`Self::finish`]).
///
/// Returned offsets represent byte distances from the end of the buffer and are passed back into
/// [`FbField::Offset`] or [`Self::push_offset_vec`] when constructing parent tables or vectors.
#[derive(Debug, Default)]
pub struct FbBuilder {
    buf: Vec<u8>,
}

impl FbBuilder {
    /// Create a new empty FlatBuffers builder.
    #[must_use]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn cur_off(&self) -> usize {
        self.buf.len()
    }

    fn align(&mut self, a: usize) {
        while !self.buf.len().is_multiple_of(a) {
            self.buf.push(0);
        }
    }

    fn write_bytes_rev(&mut self, b: &[u8]) {
        self.buf.extend(b.iter().rev().copied());
    }

    fn pad_to_align_after(&mut self, payload_len: usize, align: usize) {
        let rem = (self.buf.len() + payload_len) % align;
        if rem != 0 {
            self.buf.resize(self.buf.len() + (align - rem), 0);
        }
    }

    /// Push a NUL-terminated raw byte string (allowing arbitrary non-UTF-8 test bytes) and return its offset.
    pub fn push_str_raw(&mut self, bytes: &[u8]) -> usize {
        self.pad_to_align_after(bytes.len() + 1, 4);
        self.buf.push(0);
        self.write_bytes_rev(bytes);
        self.write_bytes_rev(&(bytes.len() as u32).to_le_bytes());
        self.cur_off()
    }

    /// Push a NUL-terminated UTF-8 string and return its offset.
    pub fn push_str(&mut self, s: &str) -> usize {
        self.push_str_raw(s.as_bytes())
    }

    /// Push a byte vector and return its offset.
    pub fn push_bytes(&mut self, b: &[u8]) -> usize {
        self.pad_to_align_after(b.len(), 4);
        self.write_bytes_rev(b);
        self.write_bytes_rev(&(b.len() as u32).to_le_bytes());
        self.cur_off()
    }

    /// Push a `u32` vector and return its offset.
    pub fn push_u32_vec(&mut self, vals: &[u32]) -> usize {
        self.align(4);
        for v in vals.iter().rev() {
            self.write_bytes_rev(&v.to_le_bytes());
        }
        self.write_bytes_rev(&(vals.len() as u32).to_le_bytes());
        self.cur_off()
    }

    /// Push an `f64` vector and return its offset.
    pub fn push_f64_vec(&mut self, vals: &[f64]) -> usize {
        self.align(8);
        for v in vals.iter().rev() {
            self.write_bytes_rev(&v.to_le_bytes());
        }
        self.write_bytes_rev(&(vals.len() as u32).to_le_bytes());
        self.cur_off()
    }

    /// Push a vector of inline fixed-size structs and return its offset.
    pub fn push_struct_vec(&mut self, items: &[&[u8]]) -> usize {
        self.align(4);
        for it in items.iter().rev() {
            self.write_bytes_rev(it);
        }
        self.write_bytes_rev(&(items.len() as u32).to_le_bytes());
        self.cur_off()
    }

    /// Push a vector of indirect offsets (tables or strings) and return its offset.
    pub fn push_offset_vec(&mut self, targets: &[usize]) -> usize {
        self.align(4);
        for &t in targets.iter().rev() {
            let elem_off = self.cur_off() + 4;
            let rel = (elem_off - t) as u32;
            self.write_bytes_rev(&rel.to_le_bytes());
        }
        self.write_bytes_rev(&(targets.len() as u32).to_le_bytes());
        self.cur_off()
    }

    /// Push a table with `num_slots` 0-based vtable slots and return its offset.
    pub fn push_table(&mut self, num_slots: usize, fields: &[(usize, FbField<'_>)]) -> usize {
        let mut slot_voffs = vec![0u16; num_slots];
        let mut body = Vec::<u8>::new();
        let mut offset_patches: Vec<(usize, usize)> = Vec::new();
        let mut cur_rel = 4usize;

        for &(slot, field) in fields {
            let align = match field {
                FbField::U8(_) => 1,
                FbField::U16(_) => 2,
                FbField::I32(_) | FbField::Offset(_) => 4,
                FbField::U64(_) => 8,
                FbField::Inline(b) if b.len() >= 8 => 8,
                FbField::Inline(b) if b.len() >= 4 => 4,
                FbField::Inline(_) => 1,
            };
            let padded = cur_rel.div_ceil(align) * align;
            body.resize(body.len() + (padded - cur_rel), 0);
            cur_rel = padded;
            slot_voffs[slot] = cur_rel as u16;
            match field {
                FbField::U8(v) => {
                    body.push(v);
                    cur_rel += 1;
                }
                FbField::U16(v) => {
                    body.extend_from_slice(&v.to_le_bytes());
                    cur_rel += 2;
                }
                FbField::I32(v) => {
                    body.extend_from_slice(&v.to_le_bytes());
                    cur_rel += 4;
                }
                FbField::U64(v) => {
                    body.extend_from_slice(&v.to_le_bytes());
                    cur_rel += 8;
                }
                FbField::Inline(b) => {
                    body.extend_from_slice(b);
                    cur_rel += b.len();
                }
                FbField::Offset(target) => {
                    offset_patches.push((cur_rel, target));
                    body.extend_from_slice(&0u32.to_le_bytes());
                    cur_rel += 4;
                }
            }
        }

        self.align(8);
        let tbl_len = 4 + body.len();
        let tbl_start = self.cur_off() + tbl_len;
        for (rel_off, target) in offset_patches {
            let field_off = tbl_start - rel_off;
            let uoff = (field_off - target) as u32;
            body[rel_off - 4..rel_off].copy_from_slice(&uoff.to_le_bytes());
        }
        self.write_bytes_rev(&body);
        let vtable_len = (4 + num_slots * 2) as u16;
        self.write_bytes_rev(&(vtable_len as i32).to_le_bytes());
        let tbl_pos = self.cur_off();

        let mut vt = Vec::with_capacity(vtable_len as usize);
        vt.extend_from_slice(&vtable_len.to_le_bytes());
        vt.extend_from_slice(&(tbl_len as u16).to_le_bytes());
        for s in slot_voffs {
            vt.extend_from_slice(&s.to_le_bytes());
        }
        self.write_bytes_rev(&vt);
        tbl_pos
    }

    /// Finalize the buffer with `root` as the root table offset.
    #[must_use]
    pub fn finish(mut self, root: usize) -> Vec<u8> {
        let root_uoff = (self.cur_off() + 4 - root) as u32;
        self.write_bytes_rev(&root_uoff.to_le_bytes());
        self.buf.reverse();
        self.buf
    }
}
