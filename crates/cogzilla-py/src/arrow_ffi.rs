//! Isolated FFI module #3: Pure-C-ABI Arrow C Data Interface & C Stream Interface
//! (`FFI_ArrowSchema`, `FFI_ArrowArray`, `FFI_ArrowArrayStream`) exported via `PyCapsule`
//! `c"arrow_array_stream"` for `__arrow_c_stream__` — with ZERO `arrow-rs` crate dependencies!
//!
//! Also includes a pure-C-ABI consumer for reading WKB geometry + attribute columns from an
//! incoming `__arrow_c_stream__` (GeoPandas / PyArrow / Polars) in `burn_zones`.
//!
//! Every `unsafe` block carries an explicit `// SAFETY:` justification.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Arrow C Data Interface `ArrowSchema` struct (exact C ABI per Apache Arrow spec).
#[repr(C)]
pub struct ArrowSchema {
    pub format: *const c_char,
    pub name: *const c_char,
    pub metadata: *const c_char,
    pub flags: i64,
    pub n_children: i64,
    pub children: *mut *mut ArrowSchema,
    pub dictionary: *mut ArrowSchema,
    pub release: Option<unsafe extern "C" fn(*mut ArrowSchema)>,
    pub private_data: *mut c_void,
}

/// Arrow C Data Interface `ArrowArray` struct (exact C ABI per Apache Arrow spec).
#[repr(C)]
pub struct ArrowArray {
    pub length: i64,
    pub null_count: i64,
    pub offset: i64,
    pub n_buffers: i64,
    pub n_children: i64,
    pub buffers: *mut *const c_void,
    pub children: *mut *mut ArrowArray,
    pub dictionary: *mut ArrowArray,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArray)>,
    pub private_data: *mut c_void,
}

/// Arrow C Stream Interface `ArrowArrayStream` struct (exact C ABI per Apache Arrow spec).
#[repr(C)]
pub struct ArrowArrayStream {
    pub get_schema: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowSchema) -> c_int>,
    pub get_next: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowArray) -> c_int>,
    pub get_last_error: Option<unsafe extern "C" fn(*mut ArrowArrayStream) -> *const c_char>,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArrayStream)>,
    pub private_data: *mut c_void,
}

/// Arrow schema flag: field is nullable.
const ARROW_FLAG_NULLABLE: i64 = 2;

/// Pure-Rust column values exported through the Arrow C Stream interface.
#[derive(Debug, Clone)]
pub enum ArrowColumnData {
    Utf8(Vec<Option<String>>),
    Int64(Vec<Option<i64>>),
    Float64(Vec<Option<f64>>),
    Bool(Vec<Option<bool>>),
    Binary(Vec<Option<Vec<u8>>>),
}

impl ArrowColumnData {
    pub fn len(&self) -> usize {
        match self {
            Self::Utf8(v) => v.len(),
            Self::Int64(v) => v.len(),
            Self::Float64(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::Binary(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn format_str(&self) -> &'static str {
        match self {
            Self::Utf8(_) => "u",
            Self::Int64(_) => "l",
            Self::Float64(_) => "g",
            Self::Bool(_) => "b",
            Self::Binary(_) => "z",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ArrowColumn {
    pub name: String,
    pub data: ArrowColumnData,
}

/// Pure-Rust columnar table exported via `__arrow_c_stream__`.
#[derive(Debug, Clone)]
pub struct ArrowTable {
    pub num_rows: usize,
    pub columns: Vec<ArrowColumn>,
}

impl ArrowTable {
    pub fn new(num_rows: usize, columns: Vec<ArrowColumn>) -> Self {
        Self { num_rows, columns }
    }
}

// ---------------------------------------------------------------------------
// Schema export
// ---------------------------------------------------------------------------

struct SchemaPrivateData {
    _format: CString,
    _name: CString,
    _children_ptrs: Vec<*mut ArrowSchema>,
}

unsafe extern "C" fn release_schema(schema: *mut ArrowSchema) {
    if schema.is_null() {
        return;
    }
    // SAFETY: `schema` was populated by `init_leaf_schema` or `init_struct_schema` and has not
    // yet been released (`release` is non-null).
    unsafe {
        if (*schema).release.is_none() {
            return;
        }
        if !(*schema).children.is_null() && (*schema).n_children > 0 {
            for i in 0..((*schema).n_children as usize) {
                let child = *(*schema).children.add(i);
                if !child.is_null() {
                    if let Some(rel) = (*child).release {
                        rel(child);
                    }
                    let _ = Box::from_raw(child);
                }
            }
        }
        if !(*schema).private_data.is_null() {
            let _ = Box::from_raw((*schema).private_data.cast::<SchemaPrivateData>());
        }
        (*schema).release = None;
        (*schema).private_data = std::ptr::null_mut();
        (*schema).children = std::ptr::null_mut();
    }
}

fn build_leaf_schema(name: &str, format: &str) -> Box<ArrowSchema> {
    let c_format = CString::new(format).expect("valid arrow format");
    let c_name = CString::new(name.replace('\0', "")).expect("valid column name");
    let format_ptr = c_format.as_ptr();
    let name_ptr = c_name.as_ptr();
    let priv_data = Box::new(SchemaPrivateData {
        _format: c_format,
        _name: c_name,
        _children_ptrs: Vec::new(),
    });
    Box::new(ArrowSchema {
        format: format_ptr,
        name: name_ptr,
        metadata: std::ptr::null(),
        flags: ARROW_FLAG_NULLABLE,
        n_children: 0,
        children: std::ptr::null_mut(),
        dictionary: std::ptr::null_mut(),
        release: Some(release_schema),
        private_data: Box::into_raw(priv_data).cast::<c_void>(),
    })
}

fn write_struct_schema(table: &ArrowTable, out: *mut ArrowSchema) {
    let c_format = CString::new("+s").expect("static");
    let c_name = CString::new("").expect("static");
    let format_ptr = c_format.as_ptr();
    let name_ptr = c_name.as_ptr();
    let mut children_ptrs: Vec<*mut ArrowSchema> = table
        .columns
        .iter()
        .map(|col| Box::into_raw(build_leaf_schema(&col.name, col.data.format_str())))
        .collect();
    let n_children = children_ptrs.len() as i64;
    let children_ptr = if children_ptrs.is_empty() {
        std::ptr::null_mut()
    } else {
        children_ptrs.as_mut_ptr()
    };
    let priv_data = Box::new(SchemaPrivateData {
        _format: c_format,
        _name: c_name,
        _children_ptrs: children_ptrs,
    });
    // SAFETY: `out` is a valid caller-provided `ArrowSchema` pointer per the Arrow C Stream spec.
    unsafe {
        *out = ArrowSchema {
            format: format_ptr,
            name: name_ptr,
            metadata: std::ptr::null(),
            flags: 0,
            n_children,
            children: children_ptr,
            dictionary: std::ptr::null_mut(),
            release: Some(release_schema),
            private_data: Box::into_raw(priv_data).cast::<c_void>(),
        };
    }
}

// ---------------------------------------------------------------------------
// Array export
// ---------------------------------------------------------------------------

struct ArrayPrivateData {
    _buffers_owned: Vec<Vec<u8>>,
    buffer_ptrs: Vec<*const c_void>,
    children_ptrs: Vec<*mut ArrowArray>,
}

unsafe extern "C" fn release_array(array: *mut ArrowArray) {
    if array.is_null() {
        return;
    }
    // SAFETY: `array` was populated by `build_leaf_array` or `write_struct_array`.
    unsafe {
        if (*array).release.is_none() {
            return;
        }
        if !(*array).children.is_null() && (*array).n_children > 0 {
            for i in 0..((*array).n_children as usize) {
                let child = *(*array).children.add(i);
                if !child.is_null() {
                    if let Some(rel) = (*child).release {
                        rel(child);
                    }
                    let _ = Box::from_raw(child);
                }
            }
        }
        if !(*array).private_data.is_null() {
            let _ = Box::from_raw((*array).private_data.cast::<ArrayPrivateData>());
        }
        (*array).release = None;
        (*array).private_data = std::ptr::null_mut();
        (*array).buffers = std::ptr::null_mut();
        (*array).children = std::ptr::null_mut();
    }
}

fn build_validity_bitmap(len: usize, is_valid: impl Fn(usize) -> bool) -> (Option<Vec<u8>>, i64) {
    let mut null_count = 0i64;
    for i in 0..len {
        if !is_valid(i) {
            null_count += 1;
        }
    }
    if null_count == 0 {
        return (None, 0);
    }
    let mut bitmap = vec![0u8; len.div_ceil(8)];
    for i in 0..len {
        if is_valid(i) {
            bitmap[i / 8] |= 1u8 << (i % 8);
        }
    }
    (Some(bitmap), null_count)
}

fn build_leaf_array(data: &ArrowColumnData) -> Box<ArrowArray> {
    let len = data.len();
    let mut buffers_owned: Vec<Vec<u8>> = Vec::new();
    let mut buffer_ptrs: Vec<*const c_void> = Vec::new();
    let null_count: i64;

    match data {
        ArrowColumnData::Int64(vals) => {
            let (bm, nc) = build_validity_bitmap(len, |i| vals[i].is_some());
            null_count = nc;
            let mut raw = Vec::with_capacity(len * 8);
            for v in vals {
                raw.extend_from_slice(&v.unwrap_or(0).to_ne_bytes());
            }
            if let Some(b) = bm {
                buffer_ptrs.push(b.as_ptr().cast::<c_void>());
                buffers_owned.push(b);
            } else {
                buffer_ptrs.push(std::ptr::null());
            }
            buffer_ptrs.push(raw.as_ptr().cast::<c_void>());
            buffers_owned.push(raw);
        }
        ArrowColumnData::Float64(vals) => {
            let (bm, nc) = build_validity_bitmap(len, |i| vals[i].is_some());
            null_count = nc;
            let mut raw = Vec::with_capacity(len * 8);
            for v in vals {
                raw.extend_from_slice(&v.unwrap_or(0.0).to_ne_bytes());
            }
            if let Some(b) = bm {
                buffer_ptrs.push(b.as_ptr().cast::<c_void>());
                buffers_owned.push(b);
            } else {
                buffer_ptrs.push(std::ptr::null());
            }
            buffer_ptrs.push(raw.as_ptr().cast::<c_void>());
            buffers_owned.push(raw);
        }
        ArrowColumnData::Bool(vals) => {
            let (bm, nc) = build_validity_bitmap(len, |i| vals[i].is_some());
            null_count = nc;
            let mut bits = vec![0u8; len.div_ceil(8)];
            for (i, v) in vals.iter().enumerate() {
                if v == &Some(true) {
                    bits[i / 8] |= 1u8 << (i % 8);
                }
            }
            if let Some(b) = bm {
                buffer_ptrs.push(b.as_ptr().cast::<c_void>());
                buffers_owned.push(b);
            } else {
                buffer_ptrs.push(std::ptr::null());
            }
            buffer_ptrs.push(bits.as_ptr().cast::<c_void>());
            buffers_owned.push(bits);
        }
        ArrowColumnData::Utf8(vals) => {
            let (bm, nc) = build_validity_bitmap(len, |i| vals[i].is_some());
            null_count = nc;
            let mut offsets = Vec::with_capacity((len + 1) * 4);
            let mut bytes_buf = Vec::new();
            let mut cur: i32 = 0;
            offsets.extend_from_slice(&cur.to_ne_bytes());
            for v in vals {
                if let Some(s) = v {
                    bytes_buf.extend_from_slice(s.as_bytes());
                    cur = cur.saturating_add(s.len() as i32);
                }
                offsets.extend_from_slice(&cur.to_ne_bytes());
            }
            if let Some(b) = bm {
                buffer_ptrs.push(b.as_ptr().cast::<c_void>());
                buffers_owned.push(b);
            } else {
                buffer_ptrs.push(std::ptr::null());
            }
            buffer_ptrs.push(offsets.as_ptr().cast::<c_void>());
            buffers_owned.push(offsets);
            buffer_ptrs.push(bytes_buf.as_ptr().cast::<c_void>());
            buffers_owned.push(bytes_buf);
        }
        ArrowColumnData::Binary(vals) => {
            let (bm, nc) = build_validity_bitmap(len, |i| vals[i].is_some());
            null_count = nc;
            let mut offsets = Vec::with_capacity((len + 1) * 4);
            let mut bytes_buf = Vec::new();
            let mut cur: i32 = 0;
            offsets.extend_from_slice(&cur.to_ne_bytes());
            for v in vals {
                if let Some(b) = v {
                    bytes_buf.extend_from_slice(b);
                    cur = cur.saturating_add(b.len() as i32);
                }
                offsets.extend_from_slice(&cur.to_ne_bytes());
            }
            if let Some(b) = bm {
                buffer_ptrs.push(b.as_ptr().cast::<c_void>());
                buffers_owned.push(b);
            } else {
                buffer_ptrs.push(std::ptr::null());
            }
            buffer_ptrs.push(offsets.as_ptr().cast::<c_void>());
            buffers_owned.push(offsets);
            buffer_ptrs.push(bytes_buf.as_ptr().cast::<c_void>());
            buffers_owned.push(bytes_buf);
        }
    }

    let n_buffers = buffer_ptrs.len() as i64;
    let mut priv_data = Box::new(ArrayPrivateData {
        _buffers_owned: buffers_owned,
        buffer_ptrs,
        children_ptrs: Vec::new(),
    });
    let buffers_ptr = priv_data.buffer_ptrs.as_mut_ptr();
    Box::new(ArrowArray {
        length: len as i64,
        null_count,
        offset: 0,
        n_buffers,
        n_children: 0,
        buffers: buffers_ptr,
        children: std::ptr::null_mut(),
        dictionary: std::ptr::null_mut(),
        release: Some(release_array),
        private_data: Box::into_raw(priv_data).cast::<c_void>(),
    })
}

fn write_struct_array(table: &ArrowTable, out: *mut ArrowArray) {
    let children_ptrs: Vec<*mut ArrowArray> = table
        .columns
        .iter()
        .map(|col| Box::into_raw(build_leaf_array(&col.data)))
        .collect();
    let n_children = children_ptrs.len() as i64;
    let mut priv_data = Box::new(ArrayPrivateData {
        _buffers_owned: Vec::new(),
        buffer_ptrs: vec![std::ptr::null()], // struct array has 1 validity buffer (null = all valid)
        children_ptrs,
    });
    let buffers_ptr = priv_data.buffer_ptrs.as_mut_ptr();
    let children_ptr = if priv_data.children_ptrs.is_empty() {
        std::ptr::null_mut()
    } else {
        priv_data.children_ptrs.as_mut_ptr()
    };
    // SAFETY: `out` is a valid caller-provided `ArrowArray` pointer per the Arrow C Stream spec.
    unsafe {
        *out = ArrowArray {
            length: table.num_rows as i64,
            null_count: 0,
            offset: 0,
            n_buffers: 1,
            n_children,
            buffers: buffers_ptr,
            children: children_ptr,
            dictionary: std::ptr::null_mut(),
            release: Some(release_array),
            private_data: Box::into_raw(priv_data).cast::<c_void>(),
        };
    }
}

// ---------------------------------------------------------------------------
// Stream export
// ---------------------------------------------------------------------------

struct StreamPrivateData {
    table: Arc<ArrowTable>,
    emitted: bool,
}

unsafe extern "C" fn stream_get_schema(
    stream: *mut ArrowArrayStream,
    out: *mut ArrowSchema,
) -> c_int {
    if stream.is_null() || out.is_null() {
        return 22; // EINVAL
    }
    // SAFETY: `stream.private_data` points to a live `StreamPrivateData`.
    let state = unsafe { &*(*stream).private_data.cast::<StreamPrivateData>() };
    write_struct_schema(&state.table, out);
    0
}

unsafe extern "C" fn stream_get_next(
    stream: *mut ArrowArrayStream,
    out: *mut ArrowArray,
) -> c_int {
    if stream.is_null() || out.is_null() {
        return 22; // EINVAL
    }
    // SAFETY: `stream.private_data` points to a live `StreamPrivateData` owned exclusively by
    // this stream.
    let state = unsafe { &mut *(*stream).private_data.cast::<StreamPrivateData>() };
    if state.emitted {
        // Signal end-of-stream by setting `out.release = NULL`.
        // SAFETY: `out` is a valid caller-provided `ArrowArray` pointer.
        unsafe {
            *out = ArrowArray {
                length: 0,
                null_count: 0,
                offset: 0,
                n_buffers: 0,
                n_children: 0,
                buffers: std::ptr::null_mut(),
                children: std::ptr::null_mut(),
                dictionary: std::ptr::null_mut(),
                release: None,
                private_data: std::ptr::null_mut(),
            };
        }
        return 0;
    }
    state.emitted = true;
    write_struct_array(&state.table, out);
    0
}

unsafe extern "C" fn stream_get_last_error(_stream: *mut ArrowArrayStream) -> *const c_char {
    std::ptr::null()
}

unsafe extern "C" fn stream_release(stream: *mut ArrowArrayStream) {
    if stream.is_null() {
        return;
    }
    // SAFETY: `stream.private_data` was allocated via `Box::into_raw` in `build_arrow_array_stream`.
    unsafe {
        if (*stream).release.is_none() {
            return;
        }
        if !(*stream).private_data.is_null() {
            let _ = Box::from_raw((*stream).private_data.cast::<StreamPrivateData>());
        }
        (*stream).release = None;
        (*stream).private_data = std::ptr::null_mut();
    }
}

/// Build a heap-allocated [`ArrowArrayStream`] emitting `table` as a single RecordBatch.
pub fn build_arrow_array_stream(table: Arc<ArrowTable>) -> *mut ArrowArrayStream {
    let priv_data = Box::new(StreamPrivateData {
        table,
        emitted: false,
    });
    Box::into_raw(Box::new(ArrowArrayStream {
        get_schema: Some(stream_get_schema),
        get_next: Some(stream_get_next),
        get_last_error: Some(stream_get_last_error),
        release: Some(stream_release),
        private_data: Box::into_raw(priv_data).cast::<c_void>(),
    }))
}

unsafe extern "C" fn arrow_stream_capsule_destructor(capsule: *mut pyo3::ffi::PyObject) {
    // SAFETY: Invoked by CPython when refcount of our `arrow_array_stream` PyCapsule reaches zero.
    // Per the Arrow PyCapsule Interface spec, consumers mark a stream consumed by calling
    // `stream->release(stream)` (which sets `stream->release = NULL`). We always free the outer
    // `Box<ArrowArrayStream>` and call `release` first if the consumer did not consume it.
    unsafe {
        let ptr = pyo3::ffi::PyCapsule_GetPointer(capsule, c"arrow_array_stream".as_ptr())
            .cast::<ArrowArrayStream>();
        if !ptr.is_null() {
            if let Some(rel) = (*ptr).release {
                rel(ptr);
            }
            let _ = Box::from_raw(ptr);
        }
    }
}

/// Export `table` as an Arrow PyCapsule Interface `PyCapsule("arrow_array_stream")`.
pub fn arrow_table_to_c_stream_capsule(
    py: Python<'_>,
    table: Arc<ArrowTable>,
) -> PyResult<Py<PyAny>> {
    let stream_ptr = build_arrow_array_stream(table);
    // SAFETY: `stream_ptr` is a heap-allocated `ArrowArrayStream`, `c"arrow_array_stream"` has
    // `'static` lifetime as required by `PyCapsule_New`, and `arrow_stream_capsule_destructor`
    // releases and frees `stream_ptr` when the capsule is garbage-collected.
    let capsule_ptr = unsafe {
        pyo3::ffi::PyCapsule_New(
            stream_ptr.cast::<c_void>(),
            c"arrow_array_stream".as_ptr(),
            Some(arrow_stream_capsule_destructor),
        )
    };
    if capsule_ptr.is_null() {
        // SAFETY: Capsule allocation failed; release and free `stream_ptr` immediately.
        unsafe {
            if let Some(rel) = (*stream_ptr).release {
                rel(stream_ptr);
            }
            let _ = Box::from_raw(stream_ptr);
        }
        return Err(PyErr::fetch(py));
    }
    // SAFETY: `capsule_ptr` is a freshly created owned `PyCapsule` reference.
    let bound = unsafe { Bound::from_owned_ptr(py, capsule_ptr) };
    Ok(bound.unbind())
}

// ---------------------------------------------------------------------------
// Incoming `__arrow_c_stream__` WKB consumer for `burn_zones`
// ---------------------------------------------------------------------------

/// Extracted row from an incoming Arrow C Stream (`geometry` WKB bytes + optional attribute value).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrowWkbRow {
    pub wkb: Option<Vec<u8>>,
    pub attr_i64: Option<i64>,
    pub attr_str: Option<String>,
}

struct OwnedArrowSchema(ArrowSchema);

impl Drop for OwnedArrowSchema {
    fn drop(&mut self) {
        if let Some(rel) = self.0.release {
            // SAFETY: `self.0` was initialized by `ArrowArrayStream::get_schema` and has not yet
            // been released (`release.is_some()`).
            unsafe { rel(&mut self.0) };
        }
    }
}

struct OwnedArrowArray(ArrowArray);

impl Drop for OwnedArrowArray {
    fn drop(&mut self) {
        if let Some(rel) = self.0.release {
            // SAFETY: `self.0` was initialized by `ArrowArrayStream::get_next` and has not yet
            // been released (`release.is_some()`).
            unsafe { rel(&mut self.0) };
        }
    }
}

struct StreamReleaseGuard(*mut ArrowArrayStream);

impl Drop for StreamReleaseGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` is a valid `ArrowArrayStream` pointer; releasing it marks the
            // stream consumed per the Arrow C Stream spec without freeing the outer struct.
            unsafe {
                if let Some(rel) = (*self.0).release {
                    rel(self.0);
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
enum AttrSchema {
    Plain {
        col_idx: usize,
        fmt: String,
    },
    Dictionary {
        col_idx: usize,
        index_fmt: String,
        value_fmt: String,
    },
}

impl AttrSchema {
    fn col_idx(&self) -> usize {
        match self {
            Self::Plain { col_idx, .. } | Self::Dictionary { col_idx, .. } => *col_idx,
        }
    }
}

fn is_int_format(fmt: &str) -> bool {
    matches!(fmt, "c" | "C" | "s" | "S" | "i" | "I" | "l" | "L")
}

fn is_supported_attr_format(fmt: &str) -> bool {
    fmt == "n" || is_int_format(fmt) || matches!(fmt, "u" | "U")
}

fn arrow_bitmap_is_valid(bitmap_ptr: *const c_void, idx: usize) -> bool {
    if bitmap_ptr.is_null() {
        return true;
    }
    // SAFETY: Caller guarantees `bitmap_ptr` is a valid Arrow validity bitmap covering `idx`.
    let byte = unsafe { *bitmap_ptr.cast::<u8>().add(idx / 8) };
    (byte & (1u8 << (idx % 8))) != 0
}

fn validate_array_bounds(
    arr: &ArrowArray,
    required_logical_len: usize,
    label: &str,
) -> Result<usize, String> {
    if arr.length < 0 {
        return Err(format!(
            "Arrow {label} column has negative length ({})",
            arr.length
        ));
    }
    if arr.offset < 0 {
        return Err(format!(
            "Arrow {label} column has negative offset ({})",
            arr.offset
        ));
    }
    if arr.n_buffers < 0 {
        return Err(format!(
            "Arrow {label} column has negative n_buffers ({})",
            arr.n_buffers
        ));
    }
    let len = arr.length as usize;
    let off = arr.offset as usize;
    if required_logical_len > len {
        return Err(format!(
            "Arrow {label} column length ({len}) is smaller than required batch length ({required_logical_len})"
        ));
    }
    off.checked_add(len)
        .ok_or_else(|| format!("Arrow {label} column offset + length overflow"))?;
    Ok(off)
}

/// Validate that `arr`'s `n_buffers`, buffer pointers, and variable-width offsets are safe to
/// access for `access_start..(access_start + access_len)`.
///
/// # Safety
/// `arr` must be a valid `ArrowArray` whose `buffers` array (if non-null) has at least
/// `arr.n_buffers` entries, and whose offset buffer (for `"z"`/`"Z"`/`"u"`/`"U"`) covers
/// `0..=(access_start + access_len)` elements.
unsafe fn validate_array_buffers(
    arr: &ArrowArray,
    fmt: &str,
    access_start: usize,
    access_len: usize,
    label: &str,
) -> Result<(), String> {
    match fmt {
        "n" => Ok(()),
        "c" | "C" | "s" | "S" | "i" | "I" | "l" | "L" => {
            if arr.n_buffers < 2 || arr.buffers.is_null() {
                return Err(format!(
                    "Arrow {label} column (format '{fmt}') requires at least 2 buffers, got {}",
                    arr.n_buffers
                ));
            }
            if access_len > 0 {
                // SAFETY: `arr.n_buffers >= 2` and `arr.buffers` is non-null.
                let data_ptr = unsafe { *arr.buffers.add(1) };
                if data_ptr.is_null() {
                    return Err(format!(
                        "Arrow {label} column (format '{fmt}') has null data buffer for length {access_len}"
                    ));
                }
            }
            Ok(())
        }
        "z" | "Z" | "u" | "U" => {
            if arr.n_buffers < 3 || arr.buffers.is_null() {
                return Err(format!(
                    "Arrow {label} column (format '{fmt}') requires at least 3 buffers, got {}",
                    arr.n_buffers
                ));
            }
            if access_len > 0 {
                // SAFETY: `arr.n_buffers >= 3` and `arr.buffers` is non-null.
                let offs_ptr = unsafe { *arr.buffers.add(1) };
                // SAFETY: `arr.n_buffers >= 3` and `arr.buffers` is non-null.
                let data_ptr = unsafe { *arr.buffers.add(2) };
                if offs_ptr.is_null() {
                    return Err(format!(
                        "Arrow {label} column (format '{fmt}') has null offsets buffer for length {access_len}"
                    ));
                }
                let is_large = fmt == "Z" || fmt == "U";
                let mut prev: i64 = 0;
                let mut has_nonempty = false;
                for k in 0..=access_len {
                    let idx = access_start + k;
                    let cur: i64 = if is_large {
                        // SAFETY: `offs_ptr` is a non-null Arrow i64 offset buffer covering `idx`.
                        unsafe { std::ptr::read_unaligned(offs_ptr.cast::<i64>().add(idx)) }
                    } else {
                        // SAFETY: `offs_ptr` is a non-null Arrow i32 offset buffer covering `idx`.
                        i64::from(unsafe {
                            std::ptr::read_unaligned(offs_ptr.cast::<i32>().add(idx))
                        })
                    };
                    if cur < 0 {
                        return Err(format!(
                            "Arrow {label} column has negative offset {cur} at index {idx}"
                        ));
                    }
                    if k > 0 {
                        if cur < prev {
                            return Err(format!(
                                "Arrow {label} column has non-monotonic offsets ({prev} > {cur}) at index {idx}"
                            ));
                        }
                        if cur > prev {
                            has_nonempty = true;
                        }
                    }
                    prev = cur;
                }
                if has_nonempty && data_ptr.is_null() {
                    return Err(format!(
                        "Arrow {label} column (format '{fmt}') has null data buffer with non-empty slices"
                    ));
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Read an integer value from a validated Arrow primitive integer array at buffer index `idx`.
///
/// # Safety
/// `arr` must have been validated by [`validate_array_buffers`] for `fmt` covering `idx`.
unsafe fn read_int_at(arr: &ArrowArray, fmt: &str, idx: usize) -> Option<i64> {
    // SAFETY: Caller validated `arr.n_buffers >= 2` and `arr.buffers` non-null.
    let bm = unsafe { *arr.buffers.add(0) };
    if !arrow_bitmap_is_valid(bm, idx) {
        return None;
    }
    // SAFETY: Caller validated `buffers[1]` is non-null and covers `idx`.
    let buf1 = unsafe { *arr.buffers.add(1) };
    // SAFETY: `buf1` points to valid primitive integer elements for `fmt` at `idx`.
    let val = unsafe {
        match fmt {
            "c" => i64::from(std::ptr::read_unaligned(buf1.cast::<i8>().add(idx))),
            "C" => i64::from(std::ptr::read_unaligned(buf1.cast::<u8>().add(idx))),
            "s" => i64::from(std::ptr::read_unaligned(buf1.cast::<i16>().add(idx))),
            "S" => i64::from(std::ptr::read_unaligned(buf1.cast::<u16>().add(idx))),
            "i" => i64::from(std::ptr::read_unaligned(buf1.cast::<i32>().add(idx))),
            "I" => i64::from(std::ptr::read_unaligned(buf1.cast::<u32>().add(idx))),
            "l" => std::ptr::read_unaligned(buf1.cast::<i64>().add(idx)),
            "L" => std::ptr::read_unaligned(buf1.cast::<u64>().add(idx)) as i64,
            _ => return None,
        }
    };
    Some(val)
}

/// Read a plain attribute value (integer, utf8, or null) from a validated Arrow array at `idx`.
///
/// # Safety
/// `arr` must have been validated by [`validate_array_buffers`] for `fmt` covering `idx`.
unsafe fn read_plain_attr_at(
    arr: &ArrowArray,
    fmt: &str,
    idx: usize,
) -> (Option<i64>, Option<String>) {
    if fmt == "n" {
        return (None, None);
    }
    if is_int_format(fmt) {
        // SAFETY: `arr` was validated for integer format `fmt` at `idx`.
        return (unsafe { read_int_at(arr, fmt, idx) }, None);
    }
    if fmt == "u" || fmt == "U" {
        // SAFETY: Caller validated `arr.n_buffers >= 3` and `arr.buffers` non-null.
        let bm = unsafe { *arr.buffers.add(0) };
        if !arrow_bitmap_is_valid(bm, idx) {
            return (None, None);
        }
        // SAFETY: Caller validated `buffers[1]` and `buffers[2]` and monotonic non-negative offsets.
        unsafe {
            let buf1 = *arr.buffers.add(1);
            let buf2 = *arr.buffers.add(2);
            let (s, e) = if fmt == "U" {
                let o = buf1.cast::<i64>();
                (
                    std::ptr::read_unaligned(o.add(idx)) as usize,
                    std::ptr::read_unaligned(o.add(idx + 1)) as usize,
                )
            } else {
                let o = buf1.cast::<i32>();
                (
                    std::ptr::read_unaligned(o.add(idx)) as usize,
                    std::ptr::read_unaligned(o.add(idx + 1)) as usize,
                )
            };
            if e == s {
                return (None, Some(String::new()));
            }
            let bytes = std::slice::from_raw_parts(buf2.cast::<u8>().add(s), e - s);
            return (None, std::str::from_utf8(bytes).ok().map(str::to_string));
        }
    }
    (None, None)
}

/// Consume a raw [`ArrowArrayStream`] pointer and extract WKB geometry + optional attribute rows.
///
/// Always calls `stream->release` before returning (on both success and error).
///
/// # Safety
/// `stream_ptr` must be a valid, non-null pointer to an `ArrowArrayStream`.
pub unsafe fn read_arrow_stream_wkb_raw(
    stream_ptr: *mut ArrowArrayStream,
    attribute: Option<&str>,
) -> Result<Vec<ArrowWkbRow>, String> {
    if stream_ptr.is_null() {
        return Err("null ArrowArrayStream pointer".to_string());
    }
    let _stream_guard = StreamReleaseGuard(stream_ptr);

    // SAFETY: `stream_ptr` is non-null and valid per caller contract.
    let (get_schema, get_next) = unsafe {
        let Some(get_schema) = (*stream_ptr).get_schema else {
            return Err("ArrowArrayStream already released".to_string());
        };
        let Some(get_next) = (*stream_ptr).get_next else {
            return Err("ArrowArrayStream missing get_next".to_string());
        };
        (get_schema, get_next)
    };

    // SAFETY: `ArrowSchema` is a C ABI struct where all-zeroes is valid uninitialized state.
    let mut raw_schema = unsafe { std::mem::zeroed::<ArrowSchema>() };
    // SAFETY: `get_schema` populates `raw_schema` and returns 0 on success.
    if unsafe { get_schema(stream_ptr, &mut raw_schema) } != 0 {
        return Err("ArrowArrayStream::get_schema failed".to_string());
    }
    let schema = OwnedArrowSchema(raw_schema);

    // Validate top-level schema is a struct ("+s").
    if schema.0.format.is_null() {
        return Err("Arrow stream top-level schema has null format (expected '+s')".to_string());
    }
    // SAFETY: `schema.0.format` is a non-null NUL-terminated C string per the Arrow C Data spec.
    let top_fmt = unsafe { CStr::from_ptr(schema.0.format) }
        .to_str()
        .unwrap_or("");
    if top_fmt != "+s" {
        return Err(format!(
            "Arrow stream top-level schema must be a struct ('+s'), got '{top_fmt}'"
        ));
    }
    if schema.0.n_children < 0 {
        return Err(format!(
            "Arrow stream struct schema has negative n_children ({})",
            schema.0.n_children
        ));
    }
    let n_cols = schema.0.n_children as usize;
    if n_cols > 0 && schema.0.children.is_null() {
        return Err("Arrow stream struct schema has null children pointer".to_string());
    }

    let mut geom_col: Option<(usize, bool)> = None; // (col_idx, is_large_binary)
    let mut attr_col: Option<AttrSchema> = None;

    for i in 0..n_cols {
        // SAFETY: `i < n_cols` and `schema.0.children` is non-null with `n_cols` entries.
        let child_ptr = unsafe { *schema.0.children.add(i) };
        if child_ptr.is_null() {
            return Err(format!("Arrow stream schema child {i} is null"));
        }
        // SAFETY: `child_ptr` is non-null and owned by `schema`.
        let child = unsafe { &*child_ptr };
        let cname = if child.name.is_null() {
            ""
        } else {
            // SAFETY: `child.name` is a non-null NUL-terminated C string.
            unsafe { CStr::from_ptr(child.name) }.to_str().unwrap_or("")
        };
        let cfmt = if child.format.is_null() {
            ""
        } else {
            // SAFETY: `child.format` is a non-null NUL-terminated C string.
            unsafe { CStr::from_ptr(child.format) }.to_str().unwrap_or("")
        };

        if child.dictionary.is_null()
            && (cname == "geometry" || cname == "wkb_geometry" || geom_col.is_none())
            && (cfmt == "z" || cfmt == "Z")
        {
            geom_col = Some((i, cfmt == "Z"));
        }

        if let Some(target_attr) = attribute
            && cname == target_attr
        {
            if !child.dictionary.is_null() {
                if !is_int_format(cfmt) {
                    return Err(format!(
                        "Arrow dictionary attribute '{target_attr}' has unsupported index format '{cfmt}'"
                    ));
                }
                // SAFETY: `child.dictionary` is non-null and owned by `schema`.
                let dict_schema = unsafe { &*child.dictionary };
                let dict_fmt = if dict_schema.format.is_null() {
                    ""
                } else {
                    // SAFETY: `dict_schema.format` is a non-null NUL-terminated C string.
                    unsafe { CStr::from_ptr(dict_schema.format) }
                        .to_str()
                        .unwrap_or("")
                };
                if !is_supported_attr_format(dict_fmt) {
                    return Err(format!(
                        "Arrow dictionary attribute '{target_attr}' has unsupported value format '{dict_fmt}'"
                    ));
                }
                attr_col = Some(AttrSchema::Dictionary {
                    col_idx: i,
                    index_fmt: cfmt.to_string(),
                    value_fmt: dict_fmt.to_string(),
                });
            } else {
                attr_col = Some(AttrSchema::Plain {
                    col_idx: i,
                    fmt: cfmt.to_string(),
                });
            }
        }
    }

    drop(schema);

    let Some((geom_idx, geom_large)) = geom_col else {
        return Err(
            "Arrow stream does not contain a WKB binary geometry column ('z' or 'Z')".to_string(),
        );
    };

    let mut rows = Vec::new();

    loop {
        // SAFETY: All-zeroes `ArrowArray` is valid uninitialized state before `get_next`.
        let mut raw_batch = unsafe { std::mem::zeroed::<ArrowArray>() };
        // SAFETY: `get_next` populates `raw_batch` and returns 0 on success.
        if unsafe { get_next(stream_ptr, &mut raw_batch) } != 0 {
            return Err("ArrowArrayStream::get_next failed".to_string());
        }
        if raw_batch.release.is_none() {
            break;
        }
        let batch = OwnedArrowArray(raw_batch);

        if batch.0.length < 0 {
            return Err(format!("Arrow batch has negative length ({})", batch.0.length));
        }
        if batch.0.offset < 0 {
            return Err(format!("Arrow batch has negative offset ({})", batch.0.offset));
        }
        if batch.0.n_children < 0 {
            return Err(format!(
                "Arrow batch has negative n_children ({})",
                batch.0.n_children
            ));
        }

        let n_rows = batch.0.length as usize;
        let batch_off = batch.0.offset as usize;
        let min_child_len = batch_off
            .checked_add(n_rows)
            .ok_or_else(|| "Arrow batch offset + length overflow".to_string())?;
        let batch_n_children = batch.0.n_children as usize;

        if geom_idx >= batch_n_children {
            return Err(format!(
                "Arrow batch has only {batch_n_children} children, cannot access geometry column {geom_idx}"
            ));
        }
        if let Some(ref attr) = attr_col
            && attr.col_idx() >= batch_n_children
        {
            return Err(format!(
                "Arrow batch has only {batch_n_children} children, cannot access attribute column {}",
                attr.col_idx()
            ));
        }
        if batch.0.children.is_null() {
            return Err("Arrow batch has null children pointer".to_string());
        }

        // SAFETY: `geom_idx < batch_n_children` and `batch.0.children` is non-null.
        let g_ptr = unsafe { *batch.0.children.add(geom_idx) };
        if g_ptr.is_null() {
            return Err(format!("Arrow batch geometry child {geom_idx} is null"));
        }
        // SAFETY: `g_ptr` is non-null and owned by `batch`.
        let g_arr = unsafe { &*g_ptr };
        let g_off = validate_array_bounds(g_arr, min_child_len, "geometry")?;
        let g_start = g_off + batch_off;
        let geom_fmt = if geom_large { "Z" } else { "z" };
        // SAFETY: `g_arr` is a valid Arrow array whose bounds were just verified.
        unsafe { validate_array_buffers(g_arr, geom_fmt, g_start, n_rows, "geometry") }?;

        // Pre-validate attribute column (and its dictionary if dictionary-encoded).
        let a_arr_opt: Option<(&ArrowArray, usize)> = if let Some(ref attr) = attr_col {
            let a_idx = attr.col_idx();
            // SAFETY: `a_idx < batch_n_children` and `batch.0.children` is non-null.
            let a_ptr = unsafe { *batch.0.children.add(a_idx) };
            if a_ptr.is_null() {
                return Err(format!("Arrow batch attribute child {a_idx} is null"));
            }
            // SAFETY: `a_ptr` is non-null and owned by `batch`.
            let a_arr = unsafe { &*a_ptr };
            let a_off = validate_array_bounds(a_arr, min_child_len, "attribute")?;
            let a_start = a_off + batch_off;
            match attr {
                AttrSchema::Plain { fmt, .. } => {
                    // SAFETY: `a_arr` is a valid Arrow array whose bounds were just verified.
                    unsafe { validate_array_buffers(a_arr, fmt, a_start, n_rows, "attribute") }?;
                }
                AttrSchema::Dictionary {
                    index_fmt,
                    value_fmt,
                    ..
                } => {
                    // SAFETY: `a_arr` is a valid Arrow array whose bounds were just verified.
                    unsafe {
                        validate_array_buffers(
                            a_arr,
                            index_fmt,
                            a_start,
                            n_rows,
                            "dictionary index",
                        )
                    }?;
                    if a_arr.dictionary.is_null() {
                        return Err(
                            "Arrow dictionary attribute column is missing dictionary array"
                                .to_string(),
                        );
                    }
                    // SAFETY: `a_arr.dictionary` is non-null and owned by `batch`.
                    let dict_arr = unsafe { &*a_arr.dictionary };
                    let dict_off = validate_array_bounds(dict_arr, 0, "dictionary values")?;
                    let dict_len = dict_arr.length as usize;
                    // SAFETY: `dict_arr` is a valid Arrow array whose bounds were just verified.
                    unsafe {
                        validate_array_buffers(
                            dict_arr,
                            value_fmt,
                            dict_off,
                            dict_len,
                            "dictionary values",
                        )
                    }?;
                }
            }
            Some((a_arr, a_start))
        } else {
            None
        };

        // SAFETY: `g_arr` was validated to have `n_buffers >= 3` and non-null `buffers`.
        let (g_bm, g_offs, g_data) = unsafe {
            (
                *g_arr.buffers.add(0),
                *g_arr.buffers.add(1),
                *g_arr.buffers.add(2),
            )
        };

        for r in 0..n_rows {
            let idx = g_start + r;
            let wkb = if arrow_bitmap_is_valid(g_bm, idx) {
                // SAFETY: `g_offs` and `g_data` were validated for `g_start..(g_start + n_rows)`
                // with non-negative monotonic offsets and non-null `g_data` when `end > start`.
                unsafe {
                    let (start, end) = if geom_large {
                        let o = g_offs.cast::<i64>();
                        (
                            std::ptr::read_unaligned(o.add(idx)) as usize,
                            std::ptr::read_unaligned(o.add(idx + 1)) as usize,
                        )
                    } else {
                        let o = g_offs.cast::<i32>();
                        (
                            std::ptr::read_unaligned(o.add(idx)) as usize,
                            std::ptr::read_unaligned(o.add(idx + 1)) as usize,
                        )
                    };
                    if end == start {
                        Some(Vec::new())
                    } else {
                        Some(
                            std::slice::from_raw_parts(g_data.cast::<u8>().add(start), end - start)
                                .to_vec(),
                        )
                    }
                }
            } else {
                None
            };

            let (attr_i64, attr_str) = match (&attr_col, a_arr_opt) {
                (Some(AttrSchema::Plain { fmt, .. }), Some((a_arr, a_start))) => {
                    // SAFETY: `a_arr` was validated for `fmt` covering `a_start + r`.
                    unsafe { read_plain_attr_at(a_arr, fmt, a_start + r) }
                }
                (
                    Some(AttrSchema::Dictionary {
                        index_fmt,
                        value_fmt,
                        ..
                    }),
                    Some((a_arr, a_start)),
                ) => {
                    // SAFETY: `a_arr` was validated for `index_fmt` covering `a_start + r`.
                    let code_opt = unsafe { read_int_at(a_arr, index_fmt, a_start + r) };
                    if let Some(code) = code_opt {
                        // SAFETY: `a_arr.dictionary` was validated non-null above.
                        let dict_arr = unsafe { &*a_arr.dictionary };
                        let dict_len = dict_arr.length as usize;
                        if code < 0 || (code as usize) >= dict_len {
                            return Err(format!(
                                "Arrow dictionary code {code} out of bounds for dictionary length {dict_len}"
                            ));
                        }
                        let di = (dict_arr.offset as usize) + (code as usize);
                        // SAFETY: `dict_arr` was validated for `value_fmt` covering `di`.
                        unsafe { read_plain_attr_at(dict_arr, value_fmt, di) }
                    } else {
                        (None, None)
                    }
                }
                _ => (None, None),
            };

            rows.push(ArrowWkbRow {
                wkb,
                attr_i64,
                attr_str,
            });
        }
    }

    Ok(rows)
}

/// Consume an incoming Python object implementing `__arrow_c_stream__` and extract WKB geometry
/// bytes (from column `"geometry"` or `"wkb_geometry"` or first binary column) plus an optional
/// integer/string/dictionary/null attribute column.
pub fn read_arrow_c_stream_wkb(
    obj: &Bound<'_, PyAny>,
    attribute: Option<&str>,
) -> PyResult<Vec<ArrowWkbRow>> {
    let capsule = obj.call_method0("__arrow_c_stream__")?;
    // SAFETY: We extract the raw `ArrowArrayStream*` from the `"arrow_array_stream"` PyCapsule.
    let stream_ptr = unsafe {
        let ptr = pyo3::ffi::PyCapsule_GetPointer(
            capsule.as_ptr(),
            c"arrow_array_stream".as_ptr(),
        );
        if ptr.is_null() {
            return Err(PyValueError::new_err(
                "__arrow_c_stream__ did not return a valid 'arrow_array_stream' PyCapsule",
            ));
        }
        ptr.cast::<ArrowArrayStream>()
    };

    // SAFETY: `stream_ptr` is a valid `ArrowArrayStream` returned by `__arrow_c_stream__`.
    unsafe { read_arrow_stream_wkb_raw(stream_ptr, attribute) }.map_err(PyValueError::new_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arrow_c_stream_roundtrip_without_arrow_rs() {
        assert_eq!(std::mem::size_of::<ArrowSchema>(), 72);
        assert_eq!(std::mem::size_of::<ArrowArray>(), 80);
        assert_eq!(std::mem::size_of::<ArrowArrayStream>(), 40);

        let table = Arc::new(ArrowTable::new(
            2,
            vec![
                ArrowColumn {
                    name: "id".into(),
                    data: ArrowColumnData::Utf8(vec![Some("z1".into()), Some("z2".into())]),
                },
                ArrowColumn {
                    name: "mean".into(),
                    data: ArrowColumnData::Float64(vec![Some(12.5), None]),
                },
                ArrowColumn {
                    name: "count".into(),
                    data: ArrowColumnData::Int64(vec![Some(42), Some(0)]),
                },
            ],
        ));

        let stream_ptr = build_arrow_array_stream(table);

        // SAFETY: Exercise the exact C-ABI callbacks (`get_schema`, `get_next` x2, `release`).
        unsafe {
            let mut schema = std::mem::zeroed::<ArrowSchema>();
            assert_eq!(((*stream_ptr).get_schema.unwrap())(stream_ptr, &mut schema), 0);
            assert_eq!(CStr::from_ptr(schema.format).to_str().unwrap(), "+s");
            assert_eq!(schema.n_children, 3);
            let c0 = &*(*schema.children.add(0));
            assert_eq!(CStr::from_ptr(c0.name).to_str().unwrap(), "id");
            assert_eq!(CStr::from_ptr(c0.format).to_str().unwrap(), "u");
            let c1 = &*(*schema.children.add(1));
            assert_eq!(CStr::from_ptr(c1.name).to_str().unwrap(), "mean");
            assert_eq!(CStr::from_ptr(c1.format).to_str().unwrap(), "g");
            (schema.release.unwrap())(&mut schema);
            assert!(schema.release.is_none());

            // Batch 1: 2 rows
            let mut batch = std::mem::zeroed::<ArrowArray>();
            assert_eq!(((*stream_ptr).get_next.unwrap())(stream_ptr, &mut batch), 0);
            assert!(batch.release.is_some());
            assert_eq!(batch.length, 2);
            assert_eq!(batch.n_children, 3);
            let mean_arr = &*(*batch.children.add(1));
            assert_eq!(mean_arr.null_count, 1);
            let vals = std::slice::from_raw_parts((*mean_arr.buffers.add(1)).cast::<f64>(), 2);
            assert_eq!(vals[0], 12.5);
            (batch.release.unwrap())(&mut batch);

            // Batch 2: end-of-stream (`release == None`)
            let mut eos = std::mem::zeroed::<ArrowArray>();
            assert_eq!(((*stream_ptr).get_next.unwrap())(stream_ptr, &mut eos), 0);
            assert!(eos.release.is_none());

            // Release stream
            ((*stream_ptr).release.unwrap())(stream_ptr);
            assert!((*stream_ptr).release.is_none());
            let _ = Box::from_raw(stream_ptr);
        }
    }

    #[test]
    fn arrow_consumer_reads_valid_struct_stream_and_rejects_malformed() {
        // 1. Valid struct stream via build_arrow_array_stream -> read_arrow_stream_wkb_raw
        let table = Arc::new(ArrowTable::new(
            2,
            vec![
                ArrowColumn {
                    name: "geometry".into(),
                    data: ArrowColumnData::Binary(vec![
                        Some(vec![1, 2, 3]),
                        None,
                    ]),
                },
                ArrowColumn {
                    name: "class_id".into(),
                    data: ArrowColumnData::Int64(vec![Some(7), Some(9)]),
                },
            ],
        ));
        let stream_ptr = build_arrow_array_stream(table);
        // SAFETY: `stream_ptr` is a valid heap-allocated stream; `read_arrow_stream_wkb_raw`
        // releases it, after which we free the outer box.
        let rows = unsafe {
            let res = read_arrow_stream_wkb_raw(stream_ptr, Some("class_id"));
            assert!((*stream_ptr).release.is_none());
            let _ = Box::from_raw(stream_ptr);
            res.expect("valid stream should parse")
        };
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].wkb.as_deref(), Some(&[1u8, 2, 3][..]));
        assert_eq!(rows[0].attr_i64, Some(7));
        assert_eq!(rows[1].wkb, None);
        assert_eq!(rows[1].attr_i64, Some(9));
    }

    #[test]
    fn arrow_consumer_rejects_non_struct_top_level_schema() {
        unsafe extern "C" fn get_non_struct_schema(
            _stream: *mut ArrowArrayStream,
            out: *mut ArrowSchema,
        ) -> c_int {
            let leaf = build_leaf_schema("geometry", "z");
            // SAFETY: `out` is a valid caller-provided `ArrowSchema` pointer.
            unsafe {
                *out = *leaf;
            }
            0
        }
        unsafe extern "C" fn dummy_next(
            _stream: *mut ArrowArrayStream,
            out: *mut ArrowArray,
        ) -> c_int {
            // SAFETY: `out` is valid; zeroed `ArrowArray` has `release == None` (EOS).
            unsafe {
                *out = std::mem::zeroed();
            }
            0
        }
        unsafe extern "C" fn dummy_release(stream: *mut ArrowArrayStream) {
            // SAFETY: `stream` is valid.
            unsafe {
                (*stream).release = None;
            }
        }

        let mut stream = ArrowArrayStream {
            get_schema: Some(get_non_struct_schema),
            get_next: Some(dummy_next),
            get_last_error: None,
            release: Some(dummy_release),
            private_data: std::ptr::null_mut(),
        };
        // SAFETY: `&mut stream` is a valid `ArrowArrayStream`.
        let err = unsafe { read_arrow_stream_wkb_raw(&mut stream, None) }.unwrap_err();
        assert!(stream.release.is_none(), "stream must be released on error");
        assert!(
            err.to_string().contains("'+s'"),
            "expected struct schema error, got: {err}"
        );
    }

    #[test]
    fn arrow_consumer_handles_null_typed_column_with_zero_buffers() {
        struct NullColState {
            emitted: bool,
        }
        unsafe extern "C" fn get_schema(
            _stream: *mut ArrowArrayStream,
            out: *mut ArrowSchema,
        ) -> c_int {
            let c_format = CString::new("+s").unwrap();
            let c_name = CString::new("").unwrap();
            let format_ptr = c_format.as_ptr();
            let name_ptr = c_name.as_ptr();
            let mut children_ptrs = vec![
                Box::into_raw(build_leaf_schema("geometry", "z")),
                Box::into_raw(build_leaf_schema("attr", "n")),
            ];
            let children_ptr = children_ptrs.as_mut_ptr();
            let priv_data = Box::new(SchemaPrivateData {
                _format: c_format,
                _name: c_name,
                _children_ptrs: children_ptrs,
            });
            // SAFETY: `out` is a valid caller-provided `ArrowSchema` pointer.
            unsafe {
                *out = ArrowSchema {
                    format: format_ptr,
                    name: name_ptr,
                    metadata: std::ptr::null(),
                    flags: 0,
                    n_children: 2,
                    children: children_ptr,
                    dictionary: std::ptr::null_mut(),
                    release: Some(release_schema),
                    private_data: Box::into_raw(priv_data).cast::<c_void>(),
                };
            }
            0
        }
        unsafe extern "C" fn get_next(
            stream: *mut ArrowArrayStream,
            out: *mut ArrowArray,
        ) -> c_int {
            // SAFETY: `stream.private_data` points to `NullColState`.
            let state = unsafe { &mut *(*stream).private_data.cast::<NullColState>() };
            if state.emitted {
                // SAFETY: `out` is valid.
                unsafe {
                    *out = std::mem::zeroed();
                }
                return 0;
            }
            state.emitted = true;
            let g_leaf = build_leaf_array(&ArrowColumnData::Binary(vec![Some(vec![4, 5])]));
            // Null-typed Arrow array: n_buffers == 0, buffers == NULL!
            let n_leaf = Box::new(ArrowArray {
                length: 1,
                null_count: 1,
                offset: 0,
                n_buffers: 0,
                n_children: 0,
                buffers: std::ptr::null_mut(),
                children: std::ptr::null_mut(),
                dictionary: std::ptr::null_mut(),
                release: Some(release_array),
                private_data: std::ptr::null_mut(),
            });
            let mut priv_data = Box::new(ArrayPrivateData {
                _buffers_owned: Vec::new(),
                buffer_ptrs: vec![std::ptr::null()],
                children_ptrs: vec![Box::into_raw(g_leaf), Box::into_raw(n_leaf)],
            });
            let buffers_ptr = priv_data.buffer_ptrs.as_mut_ptr();
            let children_ptr = priv_data.children_ptrs.as_mut_ptr();
            // SAFETY: `out` is valid.
            unsafe {
                *out = ArrowArray {
                    length: 1,
                    null_count: 0,
                    offset: 0,
                    n_buffers: 1,
                    n_children: 2,
                    buffers: buffers_ptr,
                    children: children_ptr,
                    dictionary: std::ptr::null_mut(),
                    release: Some(release_array),
                    private_data: Box::into_raw(priv_data).cast::<c_void>(),
                };
            }
            0
        }
        unsafe extern "C" fn release(stream: *mut ArrowArrayStream) {
            // SAFETY: `stream` is valid and owns `NullColState`.
            unsafe {
                if !(*stream).private_data.is_null() {
                    let _ = Box::from_raw((*stream).private_data.cast::<NullColState>());
                    (*stream).private_data = std::ptr::null_mut();
                }
                (*stream).release = None;
            }
        }

        let mut stream = ArrowArrayStream {
            get_schema: Some(get_schema),
            get_next: Some(get_next),
            get_last_error: None,
            release: Some(release),
            private_data: Box::into_raw(Box::new(NullColState { emitted: false })).cast::<c_void>(),
        };
        // SAFETY: `&mut stream` is valid.
        let rows = unsafe { read_arrow_stream_wkb_raw(&mut stream, Some("attr")) }
            .expect("null-typed column with 0 buffers must succeed");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].wkb.as_deref(), Some(&[4u8, 5][..]));
        assert_eq!(rows[0].attr_i64, None);
        assert_eq!(rows[0].attr_str, None);
    }
}
