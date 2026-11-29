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
pub struct ArrowWkbRow {
    pub wkb: Option<Vec<u8>>,
    pub attr_i64: Option<i64>,
    pub attr_str: Option<String>,
}

fn arrow_bitmap_is_valid(bitmap_ptr: *const c_void, idx: usize) -> bool {
    if bitmap_ptr.is_null() {
        return true;
    }
    // SAFETY: Caller guarantees `bitmap_ptr` is a valid Arrow validity bitmap covering `idx`.
    let byte = unsafe { *bitmap_ptr.cast::<u8>().add(idx / 8) };
    (byte & (1u8 << (idx % 8))) != 0
}

/// Consume an incoming Python object implementing `__arrow_c_stream__` and extract WKB geometry
/// bytes (from column `"geometry"` or `"wkb_geometry"` or first binary column) plus an optional
/// integer/string attribute column.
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

    let mut rows = Vec::new();

    // SAFETY: `stream_ptr` is a valid `ArrowArrayStream` returned by `__arrow_c_stream__`.
    // We call `get_schema`, iterate `get_next` until `release == None`, and release schema,
    // each batch, and finally the stream itself.
    unsafe {
        let Some(get_schema) = (*stream_ptr).get_schema else {
            return Err(PyValueError::new_err("ArrowArrayStream already released"));
        };
        let Some(get_next) = (*stream_ptr).get_next else {
            return Err(PyValueError::new_err("ArrowArrayStream missing get_next"));
        };

        let mut schema = std::mem::zeroed::<ArrowSchema>();
        if get_schema(stream_ptr, &mut schema) != 0 {
            if let Some(rel) = (*stream_ptr).release {
                rel(stream_ptr);
            }
            return Err(PyValueError::new_err("ArrowArrayStream::get_schema failed"));
        }

        let n_cols = schema.n_children.max(0) as usize;
        let mut geom_col: Option<(usize, bool)> = None; // (col_idx, is_large_binary)
        let mut attr_col: Option<(usize, String)> = None;

        for i in 0..n_cols {
            let child = *schema.children.add(i);
            let cname = if (*child).name.is_null() {
                ""
            } else {
                CStr::from_ptr((*child).name).to_str().unwrap_or("")
            };
            let cfmt = if (*child).format.is_null() {
                ""
            } else {
                CStr::from_ptr((*child).format).to_str().unwrap_or("")
            };
            if (cname == "geometry" || cname == "wkb_geometry" || geom_col.is_none())
                && (cfmt == "z" || cfmt == "Z")
            {
                geom_col = Some((i, cfmt == "Z"));
            }
            if let Some(target_attr) = attribute
                && cname == target_attr
            {
                attr_col = Some((i, cfmt.to_string()));
            }
        }

        if let Some(rel) = schema.release {
            rel(&mut schema);
        }

        let Some((geom_idx, geom_large)) = geom_col else {
            if let Some(rel) = (*stream_ptr).release {
                rel(stream_ptr);
            }
            return Err(PyValueError::new_err(
                "Arrow stream does not contain a WKB binary geometry column ('z' or 'Z')",
            ));
        };

        loop {
            let mut batch = std::mem::zeroed::<ArrowArray>();
            if get_next(stream_ptr, &mut batch) != 0 {
                if let Some(rel) = (*stream_ptr).release {
                    rel(stream_ptr);
                }
                return Err(PyValueError::new_err("ArrowArrayStream::get_next failed"));
            }
            if batch.release.is_none() {
                break;
            }
            let n_rows = batch.length.max(0) as usize;
            let g_arr = &*(*batch.children.add(geom_idx));
            let g_off = g_arr.offset.max(0) as usize;
            let g_bm = *g_arr.buffers.add(0);
            let g_offs = *g_arr.buffers.add(1);
            let g_data = *g_arr.buffers.add(2);

            for r in 0..n_rows {
                let idx = g_off + r;
                let wkb = if arrow_bitmap_is_valid(g_bm, idx) {
                    let (start, end) = if geom_large {
                        let o = g_offs.cast::<i64>();
                        (*o.add(idx) as usize, *o.add(idx + 1) as usize)
                    } else {
                        let o = g_offs.cast::<i32>();
                        (*o.add(idx) as usize, *o.add(idx + 1) as usize)
                    };
                    if end >= start {
                        Some(std::slice::from_raw_parts(g_data.cast::<u8>().add(start), end - start).to_vec())
                    } else {
                        None
                    }
                } else {
                    None
                };

                let mut attr_i64 = None;
                let mut attr_str = None;
                if let Some((a_idx, ref a_fmt)) = attr_col {
                    let a_arr = &*(*batch.children.add(a_idx));
                    let ai = a_arr.offset.max(0) as usize + r;
                    let a_bm = *a_arr.buffers.add(0);
                    if arrow_bitmap_is_valid(a_bm, ai) {
                        let buf1 = *a_arr.buffers.add(1);
                        match a_fmt.as_str() {
                            "c" => attr_i64 = Some(i64::from(*buf1.cast::<i8>().add(ai))),
                            "C" => attr_i64 = Some(i64::from(*buf1.cast::<u8>().add(ai))),
                            "s" => attr_i64 = Some(i64::from(*buf1.cast::<i16>().add(ai))),
                            "S" => attr_i64 = Some(i64::from(*buf1.cast::<u16>().add(ai))),
                            "i" => attr_i64 = Some(i64::from(*buf1.cast::<i32>().add(ai))),
                            "I" => attr_i64 = Some(i64::from(*buf1.cast::<u32>().add(ai))),
                            "l" => attr_i64 = Some(*buf1.cast::<i64>().add(ai)),
                            "L" => attr_i64 = Some(*buf1.cast::<u64>().add(ai) as i64),
                            "u" | "U" => {
                                let buf2 = *a_arr.buffers.add(2);
                                let (s, e) = if a_fmt == "U" {
                                    let o = buf1.cast::<i64>();
                                    (*o.add(ai) as usize, *o.add(ai + 1) as usize)
                                } else {
                                    let o = buf1.cast::<i32>();
                                    (*o.add(ai) as usize, *o.add(ai + 1) as usize)
                                };
                                if e >= s {
                                    let bytes = std::slice::from_raw_parts(buf2.cast::<u8>().add(s), e - s);
                                    attr_str = std::str::from_utf8(bytes).ok().map(str::to_string);
                                }
                            }
                            _ => {}
                        }
                    }
                }

                rows.push(ArrowWkbRow {
                    wkb,
                    attr_i64,
                    attr_str,
                });
            }

            if let Some(rel) = batch.release {
                rel(&mut batch);
            }
        }

        if let Some(rel) = (*stream_ptr).release {
            rel(stream_ptr);
        }
    }

    Ok(rows)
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
}
