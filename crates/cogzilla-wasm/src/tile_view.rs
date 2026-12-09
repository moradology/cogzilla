//! Zero-copy pinned tile buffer view into WASM linear memory (`#1323`).
//!
//! Eliminates the avoidable WASM→JS heap allocation and `memcpy` (`js_sys::Uint8Array::from(...)`)
//! for synchronous consumers (WebGL `texImage2D` / `texSubImage2D`, Canvas2D `ImageData` /
//! `createImageBitmap`, custom shader/binary consumers) while preserving 100% safe Rust
//! (`#![forbid(unsafe_code)]`) and deterministic `.free()` / `[Symbol.dispose]` lifetime control.
//!
//! ### Safety, Exclusivity & `memory.grow()` Detachment Contract
//! - **Exclusive backing**: `cogzilla-kernel` caches process-wide static/shared empty PNG, RGBA,
//!   and `f32` buffers for transparent/nodata tiles. [`ensure_exclusive_bytes`] uses
//!   `Bytes::try_into_mut()` (`O(1)` zero-copy when refcount is 1) and clones shared/static slices
//!   so writable JS `TypedArray` views can never mutate shared renderer constants.
//! - **Pinned linear address across `memory.grow()`**: [`WasmTileView`] pins its exclusive
//!   [`Bytes`] at `[ptr() .. ptr() + len())` until `.free()` (or `[Symbol.dispose]()`) runs.
//!   WASM `memory.grow()` never relocates live allocations, while every call to
//!   `WasmTileView::as_view` or `WasmTileView::as_f32_view` re-reads the current `WebAssembly.Memory.buffer` so views can be re-acquired cleanly after
//!   buffer detachment.
//! - **Scoped consumption**: Prefer `WasmTileView::consume_and_free` so the owner handle stays
//!   pinned on the WASM stack for the exact duration of synchronous consumption and raw `TypedArray` views never outlive `.free()`.
//!   Call `WasmTileView::copy_to_owned` whenever bytes must outlive `.free()` or transfer across
//!   `postMessage`.

use bytes::Bytes;
use cogzilla_tiler::OutputFormat;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::JsCast;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

use crate::WasmError;
#[cfg(target_arch = "wasm32")]
use crate::browser_bindings::to_js_error;

/// Output encoding of a zero-copy tile view or of every tile in a batch render call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchTileFormat {
    /// 256×256 PNG (stored-block uncompressed zlib on `wasm32`).
    Png,
    /// 256×256 raw RGBA8 (`262,144` bytes per tile).
    Rgba,
    /// 256×256 raw little-endian `f32` plane(s) (`262,144` bytes per band, CHW order).
    F32,
}

impl BatchTileFormat {
    /// Parse `"png"`, `"rgba"`, or `"f32"` (case-insensitive, trimmed).
    pub fn parse(raw: &str) -> Result<Self, WasmError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "png" => Ok(Self::Png),
            "rgba" | "raw_rgba" | "rgba8" => Ok(Self::Rgba),
            "f32" | "raw_f32" | "float32" => Ok(Self::F32),
            _ => Err(WasmError::bad_request(format!(
                "invalid tile format {raw:?}; expected \"png\", \"rgba\", or \"f32\""
            ))),
        }
    }

    /// Canonical lowercase format identifier (`"png"`, `"rgba"`, or `"f32"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Rgba => "rgba",
            Self::F32 => "f32",
        }
    }

    /// Corresponding `cogzilla_tiler` raster [`OutputFormat`].
    #[inline]
    pub const fn to_output_format(self) -> OutputFormat {
        match self {
            Self::Png => OutputFormat::Png,
            Self::Rgba => OutputFormat::RawRgba,
            Self::F32 => OutputFormat::RawF32,
        }
    }
}

/// Ensure `bytes` has exclusive backing storage (`O(1)` zero-copy when uniquely owned; copies only
/// shared or `from_static` buffers such as cached process-wide `OnceLock<Bytes>` empty/nodata
/// tiles, so writable JS views can never mutate a shared singleton).
pub(crate) fn ensure_exclusive_bytes(bytes: Bytes) -> Bytes {
    if bytes.is_empty() {
        return bytes;
    }
    match bytes.try_into_mut() {
        Ok(unique) => unique.freeze(),
        Err(shared) => Bytes::from(shared.to_vec()),
    }
}

/// Ensure `bytes` has exclusive backing storage AND starts at a 4-byte-aligned address without
/// `unsafe` code (`#![forbid(unsafe_code)]`).
pub(crate) fn align_bytes_4(bytes: Bytes) -> Bytes {
    let bytes = ensure_exclusive_bytes(bytes);
    if bytes.is_empty() || (bytes.as_ptr() as usize).is_multiple_of(4) {
        return bytes;
    }
    let len = bytes.len();
    let mut buf = Vec::with_capacity(len + 3);
    let base = buf.as_ptr() as usize;
    let pad = (4 - (base & 3)) & 3;
    buf.resize(pad, 0);
    buf.extend_from_slice(&bytes);
    debug_assert_eq!(
        buf.as_ptr() as usize,
        base,
        "exact capacity reservation must not reallocate"
    );
    let aligned = Bytes::from(buf).slice(pad..pad + len);
    debug_assert!(
        (aligned.as_ptr() as usize).is_multiple_of(4),
        "aligned slice pointer must be 4-byte aligned"
    );
    aligned
}

/// Return the current `WebAssembly.Memory.prototype.buffer` (`ArrayBuffer`) in safe Rust.
#[cfg(target_arch = "wasm32")]
#[inline]
pub(crate) fn current_wasm_memory_buffer() -> JsValue {
    wasm_bindgen::memory()
        .unchecked_into::<js_sys::WebAssembly::Memory>()
        .buffer()
}

/// Build a `Float32Array` over `[ptr, ptr + len)` after validating the `"f32"` format and 4-byte
/// length/address alignment (shared by [`WasmTileView`] and `WasmTileBatch`).
#[cfg(target_arch = "wasm32")]
pub(crate) fn f32_view_at(
    format: BatchTileFormat,
    ptr: u32,
    len: u32,
) -> Result<js_sys::Float32Array, JsValue> {
    if format != BatchTileFormat::F32 {
        return Err(to_js_error(WasmError::bad_request(format!(
            "Float32Array view requires format \"f32\" (format is {:?})",
            format.as_str()
        ))));
    }
    if !len.is_multiple_of(4) || !ptr.is_multiple_of(4) {
        return Err(to_js_error(WasmError::bad_request(format!(
            "f32 tile at {ptr:#x} (+{len} bytes) is not 4-byte aligned"
        ))));
    }
    Ok(js_sys::Float32Array::new_with_byte_offset_and_length(
        &current_wasm_memory_buffer(),
        ptr,
        len / 4,
    ))
}

/// Pinned tile output buffer living in WASM linear memory for zero-copy JS `TypedArray` consumption
/// (`#1323`), carrying format and dimension metadata ready for `#1337`'s typed client wrapper.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[derive(Debug)]
pub struct WasmTileView {
    bytes: Bytes,
    format: BatchTileFormat,
    width: u32,
    height: u32,
}

impl WasmTileView {
    /// Wrap a tile buffer with explicit format and pixel dimensions, enforcing exclusive backing
    /// storage (and 4-byte alignment for `F32`).
    pub fn with_format(bytes: Bytes, format: BatchTileFormat, width: u32, height: u32) -> Self {
        let bytes = match format {
            BatchTileFormat::F32 => align_bytes_4(bytes),
            BatchTileFormat::Png | BatchTileFormat::Rgba => ensure_exclusive_bytes(bytes),
        };
        Self {
            bytes,
            format,
            width,
            height,
        }
    }

    /// Wrap a 256×256 RGBA8 buffer.
    #[inline]
    pub fn new_rgba(bytes: Bytes) -> Self {
        Self::with_format(bytes, BatchTileFormat::Rgba, 256, 256)
    }

    /// Wrap a 256×256 PNG buffer.
    #[inline]
    pub fn new_png(bytes: Bytes) -> Self {
        Self::with_format(bytes, BatchTileFormat::Png, 256, 256)
    }

    /// Wrap a 256×256 raw little-endian `f32` buffer (4-byte aligned for `Float32Array` views).
    #[inline]
    pub fn new_f32(bytes: Bytes) -> Self {
        Self::with_format(bytes, BatchTileFormat::F32, 256, 256)
    }

    /// Borrow the underlying byte slice.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Linear-memory byte offset of the pinned buffer (`0` when empty so dangling zero-length
    /// pointers never reach JS `TypedArray` constructors).
    #[cfg(target_arch = "wasm32")]
    fn ptr(&self) -> u32 {
        if self.bytes.is_empty() {
            0
        } else {
            self.bytes.as_ptr() as u32
        }
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WasmTileView {
    /// Canonical lowercase tile format (`"png"`, `"rgba"`, or `"f32"`).
    pub fn format(&self) -> String {
        self.format.as_str().to_string()
    }

    /// Tile width in pixels (`256` for standard tiles).
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Tile height in pixels (`256`).
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Channel / plane count (`C` planes for `"f32"` `(C, H, W)` arrays; `4` for `"rgba"`/`"png"`).
    pub fn bands(&self) -> u32 {
        match self.format {
            BatchTileFormat::F32 => {
                let plane_bytes = (self.width as usize)
                    .saturating_mul(self.height as usize)
                    .saturating_mul(4);
                let planes = self.bytes.len().checked_div(plane_bytes).unwrap_or(1);
                u32::try_from(planes.max(1)).unwrap_or(1)
            }
            BatchTileFormat::Rgba | BatchTileFormat::Png => 4,
        }
    }

    /// Byte length of the pinned tile payload.
    pub fn len(&self) -> u32 {
        u32::try_from(self.bytes.len()).unwrap_or(u32::MAX)
    }

    /// Returns `true` when the pinned payload contains zero bytes.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// Reject return values from [`WasmTileView::consume_and_free`] that would escape a dangling view
/// over freed WASM linear memory (`ArrayBuffer` / `ArrayBufferView` backed by `WebAssembly.Memory`)
/// or defer consumption past synchronous `.free()` (`Promise` / thenable).
#[cfg(target_arch = "wasm32")]
fn reject_escaped_wasm_view_or_thenable(res: &JsValue) -> Result<(), JsValue> {
    if res.is_null() || res.is_undefined() {
        return Ok(());
    }
    let reject = |msg: &str| Err(to_js_error(WasmError::bad_request(msg)));
    if res.is_instance_of::<js_sys::Promise>()
        || ((res.is_object() || res.is_function())
            && js_sys::Reflect::get(res, &JsValue::from_str("then")).is_ok_and(|t| t.is_function()))
    {
        return reject(
            "consume_and_free callback cannot return a Promise or thenable because the pinned WASM tile buffer is freed synchronously upon return",
        );
    }
    let wasm_buf = current_wasm_memory_buffer();
    if js_sys::Object::is(res, &wasm_buf) {
        return reject(
            "consume_and_free callback cannot return the live WebAssembly.Memory buffer",
        );
    }
    if js_sys::ArrayBuffer::is_view(res) {
        let backing = js_sys::Reflect::get(res, &JsValue::from_str("buffer"))?;
        if js_sys::Object::is(&backing, &wasm_buf) {
            return reject(
                "consume_and_free callback cannot return a view backed by WASM linear memory (copy via slice() / copy_to_owned() if bytes must outlive the callback)",
            );
        }
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl WasmTileView {
    /// Live zero-copy `Uint8Array` view backed directly by WASM linear memory.
    ///
    /// The view aliases WASM memory: re-acquire it after `memory.grow()` and never read it after
    /// `.free()`. Use [`Self::consume_and_free`] or [`Self::copy_to_owned`] for safe access.
    pub fn as_view(&self) -> js_sys::Uint8Array {
        let buf = current_wasm_memory_buffer();
        js_sys::Uint8Array::new_with_byte_offset_and_length(&buf, self.ptr(), self.len())
    }

    /// Live zero-copy `Float32Array` view (`len() / 4` elements) over a 4-byte-aligned `"f32"`
    /// tile (rejecting other formats with `BAD_REQUEST`).
    pub fn as_f32_view(&self) -> Result<js_sys::Float32Array, JsValue> {
        f32_view_at(self.format, self.ptr(), self.len())
    }

    /// Invoke `consumer(view)` with a live zero-copy `Uint8Array` and deterministically free `self`
    /// immediately upon return (even if `consumer` throws) in a single JS→WASM call.
    ///
    /// Rejects with `BAD_REQUEST` (after freeing `self`) if `consumer` returns a `Promise`/thenable
    /// or any `ArrayBuffer`/`ArrayBufferView` backed by WASM linear memory so dangling views over
    /// freed WASM memory can never escape to the caller.
    pub fn consume_and_free(self, consumer: &js_sys::Function) -> Result<JsValue, JsValue> {
        let view = self.as_view();
        let res = consumer.call1(&JsValue::NULL, &view)?;
        reject_escaped_wasm_view_or_thenable(&res)?;
        Ok(res)
    }

    /// Copy the pinned tile bytes into an independent JS-heap `Uint8Array` whose `ArrayBuffer`
    /// survives both WASM `memory.grow()` and `.free()`.
    pub fn copy_to_owned(&self) -> js_sys::Uint8Array {
        js_sys::Uint8Array::from(self.bytes.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ensure_exclusive_bytes_is_zero_copy_when_unique_and_isolates_shared_or_static_buffers() {
        let unique_vec = vec![7_u8; 64];
        let orig_ptr = unique_vec.as_ptr();
        let unique = Bytes::from(unique_vec);
        let kept = ensure_exclusive_bytes(unique);
        assert_eq!(
            kept.as_ptr(),
            orig_ptr,
            "unique Vec-backed Bytes must stay zero-copy"
        );

        let shared_a = Bytes::from(vec![9_u8; 64]);
        let shared_b = shared_a.clone();
        let isolated = ensure_exclusive_bytes(shared_b);
        assert_ne!(
            isolated.as_ptr(),
            shared_a.as_ptr(),
            "shared Bytes must be isolated so JS view writes cannot corrupt shared caches"
        );
        assert_eq!(&isolated[..], &shared_a[..]);

        let static_buf = Bytes::from_static(b"STATIC_EMPTY_TILE");
        let isolated_static = ensure_exclusive_bytes(static_buf);
        assert_ne!(isolated_static.as_ptr(), b"STATIC_EMPTY_TILE".as_ptr());
        assert_eq!(&isolated_static[..], b"STATIC_EMPTY_TILE");
    }

    #[test]
    fn align_bytes_4_is_zero_copy_when_unique_aligned_and_fixes_unaligned_slices() {
        let empty = Bytes::new();
        assert!(align_bytes_4(empty).is_empty());

        let backing = Bytes::from(vec![10_u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]);
        for shift in 0..4 {
            let sub = backing.slice(shift..shift + 8);
            let fixed = align_bytes_4(sub.clone());
            assert_eq!(&fixed[..], &sub[..]);
            assert!(
                (fixed.as_ptr() as usize).is_multiple_of(4),
                "shift={shift} produced unaligned pointer {:p}",
                fixed.as_ptr()
            );
            assert_ne!(
                fixed.as_ptr(),
                sub.as_ptr(),
                "shared backing slice must also be detached from `backing`"
            );
        }
    }

    #[test]
    fn wasm_tile_view_constructors_preserve_bytes_exclusivity_and_alignment() {
        let raw = Bytes::from(vec![1_u8, 2, 3, 4, 5, 6, 7, 8, 9]);
        let unaligned = raw.slice(1..9);
        let f32_view = WasmTileView::new_f32(unaligned.clone());
        assert_eq!(f32_view.len(), 8);
        assert_eq!(f32_view.as_bytes(), &unaligned[..]);
        assert!((f32_view.as_bytes().as_ptr() as usize).is_multiple_of(4));

        let plain = WasmTileView::new_png(Bytes::from_static(b"\x89PNG"));
        assert_eq!(plain.len(), 4);
        assert_eq!(plain.format(), "png");
        assert_eq!(plain.width(), 256);
        assert_eq!(plain.height(), 256);
        assert_eq!(plain.bands(), 4);
        assert_ne!(plain.as_bytes().as_ptr(), b"\x89PNG".as_ptr());
        assert_eq!(plain.as_bytes(), b"\x89PNG");

        let multi_f32 = WasmTileView::new_f32(Bytes::from(vec![0_u8; 256 * 256 * 4 * 3]));
        assert_eq!(multi_f32.format(), "f32");
        assert_eq!(multi_f32.bands(), 3);

        let strip = WasmTileView::with_format(
            Bytes::from(vec![0_u8; 512 * 256 * 4]),
            BatchTileFormat::Rgba,
            512,
            256,
        );
        assert_eq!(strip.format(), "rgba");
        assert_eq!(strip.width(), 512);
        assert_eq!(strip.height(), 256);
        assert_eq!(strip.bands(), 4);
    }
}
