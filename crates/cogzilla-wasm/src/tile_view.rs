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
//!   [`WasmTileView::as_view`], [`WasmTileView::as_clamped_view`], or [`WasmTileView::as_f32_view`]
//!   re-reads the current `WebAssembly.Memory.buffer` so views can be re-acquired cleanly after
//!   buffer detachment.
//! - **Scoped consumption**: Prefer [`WasmTileView::with_view`] or
//!   [`WasmTileView::consume_and_free`] so the owner handle stays pinned on the WASM stack for the
//!   exact duration of synchronous consumption and raw `TypedArray` views never outlive `.free()`.
//!   Call [`WasmTileView::copy_to_owned`] whenever bytes must outlive `.free()` or transfer across
//!   `postMessage`.

use bytes::Bytes;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::JsCast;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
use crate::WasmError;
use crate::batch::BatchTileFormat;

/// Ensure `bytes` has exclusive backing storage (`O(1)` zero-copy when uniquely owned; copies only
/// shared or `from_static` buffers such as cached process-wide empty/nodata tiles).
pub fn ensure_exclusive_bytes(bytes: Bytes) -> Bytes {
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
pub fn align_bytes_4(bytes: Bytes) -> Bytes {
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

/// Convert a [`WasmError`] to a JS `Error` carrying `.code` (matching `browser_bindings::to_js_error`).
#[cfg(target_arch = "wasm32")]
pub(crate) fn view_js_error(err: WasmError) -> JsValue {
    let js_err = js_sys::Error::new(&err.message);
    let _ = js_sys::Reflect::set(
        js_err.as_ref(),
        &JsValue::from_str("name"),
        &JsValue::from_str("Error"),
    );
    let _ = js_sys::Reflect::set(
        js_err.as_ref(),
        &JsValue::from_str("code"),
        &JsValue::from_str(err.code),
    );
    js_err.into()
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
    /// Wrap a tile buffer with explicit format (`Png`, `Rgba`, or `F32`) and pixel dimensions,
    /// enforcing exclusive backing storage (and 4-byte alignment for `F32`).
    #[inline]
    pub fn with_format(bytes: Bytes, format: BatchTileFormat, width: u32, height: u32) -> Self {
        let prepared = match format {
            BatchTileFormat::F32 => align_bytes_4(bytes),
            BatchTileFormat::Png | BatchTileFormat::Rgba => ensure_exclusive_bytes(bytes),
        };
        Self {
            bytes: prepared,
            format,
            width,
            height,
        }
    }

    /// Wrap a 256×256 RGBA8 [`Bytes`] buffer with guaranteed exclusive backing (`O(1)` zero-copy
    /// when unique).
    #[inline]
    pub fn new(bytes: Bytes) -> Self {
        Self::with_format(bytes, BatchTileFormat::Rgba, 256, 256)
    }

    /// Wrap a 256×256 PNG [`Bytes`] buffer with guaranteed exclusive backing (`O(1)` zero-copy
    /// when unique).
    #[inline]
    pub fn new_png(bytes: Bytes) -> Self {
        Self::with_format(bytes, BatchTileFormat::Png, 256, 256)
    }

    /// Wrap a 256×256 raw little-endian `f32` tile buffer, guaranteeing both exclusive backing and
    /// 4-byte linear-memory alignment for zero-copy `Float32Array` views.
    #[inline]
    pub fn new_f32(bytes: Bytes) -> Self {
        Self::with_format(bytes, BatchTileFormat::F32, 256, 256)
    }

    /// Output format enum (`Png`, `Rgba`, or `F32`).
    #[inline]
    pub fn tile_format(&self) -> BatchTileFormat {
        self.format
    }

    /// Borrow the underlying byte slice on native or `wasm32` Rust callers.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Consume the handle and return the underlying exclusive [`Bytes`].
    #[inline]
    pub fn into_bytes(self) -> Bytes {
        self.bytes
    }

    /// Exact byte length as `usize`.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WasmTileView {
    /// Canonical lowercase tile format (`"png"`, `"rgba"`, or `"f32"`).
    pub fn format(&self) -> String {
        self.format.as_str().to_string()
    }

    /// Tile width in pixels (`256` for standard tiles; `K * 256` for horizontal strips).
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Tile height in pixels (`256`).
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Channel / plane count (`C` planes for `"f32"` `(C, H, W)` arrays; `4` RGBA channels for
    /// `"rgba"` and `"png"`).
    pub fn bands(&self) -> u32 {
        match self.format {
            BatchTileFormat::F32 => {
                let plane_bytes = (self.width as usize)
                    .saturating_mul(self.height as usize)
                    .saturating_mul(4);
                if plane_bytes == 0 || self.bytes.is_empty() {
                    1
                } else {
                    u32::try_from((self.bytes.len() / plane_bytes).max(1)).unwrap_or(1)
                }
            }
            BatchTileFormat::Rgba | BatchTileFormat::Png => 4,
        }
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
    if res.is_instance_of::<js_sys::Promise>()
        || ((res.is_object() || res.is_function())
            && js_sys::Reflect::get(res, &JsValue::from_str("then"))
                .is_ok_and(|t| t.is_function()))
    {
        return Err(view_js_error(WasmError::bad_request(
            "consume_and_free callback cannot return a Promise or thenable because the pinned WASM tile buffer is freed synchronously upon return",
        )));
    }
    let wasm_buf = current_wasm_memory_buffer();
    if js_sys::Object::is(res, &wasm_buf) {
        return Err(view_js_error(WasmError::bad_request(
            "consume_and_free callback cannot return the live WebAssembly.Memory buffer",
        )));
    }
    if js_sys::ArrayBuffer::is_view(res) {
        let backing = js_sys::Reflect::get(res, &JsValue::from_str("buffer"))?;
        if js_sys::Object::is(&backing, &wasm_buf) {
            return Err(view_js_error(WasmError::bad_request(
                "consume_and_free callback cannot return a view backed by WASM linear memory (copy via slice() / into_owned() if bytes must outlive the callback)",
            )));
        }
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl WasmTileView {
    /// Linear-memory byte offset of the pinned buffer (`0` when empty so dangling zero-length
    /// pointers never escape to JS `TypedArray` constructors).
    pub fn ptr(&self) -> u32 {
        if self.bytes.is_empty() {
            0
        } else {
            self.bytes.as_ptr() as u32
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

    /// Construct a live zero-copy `Uint8Array` view backed directly by WASM linear memory.
    ///
    /// Warning: the returned `Uint8Array` aliases WASM linear memory directly and MUST NOT be
    /// retained or read after calling `.free()`. Use [`Self::with_view`],
    /// [`Self::consume_and_free`], or [`Self::copy_to_owned`] for safe scoped or escaped access.
    pub fn as_view(&self) -> js_sys::Uint8Array {
        let buf = current_wasm_memory_buffer();
        js_sys::Uint8Array::new_with_byte_offset_and_length(&buf, self.ptr(), self.len())
    }

    /// Construct a live zero-copy `Uint8ClampedArray` view backed directly by WASM linear memory
    /// (for synchronous Canvas2D `putImageData` / `createImageBitmap` consumption before `.free()`).
    pub fn as_clamped_view(&self) -> js_sys::Uint8ClampedArray {
        let buf = current_wasm_memory_buffer();
        js_sys::Uint8ClampedArray::new_with_byte_offset_and_length(&buf, self.ptr(), self.len())
    }

    /// Construct a live zero-copy `Float32Array` view (`len() / 4` elements) over a 4-byte-aligned
    /// `f32` tile plane in WASM linear memory (rejecting non-`"f32"` views with `BAD_REQUEST`).
    pub fn as_f32_view(&self) -> Result<js_sys::Float32Array, JsValue> {
        if self.format != BatchTileFormat::F32 {
            return Err(view_js_error(WasmError::bad_request(format!(
                "as_f32_view requires tile format \"f32\" (tile format is {:?})",
                self.format.as_str()
            ))));
        }
        let byte_len = self.len();
        if !byte_len.is_multiple_of(4) {
            return Err(view_js_error(WasmError::bad_request(format!(
                "tile byte length ({byte_len}) is not a multiple of 4 for Float32Array view"
            ))));
        }
        let byte_ptr = self.ptr();
        if !byte_ptr.is_multiple_of(4) {
            return Err(view_js_error(WasmError::bad_request(format!(
                "tile linear-memory offset ({byte_ptr:#x}) is not 4-byte aligned for Float32Array view"
            ))));
        }
        let buf = current_wasm_memory_buffer();
        Ok(js_sys::Float32Array::new_with_byte_offset_and_length(
            &buf,
            byte_ptr,
            byte_len / 4,
        ))
    }

    /// Invoke `consumer(view)` while keeping `self` pinned on the WASM call stack so GC
    /// finalization cannot reclaim the backing [`Bytes`] mid-callback.
    pub fn with_view(&self, consumer: &js_sys::Function) -> Result<JsValue, JsValue> {
        let view = self.as_view();
        consumer.call1(&JsValue::NULL, &view)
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

    /// Copy the pinned tile bytes into an owned JS-heap `Uint8Array` and consume/free `self` in a
    /// single JS→WASM boundary crossing.
    pub fn into_owned(self) -> js_sys::Uint8Array {
        js_sys::Uint8Array::from(self.bytes.as_ref())
    }

    /// Copy an `"f32"` tile view into an owned JS-heap `Float32Array` and consume/free `self` in a
    /// single JS→WASM boundary crossing (rejecting non-`"f32"` views with `BAD_REQUEST`).
    pub fn into_owned_f32(self) -> Result<js_sys::Float32Array, JsValue> {
        let live = self.as_f32_view()?;
        Ok(js_sys::Float32Array::new(&live))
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
        assert_eq!(kept.as_ptr(), orig_ptr, "unique Vec-backed Bytes must stay zero-copy");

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

        let backing = Bytes::from(vec![
            10_u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120,
        ]);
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
    fn wasm_tile_view_new_and_new_f32_preserve_bytes_exclusivity_and_alignment() {
        let raw = Bytes::from(vec![1_u8, 2, 3, 4, 5, 6, 7, 8, 9]);
        let unaligned = raw.slice(1..9);
        let f32_view = WasmTileView::new_f32(unaligned.clone());
        assert_eq!(f32_view.byte_len(), 8);
        assert_eq!(f32_view.as_bytes(), &unaligned[..]);
        assert!((f32_view.as_bytes().as_ptr() as usize).is_multiple_of(4));

        let plain = WasmTileView::new_png(Bytes::from_static(b"\x89PNG"));
        assert_eq!(plain.byte_len(), 4);
        assert_eq!(plain.format(), "png");
        assert_eq!(plain.width(), 256);
        assert_eq!(plain.height(), 256);
        assert_eq!(plain.bands(), 4);
        assert_ne!(plain.as_bytes().as_ptr(), b"\x89PNG".as_ptr());
        assert_eq!(plain.into_bytes().as_ref(), b"\x89PNG");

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
