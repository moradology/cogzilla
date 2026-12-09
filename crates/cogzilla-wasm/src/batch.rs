//! Batched viewport tile rendering result & zero-copy layout primitives (`#1323`).
//!
//! Amortizes JS↔WASM boundary crossings, URL string copies, `Promise` allocations, option-handle
//! lookups, dataset reader opens, `TileMatrixSet` resolution, and `RenderPlan` construction across
//! an entire viewport of tiles.
//!
//! ### Storage & Zero-Copy Design
//! - **Zero gather-copy per-slot pinning (`BatchStorage::Slots`)**: Immediately after rendering,
//!   each successful tile's exclusive, 4-byte-aligned [`Bytes`] buffer is retained directly in its
//!   slot with **zero** WASM→WASM gather `memcpy` and **zero** WASM→JS copy. Per-tile consumers
//!   calling [`WasmTileBatch::tile_view`], [`WasmTileBatch::tile_clamped_view`],
//!   [`WasmTileBatch::tile_f32_view`], [`WasmTileBatch::with_tile_view`], or
//!   [`WasmTileBatch::tile_ptr`] pay `0` copies end-to-end (`1×` payload memory high-water mark).
//! - **On-demand 4-byte-aligned contiguous arena (`BatchStorage::Packed`)**: Bulk consumers that
//!   request [`WasmTileBatch::payload_view`], [`WasmTileBatch::payload_ptr`], or
//!   [`WasmTileBatch::copy_payload`] materialize one contiguous 4-byte-aligned arena lazily on
//!   first call (adopting single-tile batches with `0` copies). Borrowed slots are tracked
//!   individually (`[AtomicU64; 4]` bitset with `Acquire`/`Release` ordering) so **only** the
//!   specific slot(s) whose live view/pointer (`tile_view`, `tile_clamped_view`, `tile_f32_view`,
//!   `tile_ptr`, `with_tile_view`) was previously handed out are retained in `retired_slots` until
//!   `.free()`, while all unborrowed slot buffers release immediately during packing. Note that
//!   `payload_view()` packs a snapshot of the slot bytes at pack time: mutating a pre-pack
//!   `tile_view(i)` in-place after `payload_view()` has materialized does not retroactively mutate
//!   `payload_view()` (and vice versa).
//! - **Private tamper-proof metadata**: Authoritative per-slot offsets, lengths, statuses, and
//!   error details remain strictly private inside Rust; JS `offsets()`, `lengths()`, and
//!   `statuses()` return compact owned `TypedArray` snapshots (`16 B/tile` total).

use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_tiler::OutputFormat;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

use crate::WasmError;
use crate::tile_view::align_bytes_4;
#[cfg(target_arch = "wasm32")]
use crate::tile_view::{current_wasm_memory_buffer, view_js_error};

/// Maximum number of tiles permitted in a single `render_tiles_batch*` call.
pub const MAX_BATCH_TILES: usize = 256;

/// Hard aggregate payload byte budget for a single `render_tiles_batch*` call (128 MiB).
pub const MAX_BATCH_OUTPUT_BYTES: usize = 128 * 1024 * 1024;

/// Maximum number of tile render futures polled concurrently inside a single async I/O batch attempt.
pub const DEFAULT_BATCH_CONCURRENCY: usize = 32;

/// Per-tile status code: tile rendered successfully.
pub const BATCH_TILE_OK: u8 = 0;
/// Per-tile status code: invalid tile coordinate or request parameter (`BAD_REQUEST`).
pub const BATCH_TILE_BAD_REQUEST: u8 = 1;
/// Per-tile status code: tile outside dataset coverage or missing resource (`NOT_FOUND`).
pub const BATCH_TILE_NOT_FOUND: u8 = 2;
/// Per-tile status code: unsupported codec/crs/operation (`UNSUPPORTED`).
pub const BATCH_TILE_UNSUPPORTED: u8 = 3;
/// Per-tile status code: output size exceeded budget (`OUTPUT_LIMIT_EXCEEDED`).
pub const BATCH_TILE_OUTPUT_LIMIT_EXCEEDED: u8 = 4;
/// Per-tile status code: upstream transport/HTTP failure (`IO_ERROR`).
pub const BATCH_TILE_IO_ERROR: u8 = 5;
/// Per-tile status code: internal decoding/rendering failure (`INTERNAL`).
pub const BATCH_TILE_INTERNAL: u8 = 6;

/// Map a [`WasmError`] `.code` string to a compact `u8` batch slot status code (`1..=6`).
#[inline]
pub fn classify_batch_error_status(code: &str) -> u8 {
    match code {
        WasmError::BAD_REQUEST => BATCH_TILE_BAD_REQUEST,
        WasmError::NOT_FOUND => BATCH_TILE_NOT_FOUND,
        WasmError::UNSUPPORTED => BATCH_TILE_UNSUPPORTED,
        WasmError::OUTPUT_LIMIT_EXCEEDED => BATCH_TILE_OUTPUT_LIMIT_EXCEEDED,
        WasmError::IO_ERROR => BATCH_TILE_IO_ERROR,
        _ => BATCH_TILE_INTERNAL,
    }
}

/// Output encoding requested for every tile in a batch render call.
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
                "invalid batch tile format {raw:?}; expected \"png\", \"rgba\", or \"f32\""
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

/// Validate and unpack a flat `[z0, x0, y0, z1, x1, y1, ...]` coordinate slice into `[z, x, y]`
/// triples, enforcing [`MAX_BATCH_TILES`].
pub fn parse_packed_tile_coords(flat: &[u32]) -> Result<Vec<[u32; 3]>, WasmError> {
    if !flat.len().is_multiple_of(3) {
        return Err(WasmError::bad_request(format!(
            "packed batch coordinates length ({}) must be a multiple of 3 ([z, x, y, ...])",
            flat.len()
        )));
    }
    let tile_count = flat.len() / 3;
    if tile_count > MAX_BATCH_TILES {
        return Err(WasmError::bad_request(format!(
            "batch tile count ({tile_count}) exceeds maximum supported batch size ({MAX_BATCH_TILES})"
        )));
    }
    let mut out = Vec::with_capacity(tile_count);
    for tri in flat.chunks_exact(3) {
        out.push([tri[0], tri[1], tri[2]]);
    }
    Ok(out)
}

/// Snapshot a JS `Uint32Array` of packed `[z, x, y, ...]` triples **after** validating its length
/// in JS space so oversized inputs are rejected in `O(1)` before any WASM linear-memory allocation.
///
/// If `coords` itself views `WebAssembly.Memory.buffer`, clones the bounded (`<= 3 KiB`) slice onto
/// the JS heap **before** allocating `Vec<u32>` in WASM linear memory so `memory.grow()` during
/// allocation can never detach `coords` prior to `copy_to`.
#[cfg(target_arch = "wasm32")]
pub(crate) fn snapshot_js_tile_coords(
    coords: &js_sys::Uint32Array,
) -> Result<Vec<[u32; 3]>, WasmError> {
    let raw_len = coords.length() as usize;
    if !raw_len.is_multiple_of(3) {
        return Err(WasmError::bad_request(format!(
            "packed batch coordinates length ({raw_len}) must be a multiple of 3 ([z, x, y, ...])"
        )));
    }
    let tile_count = raw_len / 3;
    if tile_count > MAX_BATCH_TILES {
        return Err(WasmError::bad_request(format!(
            "batch tile count ({tile_count}) exceeds maximum supported batch size ({MAX_BATCH_TILES})"
        )));
    }
    if raw_len == 0 {
        return Ok(Vec::new());
    }
    let wasm_backed = js_sys::Object::is(&coords.buffer().into(), &current_wasm_memory_buffer());
    let owned_js_copy;
    let src = if wasm_backed {
        owned_js_copy = coords.slice(0, coords.length());
        &owned_js_copy
    } else {
        coords
    };
    let mut flat = vec![0_u32; raw_len];
    src.copy_to(&mut flat);
    parse_packed_tile_coords(&flat)
}

#[derive(Debug)]
enum BatchStorage {
    Slots(Vec<Option<Bytes>>),
    Packed {
        payload: Bytes,
        offsets: Vec<u32>,
        /// Keeps pre-pack per-slot `Bytes` allocations alive until `WasmTileBatch` is dropped
        /// whenever any per-slot view/pointer was issued prior to `ensure_packed()`, preventing
        /// `dlmalloc` from recycling those addresses while previously returned JS `TypedArray`
        /// views remain live (`#1323`).
        #[allow(dead_code)]
        retired_slots: Vec<Bytes>,
    },
}

#[cfg(target_arch = "wasm32")]
type StorageCell = std::cell::RefCell<BatchStorage>;
#[cfg(not(target_arch = "wasm32"))]
type StorageCell = std::sync::RwLock<BatchStorage>;

fn new_storage_cell(storage: BatchStorage) -> StorageCell {
    #[cfg(target_arch = "wasm32")]
    {
        std::cell::RefCell::new(storage)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::sync::RwLock::new(storage)
    }
}

/// Compute the exact 4-byte-padded contiguous payload size and per-slot offsets for `lengths` &
/// `statuses`.
fn compute_packed_offsets_and_len(
    lengths: &[u32],
    statuses: &[u8],
) -> Result<(Vec<u32>, usize), WasmError> {
    let mut offsets = vec![0_u32; lengths.len()];
    let mut cursor: usize = 0;
    for i in 0..lengths.len() {
        if statuses[i] != BATCH_TILE_OK {
            continue;
        }
        let pad = (4 - (cursor & 3)) & 3;
        let aligned_start = cursor.checked_add(pad).ok_or_else(|| {
            WasmError::new(
                WasmError::OUTPUT_LIMIT_EXCEEDED,
                "batch payload offset overflow",
            )
        })?;
        let end = aligned_start
            .checked_add(lengths[i] as usize)
            .ok_or_else(|| {
                WasmError::new(
                    WasmError::OUTPUT_LIMIT_EXCEEDED,
                    "batch payload size overflow",
                )
            })?;
        if end > MAX_BATCH_OUTPUT_BYTES {
            return Err(WasmError::new(
                WasmError::OUTPUT_LIMIT_EXCEEDED,
                format!(
                    "batch output ({end} bytes) exceeds batch limit ({MAX_BATCH_OUTPUT_BYTES} bytes)"
                ),
            ));
        }
        offsets[i] = u32::try_from(aligned_start).map_err(|_| {
            WasmError::new(
                WasmError::OUTPUT_LIMIT_EXCEEDED,
                "batch payload offset exceeds u32::MAX",
            )
        })?;
        cursor = end;
    }
    Ok((offsets, cursor))
}

/// Incremental zero-gather-copy batch builder enforcing [`MAX_BATCH_OUTPUT_BYTES`].
pub(crate) struct BatchAssembler {
    format: BatchTileFormat,
    slots: Vec<Option<Bytes>>,
    lengths: Vec<u32>,
    statuses: Vec<u8>,
    errors: Vec<Option<WasmError>>,
    ok_count: usize,
    running_aligned_bytes: usize,
}

impl BatchAssembler {
    pub(crate) fn with_tile_count(
        tile_count: usize,
        format: BatchTileFormat,
        upfront_required_bytes: usize,
    ) -> Result<Self, WasmError> {
        if upfront_required_bytes > MAX_BATCH_OUTPUT_BYTES {
            return Err(WasmError::new(
                WasmError::OUTPUT_LIMIT_EXCEEDED,
                format!(
                    "batch output ({upfront_required_bytes} bytes) exceeds batch limit ({MAX_BATCH_OUTPUT_BYTES} bytes)"
                ),
            ));
        }
        Ok(Self {
            format,
            slots: vec![None; tile_count],
            lengths: vec![0; tile_count],
            statuses: vec![BATCH_TILE_OK; tile_count],
            errors: vec![None; tile_count],
            ok_count: 0,
            running_aligned_bytes: 0,
        })
    }

    /// Pin an exclusive, 4-byte-aligned [`Bytes`] tile output into slot `index` with zero gather
    /// copy.
    pub(crate) fn put_ok_bytes(&mut self, index: usize, tile_bytes: Bytes) -> Result<(), WasmError> {
        // Account for worst-case 4-byte inter-slot padding regardless of completion order.
        let padded_tile = tile_bytes.len().checked_add(3).map(|n| n & !3).ok_or_else(|| {
            WasmError::new(
                WasmError::OUTPUT_LIMIT_EXCEEDED,
                "tile byte size overflow",
            )
        })?;
        let next_running = self
            .running_aligned_bytes
            .checked_add(padded_tile)
            .ok_or_else(|| {
                WasmError::new(
                    WasmError::OUTPUT_LIMIT_EXCEEDED,
                    "batch payload size overflow",
                )
            })?;
        // Use exact unpadded bound when checking single or final packed size.
        if next_running.saturating_sub(3) > MAX_BATCH_OUTPUT_BYTES {
            return Err(WasmError::new(
                WasmError::OUTPUT_LIMIT_EXCEEDED,
                format!(
                    "batch output exceeds batch limit ({MAX_BATCH_OUTPUT_BYTES} bytes)"
                ),
            ));
        }
        let len_u32 = u32::try_from(tile_bytes.len()).map_err(|_| {
            WasmError::new(
                WasmError::OUTPUT_LIMIT_EXCEEDED,
                "tile byte length exceeds u32::MAX",
            )
        })?;
        let aligned = align_bytes_4(tile_bytes);
        self.slots[index] = Some(aligned);
        self.lengths[index] = len_u32;
        self.statuses[index] = BATCH_TILE_OK;
        self.errors[index] = None;
        self.ok_count += 1;
        self.running_aligned_bytes = next_running;
        Ok(())
    }

    /// Record a classified per-tile failure into slot `index`.
    pub(crate) fn put_err(&mut self, index: usize, err: WasmError) {
        self.slots[index] = None;
        self.lengths[index] = 0;
        self.statuses[index] = classify_batch_error_status(err.code);
        self.errors[index] = Some(err);
    }

    /// Finalize into a [`WasmTileBatch`], validating exact input-order packed offsets & total byte
    /// budget without copying tile payloads.
    pub(crate) fn finish(self) -> Result<WasmTileBatch, WasmError> {
        let (offsets, packed_len) =
            compute_packed_offsets_and_len(&self.lengths, &self.statuses)?;
        // Zero-copy fast path for 0 or 1 successful slot: already contiguous!
        let storage = if self.ok_count == 0 {
            BatchStorage::Packed {
                payload: Bytes::new(),
                offsets: offsets.clone(),
                retired_slots: Vec::new(),
            }
        } else if self.ok_count == 1 {
            let mut slots = self.slots;
            let single = slots
                .iter_mut()
                .find_map(Option::take)
                .unwrap_or_default();
            BatchStorage::Packed {
                payload: single,
                offsets: offsets.clone(),
                retired_slots: Vec::new(),
            }
        } else {
            BatchStorage::Slots(self.slots)
        };
        Ok(WasmTileBatch {
            format: self.format,
            storage: new_storage_cell(storage),
            slot_views_issued: new_slot_view_bitset(),
            planned_offsets: offsets,
            packed_byte_len: packed_len,
            lengths: self.lengths,
            statuses: self.statuses,
            errors: self.errors,
            ok_count: self.ok_count,
        })
    }
}

const SLOT_VIEW_WORDS: usize = MAX_BATCH_TILES.div_ceil(64);

#[inline]
const fn new_slot_view_bitset() -> [AtomicU64; SLOT_VIEW_WORDS] {
    [const { AtomicU64::new(0) }; SLOT_VIEW_WORDS]
}

/// Pinned batched tile render result supporting zero-copy per-tile views (`tile_view(i)`) AND
/// on-demand contiguous 4-byte-aligned arena views (`payload_view()` + `offsets()`) (`#1323`).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[derive(Debug)]
pub struct WasmTileBatch {
    format: BatchTileFormat,
    storage: StorageCell,
    slot_views_issued: [AtomicU64; SLOT_VIEW_WORDS],
    planned_offsets: Vec<u32>,
    packed_byte_len: usize,
    lengths: Vec<u32>,
    statuses: Vec<u8>,
    errors: Vec<Option<WasmError>>,
    ok_count: usize,
}

impl WasmTileBatch {
    /// Construct an empty batch result for zero coordinates.
    pub fn empty(format: BatchTileFormat) -> Self {
        Self {
            format,
            storage: new_storage_cell(BatchStorage::Packed {
                payload: Bytes::new(),
                offsets: Vec::new(),
                retired_slots: Vec::new(),
            }),
            slot_views_issued: new_slot_view_bitset(),
            planned_offsets: Vec::new(),
            packed_byte_len: 0,
            lengths: Vec::new(),
            statuses: Vec::new(),
            errors: Vec::new(),
            ok_count: 0,
        }
    }

    #[cfg(any(test, target_arch = "wasm32"))]
    #[inline]
    fn mark_slot_view_issued(&self, index: usize) {
        if let Some(word) = self.slot_views_issued.get(index / 64) {
            word.fetch_or(1_u64 << (index & 63), Ordering::Release);
        }
    }

    #[inline]
    fn is_slot_view_issued(&self, index: usize) -> bool {
        self.slot_views_issued
            .get(index / 64)
            .is_some_and(|w| (w.load(Ordering::Acquire) & (1_u64 << (index & 63))) != 0)
    }

    /// Output format used to produce this batch.
    #[inline]
    pub fn batch_format(&self) -> BatchTileFormat {
        self.format
    }

    /// Planned input-order byte offsets into the contiguous payload arena.
    #[inline]
    pub fn offsets_slice(&self) -> &[u32] {
        &self.planned_offsets
    }

    /// Per-slot byte lengths.
    #[inline]
    pub fn lengths_slice(&self) -> &[u32] {
        &self.lengths
    }

    /// Per-slot status codes (`0 = OK`, `1..=6` on error).
    #[inline]
    pub fn statuses_slice(&self) -> &[u8] {
        &self.statuses
    }

    /// Return the structured [`WasmError`] for failed slot `index`, or `None` if slot `index`
    /// succeeded.
    pub fn tile_error(&self, index: usize) -> Result<Option<&WasmError>, WasmError> {
        self.check_index(index)?;
        Ok(self.errors[index].as_ref())
    }

    /// Return a cloned [`Bytes`] slice for slot `index` (`O(1)` refcount clone, zero copy), or its
    /// [`WasmError`] if slot `index` failed.
    pub fn tile_bytes(&self, index: usize) -> Result<Bytes, WasmError> {
        self.check_ok_slot(index)?;
        let len = self.lengths[index] as usize;
        self.with_storage_read(|st| match st {
            BatchStorage::Slots(slots) => slots[index]
                .as_ref()
                .cloned()
                .ok_or_else(|| WasmError::internal("missing batch slot buffer")),
            BatchStorage::Packed { payload, offsets, .. } => {
                let off = offsets[index] as usize;
                let end = off
                    .checked_add(len)
                    .filter(|&e| e <= payload.len())
                    .ok_or_else(|| WasmError::internal("corrupt packed slot bounds"))?;
                Ok(payload.slice(off..end))
            }
        })
    }

    /// Materialize (if not yet packed) and return the contiguous 4-byte-aligned payload [`Bytes`]
    /// (`O(1)` refcount clone once packed).
    pub fn payload_bytes(&self) -> Result<Bytes, WasmError> {
        self.ensure_packed()?;
        self.with_storage_read(|st| match st {
            BatchStorage::Packed { payload, .. } => Ok(payload.clone()),
            BatchStorage::Slots(_) => unreachable!("ensure_packed transitions to Packed"),
        })
    }

    /// Returns `true` when the contiguous arena has already been materialized.
    pub fn is_packed(&self) -> bool {
        self.with_storage_read(|st| matches!(st, BatchStorage::Packed { .. }))
    }

    fn with_storage_read<R>(&self, f: impl FnOnce(&BatchStorage) -> R) -> R {
        #[cfg(target_arch = "wasm32")]
        {
            f(&self.storage.borrow())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            f(&self.storage.read().unwrap_or_else(|e| e.into_inner()))
        }
    }

    fn ensure_packed(&self) -> Result<(), WasmError> {
        if self.is_packed() {
            return Ok(());
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(self.packed_byte_len.saturating_add(3))
            .map_err(|_| {
                WasmError::new(
                    WasmError::OUTPUT_LIMIT_EXCEEDED,
                    format!(
                        "failed to allocate {} bytes for contiguous batch arena",
                        self.packed_byte_len
                    ),
                )
            })?;
        let base = buf.as_ptr() as usize;
        let lead_pad = (4 - (base & 3)) & 3;
        if lead_pad > 0 {
            buf.resize(lead_pad, 0);
        }

        #[cfg(target_arch = "wasm32")]
        let mut guard = self.storage.borrow_mut();
        #[cfg(not(target_arch = "wasm32"))]
        let mut guard = self.storage.write().unwrap_or_else(|e| e.into_inner());

        if let BatchStorage::Slots(slots) = &mut *guard {
            for (i, slot) in slots.iter().enumerate() {
                if self.statuses[i] != BATCH_TILE_OK {
                    continue;
                }
                let Some(tile_bytes) = slot.as_ref() else {
                    return Err(WasmError::internal("missing slot bytes during packing"));
                };
                let target_off = lead_pad + (self.planned_offsets[i] as usize);
                if buf.len() < target_off {
                    buf.resize(target_off, 0);
                }
                buf.extend_from_slice(tile_bytes);
            }
            let mut retired_slots = Vec::new();
            for (i, slot) in slots.iter_mut().enumerate() {
                if let Some(tile_bytes) = slot.take()
                    && self.is_slot_view_issued(i)
                {
                    retired_slots.push(tile_bytes);
                }
            }
            slots.clear();
            let total_end = lead_pad + self.packed_byte_len;
            let payload = Bytes::from(buf).slice(lead_pad..total_end);
            debug_assert!((payload.as_ptr() as usize).is_multiple_of(4));
            *guard = BatchStorage::Packed {
                payload,
                offsets: self.planned_offsets.clone(),
                retired_slots,
            };
        }
        Ok(())
    }

    #[inline]
    fn check_index(&self, index: usize) -> Result<(), WasmError> {
        let total = self.statuses.len();
        if index >= total {
            return Err(WasmError::bad_request(format!(
                "batch tile index {index} out of bounds (tile_count = {total})"
            )));
        }
        Ok(())
    }

    fn check_ok_slot(&self, index: usize) -> Result<(), WasmError> {
        self.check_index(index)?;
        if self.statuses[index] != BATCH_TILE_OK {
            let err = self.errors[index].clone().unwrap_or_else(|| {
                WasmError::internal(format!(
                    "batch tile {index} failed with status {}",
                    self.statuses[index]
                ))
            });
            return Err(err);
        }
        Ok(())
    }

    #[cfg(any(test, target_arch = "wasm32"))]
    pub(crate) fn slot_ptr_and_len(&self, index: usize) -> Result<(usize, u32), WasmError> {
        self.check_ok_slot(index)?;
        let len = self.lengths[index];
        if len == 0 {
            return Ok((0, 0));
        }
        self.with_storage_read(|st| match st {
            BatchStorage::Slots(slots) => {
                let b = slots[index]
                    .as_ref()
                    .ok_or_else(|| WasmError::internal("missing batch slot buffer"))?;
                self.mark_slot_view_issued(index);
                Ok((b.as_ptr() as usize, len))
            }
            BatchStorage::Packed {
                payload, offsets, ..
            } => {
                let off = offsets[index] as usize;
                let end = off
                    .checked_add(len as usize)
                    .filter(|&e| e <= payload.len())
                    .ok_or_else(|| WasmError::internal("corrupt batch slot slice bounds"))?;
                let ptr = (payload.as_ptr() as usize)
                    .checked_add(off)
                    .ok_or_else(|| WasmError::internal("tile view pointer overflow"))?;
                debug_assert_eq!(end - off, len as usize);
                Ok((ptr, len))
            }
        })
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl WasmTileBatch {
    /// Total number of requested tile slots in input coordinate order.
    pub fn tile_count(&self) -> usize {
        self.statuses.len()
    }

    /// Number of tiles that rendered successfully (`status === 0`).
    pub fn ok_count(&self) -> usize {
        self.ok_count
    }

    /// Number of tiles that recorded a per-tile error (`status !== 0`).
    pub fn error_count(&self) -> usize {
        self.statuses.len().saturating_sub(self.ok_count)
    }

    /// Canonical format string (`"png"`, `"rgba"`, or `"f32"`).
    pub fn format(&self) -> String {
        self.format.as_str().to_string()
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl WasmTileBatch {
    /// Linear-memory base pointer of the packed contiguous payload buffer (`0` when empty).
    ///
    /// Materializes the contiguous arena on demand if not yet packed.
    pub fn payload_ptr(&self) -> Result<u32, JsValue> {
        self.ensure_packed().map_err(view_js_error)?;
        Ok(self.with_storage_read(|st| match st {
            BatchStorage::Packed { payload, .. } => {
                if payload.is_empty() {
                    0
                } else {
                    payload.as_ptr() as u32
                }
            }
            BatchStorage::Slots(_) => unreachable!(),
        }))
    }

    /// Total byte length of the packed payload buffer (including 0..3-byte alignment padding
    /// between variable-length PNG tiles). Computed in `O(1)` without forcing arena packing.
    pub fn payload_len(&self) -> u32 {
        u32::try_from(self.packed_byte_len).unwrap_or(u32::MAX)
    }

    /// Owned `Uint32Array` snapshot of per-tile byte offsets into [`Self::payload_view`].
    pub fn offsets(&self) -> js_sys::Uint32Array {
        js_sys::Uint32Array::from(self.planned_offsets.as_slice())
    }

    /// Owned `Uint32Array` snapshot of per-tile byte lengths.
    pub fn lengths(&self) -> js_sys::Uint32Array {
        js_sys::Uint32Array::from(self.lengths.as_slice())
    }

    /// Owned `Uint8Array` snapshot of per-tile status codes (`0 = OK`, `1..=6` on error).
    pub fn statuses(&self) -> js_sys::Uint8Array {
        js_sys::Uint8Array::from(self.statuses.as_slice())
    }

    /// Per-slot status code (`0 = OK`, non-zero on error).
    pub fn tile_status(&self, index: usize) -> Result<u8, JsValue> {
        self.check_index(index).map_err(view_js_error)?;
        Ok(self.statuses[index])
    }

    /// Planned byte offset of slot `index` within [`Self::payload_view`].
    pub fn tile_offset(&self, index: usize) -> Result<u32, JsValue> {
        self.check_index(index).map_err(view_js_error)?;
        Ok(self.planned_offsets[index])
    }

    /// Direct linear-memory pointer for slot `index` (`0` if empty; works without packing!).
    pub fn tile_ptr(&self, index: usize) -> Result<u32, JsValue> {
        let (ptr, _) = self.slot_ptr_and_len(index).map_err(view_js_error)?;
        Ok(ptr as u32)
    }

    /// Unpadded byte length of slot `index`.
    pub fn tile_len(&self, index: usize) -> Result<u32, JsValue> {
        self.check_index(index).map_err(view_js_error)?;
        Ok(self.lengths[index])
    }

    /// Error `.code` string for slot `index` (`undefined` in JS when slot `index` succeeded).
    pub fn tile_error_code(&self, index: usize) -> Result<Option<String>, JsValue> {
        self.check_index(index).map_err(view_js_error)?;
        Ok(self.errors[index].as_ref().map(|e| e.code.to_string()))
    }

    /// Error message string for slot `index` (`undefined` in JS when slot `index` succeeded).
    pub fn tile_error_message(&self, index: usize) -> Result<Option<String>, JsValue> {
        self.check_index(index).map_err(view_js_error)?;
        Ok(self.errors[index].as_ref().map(|e| e.message.clone()))
    }

    /// Live zero-copy `Uint8Array` view over the entire packed payload buffer in WASM linear
    /// memory (materializing the contiguous arena once on first bulk access).
    ///
    /// Note: `payload_view()` packs a snapshot of the slot buffers at pack time; in-place JS writes
    /// to a pre-pack `tile_view(i)` after `payload_view()` has materialized do not retroactively
    /// modify `payload_view()` (and vice versa).
    pub fn payload_view(&self) -> Result<js_sys::Uint8Array, JsValue> {
        let ptr = self.payload_ptr()?;
        let buf = current_wasm_memory_buffer();
        Ok(js_sys::Uint8Array::new_with_byte_offset_and_length(
            &buf,
            ptr,
            self.payload_len(),
        ))
    }

    /// Invoke `consumer(payloadView)` while keeping `self` pinned on the WASM call stack.
    pub fn with_payload_view(&self, consumer: &js_sys::Function) -> Result<JsValue, JsValue> {
        let view = self.payload_view()?;
        consumer.call1(&JsValue::NULL, &view)
    }

    /// Copy the entire packed payload buffer into an independent JS-heap `Uint8Array` surviving
    /// `memory.grow()` and `.free()`.
    pub fn copy_payload(&self) -> Result<js_sys::Uint8Array, JsValue> {
        let bytes = self.payload_bytes().map_err(view_js_error)?;
        Ok(js_sys::Uint8Array::from(bytes.as_ref()))
    }

    /// Copy the entire packed payload buffer into an owned JS-heap `Uint8Array` and consume/free
    /// this [`WasmTileBatch`] in a single JS→WASM call.
    pub fn into_owned_payload(self) -> Result<js_sys::Uint8Array, JsValue> {
        let bytes = self.payload_bytes().map_err(view_js_error)?;
        Ok(js_sys::Uint8Array::from(bytes.as_ref()))
    }

    /// Live zero-copy `Uint8Array` view for slot `index` directly in WASM linear memory (zero
    /// gather copy when accessed per-slot!).
    pub fn tile_view(&self, index: usize) -> Result<js_sys::Uint8Array, JsValue> {
        let (ptr, len) = self.slot_ptr_and_len(index).map_err(view_js_error)?;
        let buf = current_wasm_memory_buffer();
        Ok(js_sys::Uint8Array::new_with_byte_offset_and_length(
            &buf,
            ptr as u32,
            len,
        ))
    }

    /// Invoke `consumer(tileView)` while keeping `self` pinned on the WASM call stack.
    pub fn with_tile_view(
        &self,
        index: usize,
        consumer: &js_sys::Function,
    ) -> Result<JsValue, JsValue> {
        let view = self.tile_view(index)?;
        consumer.call1(&JsValue::NULL, &view)
    }

    /// Live zero-copy `Uint8ClampedArray` view for slot `index` (zero gather copy).
    pub fn tile_clamped_view(&self, index: usize) -> Result<js_sys::Uint8ClampedArray, JsValue> {
        let (ptr, len) = self.slot_ptr_and_len(index).map_err(view_js_error)?;
        let buf = current_wasm_memory_buffer();
        Ok(js_sys::Uint8ClampedArray::new_with_byte_offset_and_length(
            &buf,
            ptr as u32,
            len,
        ))
    }

    /// Live zero-copy `Float32Array` view (`len / 4` elements) for slot `index` when rendered with
    /// `format = "f32"`.
    pub fn tile_f32_view(&self, index: usize) -> Result<js_sys::Float32Array, JsValue> {
        if self.format != BatchTileFormat::F32 {
            return Err(view_js_error(WasmError::bad_request(format!(
                "tile_f32_view requires batch format \"f32\" (batch format is {:?})",
                self.format.as_str()
            ))));
        }
        let (ptr_usize, len) = self.slot_ptr_and_len(index).map_err(view_js_error)?;
        let ptr = ptr_usize as u32;
        if !len.is_multiple_of(4) {
            return Err(view_js_error(WasmError::bad_request(format!(
                "tile {index} byte length ({len}) is not a multiple of 4"
            ))));
        }
        if !ptr.is_multiple_of(4) {
            return Err(view_js_error(WasmError::bad_request(format!(
                "tile {index} offset ({ptr:#x}) is not 4-byte aligned"
            ))));
        }
        let buf = current_wasm_memory_buffer();
        Ok(js_sys::Float32Array::new_with_byte_offset_and_length(
            &buf,
            ptr,
            len / 4,
        ))
    }

    /// Copy slot `index` into an independent JS-heap `Uint8Array` surviving `memory.grow()` and
    /// `.free()` without forcing full-batch arena packing.
    pub fn copy_tile(&self, index: usize) -> Result<js_sys::Uint8Array, JsValue> {
        let bytes = self.tile_bytes(index).map_err(view_js_error)?;
        Ok(js_sys::Uint8Array::from(bytes.as_ref()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_format_parses_canonical_and_rejects_unknown() {
        assert_eq!(BatchTileFormat::parse("png").unwrap(), BatchTileFormat::Png);
        assert_eq!(
            BatchTileFormat::parse(" RGBA ").unwrap(),
            BatchTileFormat::Rgba
        );
        assert_eq!(BatchTileFormat::parse("f32").unwrap(), BatchTileFormat::F32);
        assert_eq!(
            BatchTileFormat::parse("webp").unwrap_err().code,
            WasmError::BAD_REQUEST
        );
    }

    #[test]
    fn parse_packed_tile_coords_validates_triples_and_cap() {
        assert!(parse_packed_tile_coords(&[]).unwrap().is_empty());
        assert_eq!(
            parse_packed_tile_coords(&[3, 1, 2, 4, 7, 8]).unwrap(),
            vec![[3, 1, 2], [4, 7, 8]]
        );
        assert_eq!(
            parse_packed_tile_coords(&[0, 0]).unwrap_err().code,
            WasmError::BAD_REQUEST
        );
        let too_many = vec![0_u32; (MAX_BATCH_TILES + 1) * 3];
        assert_eq!(
            parse_packed_tile_coords(&too_many).unwrap_err().code,
            WasmError::BAD_REQUEST
        );
    }

    #[test]
    fn batch_assembler_stays_unpacked_for_per_slot_reads_and_aligns_on_demand_packing() {
        let mut asm = BatchAssembler::with_tile_count(3, BatchTileFormat::Png, 32).unwrap();
        asm.put_ok_bytes(0, Bytes::from_static(b"12345")).unwrap();
        asm.put_err(1, WasmError::not_found("outside coverage"));
        asm.put_ok_bytes(2, Bytes::from_static(b"ABCDEFGH"))
            .unwrap();

        let batch = asm.finish().unwrap();
        assert!(!batch.is_packed(), "multi-tile batch must stay zero-gather-copy until bulk arena requested");
        assert_eq!(batch.offsets_slice(), &[0, 0, 8]);
        assert_eq!(batch.lengths_slice(), &[5, 0, 8]);
        assert_eq!(
            batch.statuses_slice(),
            &[BATCH_TILE_OK, BATCH_TILE_NOT_FOUND, BATCH_TILE_OK]
        );
        assert_eq!(batch.tile_bytes(0).unwrap().as_ref(), b"12345");
        assert_eq!(batch.tile_bytes(1).unwrap_err().code, WasmError::NOT_FOUND);
        assert_eq!(batch.tile_bytes(2).unwrap().as_ref(), b"ABCDEFGH");
        assert!((batch.tile_bytes(0).unwrap().as_ptr() as usize).is_multiple_of(4));
        assert!((batch.tile_bytes(2).unwrap().as_ptr() as usize).is_multiple_of(4));
        assert!(!batch.is_packed(), "per-slot tile_bytes must not trigger arena packing");

        // Trigger lazy packing via payload_bytes() and confirm arena + per-slot alignment!
        let arena = batch.payload_bytes().unwrap();
        assert!(batch.is_packed());
        assert_eq!(arena.len(), 16);
        assert_eq!(&arena[0..5], b"12345");
        assert_eq!(&arena[8..16], b"ABCDEFGH");
        assert!((arena.as_ptr() as usize).is_multiple_of(4));
        assert_eq!(batch.tile_bytes(0).unwrap().as_ref(), b"12345");
        assert_eq!(batch.tile_bytes(2).unwrap().as_ref(), b"ABCDEFGH");
        assert!((batch.tile_bytes(2).unwrap().as_ptr() as usize).is_multiple_of(4));
        assert_eq!(
            batch.tile_bytes(3).unwrap_err().code,
            WasmError::BAD_REQUEST
        );
    }

    #[test]
    fn single_ok_slot_adopts_buffer_without_copy_and_enforces_byte_limit() {
        let unique = vec![42_u8; 64];
        let orig_ptr = unique.as_ptr();
        let mut asm = BatchAssembler::with_tile_count(1, BatchTileFormat::Rgba, 64).unwrap();
        asm.put_ok_bytes(0, Bytes::from(unique)).unwrap();
        let batch = asm.finish().unwrap();
        assert!(batch.is_packed(), "1-slot batch is already contiguous without copying");
        assert_eq!(batch.payload_bytes().unwrap().as_ptr(), orig_ptr);

        let err = BatchAssembler::with_tile_count(1, BatchTileFormat::Rgba, MAX_BATCH_OUTPUT_BYTES + 1)
            .err()
            .expect("must reject over-limit upfront capacity");
        assert_eq!(err.code, WasmError::OUTPUT_LIMIT_EXCEEDED);
    }

    #[test]
    fn slots_to_packed_transition_pins_only_borrowed_slots_with_acquire_release_hygiene() {
        // Case A: Only slot 0 is borrowed before payload_bytes() -> retired_slots retains ONLY
        // slot 0's allocation while unborrowed slots 1 and 2 are released immediately!
        let mut asm_a = BatchAssembler::with_tile_count(3, BatchTileFormat::Rgba, 192).unwrap();
        asm_a
            .put_ok_bytes(0, Bytes::from(vec![0x11_u8; 64]))
            .unwrap();
        asm_a
            .put_ok_bytes(1, Bytes::from(vec![0x22_u8; 64]))
            .unwrap();
        asm_a
            .put_ok_bytes(2, Bytes::from(vec![0x33_u8; 64]))
            .unwrap();
        let batch_a = asm_a.finish().unwrap();
        let (ptr0_before, len0) = batch_a.slot_ptr_and_len(0).unwrap();
        assert_eq!(len0, 64);
        assert!(batch_a.is_slot_view_issued(0));
        assert!(!batch_a.is_slot_view_issued(1));
        assert!(!batch_a.is_slot_view_issued(2));

        let arena_a = batch_a.payload_bytes().unwrap();
        assert_eq!(arena_a.len(), 192);
        batch_a.with_storage_read(|st| match st {
            BatchStorage::Packed { retired_slots, .. } => {
                assert_eq!(
                    retired_slots.len(),
                    1,
                    "only slot 0 was borrowed prior to packing; unborrowed slots 1 & 2 must be freed immediately"
                );
                assert_eq!(retired_slots[0].as_ptr() as usize, ptr0_before);
                assert_eq!(&retired_slots[0][..], &[0x11_u8; 64]);
            }
            BatchStorage::Slots(_) => panic!("expected Packed"),
        });

        // Case B: payload_bytes() called FIRST without any prior slot view -> retired_slots is empty.
        let mut asm_b = BatchAssembler::with_tile_count(2, BatchTileFormat::Rgba, 128).unwrap();
        asm_b
            .put_ok_bytes(0, Bytes::from(vec![0x33_u8; 64]))
            .unwrap();
        asm_b
            .put_ok_bytes(1, Bytes::from(vec![0x44_u8; 64]))
            .unwrap();
        let batch_b = asm_b.finish().unwrap();
        assert!(!batch_b.is_slot_view_issued(0));
        let _ = batch_b.payload_bytes().unwrap();
        batch_b.with_storage_read(|st| match st {
            BatchStorage::Packed { retired_slots, .. } => {
                assert!(
                    retired_slots.is_empty(),
                    "bulk-first packing must release slot buffers immediately when no slot view was issued"
                );
            }
            BatchStorage::Slots(_) => panic!("expected Packed"),
        });
    }
}
