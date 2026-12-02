use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
use std::sync::{Arc, Mutex, OnceLock};
#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
use std::sync::Arc;

#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
struct SendF32Ptr(*mut f32);
// SAFETY: `SendF32Ptr` exclusively owns a heap-allocated, aligned `f32` buffer stored inside a
// `Mutex`-guarded free list; transferring ownership of that allocation across threads is safe.
#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
unsafe impl Send for SendF32Ptr {}

#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
struct SlabPools {
    /// 256×256 f32 (256 KiB each, max 16 = 4 MiB)
    p256: Mutex<Vec<SendF32Ptr>>,
    /// 512×512 f32 (1 MiB each, max 16 = 16 MiB)
    p512: Mutex<Vec<SendF32Ptr>>,
    /// 1024×1024 f32 (4 MiB each, max 4 = 16 MiB)
    p1024: Mutex<Vec<SendF32Ptr>>,
}

#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
fn slab_pools() -> &'static SlabPools {
    static POOLS: OnceLock<SlabPools> = OnceLock::new();
    POOLS.get_or_init(|| SlabPools {
        p256: Mutex::new(Vec::with_capacity(16)),
        p512: Mutex::new(Vec::with_capacity(16)),
        p1024: Mutex::new(Vec::with_capacity(4)),
    })
}

#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
#[inline]
fn pop_pooled_slab(len: usize) -> Option<*mut f32> {
    let pool = match len {
        65_536 => &slab_pools().p256,
        262_144 => &slab_pools().p512,
        1_048_576 => &slab_pools().p1024,
        _ => return None,
    };
    pool.lock().ok().and_then(|mut g| g.pop().map(|SendF32Ptr(p)| p))
}

#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
#[inline]
fn try_push_pooled_slab(len: usize, ptr: *mut f32) -> bool {
    let (pool, cap) = match len {
        65_536 => (&slab_pools().p256, 16),
        262_144 => (&slab_pools().p512, 16),
        1_048_576 => (&slab_pools().p1024, 4),
        _ => return false,
    };
    if let Ok(mut guard) = pool.lock()
        && guard.len() < cap
    {
        guard.push(SendF32Ptr(ptr));
        return true;
    }
    false
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
struct WasmSlabPools {
    p256: Vec<*mut f32>,
    p512: Vec<*mut f32>,
    p1024: Vec<*mut f32>,
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
thread_local! {
    static WASM_SLAB_POOLS: std::cell::RefCell<WasmSlabPools> = std::cell::RefCell::new(WasmSlabPools {
        p256: Vec::with_capacity(16),
        p512: Vec::with_capacity(16),
        p1024: Vec::with_capacity(4),
    });
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
#[inline]
fn pop_pooled_slab(len: usize) -> Option<*mut f32> {
    if !matches!(len, 65_536 | 262_144 | 1_048_576) {
        return None;
    }
    WASM_SLAB_POOLS.with(|cell| {
        let mut pools = cell.borrow_mut();
        match len {
            65_536 => pools.p256.pop(),
            262_144 => pools.p512.pop(),
            1_048_576 => pools.p1024.pop(),
            _ => None,
        }
    })
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
#[inline]
fn try_push_pooled_slab(len: usize, ptr: *mut f32) -> bool {
    if !matches!(len, 65_536 | 262_144 | 1_048_576) {
        return false;
    }
    WASM_SLAB_POOLS.with(|cell| {
        let mut pools = cell.borrow_mut();
        let (vec, cap) = match len {
            65_536 => (&mut pools.p256, 16),
            262_144 => (&mut pools.p512, 16),
            1_048_576 => (&mut pools.p1024, 4),
            _ => return false,
        };
        if vec.len() < cap {
            vec.push(ptr);
            true
        } else {
            false
        }
    })
}

/// Minimum slab size (2 MiB) for requesting Linux Transparent Huge Pages (`MADV_HUGEPAGE`).
const HUGE_SLAB_BYTES: usize = 2 * 1024 * 1024;

#[inline]
fn slab_layout(len: usize) -> Layout {
    #[allow(clippy::expect_used)] // invariant: len * 4 fits in usize (matches Vec::with_capacity contract)
    let bytes = len
        .checked_mul(std::mem::size_of::<f32>())
        .expect("invariant: AlignedF32Slab size overflow");
    // Page-align large slabs (>= 2 MiB) so `madvise(MADV_HUGEPAGE)` on Linux is guaranteed
    // page-aligned, reducing TLB pressure in multi-GiB block caches.
    let align = if bytes >= HUGE_SLAB_BYTES { 4096 } else { 64 };
    #[allow(clippy::expect_used)] // invariant: align is power of two (64 or 4096) and bytes <= isize::MAX - align
    Layout::from_size_align(bytes, align).expect("invariant: valid aligned f32 layout")
}

/// Advise the Linux kernel to back large page-aligned allocations with Transparent Huge Pages.
///
/// # Safety
/// `ptr` must be a valid page-aligned pointer to at least `bytes` allocated bytes.
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
unsafe fn advise_hugepage(ptr: *mut f32, bytes: usize) {
    // MADV_HUGEPAGE = 14 on Linux x86_64 and aarch64.
    const MADV_HUGEPAGE: std::ffi::c_int = 14;
    // SAFETY: Standard POSIX/Linux libc `madvise(void*, size_t, int) -> int` symbol.
    unsafe extern "C" {
        fn madvise(
            addr: *mut std::ffi::c_void,
            length: usize,
            advice: std::ffi::c_int,
        ) -> std::ffi::c_int;
    }
    if bytes >= HUGE_SLAB_BYTES {
        // SAFETY: Caller guarantees `ptr` is page-aligned and valid for `bytes` bytes; `MADV_HUGEPAGE` is advisory.
        let _ = unsafe { madvise(ptr as *mut std::ffi::c_void, bytes, MADV_HUGEPAGE) };
    }
}

/// 64-byte-aligned heap-allocated contiguous `f32` slab for SIMD-friendly tile storage.
/// Recycles standard COG block sizes (`256×256`, `512×512`, `1024×1024`) through a bounded
/// free-list pool to avoid repeated `mmap`/`munmap` zero-page faults under cold-cache churn.
pub struct AlignedF32Slab {
    ptr: NonNull<f32>,
    len: usize,
}

impl std::fmt::Debug for AlignedF32Slab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlignedF32Slab")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

// SAFETY: `AlignedF32Slab` uniquely owns its heap allocation of plain `f32` values (like `Box<[f32]>`).
unsafe impl Send for AlignedF32Slab {}
// SAFETY: Shared references `&AlignedF32Slab` only permit immutable `&[f32]` reads with no interior mutability.
unsafe impl Sync for AlignedF32Slab {}

impl AlignedF32Slab {
    /// Allocate an aligned slab of `len` `f32` elements whose initial contents are unspecified.
    ///
    /// Despite the `new_uninit` name, this method is safe and never exposes uninitialized memory
    /// or undefined behavior: fresh allocations are zero-initialized, while slabs popped from the
    /// internal recycle pool contain initialized `f32` values left over from a previous tile.
    /// Callers must overwrite all elements before relying on their values; use
    /// [`AlignedF32Slab::filled`] when a specific initial value is required.
    pub fn new_uninit(len: usize) -> Self {
        if len == 0 {
            return Self {
                ptr: NonNull::dangling(),
                len: 0,
            };
        }
        if let Some(raw) = pop_pooled_slab(len) {
            return Self {
                // SAFETY: Only non-null `NonNull<f32>` pointers from live `AlignedF32Slab`s are pushed into the pool.
                ptr: unsafe { NonNull::new_unchecked(raw) },
                len,
            };
        }
        let layout = slab_layout(len);
        // On Linux (x86_64/aarch64) for >= 2 MiB slabs, allocate uninitialized first and call
        // `madvise(MADV_HUGEPAGE)` *before* zeroing so the first-touch page faults allocate
        // 2 MiB transparent huge pages under `madvise` mode instead of 4 KiB pages.
        #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
        let ptr = if layout.size() >= HUGE_SLAB_BYTES {
            // SAFETY: `len > 0` so `layout.size() > 0` and `slab_layout` guarantees valid alignment.
            let raw = unsafe { std::alloc::alloc(layout) as *mut f32 };
            let Some(ptr) = NonNull::new(raw) else {
                std::alloc::handle_alloc_error(layout);
            };
            // SAFETY: `raw` is non-null, 4096-byte aligned (since `layout.size() >= HUGE_SLAB_BYTES`),
            // and valid for `len` `f32` elements (`layout.size()` bytes); zeroing initializes all elements.
            unsafe {
                advise_hugepage(raw, layout.size());
                std::ptr::write_bytes(raw, 0, len);
            }
            ptr
        } else {
            // SAFETY: `len > 0` so `layout.size() > 0` and `slab_layout` guarantees valid 64-byte alignment.
            let raw = unsafe { alloc_zeroed(layout) as *mut f32 };
            let Some(ptr) = NonNull::new(raw) else {
                std::alloc::handle_alloc_error(layout);
            };
            ptr
        };
        #[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
        let ptr = {
            // SAFETY: `len > 0` so `layout.size() > 0` and `slab_layout` guarantees valid alignment.
            let raw = unsafe { alloc_zeroed(layout) as *mut f32 };
            let Some(ptr) = NonNull::new(raw) else {
                std::alloc::handle_alloc_error(layout);
            };
            ptr
        };
        Self { ptr, len }
    }

    pub fn filled(len: usize, val: f32) -> Self {
        let mut s = Self::new_uninit(len);
        s.as_mut_slice().fill(val);
        s
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[f32] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` is properly aligned (64 or 4096 bytes) and points to `self.len` initialized `f32`s.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `self.ptr` is uniquely owned, properly aligned, and points to `self.len` initialized `f32`s.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }
}

impl Deref for AlignedF32Slab {
    type Target = [f32];
    #[inline(always)]
    fn deref(&self) -> &[f32] {
        self.as_slice()
    }
}

impl DerefMut for AlignedF32Slab {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [f32] {
        self.as_mut_slice()
    }
}

impl Drop for AlignedF32Slab {
    fn drop(&mut self) {
        if self.len > 0 {
            if try_push_pooled_slab(self.len, self.ptr.as_ptr()) {
                return;
            }
            let layout = slab_layout(self.len);
            // SAFETY: `self.ptr` was allocated via the global allocator with `slab_layout(self.len)` and `self.len > 0`.
            unsafe { dealloc(self.ptr.as_ptr() as *mut u8, layout) };
        }
    }
}

/// Summary statistics computed in registers during block decode / unshuffling.
/// Enables `<200ns` empty-tile short-circuiting and branchless `CleanFastPath` kernels.
#[derive(Debug, Clone, Copy)]
pub struct BlockStats {
    pub all_nodata: bool,
    pub no_nodata: bool,
    pub min: f32,
    pub max: f32,
}

impl BlockStats {
    pub const ALL_NODATA: Self = Self {
        all_nodata: true,
        no_nodata: false,
        min: f32::NAN,
        max: f32::NAN,
    };
}

/// Compact planar tile storage: keeps `uint8` (Sentinel-2 TCI, visual RGB) at 1 byte/px
/// and `uint16` (Landsat C2, Sentinel-2 L2A) at 2 bytes/px, while storing `f32` and other
/// numeric types in 64-byte-aligned `AlignedF32Slab`.
#[derive(Debug)]
pub enum BandData {
    F32(AlignedF32Slab),
    U16 {
        data: Box<[u16]>,
        nodata: Option<u16>,
    },
    U8 {
        data: Box<[u8]>,
        nodata: Option<u8>,
    },
    /// Exact 64-bit floating-point storage for wide TIFF sample types whose precision exceeds
    /// IEEE-754 `f32`'s 24-bit mantissa (`Uint32`, `Int32`, `Float64`).
    /// Holds every `u32`, `i32`, and `f64` bit-exact (`NaN` = nodata).
    F64(Box<[f64]>),
    /// Exact 64-bit signed integer storage (`Int64`), preserving all values including those
    /// beyond IEEE-754 `f64`'s ±2^53 exact-integer boundary.
    I64 {
        data: Box<[i64]>,
        nodata: Option<i64>,
        /// Optional per-pixel validity mask (`1` = valid, `0` = masked), allocated only when
        /// an internal transparency mask IFD or alpha channel masks arbitrary pixels.
        valid: Option<Box<[u8]>>,
    },
    /// Exact 64-bit unsigned integer storage (`Uint64`), preserving all values including those
    /// beyond IEEE-754 `f64`'s 2^53 exact-integer boundary.
    U64 {
        data: Box<[u64]>,
        nodata: Option<u64>,
        /// Optional per-pixel validity mask (`1` = valid, `0` = masked), allocated only when
        /// an internal transparency mask IFD or alpha channel masks arbitrary pixels.
        valid: Option<Box<[u8]>>,
    },
    /// Zero-deinterleave view into a shared interleaved RGB8 (`[R, G, B, ...]`) block
    /// for chunky 3-band `uint8` COGs (Sentinel-2 TCI, NAIP, aerial JPEG/WebP RGB).
    RgbU8Channel {
        rgb: Arc<[u8]>,
        channel: u8,
        nodata: Option<u8>,
    },
    /// Paired `(re, im)` `f32` planes for complex SAR (`CInt16`, `CFloat32`).
    ComplexF32 {
        re: AlignedF32Slab,
        im: AlignedF32Slab,
    },
    /// Paired `(re, im)` `f64` planes for wide complex SAR (`CInt32`, `CFloat64`).
    ComplexF64 {
        re: Box<[f64]>,
        im: Box<[f64]>,
    },
}

impl From<AlignedF32Slab> for BandData {
    #[inline(always)]
    fn from(slab: AlignedF32Slab) -> Self {
        Self::F32(slab)
    }
}

impl BandData {
    #[inline(always)]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
            Self::I64 { data, .. } => data.len(),
            Self::U64 { data, .. } => data.len(),
            Self::U16 { data, .. } => data.len(),
            Self::U8 { data, .. } => data.len(),
            Self::RgbU8Channel { rgb, .. } => rgb.len() / 3,
            Self::ComplexF32 { re, .. } => re.len(),
            Self::ComplexF64 { re, .. } => re.len(),
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True if this band holds paired `(re, im)` complex SAR samples.
    #[inline(always)]
    pub fn is_complex(&self) -> bool {
        matches!(self, Self::ComplexF32 { .. } | Self::ComplexF64 { .. })
    }

    /// Resident heap byte size of this band.
    #[inline(always)]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::F32(s) => s.len() * 4,
            Self::F64(s) => s.len() * 8,
            Self::I64 { data, valid, .. } => {
                data.len() * 8 + valid.as_ref().map_or(0, |v| v.len())
            }
            Self::U64 { data, valid, .. } => {
                data.len() * 8 + valid.as_ref().map_or(0, |v| v.len())
            }
            Self::U16 { data, .. } => data.len() * 2,
            Self::U8 { data, .. } => data.len(),
            Self::RgbU8Channel { rgb, .. } => rgb.len() / 3,
            Self::ComplexF32 { re, .. } => re.len() * 8,
            Self::ComplexF64 { re, .. } => re.len() * 16,
        }
    }

    /// Borrow the underlying `f32` slice if this band is stored as `F32`.
    #[inline(always)]
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            Self::F32(s) => Some(s.as_slice()),
            _ => None,
        }
    }

    /// Borrow the underlying `f64` slice if this band is stored as `F64`.
    #[inline(always)]
    pub fn as_f64_slice(&self) -> Option<&[f64]> {
        match self {
            Self::F64(s) => Some(s),
            _ => None,
        }
    }

    /// Borrow paired `(re, im)` `f32` slices if this band is stored as `ComplexF32`.
    #[inline(always)]
    pub fn as_complex_f32(&self) -> Option<(&[f32], &[f32])> {
        match self {
            Self::ComplexF32 { re, im } => Some((re.as_slice(), im.as_slice())),
            _ => None,
        }
    }

    /// Borrow paired `(re, im)` `f64` slices if this band is stored as `ComplexF64`.
    #[inline(always)]
    pub fn as_complex_f64(&self) -> Option<(&[f64], &[f64])> {
        match self {
            Self::ComplexF64 { re, im } => Some((re, im)),
            _ => None,
        }
    }

    /// Bounds-checked read of pixel `idx` as `(re, im)` `f32` (`nodata` normalized to `(NaN, NaN)`).
    #[inline(always)]
    pub fn get_complex_f32(&self, idx: usize) -> (f32, f32) {
        match self {
            Self::ComplexF32 { re, im } => (re.as_slice()[idx], im.as_slice()[idx]),
            Self::ComplexF64 { re, im } => (re[idx] as f32, im[idx] as f32),
            _ => {
                let v = self.get_f32(idx);
                if v.is_nan() { (f32::NAN, f32::NAN) } else { (v, 0.0) }
            }
        }
    }

    /// Bounds-checked read of pixel `idx` as `(re, im)` `f64` (`nodata` normalized to `(NaN, NaN)`).
    #[inline(always)]
    pub fn get_complex_f64(&self, idx: usize) -> (f64, f64) {
        match self {
            Self::ComplexF64 { re, im } => (re[idx], im[idx]),
            Self::ComplexF32 { re, im } => (
                f64::from(re.as_slice()[idx]),
                f64::from(im.as_slice()[idx]),
            ),
            _ => {
                let v = self.get_f64(idx);
                if v.is_nan() { (f64::NAN, f64::NAN) } else { (v, 0.0) }
            }
        }
    }

    /// Read pixel `idx` as `f32` without bounds checking (`nodata` normalized to `f32::NAN`).
    /// For complex bands, returns scalar amplitude `re.hypot(im)`.
    ///
    /// # Safety
    /// `idx` must be `< self.len()`.
    #[inline(always)]
    pub unsafe fn get_f32_unchecked(&self, idx: usize) -> f32 {
        match self {
            // SAFETY: Caller guarantees `idx < self.len() == s.len()`.
            Self::F32(s) => unsafe { *s.as_slice().get_unchecked(idx) },
            // SAFETY: Caller guarantees `idx < self.len() == s.len()`.
            Self::F64(s) => unsafe { *s.get_unchecked(idx) as f32 },
            Self::I64 { data, nodata, valid } => {
                // SAFETY: Caller guarantees `idx < self.len() == data.len()` and `valid.len() == data.len()` when `Some`.
                if let Some(m) = valid
                    && unsafe { *m.get_unchecked(idx) } == 0
                {
                    return f32::NAN;
                }
                let v = unsafe { *data.get_unchecked(idx) };
                if *nodata == Some(v) { f32::NAN } else { v as f32 }
            }
            Self::U64 { data, nodata, valid } => {
                // SAFETY: Caller guarantees `idx < self.len() == data.len()` and `valid.len() == data.len()` when `Some`.
                if let Some(m) = valid
                    && unsafe { *m.get_unchecked(idx) } == 0
                {
                    return f32::NAN;
                }
                let v = unsafe { *data.get_unchecked(idx) };
                if *nodata == Some(v) { f32::NAN } else { v as f32 }
            }
            // SAFETY: Caller guarantees `idx < self.len() == re.len() == im.len()`.
            Self::ComplexF32 { re, im } => unsafe {
                let r = *re.as_slice().get_unchecked(idx);
                let i = *im.as_slice().get_unchecked(idx);
                if r.is_finite() && i.is_finite() { r.hypot(i) } else { f32::NAN }
            },
            // SAFETY: Caller guarantees `idx < self.len() == re.len() == im.len()`.
            Self::ComplexF64 { re, im } => unsafe {
                let r = *re.get_unchecked(idx);
                let i = *im.get_unchecked(idx);
                if r.is_finite() && i.is_finite() { r.hypot(i) as f32 } else { f32::NAN }
            },
            Self::U16 { data, nodata } => {
                // SAFETY: Caller guarantees `idx < self.len() == data.len()`.
                let v = unsafe { *data.get_unchecked(idx) };
                if *nodata == Some(v) {
                    f32::NAN
                } else {
                    v as f32
                }
            }
            Self::U8 { data, nodata } => {
                // SAFETY: Caller guarantees `idx < self.len() == data.len()`.
                let v = unsafe { *data.get_unchecked(idx) };
                if *nodata == Some(v) {
                    f32::NAN
                } else {
                    v as f32
                }
            }
            Self::RgbU8Channel {
                rgb,
                channel,
                nodata,
            } => {
                // SAFETY: Caller guarantees `idx < self.len() == rgb.len() / 3` and `*channel < 3`.
                let v = unsafe { *rgb.get_unchecked(idx * 3 + (*channel as usize)) };
                if *nodata == Some(v) {
                    f32::NAN
                } else {
                    v as f32
                }
            }
        }
    }

    /// Bounds-checked read of pixel `idx` as `f32` (`nodata` normalized to `f32::NAN`).
    /// For complex bands, returns scalar amplitude `re.hypot(im)`.
    #[inline(always)]
    pub fn get_f32(&self, idx: usize) -> f32 {
        match self {
            Self::F32(s) => s.as_slice()[idx],
            Self::F64(s) => s[idx] as f32,
            Self::I64 { data, nodata, valid } => {
                if valid.as_ref().is_some_and(|m| m[idx] == 0) {
                    return f32::NAN;
                }
                let v = data[idx];
                if *nodata == Some(v) { f32::NAN } else { v as f32 }
            }
            Self::U64 { data, nodata, valid } => {
                if valid.as_ref().is_some_and(|m| m[idx] == 0) {
                    return f32::NAN;
                }
                let v = data[idx];
                if *nodata == Some(v) { f32::NAN } else { v as f32 }
            }
            Self::ComplexF32 { re, im } => {
                let r = re.as_slice()[idx];
                let i = im.as_slice()[idx];
                if r.is_finite() && i.is_finite() { r.hypot(i) } else { f32::NAN }
            }
            Self::ComplexF64 { re, im } => {
                let r = re[idx];
                let i = im[idx];
                if r.is_finite() && i.is_finite() { r.hypot(i) as f32 } else { f32::NAN }
            }
            Self::U16 { data, nodata } => {
                let v = data[idx];
                if *nodata == Some(v) {
                    f32::NAN
                } else {
                    v as f32
                }
            }
            Self::U8 { data, nodata } => {
                let v = data[idx];
                if *nodata == Some(v) {
                    f32::NAN
                } else {
                    v as f32
                }
            }
            Self::RgbU8Channel {
                rgb,
                channel,
                nodata,
            } => {
                let v = rgb[idx * 3 + (*channel as usize)];
                if *nodata == Some(v) {
                    f32::NAN
                } else {
                    v as f32
                }
            }
        }
    }

    /// Bounds-checked read of pixel `idx` as exact `f64` (`nodata` normalized to `f64::NAN`).
    /// For complex bands, returns scalar amplitude `re.hypot(im)`.
    #[inline(always)]
    pub fn get_f64(&self, idx: usize) -> f64 {
        match self {
            Self::F64(s) => s[idx],
            Self::I64 { data, nodata, valid } => {
                if valid.as_ref().is_some_and(|m| m[idx] == 0) {
                    return f64::NAN;
                }
                let v = data[idx];
                if *nodata == Some(v) { f64::NAN } else { v as f64 }
            }
            Self::U64 { data, nodata, valid } => {
                if valid.as_ref().is_some_and(|m| m[idx] == 0) {
                    return f64::NAN;
                }
                let v = data[idx];
                if *nodata == Some(v) { f64::NAN } else { v as f64 }
            }
            Self::F32(s) => s.as_slice()[idx] as f64,
            Self::ComplexF64 { re, im } => {
                let r = re[idx];
                let i = im[idx];
                if r.is_finite() && i.is_finite() { r.hypot(i) } else { f64::NAN }
            }
            Self::ComplexF32 { re, im } => {
                let r = f64::from(re.as_slice()[idx]);
                let i = f64::from(im.as_slice()[idx]);
                if r.is_finite() && i.is_finite() { r.hypot(i) } else { f64::NAN }
            }
            Self::U16 { data, nodata } => {
                let v = data[idx];
                if *nodata == Some(v) {
                    f64::NAN
                } else {
                    v as f64
                }
            }
            Self::U8 { data, nodata } => {
                let v = data[idx];
                if *nodata == Some(v) {
                    f64::NAN
                } else {
                    v as f64
                }
            }
            Self::RgbU8Channel {
                rgb,
                channel,
                nodata,
            } => {
                let v = rgb[idx * 3 + (*channel as usize)];
                if *nodata == Some(v) {
                    f64::NAN
                } else {
                    v as f64
                }
            }
        }
    }

    /// Read pixel `idx` as exact `f64` without bounds checking (`nodata` normalized to `f64::NAN`).
    /// For complex bands, returns scalar amplitude `re.hypot(im)`.
    ///
    /// # Safety
    /// `idx` must be `< self.len()`.
    #[inline(always)]
    pub unsafe fn get_f64_unchecked(&self, idx: usize) -> f64 {
        match self {
            // SAFETY: Caller guarantees `idx < self.len() == s.len()`.
            Self::F64(s) => unsafe { *s.get_unchecked(idx) },
            Self::I64 { data, nodata, valid } => {
                // SAFETY: Caller guarantees `idx < self.len() == data.len()` and `valid.len() == data.len()` when `Some`.
                if let Some(m) = valid
                    && unsafe { *m.get_unchecked(idx) } == 0
                {
                    return f64::NAN;
                }
                let v = unsafe { *data.get_unchecked(idx) };
                if *nodata == Some(v) { f64::NAN } else { v as f64 }
            }
            Self::U64 { data, nodata, valid } => {
                // SAFETY: Caller guarantees `idx < self.len() == data.len()` and `valid.len() == data.len()` when `Some`.
                if let Some(m) = valid
                    && unsafe { *m.get_unchecked(idx) } == 0
                {
                    return f64::NAN;
                }
                let v = unsafe { *data.get_unchecked(idx) };
                if *nodata == Some(v) { f64::NAN } else { v as f64 }
            }
            // SAFETY: Caller guarantees `idx < self.len() == s.len()`.
            Self::F32(s) => unsafe { *s.as_slice().get_unchecked(idx) as f64 },
            // SAFETY: Caller guarantees `idx < self.len() == re.len() == im.len()`.
            Self::ComplexF64 { re, im } => unsafe {
                let r = *re.get_unchecked(idx);
                let i = *im.get_unchecked(idx);
                if r.is_finite() && i.is_finite() { r.hypot(i) } else { f64::NAN }
            },
            // SAFETY: Caller guarantees `idx < self.len() == re.len() == im.len()`.
            Self::ComplexF32 { re, im } => unsafe {
                let r = f64::from(*re.as_slice().get_unchecked(idx));
                let i = f64::from(*im.as_slice().get_unchecked(idx));
                if r.is_finite() && i.is_finite() { r.hypot(i) } else { f64::NAN }
            },
            Self::U16 { data, nodata } => {
                // SAFETY: Caller guarantees `idx < self.len() == data.len()`.
                let v = unsafe { *data.get_unchecked(idx) };
                if *nodata == Some(v) {
                    f64::NAN
                } else {
                    v as f64
                }
            }
            Self::U8 { data, nodata } => {
                // SAFETY: Caller guarantees `idx < self.len() == data.len()`.
                let v = unsafe { *data.get_unchecked(idx) };
                if *nodata == Some(v) {
                    f64::NAN
                } else {
                    v as f64
                }
            }
            Self::RgbU8Channel {
                rgb,
                channel,
                nodata,
            } => {
                // SAFETY: Caller guarantees `idx < self.len() == rgb.len() / 3` and `*channel < 3`.
                let v = unsafe { *rgb.get_unchecked(idx * 3 + (*channel as usize)) };
                if *nodata == Some(v) {
                    f64::NAN
                } else {
                    v as f64
                }
            }
        }
    }

    /// Bounds-checked exact `i64` read for `BandData::I64` (`None` if nodata/masked or not `I64`).
    #[inline(always)]
    pub fn get_i64(&self, idx: usize) -> Option<i64> {
        match self {
            Self::I64 { data, nodata, valid } => {
                if valid.as_ref().is_some_and(|m| m[idx] == 0) {
                    return None;
                }
                let v = data[idx];
                if *nodata == Some(v) { None } else { Some(v) }
            }
            _ => None,
        }
    }

    /// Bounds-checked exact `u64` read for `BandData::U64` (`None` if nodata/masked or not `U64`).
    #[inline(always)]
    pub fn get_u64(&self, idx: usize) -> Option<u64> {
        match self {
            Self::U64 { data, nodata, valid } => {
                if valid.as_ref().is_some_and(|m| m[idx] == 0) {
                    return None;
                }
                let v = data[idx];
                if *nodata == Some(v) { None } else { Some(v) }
            }
            _ => None,
        }
    }

    /// Unchecked exact `i64` read for `BandData::I64` (`None` if nodata/masked or not `I64`).
    ///
    /// # Safety
    /// `idx` must be `< self.len()`.
    #[inline(always)]
    pub unsafe fn get_i64_unchecked(&self, idx: usize) -> Option<i64> {
        match self {
            Self::I64 { data, nodata, valid } => {
                if let Some(m) = valid
                    && unsafe { *m.get_unchecked(idx) } == 0
                {
                    return None;
                }
                let v = unsafe { *data.get_unchecked(idx) };
                if *nodata == Some(v) { None } else { Some(v) }
            }
            _ => None,
        }
    }

    /// Unchecked exact `u64` read for `BandData::U64` (`None` if nodata/masked or not `U64`).
    ///
    /// # Safety
    /// `idx` must be `< self.len()`.
    #[inline(always)]
    pub unsafe fn get_u64_unchecked(&self, idx: usize) -> Option<u64> {
        match self {
            Self::U64 { data, nodata, valid } => {
                if let Some(m) = valid
                    && unsafe { *m.get_unchecked(idx) } == 0
                {
                    return None;
                }
                let v = unsafe { *data.get_unchecked(idx) };
                if *nodata == Some(v) { None } else { Some(v) }
            }
            _ => None,
        }
    }

    /// Materialize this band into a mutable `AlignedF32Slab` (in-place if already `F32`,
    /// promoting `U8`/`U16` when arbitrary per-pixel `NaN` masking is needed).
    pub fn make_f32_mut(&mut self) -> &mut [f32] {
        if !matches!(self, Self::F32(_)) {
            let n = self.len();
            let mut slab = AlignedF32Slab::new_uninit(n);
            let dst = slab.as_mut_slice();
            for (i, d) in dst.iter_mut().enumerate() {
                // SAFETY: `dst.len() == n == self.len()`, so `i < self.len()`.
                *d = unsafe { self.get_f32_unchecked(i) };
            }
            *self = Self::F32(slab);
        }
        match self {
            Self::F32(s) => s.as_mut_slice(),
            _ => unreachable!(),
        }
    }
}

/// Single decoded planar tile band, with nodata values normalized to canonical `f32::NAN` on read.
#[derive(Debug)]
pub struct DecodedBand {
    pub data: BandData,
    pub width: u32,
    pub height: u32,
    pub stats: BlockStats,
}

/// Decoded COG internal tile (1 band for single-band/planar COGs, N bands for chunky multi-band COGs).
#[derive(Debug)]
pub struct DecodedTile {
    pub bands: Vec<DecodedBand>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slab_arena_recycles_standard_block_allocations() {
        let s1 = AlignedF32Slab::new_uninit(256 * 256);
        let p1 = s1.as_slice().as_ptr();
        drop(s1);
        let s2 = AlignedF32Slab::new_uninit(256 * 256);
        let p2 = s2.as_slice().as_ptr();
        assert_eq!(p1, p2, "expected 256x256 slab pointer to be recycled from free-list");
    }

    #[test]
    #[should_panic(expected = "AlignedF32Slab size overflow")]
    fn slab_new_uninit_panics_on_size_overflow_wrap_to_zero() {
        let _ = AlignedF32Slab::new_uninit(usize::MAX / std::mem::size_of::<f32>() + 1);
    }

    #[test]
    #[should_panic(expected = "AlignedF32Slab size overflow")]
    fn slab_new_uninit_panics_on_size_overflow_small_wrap() {
        let _ = AlignedF32Slab::new_uninit(usize::MAX / std::mem::size_of::<f32>() + 2);
    }

    #[test]
    fn slab_hugepage_size_is_zero_initialized_and_page_aligned() {
        let len = HUGE_SLAB_BYTES / std::mem::size_of::<f32>();
        let slab = AlignedF32Slab::new_uninit(len);
        assert_eq!(slab.len(), len);
        assert_eq!((slab.as_slice().as_ptr() as usize) % 4096, 0);
        assert!(slab.as_slice().iter().all(|&v| v == 0.0));
    }
}
