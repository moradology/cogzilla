use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
use std::sync::atomic::{AtomicPtr, Ordering};
#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
use std::sync::{Arc, Mutex};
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
struct PidSlabPools {
    pid: u32,
    pools: SlabPools,
}

#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
#[inline]
fn current_pid() -> u32 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::process::id()
    }
    #[cfg(target_arch = "wasm32")]
    {
        0
    }
}

/// Return the process-owned [`SlabPools`], checking the owning PID atomically before touching any
/// pool mutex. After `fork()`, a child process swaps in a fresh pool with unlocked mutexes and
/// intentionally leaks the inherited pre-fork pool without locking or dropping it.
#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
fn slab_pools() -> &'static SlabPools {
    static ACTIVE_POOLS: AtomicPtr<PidSlabPools> = AtomicPtr::new(std::ptr::null_mut());
    let pid = current_pid();
    loop {
        let ptr = ACTIVE_POOLS.load(Ordering::Acquire);
        if !ptr.is_null() {
            // SAFETY: `ACTIVE_POOLS` only ever holds null or a leaked `Box<PidSlabPools>`
            // valid for `'static`.
            let entry = unsafe { &*ptr };
            if entry.pid == pid {
                return &entry.pools;
            }
        }
        let fresh = Box::into_raw(Box::new(PidSlabPools {
            pid,
            pools: SlabPools {
                p256: Mutex::new(Vec::with_capacity(16)),
                p512: Mutex::new(Vec::with_capacity(16)),
                p1024: Mutex::new(Vec::with_capacity(4)),
            },
        }));
        match ACTIVE_POOLS.compare_exchange(ptr, fresh, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {
                // Any previous non-null `ptr` belonged to a pre-fork parent process and is
                // intentionally leaked without locking or dropping its mutexes.
                // SAFETY: `fresh` was just published and is never freed.
                return unsafe { &(*fresh).pools };
            }
            Err(_) => {
                // Another thread in this process won the race; drop our unpublished box.
                // SAFETY: `fresh` was allocated in this process and never published.
                unsafe { drop(Box::from_raw(fresh)) };
            }
        }
    }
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

impl Clone for AlignedF32Slab {
    fn clone(&self) -> Self {
        let mut out = Self::new_uninit(self.len);
        out.as_mut_slice().copy_from_slice(self.as_slice());
        out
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

mod sealed_pod {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for i8 {}
    impl Sealed for u16 {}
    impl Sealed for i16 {}
    impl Sealed for u32 {}
    impl Sealed for i32 {}
    impl Sealed for u64 {}
    impl Sealed for i64 {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for [f32; 2] {}
    impl Sealed for [f64; 2] {}
}

/// Sealed marker trait for tightly-packed, zero-padding POD raster sample types that can be
/// viewed safely as contiguous native-endian byte slices.
pub trait PodSample: Copy + sealed_pod::Sealed {}
impl<T: Copy + sealed_pod::Sealed> PodSample for T {}

/// View a contiguous slice of [`PodSample`] elements as its native-endian byte representation.
#[inline]
#[must_use]
pub fn pod_slice_as_bytes<T: PodSample>(slice: &[T]) -> &[u8] {
    // SAFETY: `PodSample` is sealed to tightly-packed, zero-padding primitive/array types;
    // `slice` is valid for `size_of_val(slice)` readable bytes.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

/// View a mutable contiguous slice of [`PodSample`] elements as its native-endian byte representation.
#[inline]
#[must_use]
pub fn pod_slice_as_bytes_mut<T: PodSample>(slice: &mut [T]) -> &mut [u8] {
    // SAFETY: `PodSample` is sealed to tightly-packed, zero-padding primitive/array types;
    // `slice` is uniquely borrowed and valid for `size_of_val(slice)` writable bytes.
    unsafe {
        std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(slice))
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

/// Native typed pixel sample value returned by [`BandData::sample`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SampleValue {
    /// Unsigned 8-bit integer sample (`BandData::U8`, `BandData::RgbU8Channel`).
    U8(u8),
    /// Signed 8-bit integer sample.
    I8(i8),
    /// Unsigned 16-bit integer sample (`BandData::U16`).
    U16(u16),
    /// Signed 16-bit integer sample.
    I16(i16),
    /// Unsigned 32-bit integer sample.
    U32(u32),
    /// Signed 32-bit integer sample.
    I32(i32),
    /// Unsigned 64-bit integer sample (`BandData::U64`).
    U64(u64),
    /// Signed 64-bit integer sample (`BandData::I64`).
    I64(i64),
    /// IEEE-754 32-bit float sample (`BandData::F32`).
    F32(f32),
    /// IEEE-754 64-bit float sample (`BandData::F64`).
    F64(f64),
    /// Paired `(re, im)` IEEE-754 32-bit float complex sample (`BandData::ComplexF32`).
    ComplexF32(f32, f32),
    /// Paired `(re, im)` IEEE-754 64-bit float complex sample (`BandData::ComplexF64`).
    ComplexF64(f64, f64),
}

/// A single raster sample with its native typed [`SampleValue`] and separate validity flag.
///
/// Keeping `value` and `valid` separate preserves the exact underlying value (including nodata
/// sentinels such as `u16::MAX` or `NaN`) while distinguishing valid zero samples from invalid
/// nodata or masked pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    /// Exact native sample value stored at the requested pixel index.
    pub value: SampleValue,
    /// `true` when the sample is valid data; `false` when it matches nodata, is masked, or is `NaN`.
    pub valid: bool,
}

/// Borrowed band-local validity view returned by [`BandData::validity`].
///
/// Agrees with [`BandData::sample`] at every index: returns `None` for out-of-bounds
/// indices, `Some(true)` for valid samples (including valid zero), and `Some(false)` for
/// nodata, masked, or non-finite samples.
#[derive(Debug, Clone, Copy)]
pub struct BandValidity<'a> {
    band: &'a BandData,
}

impl<'a> BandValidity<'a> {
    /// Number of pixels in the underlying band.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.band.len()
    }

    /// Returns `true` when the underlying band has zero pixels.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.band.is_empty()
    }

    /// Returns `Some(true)` if pixel `index` is valid, `Some(false)` if it is nodata or masked,
    /// or `None` if `index` is out of bounds.
    #[inline]
    pub fn is_valid(&self, index: usize) -> Option<bool> {
        self.band.sample(index).map(|s| s.valid)
    }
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

#[inline(always)]
fn sample_int64<T: Copy + PartialEq>(
    data: &[T],
    nodata: Option<T>,
    valid: Option<&[u8]>,
    index: usize,
    wrap: impl FnOnce(T) -> SampleValue,
) -> Option<Sample> {
    let v = *data.get(index)?;
    let masked = valid.is_some_and(|m| m.get(index).copied().unwrap_or(0) == 0);
    Some(Sample {
        value: wrap(v),
        valid: !masked && nodata != Some(v),
    })
}

#[inline(always)]
fn int64_opt<T: Copy + PartialEq>(
    data: &[T],
    nodata: Option<T>,
    valid: Option<&[u8]>,
    idx: usize,
) -> Option<T> {
    if valid.is_some_and(|m| m[idx] == 0) {
        return None;
    }
    let v = data[idx];
    (nodata != Some(v)).then_some(v)
}

/// # Safety
/// `idx` must be `< data.len()`, and `< m.len()` when `valid` is `Some(m)`.
#[inline(always)]
unsafe fn int64_opt_unchecked<T: Copy + PartialEq>(
    data: &[T],
    nodata: Option<T>,
    valid: Option<&[u8]>,
    idx: usize,
) -> Option<T> {
    // SAFETY: Caller guarantees `idx < data.len()` and `idx < m.len()` when `valid` is `Some`.
    if let Some(m) = valid
        && unsafe { *m.get_unchecked(idx) } == 0
    {
        return None;
    }
    let v = unsafe { *data.get_unchecked(idx) };
    (nodata != Some(v)).then_some(v)
}

#[inline(always)]
fn scalar_or_nan<T: Copy + PartialEq, F>(
    v: T,
    nodata: Option<T>,
    nan: F,
    cast: impl FnOnce(T) -> F,
) -> F {
    if nodata == Some(v) { nan } else { cast(v) }
}

fn promote_to_f32<T: Copy + PartialEq + Into<f32>>(src: &[T], nodata: Option<T>, dst: &mut [f32]) {
    if let Some(nd) = nodata {
        for (&value, out) in src.iter().zip(dst) {
            *out = if value == nd { f32::NAN } else { value.into() };
        }
    } else {
        for (&value, out) in src.iter().zip(dst) {
            *out = value.into();
        }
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

    /// Borrow the underlying `u16` slice if this band is stored as contiguous `U16`.
    #[inline(always)]
    pub fn as_u16_slice(&self) -> Option<&[u16]> {
        match self {
            Self::U16 { data, .. } => Some(data),
            _ => None,
        }
    }

    /// Borrow the underlying `u8` slice if this band is stored as contiguous `U8`.
    #[inline(always)]
    pub fn as_u8_slice(&self) -> Option<&[u8]> {
        match self {
            Self::U8 { data, .. } => Some(data),
            _ => None,
        }
    }

    /// Borrow the underlying `i64` slice if this band is stored as contiguous `I64`.
    #[inline(always)]
    pub fn as_i64_slice(&self) -> Option<&[i64]> {
        match self {
            Self::I64 { data, .. } => Some(data),
            _ => None,
        }
    }

    /// Borrow the underlying `u64` slice if this band is stored as contiguous `U64`.
    #[inline(always)]
    pub fn as_u64_slice(&self) -> Option<&[u64]> {
        match self {
            Self::U64 { data, .. } => Some(data),
            _ => None,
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

    /// Checked typed read of pixel `index`, returning its native [`SampleValue`] and separate
    /// validity flag, or `None` if `index` is out of bounds.
    #[inline]
    pub fn sample(&self, index: usize) -> Option<Sample> {
        match self {
            Self::F32(s) => {
                let v = *s.as_slice().get(index)?;
                Some(Sample {
                    value: SampleValue::F32(v),
                    valid: !v.is_nan(),
                })
            }
            Self::F64(s) => {
                let v = *s.get(index)?;
                Some(Sample {
                    value: SampleValue::F64(v),
                    valid: !v.is_nan(),
                })
            }
            Self::U16 { data, nodata } => {
                let v = *data.get(index)?;
                Some(Sample {
                    value: SampleValue::U16(v),
                    valid: *nodata != Some(v),
                })
            }
            Self::U8 { data, nodata } => {
                let v = *data.get(index)?;
                Some(Sample {
                    value: SampleValue::U8(v),
                    valid: *nodata != Some(v),
                })
            }
            Self::I64 {
                data,
                nodata,
                valid,
            } => sample_int64(data, *nodata, valid.as_deref(), index, SampleValue::I64),
            Self::U64 {
                data,
                nodata,
                valid,
            } => sample_int64(data, *nodata, valid.as_deref(), index, SampleValue::U64),
            Self::RgbU8Channel {
                rgb,
                channel,
                nodata,
            } => {
                if *channel >= 3 || index >= rgb.len() / 3 {
                    return None;
                }
                let offset = index.checked_mul(3)?.checked_add(usize::from(*channel))?;
                let v = *rgb.get(offset)?;
                Some(Sample {
                    value: SampleValue::U8(v),
                    valid: *nodata != Some(v),
                })
            }
            Self::ComplexF32 { re, im } => {
                let r = *re.as_slice().get(index)?;
                let i = *im.as_slice().get(index)?;
                Some(Sample {
                    value: SampleValue::ComplexF32(r, i),
                    valid: r.is_finite() && i.is_finite(),
                })
            }
            Self::ComplexF64 { re, im } => {
                let r = *re.get(index)?;
                let i = *im.get(index)?;
                Some(Sample {
                    value: SampleValue::ComplexF64(r, i),
                    valid: r.is_finite() && i.is_finite(),
                })
            }
        }
    }

    /// Borrow a band-local [`BandValidity`] view whose [`BandValidity::is_valid`] method agrees
    /// with [`BandData::sample`] at every index.
    #[inline(always)]
    pub fn validity(&self) -> BandValidity<'_> {
        BandValidity { band: self }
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
            // SAFETY: Caller guarantees `idx < self.len() == data.len()` and `valid.len() == data.len()` when `Some`.
            Self::I64 { data, nodata, valid } => {
                unsafe { int64_opt_unchecked(data, *nodata, valid.as_deref(), idx) }
                    .map_or(f32::NAN, |v| v as f32)
            }
            // SAFETY: Caller guarantees `idx < self.len() == data.len()` and `valid.len() == data.len()` when `Some`.
            Self::U64 { data, nodata, valid } => {
                unsafe { int64_opt_unchecked(data, *nodata, valid.as_deref(), idx) }
                    .map_or(f32::NAN, |v| v as f32)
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
            // SAFETY: Caller guarantees `idx < self.len() == data.len()`.
            Self::U16 { data, nodata } => {
                scalar_or_nan(unsafe { *data.get_unchecked(idx) }, *nodata, f32::NAN, |v| v as f32)
            }
            // SAFETY: Caller guarantees `idx < self.len() == data.len()`.
            Self::U8 { data, nodata } => {
                scalar_or_nan(unsafe { *data.get_unchecked(idx) }, *nodata, f32::NAN, |v| v as f32)
            }
            // SAFETY: Caller guarantees `idx < self.len() == rgb.len() / 3` and `*channel < 3`.
            Self::RgbU8Channel { rgb, channel, nodata } => scalar_or_nan(
                unsafe { *rgb.get_unchecked(idx * 3 + (*channel as usize)) },
                *nodata,
                f32::NAN,
                |v| v as f32,
            ),
        }
    }

    /// Bounds-checked read of pixel `idx` as `f32` (`nodata` normalized to `f32::NAN`).
    /// For complex bands, returns scalar amplitude `re.hypot(im)`.
    #[inline(always)]
    pub fn get_f32(&self, idx: usize) -> f32 {
        match self {
            // Arms are written out rather than routed through `int64_opt` / `scalar_or_nan`:
            // the helper form compiles to a 13-19% slower per-pixel loop.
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
            // Arms are written out rather than routed through `int64_opt` / `scalar_or_nan`:
            // the helper form compiles to a 13-19% slower per-pixel loop.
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
            // SAFETY: Caller guarantees `idx < self.len() == data.len()` and `valid.len() == data.len()` when `Some`.
            Self::I64 { data, nodata, valid } => {
                unsafe { int64_opt_unchecked(data, *nodata, valid.as_deref(), idx) }
                    .map_or(f64::NAN, |v| v as f64)
            }
            // SAFETY: Caller guarantees `idx < self.len() == data.len()` and `valid.len() == data.len()` when `Some`.
            Self::U64 { data, nodata, valid } => {
                unsafe { int64_opt_unchecked(data, *nodata, valid.as_deref(), idx) }
                    .map_or(f64::NAN, |v| v as f64)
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
            // SAFETY: Caller guarantees `idx < self.len() == data.len()`.
            Self::U16 { data, nodata } => {
                scalar_or_nan(unsafe { *data.get_unchecked(idx) }, *nodata, f64::NAN, |v| v as f64)
            }
            // SAFETY: Caller guarantees `idx < self.len() == data.len()`.
            Self::U8 { data, nodata } => {
                scalar_or_nan(unsafe { *data.get_unchecked(idx) }, *nodata, f64::NAN, |v| v as f64)
            }
            // SAFETY: Caller guarantees `idx < self.len() == rgb.len() / 3` and `*channel < 3`.
            Self::RgbU8Channel { rgb, channel, nodata } => scalar_or_nan(
                unsafe { *rgb.get_unchecked(idx * 3 + (*channel as usize)) },
                *nodata,
                f64::NAN,
                |v| v as f64,
            ),
        }
    }

    /// Bounds-checked exact `i64` read for `BandData::I64` (`None` if nodata/masked or not `I64`).
    #[inline(always)]
    pub fn get_i64(&self, idx: usize) -> Option<i64> {
        match self {
            Self::I64 { data, nodata, valid } => int64_opt(data, *nodata, valid.as_deref(), idx),
            _ => None,
        }
    }

    /// Bounds-checked exact `u64` read for `BandData::U64` (`None` if nodata/masked or not `U64`).
    #[inline(always)]
    pub fn get_u64(&self, idx: usize) -> Option<u64> {
        match self {
            Self::U64 { data, nodata, valid } => int64_opt(data, *nodata, valid.as_deref(), idx),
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
            // SAFETY: Caller guarantees `idx < self.len() == data.len()` and `valid.len() == data.len()` when `Some`.
            Self::I64 { data, nodata, valid } => {
                unsafe { int64_opt_unchecked(data, *nodata, valid.as_deref(), idx) }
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
            // SAFETY: Caller guarantees `idx < self.len() == data.len()` and `valid.len() == data.len()` when `Some`.
            Self::U64 { data, nodata, valid } => {
                unsafe { int64_opt_unchecked(data, *nodata, valid.as_deref(), idx) }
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
            match self {
                Self::U8 { data, nodata } => promote_to_f32(data, *nodata, dst),
                Self::U16 { data, nodata } => promote_to_f32(data, *nodata, dst),
                _ => {
                    for (i, d) in dst.iter_mut().enumerate() {
                        // SAFETY: `dst.len() == n == self.len()`, so `i < self.len()`.
                        *d = unsafe { self.get_f32_unchecked(i) };
                    }
                }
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

    #[test]
    fn sample_and_validity_cover_all_band_data_variants() {
        // U8 with nodata = 255 and valid 0
        let u8_band = BandData::U8 {
            data: Box::new([0, 42, u8::MAX]),
            nodata: Some(u8::MAX),
        };
        assert_eq!(u8_band.as_u8_slice(), Some(&[0, 42, u8::MAX][..]));
        assert_eq!(u8_band.as_u16_slice(), None);
        assert_eq!(
            u8_band.sample(0),
            Some(Sample {
                value: SampleValue::U8(0),
                valid: true
            })
        );
        assert_eq!(
            u8_band.sample(1),
            Some(Sample {
                value: SampleValue::U8(42),
                valid: true
            })
        );
        assert_eq!(
            u8_band.sample(2),
            Some(Sample {
                value: SampleValue::U8(u8::MAX),
                valid: false
            })
        );
        assert_eq!(u8_band.sample(3), None);
        assert_eq!(u8_band.validity().len(), 3);
        assert!(!u8_band.validity().is_empty());
        assert_eq!(u8_band.validity().is_valid(0), Some(true));
        assert_eq!(u8_band.validity().is_valid(1), Some(true));
        assert_eq!(u8_band.validity().is_valid(2), Some(false));
        assert_eq!(u8_band.validity().is_valid(3), None);

        // U16 with nodata = u16::MAX and valid 0
        let u16_band = BandData::U16 {
            data: Box::new([0, u16::MAX]),
            nodata: Some(u16::MAX),
        };
        assert_eq!(u16_band.as_u16_slice(), Some(&[0, u16::MAX][..]));
        assert_eq!(u16_band.as_u8_slice(), None);
        assert_eq!(
            u16_band.sample(0),
            Some(Sample {
                value: SampleValue::U16(0),
                valid: true
            })
        );
        assert_eq!(
            u16_band.sample(1),
            Some(Sample {
                value: SampleValue::U16(u16::MAX),
                valid: false
            })
        );
        assert_eq!(u16_band.sample(2), None);
        assert_eq!(u16_band.validity().is_valid(0), Some(true));
        assert_eq!(u16_band.validity().is_valid(1), Some(false));
        assert_eq!(u16_band.validity().is_valid(2), None);

        // I64 with both nodata sentinel and per-pixel validity mask
        let i64_band = BandData::I64 {
            data: Box::new([0, i64::MIN, 9_007_199_254_740_993]),
            nodata: Some(i64::MIN),
            valid: Some(Box::new([1, 1, 0])),
        };
        assert_eq!(
            i64_band.as_i64_slice(),
            Some(&[0, i64::MIN, 9_007_199_254_740_993][..])
        );
        assert_eq!(
            i64_band.sample(0),
            Some(Sample {
                value: SampleValue::I64(0),
                valid: true
            })
        );
        assert_eq!(
            i64_band.sample(1),
            Some(Sample {
                value: SampleValue::I64(i64::MIN),
                valid: false
            })
        );
        assert_eq!(
            i64_band.sample(2),
            Some(Sample {
                value: SampleValue::I64(9_007_199_254_740_993),
                valid: false
            })
        );
        assert_eq!(i64_band.sample(3), None);
        assert_eq!(i64_band.validity().is_valid(0), Some(true));
        assert_eq!(i64_band.validity().is_valid(1), Some(false));
        assert_eq!(i64_band.validity().is_valid(2), Some(false));
        assert_eq!(i64_band.validity().is_valid(3), None);

        // U64 with both nodata sentinel and per-pixel validity mask
        let u64_band = BandData::U64 {
            data: Box::new([0, u64::MAX, 18_000_000_000_000_000_001]),
            nodata: Some(u64::MAX),
            valid: Some(Box::new([1, 1, 0])),
        };
        assert_eq!(
            u64_band.as_u64_slice(),
            Some(&[0, u64::MAX, 18_000_000_000_000_000_001][..])
        );
        assert_eq!(
            u64_band.sample(0),
            Some(Sample {
                value: SampleValue::U64(0),
                valid: true
            })
        );
        assert_eq!(
            u64_band.sample(1),
            Some(Sample {
                value: SampleValue::U64(u64::MAX),
                valid: false
            })
        );
        assert_eq!(
            u64_band.sample(2),
            Some(Sample {
                value: SampleValue::U64(18_000_000_000_000_000_001),
                valid: false
            })
        );
        assert_eq!(u64_band.sample(3), None);
        assert_eq!(u64_band.validity().is_valid(0), Some(true));
        assert_eq!(u64_band.validity().is_valid(1), Some(false));
        assert_eq!(u64_band.validity().is_valid(2), Some(false));
        assert_eq!(u64_band.validity().is_valid(3), None);

        // F32 with valid 0.0 and NaN nodata
        let mut f32_slab = AlignedF32Slab::new_uninit(2);
        f32_slab.as_mut_slice().copy_from_slice(&[0.0, f32::NAN]);
        let f32_band = BandData::F32(f32_slab);
        assert_eq!(
            f32_band.sample(0),
            Some(Sample {
                value: SampleValue::F32(0.0),
                valid: true
            })
        );
        let f32_nan = f32_band.sample(1).unwrap();
        assert!(!f32_nan.valid);
        assert!(matches!(f32_nan.value, SampleValue::F32(v) if v.is_nan()));
        assert_eq!(f32_band.sample(2), None);
        assert_eq!(f32_band.validity().is_valid(0), Some(true));
        assert_eq!(f32_band.validity().is_valid(1), Some(false));
        assert_eq!(f32_band.validity().is_valid(2), None);

        // F64 with valid 0.0 and NaN nodata
        let f64_band = BandData::F64(Box::new([0.0, f64::NAN]));
        assert_eq!(
            f64_band.sample(0),
            Some(Sample {
                value: SampleValue::F64(0.0),
                valid: true
            })
        );
        let f64_nan = f64_band.sample(1).unwrap();
        assert!(!f64_nan.valid);
        assert!(matches!(f64_nan.value, SampleValue::F64(v) if v.is_nan()));
        assert_eq!(f64_band.sample(2), None);
        assert_eq!(f64_band.validity().is_valid(0), Some(true));
        assert_eq!(f64_band.validity().is_valid(1), Some(false));
        assert_eq!(f64_band.validity().is_valid(2), None);

        // RgbU8Channel (interleaved, non-contiguous so as_u8_slice is None)
        let rgb: Arc<[u8]> = Arc::from([10u8, 0, 255, 20, 255, 30]);
        let g_band = BandData::RgbU8Channel {
            rgb,
            channel: 1,
            nodata: Some(255),
        };
        assert_eq!(g_band.as_u8_slice(), None);
        assert_eq!(
            g_band.sample(0),
            Some(Sample {
                value: SampleValue::U8(0),
                valid: true
            })
        );
        assert_eq!(
            g_band.sample(1),
            Some(Sample {
                value: SampleValue::U8(255),
                valid: false
            })
        );
        assert_eq!(g_band.sample(2), None);
        assert_eq!(g_band.validity().is_valid(0), Some(true));
        assert_eq!(g_band.validity().is_valid(1), Some(false));
        assert_eq!(g_band.validity().is_valid(2), None);

        // ComplexF32 with valid (0.0, 0.0) and NaN imaginary part
        let mut re32 = AlignedF32Slab::new_uninit(2);
        let mut im32 = AlignedF32Slab::new_uninit(2);
        re32.as_mut_slice().copy_from_slice(&[0.0, 1.0]);
        im32.as_mut_slice().copy_from_slice(&[0.0, f32::NAN]);
        let c32_band = BandData::ComplexF32 { re: re32, im: im32 };
        assert_eq!(
            c32_band.sample(0),
            Some(Sample {
                value: SampleValue::ComplexF32(0.0, 0.0),
                valid: true
            })
        );
        let c32_bad = c32_band.sample(1).unwrap();
        assert!(!c32_bad.valid);
        assert!(matches!(c32_bad.value, SampleValue::ComplexF32(r, i) if r == 1.0 && i.is_nan()));
        assert_eq!(c32_band.sample(2), None);
        assert_eq!(c32_band.validity().is_valid(0), Some(true));
        assert_eq!(c32_band.validity().is_valid(1), Some(false));
        assert_eq!(c32_band.validity().is_valid(2), None);

        // ComplexF64 with valid (0.0, -3.5) and non-finite real part
        let c64_band = BandData::ComplexF64 {
            re: Box::new([0.0, f64::INFINITY]),
            im: Box::new([-3.5, 2.0]),
        };
        assert_eq!(
            c64_band.sample(0),
            Some(Sample {
                value: SampleValue::ComplexF64(0.0, -3.5),
                valid: true
            })
        );
        assert_eq!(
            c64_band.sample(1),
            Some(Sample {
                value: SampleValue::ComplexF64(f64::INFINITY, 2.0),
                valid: false
            })
        );
        assert_eq!(c64_band.sample(2), None);
        assert_eq!(c64_band.validity().is_valid(0), Some(true));
        assert_eq!(c64_band.validity().is_valid(1), Some(false));
        assert_eq!(c64_band.validity().is_valid(2), None);
    }

    #[test]
    fn aligned_slab_empty_filled_alignment_and_debug() {
        let mut empty = AlignedF32Slab::new_uninit(0);
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.as_slice(), &[0.0_f32; 0]);
        assert_eq!(empty.as_mut_slice(), &mut [0.0_f32; 0]);
        assert_eq!(&*empty, &[0.0_f32; 0]);
        assert_eq!(&mut *empty, &mut [0.0_f32; 0]);

        let empty_filled = AlignedF32Slab::filled(0, 7.0);
        assert!(empty_filled.is_empty());

        let mut s = AlignedF32Slab::filled(17, 3.25);
        assert_eq!(s.len(), 17);
        assert!(!s.is_empty());
        assert_eq!((s.as_slice().as_ptr() as usize) % 64, 0);
        assert!(s.iter().all(|&v| v == 3.25));
        s[0] = -1.5;
        assert_eq!(s[0], -1.5);
        assert!(format!("{s:?}").contains("len: 17"));

        // BlockStats::ALL_NODATA
        const {
            assert!(BlockStats::ALL_NODATA.all_nodata);
            assert!(!BlockStats::ALL_NODATA.no_nodata);
        }
        assert!(BlockStats::ALL_NODATA.min.is_nan());
        assert!(BlockStats::ALL_NODATA.max.is_nan());

        // From<AlignedF32Slab> for BandData
        let b: BandData = s.into();
        assert_eq!(b.len(), 17);
        assert_eq!(b.byte_len(), 17 * 4);
        assert_eq!(b.as_f32_slice().unwrap()[0], -1.5);
    }

    #[test]
    fn band_data_metadata_accessors_and_get_f32_f64_i64_u64_agree() {
        // Empty band
        let empty = BandData::U8 { data: Box::new([]), nodata: None };
        assert!(empty.is_empty());
        assert!(empty.validity().is_empty());
        assert_eq!(empty.byte_len(), 0);

        // RgbU8Channel with invalid channel >= 3 returns None from sample()
        let rgb: Arc<[u8]> = Arc::from([10u8, 20, 30, 40, 50, 60]);
        let bad_ch = BandData::RgbU8Channel { rgb: rgb.clone(), channel: 3, nodata: None };
        assert_eq!(bad_ch.sample(0), None);

        // Build all 9 variants with 2 pixels: pixel 0 valid, pixel 1 nodata/masked/non-finite
        let mut f32_slab = AlignedF32Slab::new_uninit(2);
        f32_slab.copy_from_slice(&[12.5, f32::NAN]);
        let mut re32 = AlignedF32Slab::new_uninit(2);
        let mut im32 = AlignedF32Slab::new_uninit(2);
        re32.copy_from_slice(&[3.0, f32::NAN]);
        im32.copy_from_slice(&[4.0, 1.0]);

        let bands: Vec<(BandData, f64, usize, bool)> = vec![
            (BandData::F32(f32_slab), 12.5, 8, false),
            (BandData::F64(Box::new([12.5, f64::NAN])), 12.5, 16, false),
            (BandData::U16 { data: Box::new([500, 0]), nodata: Some(0) }, 500.0, 4, false),
            (BandData::U8 { data: Box::new([77, 255]), nodata: Some(255) }, 77.0, 2, false),
            (
                BandData::I64 {
                    data: Box::new([-99, 10]),
                    nodata: None,
                    valid: Some(Box::new([1, 0])),
                },
                -99.0,
                18,
                false,
            ),
            (
                BandData::U64 {
                    data: Box::new([123, 999]),
                    nodata: Some(999),
                    valid: None,
                },
                123.0,
                16,
                false,
            ),
            (
                BandData::RgbU8Channel {
                    rgb,
                    channel: 2,
                    nodata: Some(60),
                },
                30.0,
                2,
                false,
            ),
            (BandData::ComplexF32 { re: re32, im: im32 }, 5.0, 16, true),
            (
                BandData::ComplexF64 {
                    re: Box::new([3.0, 1.0]),
                    im: Box::new([4.0, f64::INFINITY]),
                },
                5.0,
                32,
                true,
            ),
        ];

        for (band, expected0, expected_bytes, expected_complex) in &bands {
            assert_eq!(band.len(), 2);
            assert!(!band.is_empty());
            assert_eq!(band.byte_len(), *expected_bytes);
            assert_eq!(band.is_complex(), *expected_complex);

            // Checked and unchecked f32/f64 getters agree
            assert!((band.get_f32(0) - *expected0 as f32).abs() < 1e-5);
            assert!((band.get_f64(0) - *expected0).abs() < 1e-9);
            assert!(band.get_f32(1).is_nan());
            assert!(band.get_f64(1).is_nan());
            // SAFETY: idx 0 and 1 are < band.len() == 2.
            unsafe {
                assert!((band.get_f32_unchecked(0) - *expected0 as f32).abs() < 1e-5);
                assert!((band.get_f64_unchecked(0) - *expected0).abs() < 1e-9);
                assert!(band.get_f32_unchecked(1).is_nan());
                assert!(band.get_f64_unchecked(1).is_nan());
            }

            // Complex getters on scalar vs complex bands
            let (cr32, ci32) = band.get_complex_f32(0);
            let (cr64, ci64) = band.get_complex_f64(0);
            if *expected_complex {
                assert_eq!((cr32, ci32), (3.0, 4.0));
                assert_eq!((cr64, ci64), (3.0, 4.0));
            } else {
                assert_eq!((cr32, ci32), (*expected0 as f32, 0.0));
                assert_eq!((cr64, ci64), (*expected0, 0.0));
                let (nr32, ni32) = band.get_complex_f32(1);
                let (nr64, ni64) = band.get_complex_f64(1);
                assert!(nr32.is_nan() && ni32.is_nan());
                assert!(nr64.is_nan() && ni64.is_nan());
            }
        }

        // Exact i64/u64 getters preserve >2^53 integers and return None on mismatch/nodata/masked
        let big_i64 = (1i64 << 53) + 7;
        let i64_band = BandData::I64 {
            data: Box::new([big_i64, -1, 42]),
            nodata: Some(-1),
            valid: Some(Box::new([1, 1, 0])),
        };
        assert_eq!(i64_band.get_i64(0), Some(big_i64));
        assert_eq!(i64_band.get_i64(1), None);
        assert_eq!(i64_band.get_i64(2), None);
        assert_eq!(i64_band.get_u64(0), None);
        // SAFETY: indices 0..3 are < len == 3.
        unsafe {
            assert_eq!(i64_band.get_i64_unchecked(0), Some(big_i64));
            assert_eq!(i64_band.get_i64_unchecked(1), None);
            assert_eq!(i64_band.get_i64_unchecked(2), None);
            assert_eq!(i64_band.get_u64_unchecked(0), None);
        }

        let big_u64 = (1u64 << 53) + 9;
        let u64_band = BandData::U64 {
            data: Box::new([big_u64, 0, 5]),
            nodata: Some(0),
            valid: Some(Box::new([1, 1, 0])),
        };
        assert_eq!(u64_band.get_u64(0), Some(big_u64));
        assert_eq!(u64_band.get_u64(1), None);
        assert_eq!(u64_band.get_u64(2), None);
        assert_eq!(u64_band.get_i64(0), None);
        // SAFETY: indices 0..3 are < len == 3.
        unsafe {
            assert_eq!(u64_band.get_u64_unchecked(0), Some(big_u64));
            assert_eq!(u64_band.get_u64_unchecked(1), None);
            assert_eq!(u64_band.get_u64_unchecked(2), None);
            assert_eq!(u64_band.get_i64_unchecked(0), None);
        }

        // Typed slice accessors on complex and f64 bands
        assert!(bands[1].0.as_f64_slice().is_some());
        assert!(bands[0].0.as_f64_slice().is_none());
        assert!(bands[7].0.as_complex_f32().is_some());
        assert!(bands[7].0.as_complex_f64().is_none());
        assert!(bands[8].0.as_complex_f64().is_some());
        assert!(bands[8].0.as_complex_f32().is_none());
    }

    #[test]
    fn unsigned_promotion_matches_checked_reads() {
        fn check(mut band: BandData) {
            let expected: Vec<_> = (0..band.len()).map(|i| band.get_f32(i).to_bits()).collect();
            let actual = band.make_f32_mut();
            assert!(actual.iter().map(|v| v.to_bits()).eq(expected));
        }

        for nodata in [None, Some(0), Some(u8::MAX)] {
            let data = [0, 1, 127, 255].into_iter().cycle().take(35).collect();
            check(BandData::U8 { data, nodata });
        }
        for nodata in [None, Some(0), Some(u16::MAX)] {
            let data = [0, 255, 256, u16::MAX].into_iter().cycle().take(35).collect();
            check(BandData::U16 { data, nodata });
        }
    }

    #[test]
    fn make_f32_mut_promotes_and_normalizes_nodata_to_nan() {
        // U16 promotion
        let mut u16_band = BandData::U16 {
            data: Box::new([10, 65535, 20]),
            nodata: Some(65535),
        };
        let slice = u16_band.make_f32_mut();
        assert_eq!(slice[0], 10.0);
        assert!(slice[1].is_nan());
        assert_eq!(slice[2], 20.0);
        slice[2] = 99.0;
        assert_eq!(u16_band.as_f32_slice().unwrap()[2], 99.0);

        // ComplexF64 promotion computes amplitude and normalizes non-finite to NaN
        let mut c64 = BandData::ComplexF64 {
            re: Box::new([6.0, f64::NAN]),
            im: Box::new([8.0, 2.0]),
        };
        let cs = c64.make_f32_mut();
        assert!((cs[0] - 10.0).abs() < 1e-6);
        assert!(cs[1].is_nan());

        // Already F32 stays in-place (same pointer)
        let mut f32_band = BandData::F32(AlignedF32Slab::filled(4, 1.0));
        let ptr_before = f32_band.as_f32_slice().unwrap().as_ptr();
        let fs = f32_band.make_f32_mut();
        assert_eq!(fs.as_ptr(), ptr_before);
        fs[1] = 2.0;
        assert_eq!(f32_band.as_f32_slice().unwrap()[1], 2.0);
    }

    #[cfg(unix)]
    #[test]
    fn slab_pool_survives_fork_while_parent_holds_mutex() {
        use std::sync::mpsc;

        // SAFETY: Standard POSIX libc symbols for Unix fork regression test.
        unsafe extern "C" {
            fn fork() -> std::ffi::c_int;
            fn waitpid(
                pid: std::ffi::c_int,
                status: *mut std::ffi::c_int,
                options: std::ffi::c_int,
            ) -> std::ffi::c_int;
            fn alarm(seconds: std::ffi::c_uint) -> std::ffi::c_uint;
            fn _exit(status: std::ffi::c_int) -> !;
        }

        // Warm up the 256×256 slab pool in the parent process.
        drop(AlignedF32Slab::filled(65_536, 1.0));

        let (locked_tx, locked_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let holder = std::thread::spawn(move || {
            let _guard = slab_pools().p256.lock().unwrap();
            locked_tx.send(()).unwrap();
            let _ = release_rx.recv();
        });

        // Wait until the parent thread is guaranteed to hold `p256`'s mutex.
        locked_rx.recv().unwrap();

        // SAFETY: Child only uses fork-safe `slab_pools()`, allocation, and `_exit`.
        let pid = unsafe { fork() };
        assert!(pid >= 0, "fork() failed");
        if pid == 0 {
            // SAFETY: Set a 5-second watchdog so any deadlock fails loudly via SIGALRM.
            unsafe { alarm(5) };
            let slab = AlignedF32Slab::filled(65_536, 42.5);
            if (slab[0] - 42.5).abs() > 1e-6 || (slab[65_535] - 42.5).abs() > 1e-6 {
                // SAFETY: Immediate child termination without running parent atexit handlers.
                unsafe { _exit(2) };
            }
            drop(slab);
            // Re-pop from the child's own fresh recycle pool.
            let recycled = AlignedF32Slab::new_uninit(65_536);
            if recycled.len() != 65_536 {
                // SAFETY: Immediate child termination.
                unsafe { _exit(3) };
            }
            drop(recycled);
            // SAFETY: Immediate child termination without running parent atexit handlers.
            unsafe { _exit(0) };
        }

        let mut status: std::ffi::c_int = 0;
        // SAFETY: `pid > 0` is the child returned by `fork()`.
        let waited = unsafe { waitpid(pid, &mut status, 0) };
        let _ = release_tx.send(());
        holder.join().unwrap();

        assert_eq!(waited, pid, "waitpid failed");
        let exited = (status & 0x7f) == 0;
        let code = (status >> 8) & 0xff;
        assert!(
            exited && code == 0,
            "child failed or deadlocked under held slab mutex (raw status={status})"
        );
    }
}
