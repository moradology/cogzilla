use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
use std::sync::Arc;
#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
use std::sync::atomic::{AtomicPtr, Ordering};
#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
use std::sync::{Arc, Mutex};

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
    pool.lock()
        .ok()
        .and_then(|mut g| g.pop().map(|SendF32Ptr(p)| p))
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
    #[allow(clippy::expect_used)]
    // invariant: len * 4 fits in usize (matches Vec::with_capacity contract)
    let bytes = len
        .checked_mul(std::mem::size_of::<f32>())
        .expect("invariant: AlignedF32Slab size overflow");
    // Page-align large slabs (>= 2 MiB) so `madvise(MADV_HUGEPAGE)` on Linux is guaranteed
    // page-aligned, reducing TLB pressure in multi-GiB block caches.
    let align = if bytes >= HUGE_SLAB_BYTES { 4096 } else { 64 };
    #[allow(clippy::expect_used)]
    // invariant: align is power of two (64 or 4096) and bytes <= isize::MAX - align
    Layout::from_size_align(bytes, align).expect("invariant: valid aligned f32 layout")
}

/// Advise the Linux kernel to back large page-aligned allocations with Transparent Huge Pages.
///
/// # Safety
/// `ptr` must be a valid page-aligned pointer to at least `bytes` allocated bytes.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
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
        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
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
        #[cfg(not(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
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
        std::slice::from_raw_parts_mut(
            slice.as_mut_ptr().cast::<u8>(),
            std::mem::size_of_val(slice),
        )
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
    if let Some(m) = valid
        // SAFETY: Caller guarantees idx is in bounds for the mask.
        && unsafe { *m.get_unchecked(idx) } == 0
    {
        return None;
    }
    // SAFETY: Caller guarantees idx is in bounds for data.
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
            Self::I64 { data, valid, .. } => data.len() * 8 + valid.as_ref().map_or(0, |v| v.len()),
            Self::U64 { data, valid, .. } => data.len() * 8 + valid.as_ref().map_or(0, |v| v.len()),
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

    /// Bounds-checked read of pixel `idx` as `(re, im)` `f32` (`nodata` / non-finite pairs normalized to `(NaN, NaN)`).
    #[inline(always)]
    pub fn get_complex_f32(&self, idx: usize) -> (f32, f32) {
        match self {
            Self::ComplexF32 { re, im } => {
                let r = re.as_slice()[idx];
                let i = im.as_slice()[idx];
                if r.is_finite() && i.is_finite() {
                    (r, i)
                } else {
                    (f32::NAN, f32::NAN)
                }
            }
            Self::ComplexF64 { re, im } => {
                let r = re[idx] as f32;
                let i = im[idx] as f32;
                if r.is_finite() && i.is_finite() {
                    (r, i)
                } else {
                    (f32::NAN, f32::NAN)
                }
            }
            _ => {
                let v = self.get_f32(idx);
                if v.is_finite() {
                    (v, 0.0)
                } else {
                    (f32::NAN, f32::NAN)
                }
            }
        }
    }

    /// Bounds-checked read of pixel `idx` as `(re, im)` `f64` (`nodata` / non-finite pairs normalized to `(NaN, NaN)`).
    #[inline(always)]
    pub fn get_complex_f64(&self, idx: usize) -> (f64, f64) {
        match self {
            Self::ComplexF64 { re, im } => {
                let r = re[idx];
                let i = im[idx];
                if r.is_finite() && i.is_finite() {
                    (r, i)
                } else {
                    (f64::NAN, f64::NAN)
                }
            }
            Self::ComplexF32 { re, im } => {
                let r = f64::from(re.as_slice()[idx]);
                let i = f64::from(im.as_slice()[idx]);
                if r.is_finite() && i.is_finite() {
                    (r, i)
                } else {
                    (f64::NAN, f64::NAN)
                }
            }
            _ => {
                let v = self.get_f64(idx);
                if v.is_finite() {
                    (v, 0.0)
                } else {
                    (f64::NAN, f64::NAN)
                }
            }
        }
    }

    /// Read pixel `idx` as `f32` without bounds checking (`nodata` normalized to `f32::NAN`).
    /// For complex bands, returns scalar amplitude `re.hypot(im)`.
    ///
    /// # Safety
    /// - `idx` must be `< self.len()`.
    /// - For `I64`/`U64` with `valid: Some(m)`, `idx` must be `< m.len()`.
    /// - For `ComplexF32`/`ComplexF64`, `idx` must be `< im.len()`.
    /// - For `RgbU8Channel`, `channel` must be `< 3`.
    #[inline(always)]
    pub unsafe fn get_f32_unchecked(&self, idx: usize) -> f32 {
        match self {
            // SAFETY: Caller guarantees `idx < self.len() == s.len()`.
            Self::F32(s) => unsafe { *s.as_slice().get_unchecked(idx) },
            // SAFETY: Caller guarantees `idx < self.len() == s.len()`.
            Self::F64(s) => unsafe { *s.get_unchecked(idx) as f32 },
            Self::I64 {
                data,
                nodata,
                valid,
            } => {
                // SAFETY: Caller guarantees idx is in bounds for data and any validity mask.
                unsafe { int64_opt_unchecked(data, *nodata, valid.as_deref(), idx) }
                    .map_or(f32::NAN, |v| v as f32)
            }
            Self::U64 {
                data,
                nodata,
                valid,
            } => {
                // SAFETY: Caller guarantees idx is in bounds for data and any validity mask.
                unsafe { int64_opt_unchecked(data, *nodata, valid.as_deref(), idx) }
                    .map_or(f32::NAN, |v| v as f32)
            }
            // SAFETY: Caller guarantees `idx < self.len() == re.len() == im.len()`.
            Self::ComplexF32 { re, im } => unsafe {
                let r = *re.as_slice().get_unchecked(idx);
                let i = *im.as_slice().get_unchecked(idx);
                if r.is_finite() && i.is_finite() {
                    r.hypot(i)
                } else {
                    f32::NAN
                }
            },
            // SAFETY: Caller guarantees `idx < self.len() == re.len() == im.len()`.
            Self::ComplexF64 { re, im } => unsafe {
                let r = *re.get_unchecked(idx);
                let i = *im.get_unchecked(idx);
                if r.is_finite() && i.is_finite() {
                    r.hypot(i) as f32
                } else {
                    f32::NAN
                }
            },
            // SAFETY: Caller guarantees `idx < self.len() == data.len()`.
            Self::U16 { data, nodata } => scalar_or_nan(
                unsafe { *data.get_unchecked(idx) },
                *nodata,
                f32::NAN,
                |v| v as f32,
            ),
            // SAFETY: Caller guarantees `idx < self.len() == data.len()`.
            Self::U8 { data, nodata } => scalar_or_nan(
                unsafe { *data.get_unchecked(idx) },
                *nodata,
                f32::NAN,
                |v| v as f32,
            ),
            Self::RgbU8Channel {
                rgb,
                channel,
                nodata,
            } => scalar_or_nan(
                // SAFETY: Caller guarantees idx indexes a complete RGB triplet and channel < 3.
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
            Self::I64 {
                data,
                nodata,
                valid,
            } => {
                if valid.as_ref().is_some_and(|m| m[idx] == 0) {
                    return f32::NAN;
                }
                let v = data[idx];
                if *nodata == Some(v) {
                    f32::NAN
                } else {
                    v as f32
                }
            }
            Self::U64 {
                data,
                nodata,
                valid,
            } => {
                if valid.as_ref().is_some_and(|m| m[idx] == 0) {
                    return f32::NAN;
                }
                let v = data[idx];
                if *nodata == Some(v) {
                    f32::NAN
                } else {
                    v as f32
                }
            }
            Self::ComplexF32 { re, im } => {
                let r = re.as_slice()[idx];
                let i = im.as_slice()[idx];
                if r.is_finite() && i.is_finite() {
                    r.hypot(i)
                } else {
                    f32::NAN
                }
            }
            Self::ComplexF64 { re, im } => {
                let r = re[idx];
                let i = im[idx];
                if r.is_finite() && i.is_finite() {
                    r.hypot(i) as f32
                } else {
                    f32::NAN
                }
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
            Self::I64 {
                data,
                nodata,
                valid,
            } => {
                if valid.as_ref().is_some_and(|m| m[idx] == 0) {
                    return f64::NAN;
                }
                let v = data[idx];
                if *nodata == Some(v) {
                    f64::NAN
                } else {
                    v as f64
                }
            }
            Self::U64 {
                data,
                nodata,
                valid,
            } => {
                if valid.as_ref().is_some_and(|m| m[idx] == 0) {
                    return f64::NAN;
                }
                let v = data[idx];
                if *nodata == Some(v) {
                    f64::NAN
                } else {
                    v as f64
                }
            }
            Self::F32(s) => s.as_slice()[idx] as f64,
            Self::ComplexF64 { re, im } => {
                let r = re[idx];
                let i = im[idx];
                if r.is_finite() && i.is_finite() {
                    r.hypot(i)
                } else {
                    f64::NAN
                }
            }
            Self::ComplexF32 { re, im } => {
                let r = f64::from(re.as_slice()[idx]);
                let i = f64::from(im.as_slice()[idx]);
                if r.is_finite() && i.is_finite() {
                    r.hypot(i)
                } else {
                    f64::NAN
                }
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
    /// - `idx` must be `< self.len()`.
    /// - For `I64`/`U64` with `valid: Some(m)`, `idx` must be `< m.len()`.
    /// - For `ComplexF32`/`ComplexF64`, `idx` must be `< im.len()`.
    /// - For `RgbU8Channel`, `channel` must be `< 3`.
    #[inline(always)]
    pub unsafe fn get_f64_unchecked(&self, idx: usize) -> f64 {
        match self {
            // SAFETY: Caller guarantees `idx < self.len() == s.len()`.
            Self::F64(s) => unsafe { *s.get_unchecked(idx) },
            Self::I64 {
                data,
                nodata,
                valid,
            } => {
                // SAFETY: Caller guarantees idx is in bounds for data and any validity mask.
                unsafe { int64_opt_unchecked(data, *nodata, valid.as_deref(), idx) }
                    .map_or(f64::NAN, |v| v as f64)
            }
            Self::U64 {
                data,
                nodata,
                valid,
            } => {
                // SAFETY: Caller guarantees idx is in bounds for data and any validity mask.
                unsafe { int64_opt_unchecked(data, *nodata, valid.as_deref(), idx) }
                    .map_or(f64::NAN, |v| v as f64)
            }
            // SAFETY: Caller guarantees `idx < self.len() == s.len()`.
            Self::F32(s) => unsafe { *s.as_slice().get_unchecked(idx) as f64 },
            // SAFETY: Caller guarantees `idx < self.len() == re.len() == im.len()`.
            Self::ComplexF64 { re, im } => unsafe {
                let r = *re.get_unchecked(idx);
                let i = *im.get_unchecked(idx);
                if r.is_finite() && i.is_finite() {
                    r.hypot(i)
                } else {
                    f64::NAN
                }
            },
            // SAFETY: Caller guarantees `idx < self.len() == re.len() == im.len()`.
            Self::ComplexF32 { re, im } => unsafe {
                let r = f64::from(*re.as_slice().get_unchecked(idx));
                let i = f64::from(*im.as_slice().get_unchecked(idx));
                if r.is_finite() && i.is_finite() {
                    r.hypot(i)
                } else {
                    f64::NAN
                }
            },
            // SAFETY: Caller guarantees `idx < self.len() == data.len()`.
            Self::U16 { data, nodata } => scalar_or_nan(
                unsafe { *data.get_unchecked(idx) },
                *nodata,
                f64::NAN,
                |v| v as f64,
            ),
            // SAFETY: Caller guarantees `idx < self.len() == data.len()`.
            Self::U8 { data, nodata } => scalar_or_nan(
                unsafe { *data.get_unchecked(idx) },
                *nodata,
                f64::NAN,
                |v| v as f64,
            ),
            Self::RgbU8Channel {
                rgb,
                channel,
                nodata,
            } => scalar_or_nan(
                // SAFETY: Caller guarantees idx indexes a complete RGB triplet and channel < 3.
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
            Self::I64 {
                data,
                nodata,
                valid,
            } => int64_opt(data, *nodata, valid.as_deref(), idx),
            _ => None,
        }
    }

    /// Bounds-checked exact `u64` read for `BandData::U64` (`None` if nodata/masked or not `U64`).
    #[inline(always)]
    pub fn get_u64(&self, idx: usize) -> Option<u64> {
        match self {
            Self::U64 {
                data,
                nodata,
                valid,
            } => int64_opt(data, *nodata, valid.as_deref(), idx),
            _ => None,
        }
    }

    /// Unchecked exact `i64` read for `BandData::I64` (`None` if nodata/masked or not `I64`).
    ///
    /// # Safety
    /// - `idx` must be `< self.len()`.
    /// - For `I64` with `valid: Some(m)`, `idx` must be `< m.len()`.
    #[inline(always)]
    pub unsafe fn get_i64_unchecked(&self, idx: usize) -> Option<i64> {
        match self {
            Self::I64 {
                data,
                nodata,
                valid,
            } => {
                // SAFETY: Caller guarantees idx is in bounds for data and any validity mask.
                unsafe { int64_opt_unchecked(data, *nodata, valid.as_deref(), idx) }
            }
            _ => None,
        }
    }

    /// Unchecked exact `u64` read for `BandData::U64` (`None` if nodata/masked or not `U64`).
    ///
    /// # Safety
    /// - `idx` must be `< self.len()`.
    /// - For `U64` with `valid: Some(m)`, `idx` must be `< m.len()`.
    #[inline(always)]
    pub unsafe fn get_u64_unchecked(&self, idx: usize) -> Option<u64> {
        match self {
            Self::U64 {
                data,
                nodata,
                valid,
            } => {
                // SAFETY: Caller guarantees idx is in bounds for data and any validity mask.
                unsafe { int64_opt_unchecked(data, *nodata, valid.as_deref(), idx) }
            }
            _ => None,
        }
    }

    /// Materialize this band into a mutable `AlignedF32Slab` (in-place if already `F32`,
    /// promoting `U8`/`U16` when arbitrary per-pixel `NaN` masking is needed).
    ///
    /// # Panics
    /// Panics if paired public fields are inconsistent (`valid.len() < data.len()`,
    /// `im.len() < re.len()`, or `RgbU8Channel { channel >= 3 }`).
    pub fn make_f32_mut(&mut self) -> &mut [f32] {
        if !matches!(self, Self::F32(_)) {
            match self {
                Self::I64 {
                    data,
                    valid: Some(m),
                    ..
                } => assert!(
                    m.len() >= data.len(),
                    "BandData::I64 validity mask length {} < data length {}",
                    m.len(),
                    data.len()
                ),
                Self::U64 {
                    data,
                    valid: Some(m),
                    ..
                } => assert!(
                    m.len() >= data.len(),
                    "BandData::U64 validity mask length {} < data length {}",
                    m.len(),
                    data.len()
                ),
                Self::ComplexF32 { re, im } => assert!(
                    im.len() >= re.len(),
                    "BandData::ComplexF32 im length {} < re length {}",
                    im.len(),
                    re.len()
                ),
                Self::ComplexF64 { re, im } => assert!(
                    im.len() >= re.len(),
                    "BandData::ComplexF64 im length {} < re length {}",
                    im.len(),
                    re.len()
                ),
                Self::RgbU8Channel { channel, .. } => assert!(
                    *channel < 3,
                    "BandData::RgbU8Channel channel {channel} out of range 0..3"
                ),
                _ => {}
            }
            let n = self.len();
            let mut slab = AlignedF32Slab::new_uninit(n);
            let dst = slab.as_mut_slice();
            match self {
                Self::U8 { data, nodata } => promote_to_f32(data, *nodata, dst),
                Self::U16 { data, nodata } => promote_to_f32(data, *nodata, dst),
                _ => {
                    for (i, d) in dst.iter_mut().enumerate() {
                        // SAFETY: `dst.len() == n == self.len()`, so `i < self.len()`, and the
                        // paired-field invariants (`valid`, `im`, `channel < 3`) were asserted above.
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
mod tests;
