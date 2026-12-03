#![allow(unsafe_code)]
//! Allocator defaults for `cogzilla-server` to prevent unbounded post-burst RSS retention.
//!
//! By default `mimalloc` delays OS page purging by 10 ms (`mi_option_purge_delay = 10`) and only
//! checks purge timers on subsequent allocations on the same thread, and eagerly commits arenas on
//! overcommit systems (`mi_option_arena_eager_commit = 2`). On high-core servers serving occasional
//! `@2x`/`@4x` or Lanczos bursts, this leaves hundreds of MiB of freed segments permanently
//! committed in `VmRSS` when traffic returns to `256×256` tiles or idles.
//!
//! Setting `mi_option_arena_eager_commit` to `0` via `mi_option_set_default` (which respects an
//! explicit `MIMALLOC_ARENA_EAGER_COMMIT` environment override) before `mimalloc` reserves its
//! initial arena is what removes most of that retention.
//!
//! `mi_option_purge_delay` is pinned at 10 ms rather than `0`. Purging on every free cost 13–19%
//! of cold-cache throughput on x86-64 (STAC mosaics and `u8` PNG tiles at concurrency 8), and any
//! non-zero delay recovers most of it. At 10 ms, steady `256×256` RSS is ~8% above a `0` delay,
//! and steady, peak burst and post-burst idle RSS all stay well under half of what they were with
//! both options at mimalloc's defaults. `MIMALLOC_PURGE_DELAY=0` restores the smallest footprint.

use std::ffi::{c_int, c_long};

/// `mi_option_arena_eager_commit` in mimalloc v2 & v3 (`include/mimalloc.h`).
const MI_OPTION_ARENA_EAGER_COMMIT: c_int = 4;
/// `mi_option_purge_delay` in mimalloc v2 & v3 (`include/mimalloc.h`).
const MI_OPTION_PURGE_DELAY: c_int = 15;
/// Purge delay in milliseconds (see the module docs for why it is not `0`).
const PURGE_DELAY_MS: c_long = 10;

// SAFETY: `cogzilla-server` links `mimalloc` (via `libmimalloc-sys`), which exports
// `mi_option_set_default` and `mi_option_get` with C ABI.
unsafe extern "C" {
    fn mi_option_set_default(option: c_int, value: c_long);
    #[cfg(test)]
    fn mi_option_get(option: c_int) -> c_long;
}

/// Apply conservative RSS defaults for `mimalloc`.
///
/// Uses `mi_option_set_default`, so any explicit `MIMALLOC_PURGE_DELAY` or
/// `MIMALLOC_ARENA_EAGER_COMMIT` environment variable set by the operator takes precedence.
pub fn configure_mimalloc_defaults() {
    // SAFETY: `mi_option_set_default` is thread-safe and valid to call at startup for known
    // `mi_option_t` enum discriminants.
    unsafe {
        mi_option_set_default(MI_OPTION_ARENA_EAGER_COMMIT, 0);
        // Matches mimalloc's current 10 ms default, but is pinned explicitly so a future
        // `libmimalloc-sys` upgrade cannot silently drift the purge delay (see #1604).
        mi_option_set_default(MI_OPTION_PURGE_DELAY, PURGE_DELAY_MS);
    }
}

/// Pre-`main` constructor so `mi_option_arena_eager_commit = 0` is installed *before* `mimalloc`
/// reserves arena 0 during Rust runtime startup (`lang_start` / `mi_process_init`).
#[cfg(target_os = "linux")]
#[used]
#[unsafe(link_section = ".init_array.00101")]
static INIT_MIMALLOC_DEFAULTS: extern "C" fn() = {
    extern "C" fn init() {
        configure_mimalloc_defaults();
    }
    init
};

#[cfg(target_os = "macos")]
#[used]
#[unsafe(link_section = "__DATA,__mod_init_func,mod_init_funcs")]
static INIT_MIMALLOC_DEFAULTS: extern "C" fn() = {
    extern "C" fn init() {
        configure_mimalloc_defaults();
    }
    init
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pre_main_constructor_sets_expected_options() {
        if std::env::var_os("MIMALLOC_PURGE_DELAY").is_none() {
            // SAFETY: `mi_option_get` is safe to call for valid option discriminants.
            assert_eq!(unsafe { mi_option_get(MI_OPTION_PURGE_DELAY) }, PURGE_DELAY_MS);
        }
        if std::env::var_os("MIMALLOC_ARENA_EAGER_COMMIT").is_none() {
            assert_eq!(unsafe { mi_option_get(MI_OPTION_ARENA_EAGER_COMMIT) }, 0);
        }
    }

    #[test]
    fn configure_mimalloc_defaults_sets_expected_options() {
        configure_mimalloc_defaults();
        if std::env::var_os("MIMALLOC_PURGE_DELAY").is_none() {
            // SAFETY: `mi_option_get` is safe to call for valid option discriminants.
            assert_eq!(unsafe { mi_option_get(MI_OPTION_PURGE_DELAY) }, PURGE_DELAY_MS);
        }
        if std::env::var_os("MIMALLOC_ARENA_EAGER_COMMIT").is_none() {
            assert_eq!(unsafe { mi_option_get(MI_OPTION_ARENA_EAGER_COMMIT) }, 0);
        }
    }

    #[test]
    fn configure_mimalloc_defaults_is_idempotent() {
        configure_mimalloc_defaults();
        configure_mimalloc_defaults();
        if std::env::var_os("MIMALLOC_PURGE_DELAY").is_none() {
            // SAFETY: `mi_option_get` is safe to call for valid option discriminants.
            assert_eq!(unsafe { mi_option_get(MI_OPTION_PURGE_DELAY) }, PURGE_DELAY_MS);
        }
        if std::env::var_os("MIMALLOC_ARENA_EAGER_COMMIT").is_none() {
            assert_eq!(unsafe { mi_option_get(MI_OPTION_ARENA_EAGER_COMMIT) }, 0);
        }
    }

    #[test]
    fn mimalloc_option_discriminants_match_abi() {
        assert_eq!(MI_OPTION_ARENA_EAGER_COMMIT, 4);
        assert_eq!(MI_OPTION_PURGE_DELAY, 15);
    }
}
