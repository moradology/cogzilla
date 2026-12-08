//! Fuzz target for the shared Arrow C Data Interface and DLPack C-ABI FFI validators
//! in `cogzilla_raster::ffi_abi` (the same validation code called by `cogzilla-py`).
#![no_main]

use cogzilla_raster::ffi_abi::eval_ffi_fuzz_input;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = eval_ffi_fuzz_input(data);
});
