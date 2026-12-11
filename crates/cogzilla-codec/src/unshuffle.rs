//! Byte-plane unshuffling (any element size; `2`, `4`, and `8` use SIMD kernels) for Blosc and
//! Zarr `shuffle`/`bitshuffle` codecs, provided by the external `deltiff` crate.
//!
//! [`unshuffle_planes`] checks lengths exactly: every plane must be `dst.len() / N` bytes and
//! `dst.len()` a multiple of `N`, otherwise it returns [`ShuffleError::LengthMismatch`].

pub use deltiff::Error as ShuffleError;
pub use deltiff::shuffle::unshuffle_planes;
