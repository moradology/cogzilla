//! Byte-plane unshuffling (`elem_size` 2, 4, and 8) for Blosc and Zarr `shuffle`/`bitshuffle`
//! codecs, provided by the external `tiff-predictor` crate.

pub use tiff_predictor::shuffle::{unshuffle_planes_2, unshuffle_planes_4, unshuffle_planes_8};
