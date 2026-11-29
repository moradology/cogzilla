//! Mosaic compositing ([`MosaicReader`]), 2..=4-window temporal change algebra
//! ([`MosaicDiffReader`]), `MOSAIC_SCENES_AHEAD` short-circuiting, and GPU mosaic compositing
//! ([`FoldGpuExt`]) (#856).

pub mod engine;
pub mod gpu;
pub mod reader;

pub use engine::{
    MAX_PLANES_PER_RASTER, MOSAIC_SCENES_AHEAD, on_one_grid, value_bands, wanted_bands,
};
pub use gpu::FoldGpuExt;
pub use reader::{MosaicDiffReader, MosaicQuery, MosaicReader, MosaicWindowSpec};
