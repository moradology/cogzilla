//! Thin re-export over [`cogzilla_tiler::server_core::dataset`].

pub use cogzilla_tiler::server_core::dataset::{
    serve_dataset_bbox, serve_dataset_bounds, serve_dataset_info, serve_dataset_point,
    serve_dataset_preview, serve_dataset_statistics, serve_dataset_tile, serve_dataset_tilejson,
    serve_dataset_wmts, serve_dataset_wmts_with_zooms,
};
