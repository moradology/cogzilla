//! Consolidated integration test suite: mosaic_stac_suite.

#![recursion_limit = "256"] // Async future chain from `post_json` through `gpu_backend` exceeds default 128 depth.

#[path = "../common/mod.rs"]
mod common;

mod geoparquet_cql2_1186_1187;
mod geoparquet_first_valid_oracle;
mod geoparquet_mosaic_e2e;
mod geoparquet_pixel_selection_1188;
mod mosaic_npy_f64_header_1278;
mod mosaic_npy_nodata_1283;
mod mosaic_pgstac_bbox_f64_1281;
mod mosaic_read_ahead;
mod mosaic_register_validation_1285;
mod mosaic_return_mask_f64_1275;
mod stac_wide_bidx_1273;
mod startup_mosaic_revalidation_1268;
