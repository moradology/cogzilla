//! Consolidated integration test suite: zarr_suite.

#[path = "../common/mod.rs"]
mod common;

mod kerchunk_parquet_revalidation_1301;
mod local_zarr_revalidation_1300;
mod stac_zarr_api;
mod zarr_api;
mod zarr_cf_crs_1165_1166;
mod zarr_dtype_and_base64_fill_1168_1169;
mod zarr_expr_bidx_1279;
mod zarr_nodata_1249_1250;
mod zarr_packed_coords_1248;
mod zarr_remote_revalidation_1156;
mod zarr_resampling_footprint_1167;
mod zarr_sel_and_time_1170_1171;
mod zarr_unscale_f64_1251;
