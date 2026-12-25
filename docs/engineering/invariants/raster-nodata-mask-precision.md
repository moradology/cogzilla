---
title: Nodata and validity mask precision across raster, kernel, and GeoTIFF
kind: invariant
crates:
  - cogzilla-kernel
  - cogzilla-py
  - cogzilla-tiff
  - cogzilla-raster
  - cogzilla-tiler
  - cogzilla-wasm
paths:
  - crates/cogzilla-io/src/store/opened.rs
  - crates/cogzilla-kernel/src/render.rs
  - crates/cogzilla-kernel/src/render/dem.rs
  - crates/cogzilla-kernel/src/render/rgb.rs
  - crates/cogzilla-kernel/src/render/single_band.rs
  - crates/cogzilla-kernel/src/source.rs
  - crates/cogzilla-kernel/src/source/tests.rs
  - crates/cogzilla-py/src/raster.rs
  - crates/cogzilla-raster/src/lib.rs
  - crates/cogzilla-raster/src/scalar.rs
  - crates/cogzilla-raster/src/tests.rs
  - crates/cogzilla-tiff/src/block.rs
  - crates/cogzilla-tiff/src/geotiff.rs
  - crates/cogzilla-tiff/src/geotiff/retype_tests.rs
  - crates/cogzilla-tiler/src/buffer.rs
  - crates/cogzilla-tiler/src/cog_reader.rs
  - crates/cogzilla-tiler/src/cog_reader/native_crop.rs
  - crates/cogzilla-tiler/src/polygon_stats.rs
  - crates/cogzilla-tiler/src/reader.rs
  - crates/cogzilla-tiler/src/zarr/reader.rs
  - crates/cogzilla-wasm/src/export.rs
enforced_by:
  - crates/cogzilla-kernel/src/source/tests.rs::copy_band_data_rect_to_f64_preserves_wide_values_and_exact_nodata
  - crates/cogzilla-kernel/src/render/single_band/tests.rs::infinite_pixels_encode_like_nan
  - crates/cogzilla-kernel/src/render/single_band/tests.rs::infinity_leaves_finite_bilinear_neighborhoods_alone
  - crates/cogzilla-kernel/src/render/rgb/tests.rs::nearest_draws_infinity_like_nan
  - crates/cogzilla-kernel/src/render/rgb/tests.rs::interpolated_infinity_is_missing_and_leaves_finite_neighborhoods_alone
  - crates/cogzilla-kernel/src/render/rgb/tests.rs::strict_interpolation_drops_only_pixels_that_blend_an_infinity
  - crates/cogzilla-kernel/src/render/speckle/tests.rs::filtered_sar_rgb_needs_both_polarizations
  - crates/cogzilla-tiler/src/bbox/cpu_render/tests.rs::infinite_rgb_and_sar_bands_paint_like_nan
  - crates/cogzilla-raster/src/tests.rs::mask_validity_retype_and_exact_int_conversions
  - crates/cogzilla-raster/src/scalar.rs::scalar_value_preserves_64bit_integers_beyond_2_pow_53_3304
  - crates/cogzilla-tiff/src/geotiff/retype_tests.rs::a_float32_geotiff_is_rewritten_in_another_type
  - crates/cogzilla-tiff/src/geotiff/retype_tests.rs::retype_f32_geotiff_replaces_nan_with_zero_on_valid_masked_pixels
  - crates/cogzilla-tiff/src/block/tests.rs::tiff_block_internal_mask_replaces_gdal_nodata_3109
  - crates/cogzilla-tiler/src/buffer/tests.rs::f64_samples_near_nodata_need_a_dataset_mask_3088
  - crates/cogzilla-tiler/src/cog_reader/tests.rs::internal_mask_takes_precedence_over_gdal_nodata_3109
  - crates/cogzilla-tiler/src/cog_reader/tests.rs::wide_reads_keep_f64_values_and_validity_3088
  - crates/cogzilla-tiler/src/cog_reader/tests.rs::read_reports_the_nodata_override_3088
  - crates/cogzilla-tiler/src/zarr/reader/tests.rs::zarr_read_reports_the_nodata_override_3088
  - crates/cogzilla-tiler/src/polygon_stats/tests.rs::polygon_stats_keep_wide_samples_exact_3088
  - crates/cogzilla-tiler/src/polygon_stats/tests.rs::narrow_planes_reduce_alike_in_f32_and_f64_3088
  - crates/cogzilla-tiler/src/reader/tests.rs::encode_raster_buffer_writes_masks_that_gdal_reads
  - crates/cogzilla-tiff/src/geotiff/cog_compressed_tests.rs::translucent_overviews_average_opacity_3340
  - crates/cogzilla-wasm/src/export/fidelity_tests.rs::transparency_reads_as_gdal_validity_for_every_band_count
  - crates/cogzilla-wasm/src/export/fidelity_tests.rs::nodata_and_alpha_both_hide_pixels
  - crates/cogzilla-wasm/src/export/fidelity_tests.rs::infinite_and_nan_samples_stay_valid_beside_finite_nodata
  - crates/cogzilla-wasm/src/export/fidelity_tests.rs::nodata_outside_the_dtype_does_not_leave_missing_pixels_unmarked
  - crates/cogzilla-wasm/src/export/fidelity_tests.rs::samples_equal_to_nodata_stay_apart_from_missing_ones
  - crates/cogzilla-wasm/src/export/fidelity_tests.rs::nan_samples_that_the_source_mask_shows_stay_valid
  - crates/cogzilla-wasm/src/export/fidelity_tests.rs::crops_on_the_source_grid_do_not_interpolate
  - crates/cogzilla-wasm/src/export/fidelity_tests.rs::encode_cog_mask_reads_as_gdal_validity_for_every_dtype
  - crates/cogzilla-wasm/src/export/fidelity_tests.rs::float_crops_store_the_finite_nodata_value
  - crates/cogzilla-wasm/src/export/fidelity_tests.rs::bands_that_miss_different_pixels_keep_their_own_validity
  - crates/cogzilla-wasm/src/export/fidelity_tests.rs::rgba_crops_keep_translucent_and_opaque_alpha
  - crates/cogzilla-wasm/src/export/fidelity_tests.rs::wide_dtypes_export_bit_exact
  - crates/cogzilla-wasm/src/export/fidelity_tests.rs::raw_crops_keep_band_scaling_and_unscaled_crops_drop_it
  - crates/cogzilla-wasm/src/export/fidelity_tests.rs::unscaled_float64_crops_stay_float64_3088
---

# Nodata and validity mask precision across raster, kernel, and GeoTIFF

Narrowing sample values through `f32` or treating non-zero mask sentinels as valid causes silent data corruption on wide integer rasters, float32 GeoTIFFs, and masked outputs.

## Invariants

1. **Compare nodata in `f64` from the source type, never via `f32`:** In `Int32` or `Float64` rasters, `16_777_217` is valid when nodata is `16_777_216`. Routing through `f32` rounds `16_777_217` to `16_777_216` and masks valid pixels (#1157). For 64-bit integer metadata above `2^53`, use `ScalarValue` (`CogIndex::scalar_nodata`) so exact `i64`/`u64` values never round through `f64` (#3304).
2. **Mask validity is `is_finite() && m > 0.0`:** Both `255`/`0` masks (`.npy`) and `MAX`/`MIN` masks (retyped GeoTIFFs) rely on negative sentinels like `f32::MIN` being masked; `m != 0.0` misclassifies them as valid (#574).
3. **`NaN` on mask-valid pixels is replaced, not passed through:** Retyping replaces `NaN` on valid pixels with `nodata_fill.unwrap_or(0.0)` while preserving the raster's own sentinel such as `-9999.0` (#636). `NaN` on already-masked pixels is left untouched.
4. **Float32 GeoTIFF `NaN` nodata moves into an internal 1-bit mask IFD on retype:** Retyped outputs carry validity in the internal mask IFD with `nodata: None` rather than leaking `NaN` into integer or non-NaN-nodata types (#1158).
5. **Decode-mask bypass uses `DecodeMask::from_validity_need`:** All block-fetch mask-bypass decisions route through `bbox::resolved_grid::decode_mask_for_ifd` → `DecodeMask::from_validity_need` (#3286).
6. **`BandSource::no_nodata` selects sampling; `BandSource::all_finite` gates opaque images:** Decoders count infinities as valid samples, so `no_nodata` and `clean_interpolation` allow them, and an infinity must not move finite neighborhoods off the clean blend (its f64 intermediates neither round `100.0` nor overflow `f32::MAX`). Single-band images draw `±Inf` transparent: an opaque encoder needs `all_finite` as well as a clean sampler, and masked encoders test finiteness, not `is_nan()` (#3489). The same holds for three-band images: an infinite RGB band takes the nodata fill a NaN band takes, a pixel without a finite band is transparent, and SAR RGB, which needs both polarizations, is transparent if either is infinite, with or without a speckle filter (#3510).
7. **A tap of zero weight is never read into a blend:** `0 * Inf` is `NaN`, so an infinity would erase the finite pixels beside it at whole-pixel offsets. Checked samplers and the GPU shaders skip such taps. The clean blends of single-band, RGB, SAR and speckle images do not test weights: if the source is not `all_finite` and a clean blend is non-finite, the pixel is sampled again with the checked sampler (#3510).
8. **An alpha band is validity to GDAL only in `UInt8`/`UInt16` files with one or three data bands:** Full opacity is the type's maximum (`65535`, not `255`). A nodata tag switches it off, so the two are never written together without a mask IFD. Every other mask goes into the internal 1-bit IFD (#3340).
9. **GDAL ignores nodata beside a mask IFD:** One dataset mask turns a sentinel missing from a single band into data, so bands that miss different pixels rely on the nodata tag alone. If the output type cannot hold the nodata value, or a valid sample equals it, crops pick an unused one, or fail if an integer type has none left. They store a finite nodata value in every missing sample whenever they write its tag (#3340). Reads follow the same rule per IFD: `OpenedCog::ifd_tile_nodata` (decode) and `ifd_sample_nodata` (comparisons after decode, always with the level actually read) drop the file's `GDAL_NODATA` beside a usable mask IFD, while a caller's `?nodata=` override still applies, even when it names the file's own value (#3109).
10. **A plain crop is a copy:** `NativeCrop` reads wide types in `f64`, writes source alpha as stored with its `ExtraSamples` code, and records each selected band's scale and offset unless `unscale` applied them. On the source's own pixel grid it never interpolates. `±Inf`, and `NaN` that a mask IFD shows or that stands beside another nodata value, are valid samples, as in GDAL (#3340).
11. **Overview alpha is a mask or an opacity, never both:** If the full-resolution alpha is only transparent or opaque, an overview pixel is opaque when any source pixel is. Otherwise alpha is averaged over the whole footprint, straight colors are weighted by it, and premultiplied colors are averaged with the transparent pixels (#3340).
12. **Wide band reads are `f64`:** `CogReader::read` returns `RasterPlanes::F64` for plain bands of every type where `SampleType::needs_f64()` holds, because `1e39` becomes `inf` in `f32` and so also loses its validity. `zonal_stats` reduces such buffers in `f64`. Expressions and grids that are not north-up still compute in `f32`. WASM links only the `f64` reducers, as a second copy costs about 70 KB: for narrower samples `ZoneOnGrid::stats_f64` rounds categories to `f32` and infers the bin edge precision per band after masking, as the `f32` reducers do. A crop of a `Float64` file stays `Float64` with `unscale` too (#3088).
13. **A `MaskedArray` keeps its mask:** `RasterMask` has one flag per pixel, so `RasterArray.from_numpy` marks a pixel invalid if any band masks it (#3088).
14. **GDAL matches `Float64` nodata with `Float32` tolerance:** it masks any float sample within two `f32` ulps of the tag (`16_777_216` beside nodata `16_777_217`), so a valid sample that close needs a dataset mask (#3088).
15. **A buffer reports the nodata it was read with:** `ReadOpts::nodata_override` replaces `BandMeta::nodata` on plain, expression and Zarr reads (where it masks in addition to the fill value). Without one, a computed COG band reports none (#3088).

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-kernel --locked --lib source::tests::copy_band_data_rect_to_f64
RUST_MIN_STACK=8388608 cargo test -p cogzilla-tiff --locked --lib retype_tests
RUST_MIN_STACK=8388608 cargo test -p cogzilla-raster --locked --lib mask_validity
RUST_MIN_STACK=8388608 cargo test -p cogzilla-wasm --locked --lib export::fidelity_tests
```
