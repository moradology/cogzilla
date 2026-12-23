---
title: Nodata and validity mask precision across raster, kernel, and GeoTIFF
kind: invariant
crates:
  - cogzilla-kernel
  - cogzilla-tiff
  - cogzilla-raster
paths:
  - crates/cogzilla-kernel/src/render.rs
  - crates/cogzilla-kernel/src/render/dem.rs
  - crates/cogzilla-kernel/src/render/rgb.rs
  - crates/cogzilla-kernel/src/render/single_band.rs
  - crates/cogzilla-kernel/src/source.rs
  - crates/cogzilla-kernel/src/source/tests.rs
  - crates/cogzilla-raster/src/lib.rs
  - crates/cogzilla-raster/src/scalar.rs
  - crates/cogzilla-raster/src/tests.rs
  - crates/cogzilla-tiff/src/block.rs
  - crates/cogzilla-tiff/src/geotiff.rs
  - crates/cogzilla-tiff/src/geotiff/retype_tests.rs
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

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-kernel --locked --lib source::tests::copy_band_data_rect_to_f64
RUST_MIN_STACK=8388608 cargo test -p cogzilla-tiff --locked --lib retype_tests
RUST_MIN_STACK=8388608 cargo test -p cogzilla-raster --locked --lib mask_validity
```
