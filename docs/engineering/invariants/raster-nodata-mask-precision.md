---
title: Nodata and validity mask precision across raster, kernel, and GeoTIFF
kind: invariant
crates:
  - cogzilla-codec
  - cogzilla-io
  - cogzilla-kernel
  - cogzilla-tiff
  - cogzilla-raster
  - cogzilla-tiler
paths:
  - crates/cogzilla-codec/src/lib.rs
  - crates/cogzilla-io/src/store/blocks.rs
  - crates/cogzilla-kernel/src/source.rs
  - crates/cogzilla-kernel/src/source/tests.rs
  - crates/cogzilla-raster/src/lib.rs
  - crates/cogzilla-raster/src/scalar.rs
  - crates/cogzilla-raster/src/tests.rs
  - crates/cogzilla-tiff/src/block.rs
  - crates/cogzilla-tiff/src/geotiff.rs
  - crates/cogzilla-tiff/src/geotiff/retype_tests.rs
  - crates/cogzilla-tiler/src/output/finalize.rs
enforced_by:
  - crates/cogzilla-kernel/src/source/tests.rs::copy_band_data_rect_to_f64_preserves_wide_values_and_exact_nodata
  - crates/cogzilla-raster/src/tests.rs::mask_validity_retype_and_exact_int_conversions
  - crates/cogzilla-raster/src/scalar.rs::scalar_value_preserves_64bit_integers_beyond_2_pow_53_3304
  - crates/cogzilla-tiff/src/geotiff/retype_tests.rs::a_float32_geotiff_is_rewritten_in_another_type
  - crates/cogzilla-tiff/src/geotiff/retype_tests.rs::retype_f32_geotiff_replaces_nan_with_zero_on_valid_masked_pixels
  - crates/cogzilla-io/src/store/tests.rs::planar_associated_alpha_unpremultiplies_color_planes_only_3100
  - crates/cogzilla-tiler/src/output/finalize/tests.rs::finalize_masked_planes_preserves_valid_unscaled_zero_and_per_band_masks_3305
---

# Nodata and validity mask precision across raster, kernel, and GeoTIFF

Narrowing sample values through `f32` or treating non-zero mask sentinels as valid causes silent data corruption on wide integer rasters, float32 GeoTIFFs, and masked outputs.

## Invariants

1. **Compare nodata in `f64` from the source type, never via `f32`:** In `Int32` or `Float64` rasters, `16_777_217` is valid when nodata is `16_777_216`. Routing through `f32` rounds `16_777_217` to `16_777_216` and masks valid pixels (#1157). For 64-bit integer metadata and point readouts above `2^53`, use `ScalarValue` (`CogIndex::scalar_nodata`, `PointResult::scalar_values`) so exact `i64`/`u64` values never round through `f64` (#3304).
2. **Mask validity is `is_finite() && m > 0.0`:** Both `255`/`0` masks (`.npy`) and `MAX`/`MIN` masks (retyped GeoTIFFs) rely on negative sentinels like `f32::MIN` being masked; `m != 0.0` misclassifies them as valid (#574).
3. **`NaN` on mask-valid pixels is replaced, not passed through:** Retyping replaces `NaN` on valid pixels with `nodata_fill.unwrap_or(0.0)` while preserving the raster's own sentinel such as `-9999.0` (#636). `NaN` on already-masked pixels is left untouched.
4. **Float32 GeoTIFF `NaN` nodata moves into an internal 1-bit mask IFD on retype:** Retyped outputs carry validity in the internal mask IFD with `nodata: None` rather than leaking `NaN` into integer or non-NaN-nodata types (#1158).
5. **Internal mask IFD takes exclusive precedence over dataset `GDAL_NODATA` and alpha:** `IfdMeta::tile_decode_policy` clears dataset `GDAL_NODATA` when an internal 1-bit mask IFD is active, while preserving intrinsic LERC validity (#3109). Decode-mask bypass uses `DecodeMask::from_validity_need` (#3286).
6. **Associated alpha (`ExtraSamples=1`) is unpremultiplied on base color channels only:** Chunky decoders (`cogzilla-codec`) unpremultiply base color channels unconditionally, and planar decoders (`cogzilla-io`) unpremultiply base color planes on the masked planar alpha sidecar path (`APPLY_MASK=true`) before alpha masking (leaving extra non-color bands such as NIR untouched, and promoting `U8`/`U16` bands with a `nodata` sentinel to `F32` to prevent false sentinel collisions) (#3100, #3305).
7. **Output finalization separates internal validity from output fill:** `OutputPolicy` / `finalize_masked_planes_f32` fills invalid pixels per band according to `return_mask` / `output_nodata` without clobbering valid unscaled `0.0` samples (#3305).

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-kernel --locked --lib source::tests::copy_band_data_rect_to_f64
RUST_MIN_STACK=8388608 cargo test -p cogzilla-tiff --locked --lib retype_tests
RUST_MIN_STACK=8388608 cargo test -p cogzilla-raster --locked --lib mask_validity
```
