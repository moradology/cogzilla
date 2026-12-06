use super::*;

fn cpu_quantile(sorted: &[f32], q: f64) -> f32 {
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (pos.ceil() as usize).min(sorted.len() - 1);
    let v_lo = f64::from(sorted[lo]);
    let v_hi = f64::from(sorted[hi]);
    (v_lo + (pos - (lo as f64)) * (v_hi - v_lo)) as f32
}

fn cpu_select(planes: &[Vec<f32>], idx: usize, method: GpuPixelSelection) -> f32 {
    let mut vals: Vec<f32> = planes
        .iter()
        .map(|p| p[idx])
        .filter(|v| v.is_finite())
        .collect();
    if vals.is_empty() {
        return if matches!(method, GpuPixelSelection::Count) {
            0.0
        } else {
            f32::NAN
        };
    }
    match method {
        GpuPixelSelection::First => vals[0],
        GpuPixelSelection::Highest => vals.into_iter().fold(f32::NEG_INFINITY, f32::max),
        GpuPixelSelection::Lowest => vals.into_iter().fold(f32::INFINITY, f32::min),
        GpuPixelSelection::Mean => vals.iter().sum::<f32>() / vals.len() as f32,
        GpuPixelSelection::Median => {
            vals.sort_by(|a, b| a.total_cmp(b));
            let m = vals.len() / 2;
            if vals.len() % 2 == 1 {
                vals[m]
            } else {
                0.5 * (vals[m - 1] + vals[m])
            }
        }
        GpuPixelSelection::Stdev => {
            let mean = vals.iter().sum::<f32>() / vals.len() as f32;
            let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>()
                / vals.len() as f32;
            var.sqrt()
        }
        GpuPixelSelection::Count => vals.len() as f32,
        GpuPixelSelection::Percentile(p) => {
            vals.sort_by(|a, b| a.total_cmp(b));
            cpu_quantile(&vals, f64::from(p) / 100.0)
        }
        GpuPixelSelection::Iqr => {
            vals.sort_by(|a, b| a.total_cmp(b));
            let p25 = f64::from(cpu_quantile(&vals, 0.25));
            let p75 = f64::from(cpu_quantile(&vals, 0.75));
            ((p75 - p25).max(0.0)) as f32
        }
        GpuPixelSelection::Medoid => {
            let mut sorted = vals.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let m = cpu_quantile(&sorted, 0.5);
            *vals
                .iter()
                .min_by(|a, b| {
                    let da = (*a - m) * (*a - m);
                    let db = (*b - m) * (*b - m);
                    da.total_cmp(&db)
                })
                .unwrap()
        }
    }
}

#[test]
fn gpu_mosaic_all_seven_pixel_selection_methods_match_cpu() {
    let Some(ctx) = crate::context::test_gpu_context("gpu_mosaic_matches_cpu") else {
        return;
    };
    let mut comp = GpuMosaicCompositor::new(&ctx);

    let w = 256u32;
    let h = 256u32;
    let n = (w * h) as usize;
    let num_scenes = 12usize;
    let mut planes = Vec::with_capacity(num_scenes);
    for s in 0..num_scenes {
        let mut p = vec![0.0f32; n];
        for i in 0..n {
            // Create deterministic cloud masks + an all-nodata region
            if i < 50 || ((i + s * 37) % 5 == 0) {
                p[i] = f32::NAN;
            } else {
                p[i] = 100.0 + ((i * 13 + s * 97) % 1000) as f32 * 0.5;
            }
        }
        planes.push(p);
    }
    let refs: Vec<&[f32]> = planes.iter().map(Vec::as_slice).collect();
    let stack = comp.upload_scenes(&refs, w, h).unwrap();

    for &method in &[
        GpuPixelSelection::First,
        GpuPixelSelection::Highest,
        GpuPixelSelection::Lowest,
        GpuPixelSelection::Mean,
        GpuPixelSelection::Median,
        GpuPixelSelection::Stdev,
        GpuPixelSelection::Count,
        GpuPixelSelection::Percentile(10),
        GpuPixelSelection::Percentile(20),
        GpuPixelSelection::Percentile(25),
        GpuPixelSelection::Percentile(75),
        GpuPixelSelection::Percentile(90),
        GpuPixelSelection::Iqr,
        GpuPixelSelection::Medoid,
    ] {
        let MosaicCompositeResult::F32(staged_out) = comp
            .composite(MosaicUpload::Staged(&stack), method, MosaicOutput::F32)
            .unwrap()
        else {
            unreachable!();
        };
        let MosaicCompositeResult::F32(direct_out) = comp
            .composite(
                MosaicUpload::Direct {
                    planes: &refs,
                    width: w,
                    height: h,
                },
                method,
                MosaicOutput::F32,
            )
            .unwrap()
        else {
            unreachable!();
        };
        assert_eq!(staged_out.len(), direct_out.len());
        for i in 0..n {
            assert_eq!(
                staged_out[i].to_bits(),
                direct_out[i].to_bits(),
                "{method:?} px {i}: Staged vs Direct bit mismatch"
            );
        }
        let mut max_err = 0.0f32;
        let mut mask_err = 0usize;
        for i in 0..n {
            let c = cpu_select(&planes, i, method);
            let g = staged_out[i];
            if c.is_nan() != g.is_nan() {
                mask_err += 1;
            } else if !c.is_nan() {
                max_err = max_err.max((c - g).abs());
            }
        }
        assert_eq!(mask_err, 0, "{method:?}: nodata mask mismatch");
        assert!(max_err <= 1e-3, "{method:?}: max err {max_err} > 1e-3");
    }

    // 1-band Medoid tie-break: [16777218, 16777220, 16777216, 16777222] has exact median
    // 16777219, so earliest central scene (16777218) must win instead of float-rounded 16777220 (#1684).
    let p0 = [16_777_218.0f32];
    let p1 = [16_777_220.0f32];
    let p2 = [16_777_216.0f32];
    let p3 = [16_777_222.0f32];
    let tie_stack = comp.upload_scenes(&[&p0, &p1, &p2, &p3], 1, 1).unwrap();
    let MosaicCompositeResult::F32(medoid_out) = comp
        .composite(
            MosaicUpload::Staged(&tie_stack),
            GpuPixelSelection::Medoid,
            MosaicOutput::F32,
        )
        .unwrap()
    else {
        unreachable!();
    };
    assert_eq!(medoid_out, vec![16_777_218.0f32]);
}

#[test]
fn gpu_mosaic_batched_bands_and_fused_jpeg_match_reference() {
    let Some(ctx) = crate::context::test_gpu_context("gpu_mosaic_batched_bands_and_fused_jpeg_match_reference") else {
        return;
    };
    let mut comp = GpuMosaicCompositor::new(&ctx);
    let mut jpeg = crate::GpuJpegEncoder::new(&ctx);

    // 512x512 x 8 scenes = 8 MiB (> 2 MiB threshold, exercises parallel mapped_at_creation).
    let w = 512u32;
    let h = 512u32;
    let n = (w * h) as usize;
    let num_scenes = 8usize;
    let make_band = |seed: usize| -> Vec<Vec<f32>> {
        (0..num_scenes)
            .map(|s| {
                (0..n)
                    .map(|i| {
                        if (i + s * 31 + seed * 17).is_multiple_of(9) {
                            f32::NAN
                        } else {
                            40.0 + ((i * 7 + s * 53 + seed * 29) % 200) as f32
                        }
                    })
                    .collect()
            })
            .collect()
    };
    let b0 = make_band(0);
    let b1 = make_band(1);
    let b2 = make_band(2);
    let r0: Vec<&[f32]> = b0.iter().map(Vec::as_slice).collect();
    let r1: Vec<&[f32]> = b1.iter().map(Vec::as_slice).collect();
    let r2: Vec<&[f32]> = b2.iter().map(Vec::as_slice).collect();
    let s0 = comp.upload_scenes(&r0, w, h).unwrap();
    let s1 = comp.upload_scenes(&r1, w, h).unwrap();
    let s2 = comp.upload_scenes(&r2, w, h).unwrap();
    let direct_bands: Vec<Vec<&[f32]>> = vec![r0.clone(), r1.clone(), r2.clone()];

    for &method in &[
        GpuPixelSelection::Median,
        GpuPixelSelection::Mean,
        GpuPixelSelection::Stdev,
    ] {
        let MosaicCompositeResult::F32Bands(staged_batched) = comp
            .composite(
                MosaicUpload::StagedBands(&[&s0, &s1, &s2]),
                method,
                MosaicOutput::F32Bands,
            )
            .unwrap()
        else {
            unreachable!();
        };
        let MosaicCompositeResult::F32Bands(direct_batched) = comp
            .composite(
                MosaicUpload::DirectBands {
                    bands: &direct_bands,
                    width: w,
                    height: h,
                },
                method,
                MosaicOutput::F32Bands,
            )
            .unwrap()
        else {
            unreachable!();
        };
        assert_eq!(staged_batched.len(), 3);
        assert_eq!(direct_batched.len(), 3);
        for (b_idx, ((stack, got_staged), got_direct)) in [&s0, &s1, &s2]
            .into_iter()
            .zip(&staged_batched)
            .zip(&direct_batched)
            .enumerate()
        {
            let MosaicCompositeResult::F32(single) = comp
                .composite(MosaicUpload::Staged(stack), method, MosaicOutput::F32)
                .unwrap()
            else {
                unreachable!();
            };
            assert_eq!(got_staged.len(), single.len());
            assert_eq!(got_direct.len(), single.len());
            for i in 0..n {
                assert_eq!(
                    got_staged[i].to_bits(),
                    single[i].to_bits(),
                    "{method:?} band {b_idx} px {i} staged mismatch"
                );
                assert_eq!(
                    got_direct[i].to_bits(),
                    single[i].to_bits(),
                    "{method:?} band {b_idx} px {i} direct mismatch"
                );
            }
        }
    }

    // 1-pass fused Mosaic -> GPU JPEG and Styled (Rgba8 + IndexedU8) must be bit-identical
    // across Staged and Direct uploads, and fused JPEG must match 2-pass RGBA8 -> GPU JPEG.
    let mut lut = [0u32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let v = i as u32;
        *slot = v | ((255 - v) << 8) | (((v * 3) & 0xff) << 16) | (0xff << 24);
    }
    let MosaicCompositeResult::Bytes(staged_jpg) = comp
        .composite(
            MosaicUpload::Staged(&s0),
            GpuPixelSelection::Median,
            MosaicOutput::StyledJpeg {
                lut: &lut,
                jpeg: &mut jpeg,
                quality: 85,
                rescale: (40.0, 240.0),
            },
        )
        .unwrap()
    else {
        unreachable!();
    };
    let MosaicCompositeResult::Bytes(direct_jpg) = comp
        .composite(
            MosaicUpload::Direct {
                planes: &r0,
                width: w,
                height: h,
            },
            GpuPixelSelection::Median,
            MosaicOutput::StyledJpeg {
                lut: &lut,
                jpeg: &mut jpeg,
                quality: 85,
                rescale: (40.0, 240.0),
            },
        )
        .unwrap()
    else {
        unreachable!();
    };
    assert!(staged_jpg.starts_with(&[0xff, 0xd8]) && staged_jpg.ends_with(&[0xff, 0xd9]));
    assert_eq!(
        staged_jpg, direct_jpg,
        "StyledJpeg must be bit-exact between Staged and Direct"
    );

    for out_kind in [GpuPixelOutput::Rgba8, GpuPixelOutput::IndexedU8] {
        let MosaicCompositeResult::Bytes(staged_styled) = comp
            .composite(
                MosaicUpload::Staged(&s0),
                GpuPixelSelection::Median,
                MosaicOutput::Styled {
                    lut: &lut,
                    out: out_kind,
                    rescale: (40.0, 240.0),
                },
            )
            .unwrap()
        else {
            unreachable!();
        };
        let MosaicCompositeResult::Bytes(direct_styled) = comp
            .composite(
                MosaicUpload::Direct {
                    planes: &r0,
                    width: w,
                    height: h,
                },
                GpuPixelSelection::Median,
                MosaicOutput::Styled {
                    lut: &lut,
                    out: out_kind,
                    rescale: (40.0, 240.0),
                },
            )
            .unwrap()
        else {
            unreachable!();
        };
        assert_eq!(
            staged_styled, direct_styled,
            "Styled ({out_kind:?}) must be bit-exact between Staged and Direct"
        );
        if out_kind == GpuPixelOutput::Rgba8 {
            let ref_jpg = jpeg.encode_rgba8(&staged_styled, w, h, 85).unwrap();
            assert_eq!(
                staged_jpg, ref_jpg,
                "1-pass fused Mosaic->GPU JPEG must be bit-exact vs 2-pass RGBA8->GPU JPEG"
            );
        }
    }
}

#[test]
fn gpu_mosaic_rgb_rgba8_and_fused_jpeg_match_cpu() {
    let Some(ctx) = crate::context::test_gpu_context("gpu_mosaic_rgb_rgba8_and_fused_jpeg_match_cpu") else {
        return;
    };
    let mut comp = GpuMosaicCompositor::new(&ctx);
    let mut jpeg = crate::GpuJpegEncoder::new(&ctx);

    let w = 256u32;
    let h = 256u32;
    let n = (w * h) as usize;
    let num_scenes = 10usize;
    let make_band = |seed: usize| -> Vec<Vec<f32>> {
        (0..num_scenes)
            .map(|s| {
                (0..n)
                    .map(|i| {
                        // Force some all-NaN pixels in band 0, 1, or 2 to test any-band-NaN masking
                        if i == 17 + seed || (i + s * 41 + seed * 19).is_multiple_of(7) {
                            f32::NAN
                        } else {
                            10.0 * (seed as f32) + ((i * 11 + s * 59 + seed * 37) % 300) as f32
                        }
                    })
                    .collect()
            })
            .collect()
    };
    let r_band = make_band(0);
    let g_band = make_band(1);
    let b_band = make_band(2);
    let r_refs: Vec<&[f32]> = r_band.iter().map(Vec::as_slice).collect();
    let g_refs: Vec<&[f32]> = g_band.iter().map(Vec::as_slice).collect();
    let b_refs: Vec<&[f32]> = b_band.iter().map(Vec::as_slice).collect();
    let rgb_planes: [&[&[f32]]; 3] = [&r_refs, &g_refs, &b_refs];
    let rgb_stack = comp.upload_rgb_scenes(&rgb_planes, w, h).unwrap();

    let rmin = [0.0f32, 10.0, 20.0];
    let rmax = [300.0f32, 310.0, 320.0];
    let MosaicCompositeResult::Bytes(rgba) = comp
        .composite(
            MosaicUpload::DirectRgb {
                planes: &rgb_planes,
                width: w,
                height: h,
            },
            GpuPixelSelection::Median,
            MosaicOutput::RgbStyled {
                rescale_min: rmin,
                rescale_max: rmax,
            },
        )
        .unwrap()
    else {
        unreachable!();
    };
    let MosaicCompositeResult::Bytes(staged_rgba) = comp
        .composite(
            MosaicUpload::StagedRgb(&rgb_stack),
            GpuPixelSelection::Median,
            MosaicOutput::RgbStyled {
                rescale_min: rmin,
                rescale_max: rmax,
            },
        )
        .unwrap()
    else {
        unreachable!();
    };
    assert_eq!(rgba, staged_rgba, "RgbStyled must be bit-exact between DirectRgb and StagedRgb");
    assert_eq!(rgba.len(), n * 4);

    let inv = [
        255.0 / (rmax[0] - rmin[0]),
        255.0 / (rmax[1] - rmin[1]),
        255.0 / (rmax[2] - rmin[2]),
    ];
    let mut mask_err = 0usize;
    let mut max_diff = 0i32;
    for i in 0..n {
        let cr = cpu_select(&r_band, i, GpuPixelSelection::Median);
        let cg = cpu_select(&g_band, i, GpuPixelSelection::Median);
        let cb = cpu_select(&b_band, i, GpuPixelSelection::Median);
        let off = i * 4;
        if cr.is_finite() || cg.is_finite() || cb.is_finite() {
            if rgba[off + 3] != 255 {
                mask_err += 1;
            } else {
                let cr = if cr.is_finite() { cr } else { 0.0 };
                let cg = if cg.is_finite() { cg } else { 0.0 };
                let cb = if cb.is_finite() { cb } else { 0.0 };
                let er = ((cr - rmin[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                let eg = ((cg - rmin[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                let eb = ((cb - rmin[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                max_diff = max_diff
                    .max((er as i32 - rgba[off] as i32).abs())
                    .max((eg as i32 - rgba[off + 1] as i32).abs())
                    .max((eb as i32 - rgba[off + 2] as i32).abs());
            }
        } else if rgba[off..off + 4] != [0, 0, 0, 0] {
            mask_err += 1;
        }
    }
    assert_eq!(mask_err, 0, "RGB mosaic nodata mask mismatch");
    assert!(max_diff <= 1, "RGB mosaic max channel diff {max_diff} > 1");

    let MosaicCompositeResult::Bytes(fused_jpg) = comp
        .composite(
            MosaicUpload::DirectRgb {
                planes: &rgb_planes,
                width: w,
                height: h,
            },
            GpuPixelSelection::Median,
            MosaicOutput::RgbStyledJpeg {
                jpeg: &mut jpeg,
                quality: 85,
                rescale_min: rmin,
                rescale_max: rmax,
            },
        )
        .unwrap()
    else {
        unreachable!();
    };
    let MosaicCompositeResult::Bytes(staged_jpg) = comp
        .composite(
            MosaicUpload::StagedRgb(&rgb_stack),
            GpuPixelSelection::Median,
            MosaicOutput::RgbStyledJpeg {
                jpeg: &mut jpeg,
                quality: 85,
                rescale_min: rmin,
                rescale_max: rmax,
            },
        )
        .unwrap()
    else {
        unreachable!();
    };
    assert_eq!(
        fused_jpg, staged_jpg,
        "RgbStyledJpeg must be bit-exact between DirectRgb and StagedRgb"
    );
    assert!(fused_jpg.starts_with(&[0xff, 0xd8]) && fused_jpg.ends_with(&[0xff, 0xd9]));
    let ref_jpg = jpeg.encode_rgba8(&rgba, w, h, 85).unwrap();
    assert_eq!(
        fused_jpg, ref_jpg,
        "1-pass fused RGB Mosaic->GPU JPEG must be bit-exact vs 2-pass RGBA8->GPU JPEG"
    );
}

#[test]
fn gpu_mosaic_medoid_multiband_and_rgb_preserve_scene_tuples_and_match_cpu() {
    let Some(ctx) = crate::context::test_gpu_context("gpu_mosaic_medoid_multiband_and_rgb_preserve_scene_tuples_and_match_cpu") else {
        return;
    };
    let mut comp = GpuMosaicCompositor::new(&ctx);

    // 4 bands x 64x64 pixels x 7 scenes:
    // Includes synthetic seasonal shift + bright clouds + dark shadows + partial-band nodata
    // (scene 1 has NaN in band 2 at px % 7 == 0) + tie case (px 1 has only 2 valid equal-dist scenes).
    let w = 64u32;
    let h = 64u32;
    let n = (w * h) as usize;
    let nb = 4usize;
    let ns = 7usize;
    let mut data = vec![vec![vec![f32::NAN; n]; ns]; nb];
    for i in 0..n {
        if i == 0 {
            // Only partial bands valid across scenes -> all-B-band validity produces NaN!
            data[0][0][i] = 10.0;
            data[1][0][i] = 20.0;
            data[2][0][i] = f32::NAN;
            data[3][0][i] = 40.0;
            data[0][1][i] = f32::NAN;
            data[1][1][i] = 25.0;
            data[2][1][i] = 35.0;
            data[3][1][i] = 45.0;
            continue;
        }
        if i == 1 {
            // Distance tie between scene 2 and scene 4 -> earliest scene (2) must win!
            data[0][2][i] = 100.0;
            data[1][2][i] = 200.0;
            data[2][2][i] = 50.0;
            data[3][2][i] = 300.0;
            data[0][4][i] = 200.0;
            data[1][4][i] = 100.0;
            data[2][4][i] = 150.0;
            data[3][4][i] = 200.0;
            continue;
        }
        for s in 0..ns {
            if (i + s) % 9 == 0 {
                // Partial-band nodata on band 2: whole scene s excluded at pixel i!
                data[0][s][i] = 50.0;
                data[1][s][i] = 60.0;
                data[2][s][i] = f32::NAN;
                data[3][s][i] = 80.0;
            } else {
                // Distinct per-scene spectral tuple so chimera vs real tuple is unambiguous
                let base = ((s as f32) + 1.0) * 100.0 + (i % 13) as f32;
                data[0][s][i] = base + 1.0;
                data[1][s][i] = base + 2.0;
                data[2][s][i] = base + 3.0;
                data[3][s][i] = base + 4.0;
            }
        }
    }
    let direct_bands: Vec<Vec<&[f32]>> = data
        .iter()
        .map(|b| b.iter().map(Vec::as_slice).collect())
        .collect();
    let MosaicCompositeResult::F32Bands(gpu_bands) = comp
        .composite(
            MosaicUpload::DirectBands {
                bands: &direct_bands,
                width: w,
                height: h,
            },
            GpuPixelSelection::Medoid,
            MosaicOutput::F32Bands,
        )
        .unwrap()
    else {
        unreachable!();
    };
    assert_eq!(gpu_bands.len(), nb);

    // Pixel 0 must be all-NaN due to partial-band nodata.
    for b in 0..nb {
        assert!(gpu_bands[b][0].is_nan(), "px 0 band {b} must be NaN");
    }
    // Pixel 1 tie between scene 2 and 4 must select earliest scene 2 exactly.
    assert_eq!(
        [gpu_bands[0][1], gpu_bands[1][1], gpu_bands[2][1], gpu_bands[3][1]],
        [100.0, 200.0, 50.0, 300.0]
    );

    // Reference CPU medoid + 100% tuple membership check across all pixels.
    for i in 0..n {
        let valid_s: Vec<usize> = (0..ns)
            .filter(|&s| (0..nb).all(|b| data[b][s][i].is_finite()))
            .collect();
        if valid_s.is_empty() {
            for b in 0..nb {
                assert!(gpu_bands[b][i].is_nan(), "px {i} band {b}");
            }
            continue;
        }
        let mut dists = vec![0.0f64; valid_s.len()];
        for b in 0..nb {
            let mut col: Vec<f32> = valid_s.iter().map(|&s| data[b][s][i]).collect();
            col.sort_by(|a, b| a.total_cmp(b));
            let m = f64::from(cpu_quantile(&col, 0.5));
            for (j, &s) in valid_s.iter().enumerate() {
                let d = f64::from(data[b][s][i]) - m;
                dists[j] += d * d;
            }
        }
        let mut best_s = valid_s[0];
        let mut best_d = dists[0];
        for (j, &s) in valid_s.iter().enumerate().skip(1) {
            if dists[j] < best_d {
                best_d = dists[j];
                best_s = s;
            }
        }
        let got_tuple: Vec<f32> = (0..nb).map(|b| gpu_bands[b][i]).collect();
        let exp_tuple: Vec<f32> = (0..nb).map(|b| data[b][best_s][i]).collect();
        assert_eq!(got_tuple, exp_tuple, "GPU medoid mismatch at px {i}");
        assert!(
            valid_s
                .iter()
                .any(|&s| (0..nb).all(|b| got_tuple[b].to_bits() == data[b][s][i].to_bits())),
            "GPU medoid synthesized a spectral chimera at px {i}: {got_tuple:?}"
        );
    }

    // Verify DirectRgb + StagedRgb with Medoid match expected RGB tuple.
    let r_refs: Vec<&[f32]> = data[0].iter().map(Vec::as_slice).collect();
    let g_refs: Vec<&[f32]> = data[1].iter().map(Vec::as_slice).collect();
    let b_refs: Vec<&[f32]> = data[2].iter().map(Vec::as_slice).collect();
    let rgb_stack = comp
        .upload_rgb_scenes(&[&r_refs, &g_refs, &b_refs], w, h)
        .unwrap();
    let MosaicCompositeResult::Bytes(rgba_direct) = comp
        .composite(
            MosaicUpload::DirectRgb {
                planes: &[&r_refs, &g_refs, &b_refs],
                width: w,
                height: h,
            },
            GpuPixelSelection::Medoid,
            MosaicOutput::RgbStyled {
                rescale_min: [0.0; 3],
                rescale_max: [1000.0; 3],
            },
        )
        .unwrap()
    else {
        unreachable!();
    };
    let MosaicCompositeResult::Bytes(rgba_staged) = comp
        .composite(
            MosaicUpload::StagedRgb(&rgb_stack),
            GpuPixelSelection::Medoid,
            MosaicOutput::RgbStyled {
                rescale_min: [0.0; 3],
                rescale_max: [1000.0; 3],
            },
        )
        .unwrap()
    else {
        unreachable!();
    };
    assert_eq!(rgba_direct, rgba_staged);
    assert_eq!(&rgba_direct[0..4], &[0, 0, 0, 0]);
    assert_ne!(rgba_direct[7], 0);
}

#[test]
fn pixel_selection_codes_match_mosaic_wgsl() {
    let rust_codes: std::collections::BTreeSet<u32> = GpuPixelSelection::ALL
        .into_iter()
        .map(GpuPixelSelection::as_u32)
        .collect();
    crate::wire_modes::assert_wire_modes(
        crate::shaders::MOSAIC_WGSL,
        "params.method == ",
        &rust_codes,
        "mosaic.wgsl vs GpuPixelSelection::as_u32()",
    );
}

#[test]
fn mosaic_params_pod_layout_is_64_bytes_aligned() {
    assert_eq!(std::mem::size_of::<MosaicParams>(), 64);
    assert_eq!(std::mem::align_of::<MosaicParams>(), 4);
    assert_eq!(std::mem::size_of::<MosaicParams>() % 16, 0);
    let zeroed = MosaicParams::zeroed();
    assert_eq!(bytemuck::bytes_of(&zeroed), &[0u8; 64]);
}

#[test]
fn mosaic_params_raw_populates_metadata_defaults() {
    let p = MosaicParams::raw(64, 32, 2048, 5, GpuPixelSelection::Percentile(90));
    assert_eq!(p.width, 64);
    assert_eq!(p.height, 32);
    assert_eq!(p.plane_stride, 2048);
    assert_eq!(p.num_scenes, 5);
    assert_eq!(p.method, GpuPixelSelection::Percentile(90).as_u32());
    assert_eq!(p.band_stride, 0);
    assert!((p.quantile - 0.9).abs() < 1e-6);
    assert_eq!(p.num_bands, 1);
    assert_eq!(p.rescale_min, 0.0);
    assert_eq!(p.inv_range_255, 1.0);
    assert_eq!(p.nodata_merged, 1);
    assert_eq!(p._pad3, 0.0);
    assert_eq!(p.rescale_min_g, 0.0);
    assert_eq!(p.inv_range_255_g, 1.0);
    assert_eq!(p.rescale_min_b, 0.0);
    assert_eq!(p.inv_range_255_b, 1.0);
}

#[test]
fn mosaic_params_styled_computes_inverse_rescale_ranges() {
    let p = MosaicParams::styled(16, 16, 256, 3, GpuPixelSelection::Mean, (10.0, 110.0), 142);
    assert_eq!(p.method, GpuPixelSelection::Mean.as_u32());
    assert_eq!(p.num_bands, 1);
    assert_eq!(p.rescale_min, 10.0);
    assert!((p.inv_range_255 - 2.55).abs() < 1e-6);
    assert_eq!(p.nodata_merged, 142);
}

#[test]
fn mosaic_params_styled_zero_span_stays_finite() {
    let p = MosaicParams::styled(8, 8, 64, 2, GpuPixelSelection::First, (42.0, 42.0), 1);
    assert!(p.inv_range_255.is_finite());
}

#[test]
fn mosaic_params_rgb_populates_band_stride_per_channel_rescale() {
    let p = MosaicParams::rgb(
        8,
        4,
        32,
        6,
        GpuPixelSelection::Median,
        [0.0, 10.0, 20.0],
        [100.0, 210.0, 520.0],
    );
    assert_eq!(p.band_stride, 32 * 6);
    assert_eq!(p.num_bands, 3);
    assert_eq!(p.method, GpuPixelSelection::Median.as_u32());
    assert_eq!(p.quantile, 0.5);
    assert_eq!(p.rescale_min, 0.0);
    assert!((p.inv_range_255 - 2.55).abs() < 1e-6);
    assert_eq!(p.rescale_min_g, 10.0);
    assert!((p.inv_range_255_g - 1.275).abs() < 1e-6);
    assert_eq!(p.rescale_min_b, 20.0);
    assert!((p.inv_range_255_b - 0.51).abs() < 1e-6);
}

#[test]
fn mosaic_params_rgb_zero_span_stays_finite() {
    let p = MosaicParams::rgb(
        4,
        4,
        16,
        2,
        GpuPixelSelection::Highest,
        [5.0, 5.0, 5.0],
        [5.0, 5.0, 5.0],
    );
    assert!(p.inv_range_255.is_finite());
    assert!(p.inv_range_255_g.is_finite());
    assert!(p.inv_range_255_b.is_finite());
}

#[test]
fn pixel_selection_wire_codes_are_dense_zero_to_nine() {
    for (expected, mode) in GpuPixelSelection::ALL.into_iter().enumerate() {
        assert_eq!(mode.as_u32(), expected as u32, "{mode:?}");
    }
    assert_eq!(GpuPixelSelection::Percentile(0).as_u32(), 7);
    assert_eq!(GpuPixelSelection::Percentile(100).as_u32(), 7);
}

#[test]
fn pixel_selection_quantile_matches_analytical_values() {
    assert_eq!(GpuPixelSelection::Percentile(0).quantile(), 0.0);
    assert!((GpuPixelSelection::Percentile(25).quantile() - 0.25).abs() < 1e-6);
    assert!((GpuPixelSelection::Percentile(50).quantile() - 0.5).abs() < 1e-6);
    assert!((GpuPixelSelection::Percentile(100).quantile() - 1.0).abs() < 1e-6);
    assert_eq!(GpuPixelSelection::Median.quantile(), 0.5);
    for mode in [
        GpuPixelSelection::First,
        GpuPixelSelection::Highest,
        GpuPixelSelection::Lowest,
        GpuPixelSelection::Mean,
        GpuPixelSelection::Stdev,
        GpuPixelSelection::Count,
        GpuPixelSelection::Iqr,
        GpuPixelSelection::Medoid,
    ] {
        assert_eq!(mode.quantile(), 0.0, "{mode:?}");
    }
}

#[test]
fn mosaic_wgsl_validates_with_naga() {
    let module = wgpu::naga::front::wgsl::parse_str(crate::shaders::MOSAIC_WGSL)
        .expect("MOSAIC_WGSL must parse");
    let mut validator = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .expect("MOSAIC_WGSL must pass naga validation");

    let entry_names: std::collections::BTreeSet<&str> = module
        .entry_points
        .iter()
        .map(|ep| ep.name.as_str())
        .collect();
    assert_eq!(
        entry_names,
        std::collections::BTreeSet::from([
            "mosaic_select_f32",
            "mosaic_select_indexed_u8",
            "mosaic_select_medoid_bands",
            "mosaic_select_rgb_rgba8",
            "mosaic_select_rgba8",
        ])
    );
    for ep in &module.entry_points {
        assert_eq!(ep.workgroup_size, [16, 16, 1], "entry {}", ep.name);
    }
}

#[test]
fn upload_scenes_rejects_empty_scene_list() {
    let Some(ctx) = crate::context::test_gpu_context("upload_scenes_rejects_empty_scene_list")
    else {
        return;
    };
    let comp = GpuMosaicCompositor::new(&ctx);
    let err = comp
        .upload_scenes(&[], 4, 4)
        .expect_err("empty scenes must fail");
    assert!(matches!(err, GpuError::InvalidDimensions(_)), "got {err:?}");
}

#[test]
fn upload_scenes_rejects_more_than_32_scenes() {
    let Some(ctx) =
        crate::context::test_gpu_context("upload_scenes_rejects_more_than_32_scenes")
    else {
        return;
    };
    let comp = GpuMosaicCompositor::new(&ctx);
    let plane = [1.0f32; 4];
    let planes: Vec<&[f32]> = vec![plane.as_slice(); 33];
    let err = comp
        .upload_scenes(&planes, 2, 2)
        .expect_err(">32 scenes must fail");
    assert!(matches!(err, GpuError::InvalidDimensions(_)), "got {err:?}");
}

#[test]
fn upload_scenes_rejects_zero_dimensions() {
    let Some(ctx) = crate::context::test_gpu_context("upload_scenes_rejects_zero_dimensions")
    else {
        return;
    };
    let comp = GpuMosaicCompositor::new(&ctx);
    let plane = [1.0f32; 4];
    assert!(matches!(
        comp.upload_scenes(&[&plane], 0, 2),
        Err(GpuError::InvalidDimensions(_))
    ));
    assert!(matches!(
        comp.upload_scenes(&[&plane], 2, 0),
        Err(GpuError::InvalidDimensions(_))
    ));
}

#[test]
fn upload_scenes_rejects_short_scene_plane() {
    let Some(ctx) = crate::context::test_gpu_context("upload_scenes_rejects_short_scene_plane")
    else {
        return;
    };
    let comp = GpuMosaicCompositor::new(&ctx);
    let good = [1.0f32; 4];
    let short = [1.0f32; 3];
    let err = comp
        .upload_scenes(&[&good, &short], 2, 2)
        .expect_err("short plane must fail");
    assert!(matches!(err, GpuError::InvalidDimensions(_)), "got {err:?}");
}

#[test]
fn upload_rgb_scenes_rejects_mismatched_band_scene_counts() {
    let Some(ctx) = crate::context::test_gpu_context(
        "upload_rgb_scenes_rejects_mismatched_band_scene_counts",
    ) else {
        return;
    };
    let comp = GpuMosaicCompositor::new(&ctx);
    let p = [1.0f32; 4];
    let r = [p.as_slice(), p.as_slice()];
    let g = [p.as_slice()];
    let b = [p.as_slice(), p.as_slice()];
    let err = comp
        .upload_rgb_scenes(&[&r, &g, &b], 2, 2)
        .expect_err("mismatched RGB scene counts must fail");
    assert!(matches!(err, GpuError::InvalidDimensions(_)), "got {err:?}");
}

#[test]
fn upload_rgb_scenes_rejects_short_plane() {
    let Some(ctx) = crate::context::test_gpu_context("upload_rgb_scenes_rejects_short_plane")
    else {
        return;
    };
    let comp = GpuMosaicCompositor::new(&ctx);
    let good = [1.0f32; 4];
    let short = [1.0f32; 2];
    let r = [good.as_slice()];
    let g = [good.as_slice()];
    let b = [short.as_slice()];
    let err = comp
        .upload_rgb_scenes(&[&r, &g, &b], 2, 2)
        .expect_err("short RGB plane must fail");
    assert!(matches!(err, GpuError::InvalidDimensions(_)), "got {err:?}");
}

#[test]
fn composite_rejects_mismatched_upload_output_variants() {
    let Some(ctx) =
        crate::context::test_gpu_context("composite_rejects_mismatched_upload_output_variants")
    else {
        return;
    };
    let mut comp = GpuMosaicCompositor::new(&ctx);
    let p = [1.0f32; 4];
    let single = [p.as_slice()];
    let rgb = [&single[..], &single[..], &single[..]];

    let err_single = comp
        .composite(
            MosaicUpload::DirectRgb {
                planes: &rgb,
                width: 2,
                height: 2,
            },
            GpuPixelSelection::First,
            MosaicOutput::F32,
        )
        .expect_err("DirectRgb with F32 output must fail");
    assert!(matches!(err_single, GpuError::Unsupported(_)));

    let err_rgb = comp
        .composite(
            MosaicUpload::Direct {
                planes: &single,
                width: 2,
                height: 2,
            },
            GpuPixelSelection::First,
            MosaicOutput::RgbStyled {
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
            },
        )
        .expect_err("Direct with RgbStyled output must fail");
    assert!(matches!(err_rgb, GpuError::Unsupported(_)));

    let err_bands = comp
        .composite(
            MosaicUpload::Direct {
                planes: &single,
                width: 2,
                height: 2,
            },
            GpuPixelSelection::First,
            MosaicOutput::F32Bands,
        )
        .expect_err("Direct with F32Bands output must fail");
    assert!(matches!(err_bands, GpuError::Unsupported(_)));
}

#[test]
fn composite_staged_rgb_rejects_single_band_stack() {
    let Some(ctx) =
        crate::context::test_gpu_context("composite_staged_rgb_rejects_single_band_stack")
    else {
        return;
    };
    let mut comp = GpuMosaicCompositor::new(&ctx);
    let p = [1.0f32; 4];
    let stack = comp.upload_scenes(&[&p], 2, 2).unwrap();
    let err = comp
        .composite(
            MosaicUpload::StagedRgb(&stack),
            GpuPixelSelection::First,
            MosaicOutput::RgbStyled {
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
            },
        )
        .expect_err("1-band stack in StagedRgb must fail");
    assert!(matches!(err, GpuError::InvalidDimensions(_)), "got {err:?}");
}

#[test]
fn composite_staged_bands_rejects_medoid_selection() {
    let Some(ctx) =
        crate::context::test_gpu_context("composite_staged_bands_rejects_medoid_selection")
    else {
        return;
    };
    let mut comp = GpuMosaicCompositor::new(&ctx);
    let p = [1.0f32; 4];
    let s0 = comp.upload_scenes(&[&p], 2, 2).unwrap();
    let s1 = comp.upload_scenes(&[&p], 2, 2).unwrap();
    let err = comp
        .composite(
            MosaicUpload::StagedBands(&[&s0, &s1]),
            GpuPixelSelection::Medoid,
            MosaicOutput::F32Bands,
        )
        .expect_err("multi-band medoid on StagedBands must fail");
    assert!(matches!(err, GpuError::InvalidDimensions(_)), "got {err:?}");
}

#[test]
fn composite_staged_bands_rejects_mismatched_stack_dimensions() {
    let Some(ctx) = crate::context::test_gpu_context(
        "composite_staged_bands_rejects_mismatched_stack_dimensions",
    ) else {
        return;
    };
    let mut comp = GpuMosaicCompositor::new(&ctx);
    let p4 = [1.0f32; 4];
    let p9 = [1.0f32; 9];
    let s0 = comp.upload_scenes(&[&p4], 2, 2).unwrap();
    let s1 = comp.upload_scenes(&[&p9], 3, 3).unwrap();
    let err = comp
        .composite(
            MosaicUpload::StagedBands(&[&s0, &s1]),
            GpuPixelSelection::Mean,
            MosaicOutput::F32Bands,
        )
        .expect_err("mismatched stack dimensions must fail");
    assert!(matches!(err, GpuError::InvalidDimensions(_)), "got {err:?}");
}

#[test]
fn composite_direct_bands_empty_returns_empty_vec() {
    let Some(ctx) =
        crate::context::test_gpu_context("composite_direct_bands_empty_returns_empty_vec")
    else {
        return;
    };
    let mut comp = GpuMosaicCompositor::new(&ctx);
    let MosaicCompositeResult::F32Bands(out) = comp
        .composite(
            MosaicUpload::DirectBands {
                bands: &[],
                width: 2,
                height: 2,
            },
            GpuPixelSelection::Mean,
            MosaicOutput::F32Bands,
        )
        .expect("empty DirectBands returns empty result")
    else {
        unreachable!();
    };
    assert!(out.is_empty());
}

#[test]
fn composite_direct_bands_rejects_mismatched_band_scene_counts() {
    let Some(ctx) = crate::context::test_gpu_context(
        "composite_direct_bands_rejects_mismatched_band_scene_counts",
    ) else {
        return;
    };
    let mut comp = GpuMosaicCompositor::new(&ctx);
    let p = [1.0f32; 4];
    let bands = vec![vec![p.as_slice(), p.as_slice()], vec![p.as_slice()]];
    let err = comp
        .composite(
            MosaicUpload::DirectBands {
                bands: &bands,
                width: 2,
                height: 2,
            },
            GpuPixelSelection::Mean,
            MosaicOutput::F32Bands,
        )
        .expect_err("mismatched band scene counts must fail");
    assert!(matches!(err, GpuError::InvalidDimensions(_)), "got {err:?}");
}
