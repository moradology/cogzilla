use super::*;

#[test]
fn hann_window_is_strictly_positive_and_partition_of_unity_at_half_stride() {
    let n = 64usize;
    for i in 0..n {
        let w = hann_weight_1d(i, n);
        assert!(w > 0.0 && w <= 1.0, "w({i})={w} must be strictly positive");
    }
    for i in 0..(n / 2) {
        let sum = hann_weight_1d(i, n) + hann_weight_1d(i + n / 2, n);
        assert!((sum - 1.0).abs() < 1e-12, "sum={sum} != 1.0 at i={i}");
    }
}

#[test]
fn hann_stitch_reconstructs_linear_ramp_across_borders_and_nodata() {
    // 48x48 mosaic tiled with 32x32 patches at stride 16 (2x2 overlapping grid)
    // plus partial nodata mask on one overlapping patch.
    let mut patches = Vec::new();
    for py in [0u32, 16u32] {
        for px in [0u32, 16u32] {
            let mut data = Vec::with_capacity(32 * 32);
            let mut mask = vec![1u8; 32 * 32];
            for y in 0..32u32 {
                for x in 0..32u32 {
                    let gx = (px + x) as f32;
                    let gy = (py + y) as f32;
                    let ramp = 2.0 * gx + 3.0 * gy + 10.0;
                    // Inject NaN + nodata on one patch's overlap corner to verify no dilution.
                    if px == 16 && py == 16 && x < 4 && y < 4 {
                        data.push(f32::NAN);
                        mask[(y * 32 + x) as usize] = 0;
                    } else {
                        data.push(ramp);
                    }
                }
            }
            patches.push(StitchPatch {
                patch_id: format!("p_{px}_{py}"),
                epsg: 32610,
                affine: [
                    10.0,
                    0.0,
                    500_000.0 + f64::from(px) * 10.0,
                    0.0,
                    -10.0,
                    4_200_000.0 - f64::from(py) * 10.0,
                ],
                width: 32,
                height: 32,
                channels: 1,
                data,
                exact_i64: None,
                valid_mask: Some(mask),
            });
        }
    }

    let (grid, w, h, c, _, _) = stitch_to_f32_grid(&patches, BlendMode::Hann, f32::NAN).unwrap();
    assert_eq!((w, h, c), (48, 48, 1));
    let mut max_err = 0.0f32;
    for y in 0..48u32 {
        for x in 0..48u32 {
            let expected = 2.0 * (x as f32) + 3.0 * (y as f32) + 10.0;
            let got = grid[(y * 48 + x) as usize];
            assert!(got.is_finite(), "pixel ({x},{y}) must be finite");
            max_err = max_err.max((got - expected).abs());
        }
    }
    assert!(max_err < 1e-6, "max_abs_err={max_err} >= 1e-6");
}

#[test]
fn hann_strips_sharing_one_weight_buffer_match_the_full_grid_blend() {
    // Overlapping patches 8 and 10 px wide alternate within every 2-row strip, and the
    // lower pair lies outside the top strips, so the one weight buffer is refilled per
    // width and carried from strip to strip.
    let patch = |i: usize, (px, py): (u32, u32), (w, h): (u32, u32)| StitchPatch {
        patch_id: format!("p{i}"),
        epsg: 32610,
        affine: [
            10.0,
            0.0,
            f64::from(px) * 10.0,
            0.0,
            -10.0,
            -f64::from(py) * 10.0,
        ],
        width: w,
        height: h,
        channels: 1,
        data: (0..w * h)
            .map(|k| (i * 100) as f32 + (k % w) as f32 + 10.0 * (k / w) as f32)
            .collect(),
        exact_i64: None,
        valid_mask: None,
    };
    let patches = [
        patch(0, (0, 0), (8, 6)),
        patch(1, (6, 0), (10, 6)),
        patch(2, (0, 4), (8, 8)),
        patch(3, (6, 4), (10, 8)),
    ];
    let layout = compute_mosaic_layout(&patches).unwrap();
    let (w, h) = (layout.width as usize, layout.height as usize);
    assert_eq!((w, h), (16, 12));
    // Reference: each pixel's Hann-weighted mean, with every weight computed afresh.
    let mut full = vec![f32::NAN; w * h];
    for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (p, &(ox, oy)) in patches.iter().zip(&layout.offsets) {
            let (pw, ph) = (p.width as usize, p.height as usize);
            if (ox..ox + pw).contains(&x) && (oy..oy + ph).contains(&y) {
                let wt = hann_weight_1d(y - oy, ph) * hann_weight_1d(x - ox, pw);
                num += wt * f64::from(p.data[(y - oy) * pw + (x - ox)]);
                den += wt;
            }
        }
        if den > 0.0 {
            full[y * w + x] = (num / den) as f32;
        }
    }
    let mut hann_wx = Vec::new();
    let strips: Vec<f32> = (0..h)
        .step_by(2)
        .flat_map(|row| {
            blend_strip(
                &patches,
                &layout,
                row,
                2,
                BlendMode::Hann,
                f32::NAN,
                &mut hann_wx,
            )
        })
        .collect();
    assert_eq!(
        full.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        strips.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn center_crop_preserves_exact_discrete_class_ids() {
    let mut patches = Vec::new();
    for px in [0u32, 16u32] {
        let mut data = Vec::with_capacity(32 * 32);
        for y in 0..32u32 {
            for x in 0..32u32 {
                let gx = px + x;
                // Discrete classes: 1 on left half, 2 on right half, 3 on bottom stripe.
                let cls = if y >= 20 {
                    3.0
                } else if gx < 24 {
                    1.0
                } else {
                    2.0
                };
                data.push(cls);
            }
        }
        patches.push(StitchPatch {
            patch_id: format!("c_{px}"),
            epsg: 32610,
            affine: [
                10.0,
                0.0,
                500_000.0 + f64::from(px) * 10.0,
                0.0,
                -10.0,
                4_200_000.0,
            ],
            width: 32,
            height: 32,
            channels: 1,
            data,
            exact_i64: None,
            valid_mask: None,
        });
    }
    let (grid, w, h, _, _, _) = stitch_to_f32_grid(&patches, BlendMode::CenterCrop, 0.0).unwrap();
    assert_eq!((w, h), (48, 32));
    for &v in &grid {
        assert!(
            v == 1.0 || v == 2.0 || v == 3.0,
            "unexpected fractional class {v}"
        );
    }
}

#[test]
fn stitch_rejects_malformed_patch_shapes_and_orientations() {
    let valid = StitchPatch {
        patch_id: "ok".into(),
        epsg: 32610,
        affine: [10.0, 0.0, 500_000.0, 0.0, -10.0, 4_200_000.0],
        width: 4,
        height: 4,
        channels: 1,
        data: vec![1.0; 16],
        exact_i64: None,
        valid_mask: Some(vec![1; 16]),
    };

    // Truncated data buffer
    let mut bad_data = valid.clone();
    bad_data.data.pop();
    assert!(stitch_to_f32_grid(&[bad_data], BlendMode::Hann, f32::NAN).is_err());

    // Mismatched valid_mask length
    let mut bad_mask = valid.clone();
    bad_mask.valid_mask = Some(vec![1; 10]);
    assert!(stitch_to_f32_grid(&[bad_mask], BlendMode::Hann, f32::NAN).is_err());

    // Rotated / sheared affine
    let mut rotated = valid.clone();
    rotated.affine[1] = 0.5;
    assert!(stitch_to_f32_grid(&[rotated], BlendMode::Hann, f32::NAN).is_err());

    // South-up affine (positive e)
    let mut south_up = valid.clone();
    south_up.affine[4] = 10.0;
    assert!(stitch_to_f32_grid(&[south_up], BlendMode::Hann, f32::NAN).is_err());

    // Mixed pixel resolutions
    let mut different_res = valid.clone();
    different_res.patch_id = "res20".into();
    different_res.affine = [20.0, 0.0, 500_040.0, 0.0, -20.0, 4_200_000.0];
    assert!(stitch_to_f32_grid(&[valid, different_res], BlendMode::Hann, f32::NAN).is_err());
}

#[test]
fn stitch_rejects_subpixel_grid_offsets_and_accepts_aligned_control() {
    let base = StitchPatch {
        patch_id: "p0".into(),
        epsg: 3857,
        affine: [1.0, 0.0, 0.0, 0.0, -1.0, 2.0],
        width: 2,
        height: 2,
        channels: 1,
        data: vec![10.0; 4],
        exact_i64: None,
        valid_mask: None,
    };

    let mut tiny = base.clone();
    tiny.epsg = 4326;
    tiny.affine = [1e-6, 0.0, 0.0, 0.0, -1e-6, 2e-6];
    let mut adjacent = tiny.clone();
    adjacent.affine[2] = 2e-6;
    adjacent.affine[0] = 1.5e-6;
    assert!(compute_mosaic_layout(&[tiny, adjacent]).is_err());

    // Aligned control: second patch starts at exact integer pixel offset x = 2.0.
    let aligned = StitchPatch {
        patch_id: "p_aligned".into(),
        epsg: 3857,
        affine: [1.0, 0.0, 2.0, 0.0, -1.0, 2.0],
        width: 2,
        height: 2,
        channels: 1,
        data: vec![20.0; 4],
        exact_i64: None,
        valid_mask: None,
    };
    let (grid, w, h, c, _, _) =
        stitch_to_f32_grid(&[base.clone(), aligned], BlendMode::CenterCrop, f32::NAN).unwrap();
    assert_eq!((w, h, c), (4, 2, 1));
    assert_eq!(grid, vec![10.0, 10.0, 20.0, 20.0, 10.0, 10.0, 20.0, 20.0]);

    // Fractional X offset (2.49 px -> 0.49 px residual) must be rejected naming the patch ID.
    let shifted_x = StitchPatch {
        patch_id: "patch_shifted_x".into(),
        epsg: 3857,
        affine: [1.0, 0.0, 2.49, 0.0, -1.0, 2.0],
        width: 2,
        height: 2,
        channels: 1,
        data: vec![20.0; 4],
        exact_i64: None,
        valid_mask: None,
    };
    let err_x = stitch_to_f32_grid(&[base.clone(), shifted_x], BlendMode::CenterCrop, f32::NAN)
        .unwrap_err()
        .to_string();
    assert!(
        err_x.contains("patch_shifted_x"),
        "expected offending patch ID in error, got: {err_x}"
    );

    // Fractional Y offset (0.49 px residual) must also be rejected naming the patch ID.
    let shifted_y = StitchPatch {
        patch_id: "patch_shifted_y".into(),
        epsg: 3857,
        affine: [1.0, 0.0, 0.0, 0.0, -1.0, 2.49],
        width: 2,
        height: 2,
        channels: 1,
        data: vec![30.0; 4],
        exact_i64: None,
        valid_mask: None,
    };
    let err_y = stitch_to_f32_grid(&[base, shifted_y], BlendMode::CenterCrop, f32::NAN)
        .unwrap_err()
        .to_string();
    assert!(
        err_y.contains("patch_shifted_y"),
        "expected offending patch ID in error, got: {err_y}"
    );
}

#[tokio::test]
async fn center_crop_vector_and_cog_preserve_large_i32_class_ids_across_f32_boundary() {
    use crate::tensor::{TensorEntry, encode_safetensors, i32_slice_to_le_bytes};

    let dir = std::env::temp_dir().join(format!(
        "cogzilla_ml_test_stitch_large_i32_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let raw_i32 = i32_slice_to_le_bytes(&[16_777_216, 16_777_217, 16_777_216, 16_777_217]);
    let mut meta = BTreeMap::new();
    meta.insert("crs".into(), "EPSG:3857".into());
    meta.insert("affine".into(), "[1.0,0.0,0.0,0.0,-1.0,2.0]".into());
    let st_bytes = encode_safetensors(
        &[TensorEntry {
            name: "pred",
            dtype: SafeTensorDtype::I32,
            shape: &[1, 2, 2],
            data: &raw_i32,
        }],
        &meta,
    )
    .unwrap();
    std::fs::write(dir.join("p0.safetensors"), st_bytes).unwrap();

    let patches = load_stitch_patches(&dir, None, None).unwrap();
    assert_eq!(patches.len(), 1);

    let out_geojson = dir.join("classes.geojson");
    let summary = stitch_patches(
        &patches,
        &StitchConfig {
            blend: BlendMode::CenterCrop,
            format: StitchOutputFormat::GeoJson,
            out: out_geojson.clone(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(summary.features_emitted, 2);

    let fc: Value = serde_json::from_slice(&std::fs::read(&out_geojson).unwrap()).unwrap();
    let feats = fc["features"].as_array().unwrap();
    assert_eq!(feats.len(), 2);
    let mut class_ids: Vec<i64> = feats
        .iter()
        .map(|f| f["properties"]["class_id"].as_i64().unwrap())
        .collect();
    class_ids.sort();
    assert_eq!(class_ids, vec![16_777_216, 16_777_217]);

    use cogzilla_tiler::{CogReader, MemoryByteStore, TilerContext};
    let cog = dir.join("classes.tif");
    stitch_patches(
        &patches,
        &StitchConfig {
            blend: BlendMode::CenterCrop,
            out: cog.clone(),
            ..Default::default()
        },
    )
    .unwrap();
    let store = MemoryByteStore::new();
    store.insert("mem://classes.tif", std::fs::read(cog).unwrap());
    let reader = CogReader::open(
        std::sync::Arc::new(TilerContext::new(store, 1 << 20)),
        "mem://classes.tif",
    )
    .await
    .unwrap();
    assert_eq!(
        reader.cog.index.full_res().sample_type,
        cogzilla_tiler::SampleType::Int32
    );
    let tiles = reader
        .ctx
        .get_blocks(&reader.cog, 0, &[Some(0)])
        .await
        .unwrap();
    let band = &tiles[0].as_ref().unwrap().bands[0].data;
    assert_eq!(
        [band.get_f64(0), band.get_f64(1)],
        [16_777_216.0, 16_777_217.0]
    );

    // Also verify out-of-precision I64 class ID (> 2^53) is rejected rather than silently merged.
    let mut overflow_patch = patches[0].clone();
    overflow_patch.patch_id = "p_i64_overflow".into();
    overflow_patch.exact_i64 = Some(vec![(1i64 << 53) + 1; 4]);
    let err = stitch_patches(
        &[overflow_patch],
        &StitchConfig {
            blend: BlendMode::CenterCrop,
            format: StitchOutputFormat::GeoJson,
            out: dir.join("overflow.geojson"),
            ..Default::default()
        },
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("p_i64_overflow"),
        "expected overflow error naming patch ID, got: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hann_weight_1d_edge_cases_and_symmetry() {
    assert_eq!(hann_weight_1d(0, 0), 1.0);
    assert_eq!(hann_weight_1d(0, 1), 1.0);
    assert!((hann_weight_1d(0, 2) - 0.5).abs() < 1e-12);
    assert!((hann_weight_1d(1, 2) - 0.5).abs() < 1e-12);

    for n in [3usize, 15, 32] {
        for i in 0..n {
            let w = hann_weight_1d(i, n);
            let w_sym = hann_weight_1d(n - 1 - i, n);
            assert!(w > 0.0 && w <= 1.0);
            assert!((w - w_sym).abs() < 1e-12, "asymmetric at n={n}, i={i}");
        }
    }
}

#[test]
fn stitch_fills_uncovered_gaps_and_all_nodata_pixels_with_nodata() {
    // Two disjoint 2x2 patches separated by a 2-pixel horizontal gap.
    let left = StitchPatch {
        patch_id: "left".into(),
        epsg: 3857,
        affine: [1.0, 0.0, 0.0, 0.0, -1.0, 2.0],
        width: 2,
        height: 2,
        channels: 1,
        data: vec![5.0, 5.0, 5.0, 5.0],
        exact_i64: None,
        valid_mask: Some(vec![1, 0, 1, 1]), // pixel (1,0) masked out
    };
    let right = StitchPatch {
        patch_id: "right".into(),
        epsg: 3857,
        affine: [1.0, 0.0, 4.0, 0.0, -1.0, 2.0],
        width: 2,
        height: 2,
        channels: 1,
        data: vec![9.0, 9.0, f32::NAN, 9.0], // pixel (4,1) is NaN
        exact_i64: None,
        valid_mask: None,
    };

    for mode in [BlendMode::Hann, BlendMode::CenterCrop] {
        let (grid, w, h, c, _, _) =
            stitch_to_f32_grid(&[left.clone(), right.clone()], mode, -999.0).unwrap();
        assert_eq!((w, h, c), (6, 2, 1));
        // Row 0: [5, nodata, gap, gap, 9, 9]
        assert_eq!(grid[0], 5.0);
        assert_eq!(grid[1], -999.0);
        assert_eq!(grid[2], -999.0);
        assert_eq!(grid[3], -999.0);
        assert_eq!(grid[4], 9.0);
        assert_eq!(grid[5], 9.0);
        // Row 1: [5, 5, gap, gap, nodata, 9]
        assert_eq!(grid[6], 5.0);
        assert_eq!(grid[7], 5.0);
        assert_eq!(grid[8], -999.0);
        assert_eq!(grid[9], -999.0);
        assert_eq!(grid[10], -999.0);
        assert_eq!(grid[11], 9.0);
    }
}

#[test]
fn stitch_center_crop_prefers_closer_center_and_falls_back_on_nodata() {
    // Two 4x2 patches overlapping on columns 2..4 (total mosaic 6x2).
    // Left patch covers cols 0..4 (center x = 2.0), value = 10.
    // Right patch covers cols 2..6 (center x = 4.0), value = 20.
    // In overlap: col 2 has pixel center 2.5 (dist 0.5 from left, 1.5 from right -> left=10),
    // col 3 has pixel center 3.5 (dist 1.5 from left, 0.5 from right -> right=20).
    // Mask out (col 3, row 1) on right patch so it must fall back to left=10!
    let left = StitchPatch {
        patch_id: "left".into(),
        epsg: 3857,
        affine: [1.0, 0.0, 0.0, 0.0, -1.0, 2.0],
        width: 4,
        height: 2,
        channels: 1,
        data: vec![10.0; 8],
        exact_i64: None,
        valid_mask: None,
    };
    let mut right_mask = vec![1u8; 8];
    // local (x=1, y=1) corresponds to global (col=3, row=1)
    right_mask[4 + 1] = 0;
    let right = StitchPatch {
        patch_id: "right".into(),
        epsg: 3857,
        affine: [1.0, 0.0, 2.0, 0.0, -1.0, 2.0],
        width: 4,
        height: 2,
        channels: 1,
        data: vec![20.0; 8],
        exact_i64: None,
        valid_mask: Some(right_mask),
    };

    let (grid, w, h, _, _, _) =
        stitch_to_f32_grid(&[left, right], BlendMode::CenterCrop, -1.0).unwrap();
    assert_eq!((w, h), (6, 2));
    // Row 0: cols 0,1,2 -> 10.0; cols 3,4,5 -> 20.0
    assert_eq!(&grid[0..6], &[10.0, 10.0, 10.0, 20.0, 20.0, 20.0]);
    // Row 1: col 3 falls back to left (10.0) because right is masked out
    assert_eq!(&grid[6..12], &[10.0, 10.0, 10.0, 10.0, 20.0, 20.0]);
}

#[test]
fn stitch_multi_channel_and_rejects_empty_crs_or_channel_mismatch() {
    let p0 = StitchPatch {
        patch_id: "p0".into(),
        epsg: 3857,
        affine: [1.0, 0.0, 0.0, 0.0, -1.0, 2.0],
        width: 2,
        height: 2,
        channels: 3,
        data: vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0],
        exact_i64: None,
        valid_mask: None,
    };
    let p1 = StitchPatch {
        patch_id: "p1".into(),
        epsg: 3857,
        affine: [1.0, 0.0, 1.0, 0.0, -1.0, 2.0],
        width: 2,
        height: 2,
        channels: 3,
        data: vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0],
        exact_i64: None,
        valid_mask: None,
    };
    let (grid, w, h, c, _, _) =
        stitch_to_f32_grid(&[p0.clone(), p1], BlendMode::Hann, f32::NAN).unwrap();
    assert_eq!((w, h, c), (3, 2, 3));
    assert!(grid[0..6].iter().all(|&v| (v - 1.0).abs() < 1e-6));
    assert!(grid[6..12].iter().all(|&v| (v - 2.0).abs() < 1e-6));
    assert!(grid[12..18].iter().all(|&v| (v - 3.0).abs() < 1e-6));

    // Empty slice rejected
    assert!(stitch_to_f32_grid(&[], BlendMode::Hann, f32::NAN).is_err());

    // EPSG mismatch rejected
    let mut bad_crs = p0.clone();
    bad_crs.epsg = 32610;
    assert!(stitch_to_f32_grid(&[p0.clone(), bad_crs], BlendMode::Hann, f32::NAN).is_err());

    // Channel mismatch rejected
    let mut bad_ch = p0.clone();
    bad_ch.channels = 1;
    bad_ch.data = vec![1.0; 4];
    assert!(stitch_to_f32_grid(&[p0, bad_ch], BlendMode::Hann, f32::NAN).is_err());
}

#[test]
fn load_stitch_patches_filters_modality_in_tar_and_rejects_unknown_ext() {
    use crate::tensor::{TarWriter, TensorEntry, encode_safetensors, f32_slice_to_le_bytes};

    let dir = std::env::temp_dir().join(format!(
        "cogzilla_ml_test_stitch_load_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let make_st = |val: f32| {
        let mut meta = BTreeMap::new();
        meta.insert("crs".into(), "EPSG:3857".into());
        meta.insert("affine".into(), "[1.0,0.0,0.0,0.0,-1.0,2.0]".into());
        let raw = f32_slice_to_le_bytes(&[val; 4]);
        encode_safetensors(
            &[TensorEntry {
                name: "data",
                dtype: SafeTensorDtype::F32,
                shape: &[1, 2, 2],
                data: &raw,
            }],
            &meta,
        )
        .unwrap()
    };

    let tar_path = dir.join("shard.tar");
    {
        let f = std::fs::File::create(&tar_path).unwrap();
        let mut tw = TarWriter::new(f);
        tw.write_entry("p0.image.safetensors", &make_st(11.0))
            .unwrap();
        tw.write_entry("p0.dem.safetensors", &make_st(55.0))
            .unwrap();
        tw.write_entry("p0.mask.safetensors", &make_st(1.0))
            .unwrap();
        tw.finish().unwrap();
    }

    let dem_only = load_stitch_patches(&tar_path, None, Some("dem")).unwrap();
    assert_eq!(dem_only.len(), 1);
    assert_eq!(dem_only[0].data, vec![55.0; 4]);

    let all_non_mask = load_stitch_patches(&tar_path, None, None).unwrap();
    assert_eq!(all_non_mask.len(), 2);

    let bad_file = dir.join("notes.txt");
    std::fs::write(&bad_file, "hello").unwrap();
    assert!(load_stitch_patches(&bad_file, None, None).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn vector_coordinates_apply_nad27_shift_and_isobands_report_limit() {
    let nad27 = CrsModel::from_epsg(4267).unwrap();
    let (polygons, _) = reproject_polygons(&[vec![vec![[-100.0, 40.0]]]], &nad27).unwrap();
    let [lon, lat] = polygons[0][0][0];
    assert!((lon + 100.00041762).abs() < 1e-8 && (lat - 40.00000948).abs() < 1e-8);

    let grid = ContourGrid::from_pixel_classes_values(
        [-0.5, -0.5, 1.5, 1.5],
        2,
        2,
        vec![0.0, 300.0, 0.0, 300.0],
    )
    .unwrap();
    let cfg = StitchConfig {
        isoband_increment: Some(1.0),
        ..Default::default()
    };
    let err = extract_vector_features(&grid, &CrsModel::WGS84, &cfg)
        .err()
        .unwrap();
    assert!(err.to_string().contains("302 thresholds, limit is 256"));
}

#[test]
fn stitch_isobands_and_ignore_class_vector_outputs() {
    let dir = std::env::temp_dir().join(format!(
        "cogzilla_ml_test_stitch_vec_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 4x4 discrete class grid: background=0 on top half, class=2 on bottom half.
    let mut cls_data = vec![0.0f32; 16];
    for v in cls_data.iter_mut().skip(8) {
        *v = 2.0;
    }
    let cls_patch = StitchPatch {
        patch_id: "cls".into(),
        epsg: 4326,
        affine: [0.01, 0.0, -122.5, 0.0, -0.01, 37.8],
        width: 4,
        height: 4,
        channels: 1,
        data: cls_data,
        exact_i64: None,
        valid_mask: None,
    };

    let geojsonl = dir.join("out.geojsonl");
    let summary = stitch_patches(
        &[cls_patch],
        &StitchConfig {
            blend: BlendMode::CenterCrop,
            format: StitchOutputFormat::GeoJsonSeq,
            ignore_class: Some(0),
            out: geojsonl.clone(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(summary.features_emitted, 1);
    let text = std::fs::read_to_string(&geojsonl).unwrap();
    let feat: Value = serde_json::from_str(text.trim()).unwrap();
    assert_eq!(feat["properties"]["class_id"], 2);

    // Smooth 4x4 ramp for isobands -> GeoParquet output.
    let ramp: Vec<f32> = (0..16).map(|i| (i % 4) as f32).collect();
    let ramp_patch = StitchPatch {
        patch_id: "ramp".into(),
        epsg: 4326,
        affine: [0.01, 0.0, -122.5, 0.0, -0.01, 37.8],
        width: 4,
        height: 4,
        channels: 1,
        data: ramp,
        exact_i64: None,
        valid_mask: None,
    };
    let pq = dir.join("iso.parquet");
    let iso_summary = stitch_patches(
        &[ramp_patch],
        &StitchConfig {
            blend: BlendMode::Hann,
            format: StitchOutputFormat::GeoParquet,
            isoband_increment: Some(1.0),
            out: pq.clone(),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(iso_summary.features_emitted >= 1);
    let pq_bytes = std::fs::read(&pq).unwrap();
    assert_eq!(&pq_bytes[..4], b"PAR1");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn vectorize_isobands_rejects_f64_step_overflow() {
    let grid = ContourGrid::from_pixel_classes_values(
        [-122.5, 37.78, -122.48, 37.8],
        2,
        2,
        vec![1e308, 1e308, 1e308, 1e308],
    )
    .unwrap();
    let cfg = StitchConfig {
        isoband_increment: Some(0.5),
        ..Default::default()
    };
    assert!(extract_vector_features(&grid, &CrsModel::WGS84, &cfg).is_err());
}

#[test]
fn decode_patch_skips_auxiliary_masks_and_requires_unambiguous_fallback() {
    use crate::tensor::{TensorEntry, encode_safetensors, f32_slice_to_le_bytes};

    let mask_bytes = vec![1u8; 4];
    let pred_bytes = f32_slice_to_le_bytes(&[9.5f32, 9.5, 9.5, 9.5]);
    let other_bytes = f32_slice_to_le_bytes(&[3.0f32, 3.0, 3.0, 3.0]);
    let mut meta = BTreeMap::new();
    meta.insert("crs".into(), "EPSG:32610".into());
    meta.insert("affine".into(), "[10.0,0.0,0.0,0.0,-10.0,20.0]".into());

    // Multiple auxiliary mask tensors that sort before `z_logits` must all be skipped.
    let st = encode_safetensors(
        &[
            TensorEntry {
                name: "cloud_mask",
                dtype: SafeTensorDtype::U8,
                shape: &[2, 2],
                data: &mask_bytes,
            },
            TensorEntry {
                name: "mask",
                dtype: SafeTensorDtype::U8,
                shape: &[2, 2],
                data: &mask_bytes,
            },
            TensorEntry {
                name: "nodata_mask",
                dtype: SafeTensorDtype::U8,
                shape: &[2, 2],
                data: &mask_bytes,
            },
            TensorEntry {
                name: "valid_mask",
                dtype: SafeTensorDtype::U8,
                shape: &[2, 2],
                data: &mask_bytes,
            },
            TensorEntry {
                name: "z_logits",
                dtype: SafeTensorDtype::F32,
                shape: &[1, 2, 2],
                data: &pred_bytes,
            },
        ],
        &meta,
    )
    .unwrap();
    let patch = decode_patch_safetensors("p_masks", &st, None, None).unwrap();
    assert_eq!(patch.data, vec![9.5; 4]);
    assert_eq!(patch.valid_mask.as_deref(), Some(mask_bytes.as_slice()));

    // Mask-only SafeTensors must fail when no explicit tensor_name is requested.
    let mask_only = encode_safetensors(
        &[TensorEntry {
            name: "valid_mask",
            dtype: SafeTensorDtype::U8,
            shape: &[2, 2],
            data: &mask_bytes,
        }],
        &meta,
    )
    .unwrap();
    assert!(decode_patch_safetensors("p_only_mask", &mask_only, None, None).is_err());

    // Multiple non-mask custom tensors must fail without explicit tensor_name,
    // and succeed when tensor_name is explicitly specified.
    let ambiguous = encode_safetensors(
        &[
            TensorEntry {
                name: "alpha_scores",
                dtype: SafeTensorDtype::F32,
                shape: &[1, 2, 2],
                data: &other_bytes,
            },
            TensorEntry {
                name: "z_logits",
                dtype: SafeTensorDtype::F32,
                shape: &[1, 2, 2],
                data: &pred_bytes,
            },
        ],
        &meta,
    )
    .unwrap();
    assert!(decode_patch_safetensors("p_ambig", &ambiguous, None, None).is_err());
    let explicit = decode_patch_safetensors("p_ambig", &ambiguous, None, Some("z_logits")).unwrap();
    assert_eq!(explicit.data, vec![9.5; 4]);
}

fn integer_patch(class: i64, masked: i64) -> StitchPatch {
    StitchPatch {
        patch_id: "classes".into(),
        epsg: 3857,
        affine: [1.0, 0.0, 0.0, 0.0, -1.0, 1.0],
        width: 2,
        height: 1,
        channels: 1,
        data: vec![class as f32, masked as f32],
        exact_i64: Some(vec![class, masked]),
        valid_mask: Some(vec![1, 0]),
    }
}

#[tokio::test]
async fn explicit_nodata_round_trips_integer_tag_pixels_and_padding() {
    use cogzilla_tiler::{CogReader, MemoryByteStore, SampleType, TilerContext};
    let out = std::env::temp_dir().join(format!("ml-nodata-{}.tif", std::process::id()));
    for (class, fill, sample) in [
        (16_777_216, 16_777_217_i64, SampleType::Int32),
        (16_777_217, 16_777_216, SampleType::Int32),
        (2_147_483_646, 2_147_483_647, SampleType::Int32),
        (-2_147_483_647, -2_147_483_648, SampleType::Int32),
        (4_294_967_294, 4_294_967_295, SampleType::Int64),
        (i64::MAX - 1, i64::MAX, SampleType::Int64),
        (i64::MIN + 1, i64::MIN, SampleType::Int64),
    ] {
        let cfg = StitchConfig {
            blend: BlendMode::CenterCrop,
            nodata: Some(fill.to_string()),
            tile_size: 16,
            out: out.clone(),
            ..Default::default()
        };
        stitch_patches(&[integer_patch(class, fill)], &cfg).unwrap();
        let store = MemoryByteStore::new();
        store.insert("mem://nodata.tif", std::fs::read(&out).unwrap());
        std::fs::remove_file(&out).unwrap();
        let reader = CogReader::open(
            std::sync::Arc::new(TilerContext::new(store, 1 << 20)),
            "mem://nodata.tif",
        )
        .await
        .unwrap();
        let index = &reader.cog.index;
        assert_eq!(index.nodata_i64, Some(fill));
        assert_eq!(index.full_res().sample_type, sample);
        let tiles = reader
            .ctx
            .get_blocks(&reader.cog, 0, &[Some(0)])
            .await
            .unwrap();
        let band = &tiles[0].as_ref().unwrap().bands[0].data;
        if sample == SampleType::Int64 {
            assert_eq!(&band.as_i64_slice().unwrap()[..3], &[class, fill, fill]);
            assert_eq!(band.get_i64(0), Some(class));
        } else {
            // The reader decodes I32 exactly into F64 and maps the tagged fill to NaN.
            assert_eq!(band.get_f64(0), class as f64);
        }
        assert!(band.get_f64(1).is_nan());
        assert!(band.get_f64(2).is_nan());
    }
}

#[test]
fn explicit_nodata_rejects_invalid_integer_and_valid_class_collision() {
    let patch = integer_patch(16_777_217, 0);
    for token in [
        "16777217",
        "NaN",
        "-9999.5",
        "16777217.1",
        "9223372036854775808",
        "-9223372036854775809",
    ] {
        assert!(
            matches!(
                integer_cog_type(std::slice::from_ref(&patch), Some(token)),
                Err(MlError::InvalidArgument(_))
            ),
            "{token}"
        );
    }
}

#[test]
fn explicit_nodata_checks_valid_pixels_in_every_band() {
    let mut patch = integer_patch(1, 0);
    patch.channels = 2;
    patch.data.extend([2.0, 0.0]);
    patch.exact_i64.as_mut().unwrap().extend([2, 0]);
    let patches = [patch];
    assert!(integer_cog_type(&patches, Some("0")).is_ok());
    let err = integer_cog_type(&patches, Some("2")).unwrap_err();
    assert!(err.to_string().contains("collides"));
}

/// Fixture for the dotted patch ID loader tests (#2759): the same named files are written
/// once as a directory and once as a TAR, and both must load identically.
mod dotted_patch_ids {
    use super::*;
    use crate::tensor::{TarWriter, TensorEntry, encode_safetensors, f32_slice_to_le_bytes};

    /// Sorted `(patch_id, x origin, pixel value)` per loaded patch, or the load error.
    pub(super) type Loaded = Result<Vec<(String, f64, f32)>, String>;

    /// 2x2 one-band tensor filled with `value`; `embedded_x` adds embedded georeferencing.
    fn tensor(value: f32, embedded_x: Option<f64>) -> Vec<u8> {
        tensor_with(value, 1, embedded_x)
    }

    /// `channels`-band 2x2 tensor filled with `value`, without embedded georeferencing.
    pub(super) fn tensor_c(value: f32, channels: usize) -> Vec<u8> {
        tensor_with(value, channels, None)
    }

    fn tensor_with(value: f32, channels: usize, embedded_x: Option<f64>) -> Vec<u8> {
        let mut meta = BTreeMap::new();
        if let Some(x) = embedded_x {
            meta.insert("crs".into(), "EPSG:3857".into());
            meta.insert("affine".into(), json!(affine_at(x)).to_string());
        }
        let raw = f32_slice_to_le_bytes(&vec![value; 4 * channels]);
        encode_safetensors(
            &[TensorEntry {
                name: "data",
                dtype: SafeTensorDtype::F32,
                shape: &[channels, 2, 2],
                data: &raw,
            }],
            &meta,
        )
        .unwrap()
    }

    fn affine_at(x: f64) -> [f64; 6] {
        [1.0, 0.0, x, 0.0, -1.0, 2.0]
    }

    /// Sidecar as third-party tooling writes it: georeferencing only.
    fn sidecar(x: f64) -> Vec<u8> {
        json!({"epsg": 3857, "affine": affine_at(x)})
            .to_string()
            .into_bytes()
    }

    /// Sidecar as `cogzilla-ml chip` writes it: georeferencing plus the modality list.
    pub(super) fn chip_sidecar(x: f64, modalities: &[&str], has_label: bool) -> Vec<u8> {
        let mods: Vec<Value> = modalities.iter().map(|m| json!({"name": m})).collect();
        json!({"epsg": 3857, "affine": affine_at(x), "modalities": mods, "has_label": has_label})
            .to_string()
            .into_bytes()
    }

    /// Load `files` from a directory and from a TAR, returning sorted
    /// `(patch_id, x origin, pixel value)` per loaded patch for each.
    pub(super) fn load_both(
        case: &str,
        files: &[(&str, Vec<u8>)],
        modality: Option<&str>,
    ) -> [Loaded; 2] {
        let root = std::env::temp_dir().join(format!(
            "cogzilla_ml_test_stitch_dotted_{case}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("dir");
        std::fs::create_dir_all(&dir).unwrap();
        let tar_path = root.join("shard.tar");
        let mut tw = TarWriter::new(std::fs::File::create(&tar_path).unwrap());
        for (name, bytes) in files {
            std::fs::write(dir.join(name), bytes).unwrap();
            tw.write_entry(name, bytes).unwrap();
        }
        tw.finish().unwrap();

        let out = [dir, tar_path].map(|input| {
            load_stitch_patches(&input, None, modality)
                .map(|patches| {
                    let mut got: Vec<_> = patches
                        .into_iter()
                        .map(|p| (p.patch_id, p.affine[2], p.data[0]))
                        .collect();
                    got.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    got
                })
                .map_err(|e| e.to_string())
        });
        let _ = std::fs::remove_dir_all(&root);
        out
    }

    fn expect(got: [Loaded; 2], want: &[(&str, f64, f32)]) {
        let want: Vec<_> = want
            .iter()
            .map(|&(id, x, v)| (id.to_string(), x, v))
            .collect();
        for (source, got) in ["directory", "tar"].into_iter().zip(got) {
            assert_eq!(got.as_ref(), Ok(&want), "{source} input");
        }
    }

    fn expect_mixed(got: [Loaded; 2], modality: &str) {
        for (source, got) in ["directory", "tar"].into_iter().zip(got) {
            let err = got.expect_err(source);
            assert!(
                err.contains("--modality") && err.contains(modality),
                "{source} input: {err}"
            );
        }
    }

    fn expect_ambiguous(got: [Loaded; 2], stem: &str) {
        for (source, got) in ["directory", "tar"].into_iter().zip(got) {
            let err = got.expect_err(source);
            assert!(
                err.contains(&format!("ambiguous patch file {stem}.safetensors")),
                "{source} input: {err}"
            );
        }
    }

    /// The issue's layout: `field` beside `field.2025`, a multi-dot ID, and suffixed
    /// modality/label files of the dotted patch. Embedded metadata points at x=900 so any
    /// patch that misses its sidecar is visible.
    fn issue_files(
        make_sidecar: fn(f64, &[&str], bool) -> Vec<u8>,
    ) -> Vec<(&'static str, Vec<u8>)> {
        vec![
            ("field.safetensors", tensor(1.0, Some(900.0))),
            ("field.json", make_sidecar(0.0, &["image"], false)),
            ("field.2025.safetensors", tensor(2.0, Some(900.0))),
            ("field.2025.json", make_sidecar(2.0, &["image", "s2"], true)),
            ("field.2025.s2.safetensors", tensor(4.0, Some(900.0))),
            ("field.2025.mask.safetensors", tensor(9.0, Some(900.0))),
            ("site.a.2025.safetensors", tensor(3.0, Some(900.0))),
            ("site.a.2025.json", make_sidecar(4.0, &["image"], false)),
        ]
    }

    #[test]
    fn each_dotted_patch_is_stitched_at_its_own_sidecar_location() {
        let plain: fn(f64, &[&str], bool) -> Vec<u8> = |x, _, _| sidecar(x);
        for (case, make_sidecar) in [("plain", plain), ("chip", chip_sidecar)] {
            let files = issue_files(make_sidecar);

            // No filter: the unsuffixed tensors and `s2` are different modalities.
            expect_mixed(load_both(case, &files, None), "s2");
            // `s2` is the modality of `field.2025`, not of `field`.
            expect(
                load_both(case, &files, Some("s2")),
                &[("field.2025", 2.0, 4.0)],
            );
            // `2025` is part of the patch IDs, so it selects no modality; nor does `mask`.
            expect(load_both(case, &files, Some("2025")), &[]);
            expect(load_both(case, &files, Some("mask")), &[]);
        }

        // End to end: the three unsuffixed patches tile x = 0..6 side by side.
        let root = std::env::temp_dir().join(format!(
            "cogzilla_ml_test_stitch_dotted_mosaic_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        for (name, bytes) in issue_files(chip_sidecar) {
            if !name.contains(".s2.") {
                std::fs::write(root.join(name), bytes).unwrap();
            }
        }
        let patches = load_stitch_patches(&root, None, None).unwrap();
        let (grid, w, h, c, _, _) =
            stitch_to_f32_grid(&patches, BlendMode::CenterCrop, f32::NAN).unwrap();
        assert_eq!((w, h, c), (6, 2, 1));
        assert_eq!(grid, [[1.0f32, 1.0, 2.0, 2.0, 3.0, 3.0]; 2].concat());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn dotted_patch_without_sidecar_falls_back_to_embedded_metadata() {
        // `field.json` lists its modalities, so `field.2025` is provably not one of them.
        let files = vec![
            ("field.safetensors", tensor(1.0, None)),
            ("field.json", chip_sidecar(0.0, &["image"], false)),
            ("field.2025.safetensors", tensor(2.0, Some(6.0))),
            ("field.2025.s2.safetensors", tensor(4.0, Some(8.0))),
        ];
        expect(
            load_both("fallback", &files, None),
            &[
                ("field", 0.0, 1.0),
                ("field.2025", 6.0, 2.0),
                ("field.2025.s2", 8.0, 4.0),
            ],
        );
        expect(
            load_both("fallback_s2", &files, Some("s2")),
            &[("field.2025", 8.0, 4.0)],
        );

        // A sidecar with no modality list cannot rule the suffix out: last-period split.
        let files = vec![
            ("field.json", sidecar(0.0)),
            ("field.2025.safetensors", tensor(2.0, Some(6.0))),
        ];
        expect(load_both("lastsplit", &files, None), &[("field", 0.0, 2.0)]);
        expect(
            load_both("lastsplit_f", &files, Some("2025")),
            &[("field", 0.0, 2.0)],
        );
    }

    #[test]
    fn stems_claimed_by_two_sidecars_are_rejected() {
        // `field.json` lists a modality `2025` while a patch `field.2025` also exists.
        let files = vec![
            ("field.json", chip_sidecar(0.0, &["image", "2025"], false)),
            ("field.2025.json", sidecar(2.0)),
            ("field.2025.safetensors", tensor(2.0, None)),
        ];
        expect_ambiguous(load_both("exact", &files, None), "field.2025");
        expect_ambiguous(load_both("exact_f", &files, Some("2025")), "field.2025");

        // Two sidecars each list the remainder of the stem as a secondary (dotted) modality.
        let files = vec![
            ("a.json", chip_sidecar(0.0, &["image", "b.c"], false)),
            ("a.b.json", chip_sidecar(2.0, &["image", "c"], false)),
            ("a.b.c.safetensors", tensor(2.0, None)),
        ];
        expect_ambiguous(load_both("declared", &files, None), "a.b.c");

        // One listing settles it, whichever way it points.
        let files = vec![
            ("a.json", chip_sidecar(0.0, &["image", "b.c"], false)),
            ("a.b.json", sidecar(2.0)),
            ("a.b.c.safetensors", tensor(2.0, None)),
        ];
        expect(load_both("settled", &files, None), &[("a", 0.0, 2.0)]);
    }

    #[test]
    fn corrupt_matching_sidecar_is_rejected_not_silently_reassigned() {
        let files = vec![
            ("field.json", sidecar(0.0)),
            ("field.2025.json", b"{not valid json".to_vec()),
            ("field.2025.safetensors", tensor(2.0, Some(100.0))),
        ];
        let [dir_res, tar_res] = load_both("corrupt_exact", &files, None);
        for (kind, res) in [("dir", dir_res), ("tar", tar_res)] {
            let err = res.expect_err(&format!("{kind} should reject malformed exact sidecar"));
            assert!(err.contains("malformed sidecar JSON"), "{kind}: {err}");
        }

        // An unrelated corrupt JSON file must not block valid patches from loading.
        let files = vec![
            ("unrelated.json", b"{not valid json".to_vec()),
            ("field.2025.json", sidecar(10.0)),
            ("field.2025.safetensors", tensor(2.0, None)),
        ];
        expect(
            load_both("corrupt_unrelated", &files, None),
            &[("field.2025", 10.0, 2.0)],
        );
    }

    #[test]
    fn directory_primary_modality_does_not_falsely_collide_with_dotted_patch_id() {
        // In directory output, the primary modality (`s2`, modalities[0]) is written as
        // `field.safetensors`, never `field.s2.safetensors`. So `field` and `field.s2` both
        // declaring primary `s2` must not be rejected as ambiguous in a directory.
        let files = vec![
            ("field.json", chip_sidecar(0.0, &["s2", "dem"], false)),
            ("field.safetensors", tensor(1.0, None)),
            ("field.s2.json", chip_sidecar(20.0, &["s2", "dem"], false)),
            ("field.s2.safetensors", tensor(2.0, None)),
        ];
        let root = std::env::temp_dir().join(format!(
            "cogzilla_ml_2759_dir_primary_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        for (name, bytes) in &files {
            std::fs::write(root.join(name), bytes).unwrap();
        }
        let mut got: Vec<(String, f64, f32)> = load_stitch_patches(&root, None, None)
            .unwrap()
            .into_iter()
            .map(|p| (p.patch_id, p.affine[2], p.data[0]))
            .collect();
        got.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(
            got,
            vec![
                ("field".to_string(), 0.0, 1.0),
                ("field.s2".to_string(), 20.0, 2.0),
            ]
        );
    }

    #[test]
    fn tar_nested_directory_dots_do_not_split_into_root_sidecar() {
        let files = vec![
            ("region.json", sidecar(0.0)),
            ("region.v1/field.safetensors", tensor(5.0, Some(100.0))),
        ];
        let mut tar = Vec::new();
        {
            let mut tw = TarWriter::new(&mut tar);
            for (name, bytes) in &files {
                tw.write_entry(name, bytes).unwrap();
            }
            tw.finish().unwrap();
        }
        let mut patches = Vec::new();
        load_patches_from_tar_bytes(&tar, None, None, &mut patches).unwrap();
        assert_eq!(patches.len(), 1);
        assert_eq!(patches[0].patch_id, "region.v1/field");
        assert_eq!(patches[0].affine[2], 100.0);
        assert_eq!(patches[0].data[0], 5.0);

        // Filtered fallback must match basename only and never panic on a slash-bearing filter.
        let mut filtered = Vec::new();
        load_patches_from_tar_bytes(&tar, None, Some("v1/field"), &mut filtered).unwrap();
        assert!(filtered.is_empty());
    }
}

mod modality_selection {
    use super::dotted_patch_ids::{chip_sidecar, load_both, tensor_c};
    use super::*;

    #[test]
    fn unfiltered_multi_modality_input_is_rejected_not_blended() {
        // Equal channel counts would blend silently; unequal ones used to fail on channels.
        for (case, s2_channels) in [("equal", 1), ("unequal", 3)] {
            // `image` is the primary: unsuffixed in a directory, absent here.
            let files = vec![
                ("a.json", chip_sidecar(0.0, &["image", "s1", "s2"], false)),
                ("a.s1.safetensors", tensor_c(1.0, 1)),
                ("a.s2.safetensors", tensor_c(2.0, s2_channels)),
            ];
            for (source, got) in ["directory", "tar"].into_iter().zip(load_both(
                &format!("mixed_{case}"),
                &files,
                None,
            )) {
                let err = got.expect_err(source);
                assert!(
                    err.contains("--modality") && err.contains("s1, s2"),
                    "{source} {case}: {err}"
                );
            }
            for (pick, value) in [("s1", 1.0), ("s2", 2.0)] {
                for got in load_both(&format!("pick_{case}_{pick}"), &files, Some(pick)) {
                    assert_eq!(got, Ok(vec![("a".to_string(), 0.0, value)]));
                }
            }
        }

        // Directory `chip` output: unsuffixed primary beside a suffixed secondary.
        let files = vec![
            ("a.json", chip_sidecar(0.0, &["s1", "s2"], false)),
            ("a.safetensors", tensor_c(1.0, 1)),
            ("a.s2.safetensors", tensor_c(2.0, 1)),
        ];
        let [dir, _] = load_both("mixed_primary", &files, None);
        let err = dir.unwrap_err();
        assert!(err.contains("--modality") && err.contains("s2"), "{err}");
        // ...and `--modality <primary>` selects the unsuffixed tensor.
        let [dir, _] = load_both("pick_primary", &files, Some("s1"));
        assert_eq!(dir, Ok(vec![("a".to_string(), 0.0, 1.0)]));
    }

    #[test]
    fn unsuffixed_directory_tensors_resolve_to_their_sidecar_primary() {
        // Different primaries across patches are mixed modalities without a filter.
        let files = vec![
            ("a.json", chip_sidecar(0.0, &["s1"], false)),
            ("a.safetensors", tensor_c(1.0, 1)),
            ("b.json", chip_sidecar(2.0, &["s2"], false)),
            ("b.safetensors", tensor_c(2.0, 1)),
        ];
        let [dir, _] = load_both("diff_primary", &files, None);
        let err = dir.unwrap_err();
        assert!(err.contains("--modality") && err.contains("s2"), "{err}");

        // An unsuffixed `s1` primary beside an explicit `*.s1` tensor is one modality.
        let files = vec![
            ("a.json", chip_sidecar(0.0, &["s1"], false)),
            ("a.safetensors", tensor_c(1.0, 1)),
            ("b.json", chip_sidecar(2.0, &["s0", "s1"], false)),
            ("b.s1.safetensors", tensor_c(2.0, 1)),
        ];
        let [dir, _] = load_both("same_primary", &files, None);
        assert_eq!(
            dir,
            Ok(vec![
                ("a".to_string(), 0.0, 1.0),
                ("b".to_string(), 2.0, 2.0)
            ])
        );
    }

    #[test]
    fn unfiltered_single_modality_input_still_loads() {
        let files = vec![
            ("a.json", chip_sidecar(0.0, &["pred"], false)),
            ("a.pred.safetensors", tensor_c(1.0, 1)),
            ("b.json", chip_sidecar(2.0, &["pred"], true)),
            ("b.pred.safetensors", tensor_c(2.0, 1)),
            ("b.mask.safetensors", tensor_c(9.0, 1)),
        ];
        let [_, tar] = load_both("single_suffixed", &files, None);
        assert_eq!(
            tar,
            Ok(vec![
                ("a".to_string(), 0.0, 1.0),
                ("b".to_string(), 2.0, 2.0)
            ])
        );
        let files = vec![
            ("a.json", chip_sidecar(0.0, &["pred"], false)),
            ("a.safetensors", tensor_c(1.0, 1)),
            ("b.json", chip_sidecar(2.0, &["pred"], false)),
            ("b.safetensors", tensor_c(2.0, 1)),
        ];
        for got in load_both("single_plain", &files, None) {
            assert_eq!(
                got,
                Ok(vec![
                    ("a".to_string(), 0.0, 1.0),
                    ("b".to_string(), 2.0, 2.0)
                ])
            );
        }
    }

    #[test]
    fn single_file_resolves_patch_sidecar_like_directory_mode() {
        let root = std::env::temp_dir().join(format!(
            "cogzilla_ml_test_stitch_single_file_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        for (stem, pid, x) in [("a.pred", "a", 4.0), ("tile.1.pred", "tile.1", 6.0)] {
            std::fs::write(
                root.join(format!("{pid}.json")),
                json!({"epsg": 3857, "affine": [1.0, 0.0, x, 0.0, -1.0, 2.0]}).to_string(),
            )
            .unwrap();
            let file = root.join(format!("{stem}.safetensors"));
            std::fs::write(&file, tensor_c(1.0, 1)).unwrap();
            let single = load_stitch_patches(&file, None, None).unwrap();
            assert_eq!(single.len(), 1);
            assert_eq!((single[0].patch_id.as_str(), single[0].affine[2]), (pid, x));
            let dir = load_stitch_patches(&root, None, Some("pred")).unwrap();
            let same = dir.iter().find(|p| p.patch_id == pid).unwrap();
            assert_eq!(
                (same.affine, &same.data),
                (single[0].affine, &single[0].data)
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn literal_unsuffixed_primary_modality_does_not_collide_with_unnamed_sentinel() {
        let root = std::env::temp_dir().join(format!(
            "cogzilla_ml_test_stitch_literal_sentinel_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("a.json"), chip_sidecar(0.0, &["s1"], false)).unwrap();
        std::fs::write(root.join("a.safetensors"), tensor_c(1.0, 1)).unwrap();
        std::fs::write(
            root.join("b.json"),
            chip_sidecar(2.0, &["<unsuffixed>"], false),
        )
        .unwrap();
        std::fs::write(root.join("b.safetensors"), tensor_c(2.0, 1)).unwrap();
        let err = load_stitch_patches(&root, None, None).unwrap_err();
        let _ = std::fs::remove_dir_all(&root);
        assert!(
            err.to_string().contains("--modality"),
            "expected mixed-modality error for s1 vs literal <unsuffixed>, got: {err}"
        );
    }
}

fn budget_patch(offset: f64, channels: usize) -> StitchPatch {
    StitchPatch {
        patch_id: offset.to_string(),
        epsg: 3857,
        affine: [1., 0., offset, 0., -1., 4.],
        width: 4,
        height: 4,
        channels,
        data: vec![1.; 16 * channels],
        exact_i64: None,
        valid_mask: None,
    }
}

#[test]
fn sparse_mosaics_fail_before_allocating() {
    let patches = [budget_patch(0., 1), budget_patch(1e9, 1)];
    for format in [StitchOutputFormat::Cog, StitchOutputFormat::GeoJson] {
        let cfg = StitchConfig {
            format,
            ..Default::default()
        };
        assert!(matches!(
            stitch_patches(&patches, &cfg),
            Err(MlError::InvalidArgument(_))
        ));
    }
    assert!(matches!(
        stitch_to_f32_grid(&patches, BlendMode::Hann, 0.),
        Err(MlError::InvalidArgument(_))
    ));

    let far = f64::from(u32::MAX) - 4.;
    let mut corner = budget_patch(far, 2);
    corner.affine[5] -= far;
    assert!(
        matches!(compute_mosaic_layout(&[budget_patch(0., 2), corner]),
        Err(MlError::InvalidArgument(msg)) if msg.contains("overflows"))
    );
}

#[test]
fn padded_cog_tile_exceeds_budget_on_tiny_mosaic() {
    let cfg = StitchConfig {
        format: StitchOutputFormat::Cog,
        tile_size: 32768,
        ..Default::default()
    };
    assert!(matches!(
        stitch_patches_with_budget(&[budget_patch(0., 1)], &cfg, 1 << 30),
        Err(MlError::InvalidArgument(msg)) if msg.contains("memory budget")
    ));
}

#[test]
fn cog_budget_includes_base_and_rounded_overview() {
    let out = std::env::temp_dir().join(format!("ml-pyramid-budget-{}", std::process::id()));
    let cfg = StitchConfig {
        format: StitchOutputFormat::Cog,
        blend: BlendMode::Hann,
        tile_size: 16,
        out: out.clone(),
        ..Default::default()
    };
    let patches = [budget_patch(0., 1), budget_patch(13., 1)];
    let pixels = 17 * 4;
    let buffered = (pixels + 9 * 2) * 4;
    let bytes = pixels * 24 + pixels * 4 * 4 / 3 + buffered + 2 * 16 * 16 * 4;
    assert!(matches!(
        stitch_patches_with_budget(&patches, &cfg, bytes - 1),
        Err(MlError::InvalidArgument(msg)) if msg.contains("memory budget")
    ));
    assert!(!out.exists());
    stitch_patches_with_budget(&patches, &cfg, bytes).unwrap();
    std::fs::remove_file(out).unwrap();
}

#[test]
fn mosaic_budget_is_inclusive() {
    let out = std::env::temp_dir().join(format!("ml-budget-{}", std::process::id()));
    for (format, blend, bytes) in [
        (
            StitchOutputFormat::Cog,
            BlendMode::Hann,
            16 * 24 + 16 * 4 * 4 / 3 + 2 * 256 * 256 * 4,
        ),
        (StitchOutputFormat::GeoJson, BlendMode::Hann, 16 * 20),
        (StitchOutputFormat::GeoJson, BlendMode::CenterCrop, 16 * 32),
    ] {
        let cfg = StitchConfig {
            format,
            blend,
            out: out.clone(),
            ..Default::default()
        };
        let patches = [budget_patch(0., 1)];
        assert!(
            matches!(stitch_patches_with_budget(&patches, &cfg, bytes - 1),
            Err(MlError::InvalidArgument(msg)) if msg.contains("budget"))
        );
        assert!(!out.exists());
        stitch_patches_with_budget(&patches, &cfg, bytes).unwrap();
        std::fs::remove_file(&out).unwrap();
    }
}

#[test]
fn center_crop_rejects_lossy_mixed_integer_and_float_cog() {
    let mut float = integer_patch(1, 0);
    float.patch_id = "float".into();
    float.exact_i64 = None;
    float.affine[2] = 2.0;
    let cfg = StitchConfig {
        out: std::env::temp_dir().join(format!("ml-mixed-{}.tif", std::process::id())),
        blend: BlendMode::CenterCrop,
        ..Default::default()
    };
    for id in [16_777_217, i64::MAX] {
        assert!(matches!(
            stitch_patches(&[integer_patch(id, 0), float.clone()], &cfg),
            Err(MlError::InvalidArgument(msg)) if msg.contains(&id.to_string())
        ));
    }
    stitch_patches(&[integer_patch(16_777_216, 0), float], &cfg).unwrap();
    std::fs::remove_file(cfg.out).unwrap();
}
