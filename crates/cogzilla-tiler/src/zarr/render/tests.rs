use super::*;
use crate::zarr::cache::ZarrCaches;
use cogzilla_raster::SampleType;
use cogzilla_zarr::{ArrayMeta, MemoryStore, ZarrHierarchy, resolve_geo, select_variable};

fn parse_npy_header_and_body(npy: &[u8]) -> (&str, &[u8]) {
    assert_eq!(&npy[..6], b"\x93NUMPY");
    let hlen = u16::from_le_bytes([npy[8], npy[9]]) as usize;
    let hdr = std::str::from_utf8(&npy[10..10 + hlen]).unwrap();
    (hdr, &npy[10 + hlen..])
}

fn build_2x2_v3_store(dtype_str: &str, fill_json: &str, raw_chunk: Vec<u8>) -> MemoryStore {
    let fill: serde_json::Value = serde_json::from_str(fill_json).unwrap();
    cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
        .array_meta(
            "data",
            &[2, 2],
            &[2, 2],
            dtype_str,
            &["y", "x"],
            fill.clone(),
            serde_json::json!({"_FillValue": fill}),
        )
        .chunk("data", &[0, 0], raw_chunk)
        .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
        .build_memory()
}

#[tokio::test]
async fn zarr_uint64_nearest_preview_npy_and_tif_are_bit_exact() {
    let samples: [u64; 4] = [
        9_007_199_254_740_992,
        9_007_199_254_740_993,
        9_007_199_254_740_995,
        u64::MAX,
    ];
    let raw: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    let store = build_2x2_v3_store("uint64", "9007199254740992", raw);

    let hier = ZarrHierarchy::open(&store).await.unwrap();
    let group = hier.group(None).unwrap();
    let sel_var = select_variable(&hier, None, Some("data")).unwrap();
    let geo = resolve_geo(&store, &group, sel_var.meta).await.unwrap();
    let dst_crs = CrsModel::from_epsg(4326).unwrap();
    let dst_bounds = [0.0, 0.0, 2.0, 2.0];
    let caches = ZarrCaches::new();
    let selection = ZarrBandSelection::Single(vec![]);
    let spec = ZarrRenderSpec::default();

    for return_mask in [true, false] {
        let opts = ZarrRenderOpts {
            resample: ResampleMode::Nearest,
            return_mask,
            ..ZarrRenderOpts::default()
        };

        let caps = ZarrCaps::from_env();
        let test_rev = crate::zarr::ZarrSourceRevision::Virtual;
        let ctx = ZarrExecCtx::new(
            ZarrVarCtx::new(&store, &caches, &sel_var),
            None,
            None,
            "mem://u64",
            &test_rev,
        );
        let target = |fmt| ZarrCoordsTarget {
            geo: &geo,
            selection: &selection,
            dst_crs: &dst_crs,
            dst_bounds,
            dst_epsg: 4326,
            out_w: 2,
            out_h: 2,
            poly_mask: None,
            opts: &opts,
            spec: &spec,
            fmt,
        };

        // 1. NPY output
        let (npy, _) = render_zarr_coords_with_ctx(ctx, &target(OutputFormat::Npy), &caps)
            .await
            .unwrap();

        let (hdr, body) = parse_npy_header_and_body(&npy);
        assert!(hdr.contains("'descr': '<u8'"), "unexpected header: {hdr}");
        let expected_shape = if return_mask {
            "(2, 2, 2)"
        } else {
            "(1, 2, 2)"
        };
        assert!(
            hdr.contains(expected_shape),
            "expected shape {expected_shape}, got {hdr}"
        );
        let words: Vec<u64> = body
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            &words[..4],
            &[0, 9_007_199_254_740_993, 9_007_199_254_740_995, u64::MAX]
        );
        if return_mask {
            assert_eq!(&words[4..8], &[0, u64::MAX, u64::MAX, u64::MAX]);
        }

        // 2. GeoTIFF output
        let (tif, _) = render_zarr_coords_with_ctx(ctx, &target(OutputFormat::RawF32), &caps)
            .await
            .unwrap();

        let cog = cogzilla_tiff::parse_cog(&tif).unwrap();
        let ifd = &cog.ifds[0];
        assert_eq!(ifd.sample_type, SampleType::Uint64);
        assert_eq!(ifd.samples_per_pixel, 1);
        assert!(ifd.extra_samples.is_empty());
        let (off0, len0) = ifd.tile_byte_range(0, 0, 0).unwrap();
        let s0 = off0 as usize;
        let band0: Vec<u64> = tif[s0..s0 + len0 as usize]
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            band0,
            vec![0, 9_007_199_254_740_993, 9_007_199_254_740_995, u64::MAX]
        );
        if return_mask {
            let mask_ifd = ifd.mask_ifd.as_ref().expect("Uint64 internal mask IFD");
            let moff = mask_ifd.tile_offsets[0] as usize;
            let mlen = mask_ifd.tile_byte_counts[0] as usize;
            let mask =
                cogzilla_codec::decode_mask_tile_rows(&tif[moff..moff + mlen], &mask_ifd.layout, 2)
                    .unwrap();
            assert_eq!(mask, vec![0, 255, 255, 255]);
        } else {
            assert!(ifd.mask_ifd.is_none());
        }
    }
}

#[tokio::test]
async fn zarr_int64_nearest_preview_npy_and_tif_are_bit_exact() {
    let samples: [i64; 4] = [
        -9_007_199_254_740_992,
        -9_007_199_254_740_993,
        -9_007_199_254_740_995,
        i64::MAX,
    ];
    let raw: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    let store = build_2x2_v3_store("int64", "-9007199254740992", raw);

    let hier = ZarrHierarchy::open(&store).await.unwrap();
    let group = hier.group(None).unwrap();
    let sel_var = select_variable(&hier, None, Some("data")).unwrap();
    let geo = resolve_geo(&store, &group, sel_var.meta).await.unwrap();
    let dst_crs = CrsModel::from_epsg(4326).unwrap();
    let dst_bounds = [0.0, 0.0, 2.0, 2.0];
    let caches = ZarrCaches::new();
    let selection = ZarrBandSelection::Single(vec![]);
    let spec = ZarrRenderSpec::default();
    let opts = ZarrRenderOpts {
        resample: ResampleMode::Nearest,
        return_mask: true,
        ..ZarrRenderOpts::default()
    };

    let caps = ZarrCaps::from_env();
    let test_rev = crate::zarr::ZarrSourceRevision::Virtual;
    let ctx = ZarrExecCtx::new(
        ZarrVarCtx::new(&store, &caches, &sel_var),
        None,
        None,
        "mem://i64",
        &test_rev,
    );
    let target = |fmt| ZarrCoordsTarget {
        geo: &geo,
        selection: &selection,
        dst_crs: &dst_crs,
        dst_bounds,
        dst_epsg: 4326,
        out_w: 2,
        out_h: 2,
        poly_mask: None,
        opts: &opts,
        spec: &spec,
        fmt,
    };

    // 1. NPY output
    let (npy, _) = render_zarr_coords_with_ctx(ctx, &target(OutputFormat::Npy), &caps)
        .await
        .unwrap();

    let (hdr, body) = parse_npy_header_and_body(&npy);
    assert!(hdr.contains("'descr': '<i8'"), "unexpected header: {hdr}");
    assert!(hdr.contains("(2, 2, 2)"), "unexpected shape: {hdr}");
    let words: Vec<i64> = body
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        &words[..4],
        &[0, -9_007_199_254_740_993, -9_007_199_254_740_995, i64::MAX]
    );
    assert_eq!(&words[4..8], &[i64::MIN, i64::MAX, i64::MAX, i64::MAX]);

    // 2. GeoTIFF output
    let (tif, _) = render_zarr_coords_with_ctx(ctx, &target(OutputFormat::RawF32), &caps)
        .await
        .unwrap();

    let cog = cogzilla_tiff::parse_cog(&tif).unwrap();
    let ifd = &cog.ifds[0];
    assert_eq!(ifd.sample_type, SampleType::Int64);
    assert_eq!(ifd.samples_per_pixel, 1);
    assert!(ifd.extra_samples.is_empty());
    let (off0, len0) = ifd.tile_byte_range(0, 0, 0).unwrap();
    let s0 = off0 as usize;
    let band0: Vec<i64> = tif[s0..s0 + len0 as usize]
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        band0,
        vec![0, -9_007_199_254_740_993, -9_007_199_254_740_995, i64::MAX]
    );
    let mask_ifd = ifd.mask_ifd.as_ref().expect("Int64 internal mask IFD");
    let moff = mask_ifd.tile_offsets[0] as usize;
    let mlen = mask_ifd.tile_byte_counts[0] as usize;
    let mask = cogzilla_codec::decode_mask_tile_rows(&tif[moff..moff + mlen], &mask_ifd.layout, 2)
        .unwrap();
    assert_eq!(mask, vec![0, 255, 255, 255]);
}

#[test]
fn zarr_exact_int64_dtype_guards_non_nearest_and_styled_requests() {
    let meta = ArrayMeta::from_v3(
        br#"{
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 2],
                "data_type": "int64",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": 0,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "attributes": {"scale_factor": 2.0, "add_offset": 1.0}
            }"#,
    )
    .unwrap();
    let sel = ZarrBandSelection::Single(vec![]);
    let spec = ZarrRenderSpec::default();

    let nearest = ZarrRenderOpts {
        resample: ResampleMode::Nearest,
        ..ZarrRenderOpts::default()
    };
    assert_eq!(
        zarr_exact_int64_dtype(&meta, &nearest, &spec, &sel),
        Some(SampleType::Int64)
    );

    let bilinear = ZarrRenderOpts {
        resample: ResampleMode::Bilinear,
        ..ZarrRenderOpts::default()
    };
    assert_eq!(zarr_exact_int64_dtype(&meta, &bilinear, &spec, &sel), None);

    let unscaled = ZarrRenderOpts {
        resample: ResampleMode::Nearest,
        unscale: true,
        ..ZarrRenderOpts::default()
    };
    assert_eq!(zarr_exact_int64_dtype(&meta, &unscaled, &spec, &sel), None);

    let styled = ZarrRenderOpts {
        resample: ResampleMode::Nearest,
        rescale: Some((0.0, 100.0)),
        ..ZarrRenderOpts::default()
    };
    assert_eq!(zarr_exact_int64_dtype(&meta, &styled, &spec, &sel), None);
}

#[test]
fn zarr_gpu_source_key_preserves_temporal_pinned_params_and_freshness_guard() {
    use cogzilla_raster::TemporalOp;
    use cogzilla_zarr::{TemporalParams, TemporalSlice};

    let slices = vec![
        TemporalSlice {
            slice_idx: 0,
            t_val: 0.0,
            duration_days: 1.0,
            is_last: false,
        },
        TemporalSlice {
            slice_idx: 1,
            t_val: 1.0,
            duration_days: 1.0,
            is_last: true,
        },
    ];
    let plan_a = TemporalPlan {
        op: TemporalOp::Mean,
        params: TemporalParams::default(),
        time_axis: 0,
        pinned: vec![(1, 0)],
        slices: slices.clone(),
    };
    let plan_b = TemporalPlan {
        pinned: vec![(1, 2)],
        ..plan_a.clone()
    };
    let sel_a = ZarrBandSelection::Temporal(plan_a);
    let sel_b = ZarrBandSelection::Temporal(plan_b);

    let key_a = build_gpu_source_key(
        "s3://bucket/cube.zarr",
        "icechunk:snap-001|cfg-v1",
        "temp",
        &sel_a,
        true,
        false,
        None,
    );
    let key_b = build_gpu_source_key(
        "s3://bucket/cube.zarr",
        "icechunk:snap-001|cfg-v1",
        "temp",
        &sel_b,
        true,
        false,
        None,
    );
    assert_eq!(key_a.pinned_slices, &[(1, 0)]);
    assert_eq!(key_b.pinned_slices, &[(1, 2)]);
    assert_eq!(key_a.temporal_axis, Some(0));
    assert_eq!(key_a.temporal_op, Some(TemporalOp::Mean));
    assert_eq!(key_a.temporal_params, Some(TemporalParams::default()));
    assert!(key_a.unscale);

    let blocks: Vec<Option<&cogzilla_codec::DecodedBand>> = vec![None];
    let src = BandSource::new(16, 16, 16, 16, 0, 0, 1, 1, &blocks);

    // Mutable Zarr stores lacking immutable snapshot / chunk-level freshness evidence
    // must return None so GPU renders bypass the persistent slab cache.
    use crate::zarr::cache::{DataGeneration, RootObject, ZarrRootRevision, ZarrSourceRevision};
    use std::sync::Arc;
    let non_immutable_revs = [
        ZarrSourceRevision::Virtual,
        ZarrSourceRevision::Root(ZarrRootRevision::Local {
            validator: Arc::from("fs:none"),
        }),
        ZarrSourceRevision::Root(ZarrRootRevision::Local {
            validator: Arc::from("fs:zarr.json:100:1"),
        }),
        ZarrSourceRevision::Mutable {
            root: ZarrRootRevision::Remote {
                object: RootObject::ZarrJson,
                validator: Arc::from("e:\"abc\""),
            },
            data_generation: DataGeneration(1),
        },
        ZarrSourceRevision::Icechunk {
            snapshot_id: Arc::from(""),
            config_digest: None,
        },
        ZarrSourceRevision::Icechunk {
            snapshot_id: Arc::from(""),
            config_digest: Some(Arc::from("cfg-v1")),
        },
    ];
    for mutable_rev in &non_immutable_revs {
        assert!(
            make_zarr_slab_key(
                "file:///tmp/mutable.zarr",
                mutable_rev,
                "temp",
                &sel_a,
                false,
                false,
                None,
                &src,
            )
            .is_none(),
            "mutable revision {mutable_rev:?} must not produce a SlabKey"
        );
        assert!(
            make_zarr_multiband_key(
                "file:///tmp/mutable.zarr",
                mutable_rev,
                "temp",
                &sel_a,
                false,
                false,
                None,
                &src,
            )
            .is_none(),
            "mutable revision {mutable_rev:?} must not produce a MultiBandSlabKey"
        );
    }

    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    {
        let imm = ZarrSourceRevision::Icechunk {
            snapshot_id: Arc::from("snap-001"),
            config_digest: Some(Arc::from("cfg-v1")),
        };
        let imm_other_snap = ZarrSourceRevision::Icechunk {
            snapshot_id: Arc::from("snap-002"),
            config_digest: Some(Arc::from("cfg-v1")),
        };
        let imm_other_cfg = ZarrSourceRevision::Icechunk {
            snapshot_id: Arc::from("snap-001"),
            config_digest: Some(Arc::from("cfg-v2")),
        };
        let k_a = make_zarr_slab_key(
            "s3://bucket/cube.zarr",
            &imm,
            "temp",
            &sel_a,
            true,
            false,
            None,
            &src,
        )
        .expect("immutable snapshot produces SlabKey");
        let k_other_snap = make_zarr_slab_key(
            "s3://bucket/cube.zarr",
            &imm_other_snap,
            "temp",
            &sel_a,
            true,
            false,
            None,
            &src,
        )
        .expect("immutable snapshot produces SlabKey");
        let k_other_cfg = make_zarr_slab_key(
            "s3://bucket/cube.zarr",
            &imm_other_cfg,
            "temp",
            &sel_a,
            true,
            false,
            None,
            &src,
        )
        .expect("immutable snapshot produces SlabKey");
        assert_ne!(
            k_a, k_other_snap,
            "different snapshots must produce distinct SlabKeys"
        );
        assert_ne!(
            k_a, k_other_cfg,
            "different Icechunk configs must produce distinct SlabKeys"
        );
        let k_b = make_zarr_slab_key(
            "s3://bucket/cube.zarr",
            &imm,
            "temp",
            &sel_b,
            true,
            false,
            None,
            &src,
        )
        .expect("immutable snapshot produces SlabKey");
        assert_ne!(
            k_a, k_b,
            "temporal reductions with different plan.pinned must have distinct GPU SlabKeys"
        );

        let mb_a = make_zarr_multiband_key(
            "s3://bucket/cube.zarr",
            &imm,
            "temp",
            &sel_a,
            true,
            false,
            None,
            &src,
        )
        .expect("immutable snapshot produces MultiBandSlabKey");
        let mb_other_cfg = make_zarr_multiband_key(
            "s3://bucket/cube.zarr",
            &imm_other_cfg,
            "temp",
            &sel_a,
            true,
            false,
            None,
            &src,
        )
        .expect("immutable snapshot produces MultiBandSlabKey");
        assert_ne!(
            mb_a, mb_other_cfg,
            "different Icechunk configs must produce distinct MultiBandSlabKeys"
        );
        let mb_b = make_zarr_multiband_key(
            "s3://bucket/cube.zarr",
            &imm,
            "temp",
            &sel_b,
            true,
            false,
            None,
            &src,
        )
        .expect("immutable snapshot produces MultiBandSlabKey");
        assert_ne!(
            mb_a, mb_b,
            "temporal reductions with different plan.pinned must have distinct MultiBandSlabKeys"
        );

        // Different unscale / time_axis / reduction params also produce distinct keys.
        let k_no_unscale = make_zarr_slab_key(
            "s3://bucket/cube.zarr",
            &imm,
            "temp",
            &sel_a,
            false,
            false,
            None,
            &src,
        )
        .unwrap();
        assert_ne!(k_a, k_no_unscale);

        let sel_axis1 = ZarrBandSelection::Temporal(TemporalPlan {
            op: TemporalOp::Mean,
            params: TemporalParams::default(),
            time_axis: 1,
            pinned: vec![(1, 0)],
            slices: slices.clone(),
        });
        let k_axis1 = make_zarr_slab_key(
            "s3://bucket/cube.zarr",
            &imm,
            "temp",
            &sel_axis1,
            true,
            false,
            None,
            &src,
        )
        .unwrap();
        assert_ne!(k_a, k_axis1);

        let sel_thresh = ZarrBandSelection::Temporal(TemporalPlan {
            op: TemporalOp::Mean,
            params: TemporalParams {
                threshold: Some(25.0),
                ..TemporalParams::default()
            },
            time_axis: 0,
            pinned: vec![(1, 0)],
            slices,
        });
        let k_thresh = make_zarr_slab_key(
            "s3://bucket/cube.zarr",
            &imm,
            "temp",
            &sel_thresh,
            true,
            false,
            None,
            &src,
        )
        .unwrap();
        assert_ne!(k_a, k_thresh);
    }
}

#[test]
fn try_build_zarr_render_plan_handles_formats_epsg_and_complex_flag() {
    let opts = ZarrRenderOpts::default();
    let spec = ZarrRenderSpec::default();

    assert!(try_build_zarr_render_plan(&opts, &spec, false, OutputFormat::Npy, 3857).is_none());
    assert!(try_build_zarr_render_plan(&opts, &spec, false, OutputFormat::Png, 32610).is_none());

    let single = try_build_zarr_render_plan(&opts, &spec, false, OutputFormat::Png, 3857).unwrap();
    assert!(matches!(
        single.style,
        crate::plan::RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            ..
        }
    ));

    let complex = try_build_zarr_render_plan(&opts, &spec, true, OutputFormat::Png, 4326).unwrap();
    assert!(matches!(
        complex.style,
        crate::plan::RenderStyle::Complex {
            mode: ComplexMode::Amplitude,
            ..
        }
    ));

    // When both a point-wise expression and complex_mode are set, RenderStyle::ExprVm cannot
    // apply complex_mode, so try_build_zarr_render_plan returns None to fall back to render_rect.
    let opts_cm = ZarrRenderOpts {
        complex_mode: Some(ComplexMode::Imag),
        ..ZarrRenderOpts::default()
    };
    let spec_expr = ZarrRenderSpec {
        expr: Some(ExprProgram::compile("b1 * 2").unwrap()),
        ..ZarrRenderSpec::default()
    };
    assert!(
        try_build_zarr_render_plan(&opts_cm, &spec_expr, true, OutputFormat::Png, 3857).is_none()
    );

    // Spatial expressions (e.g. focal_mean) must NOT fall back to per-pixel render_rect
    // where spatial ops evaluate to all-NaN.
    let spec_spatial = ZarrRenderSpec {
        expr: Some(ExprProgram::compile("focal_mean(b1, 3)").unwrap()),
        ..ZarrRenderSpec::default()
    };
    assert!(
        try_build_zarr_render_plan(&opts_cm, &spec_spatial, true, OutputFormat::Png, 3857)
            .is_some()
    );
}

#[tokio::test]
async fn zarr_unscale_masks_packed_zero_before_scaling() {
    let store = cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
        .array_meta(
            "data",
            &[2, 2],
            &[2, 2],
            "uint8",
            &["y", "x"],
            serde_json::json!(0),
            serde_json::json!({"_FillValue":0,"scale_factor":2.0,"add_offset":-4.0}),
        )
        .chunk("data", &[0, 0], vec![2, 0, 4, 5])
        .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
        .build_memory();
    let hier = ZarrHierarchy::open(&store).await.unwrap();
    let group = hier.group(None).unwrap();
    let sel_var = select_variable(&hier, None, Some("data")).unwrap();
    let geo = resolve_geo(&store, &group, sel_var.meta).await.unwrap();
    let dst_crs = CrsModel::from_epsg(4326).unwrap();
    let dst_bounds = [0.0, 0.0, 2.0, 2.0];
    let caches = ZarrCaches::new();
    let selection = ZarrBandSelection::Single(vec![]);
    let spec = ZarrRenderSpec::default();
    let opts = ZarrRenderOpts {
        resample: ResampleMode::Nearest,
        return_mask: false,
        unscale: true,
        ..ZarrRenderOpts::default()
    };

    let caps = ZarrCaps::from_env();
    let test_rev = crate::zarr::ZarrSourceRevision::Virtual;
    let ctx = ZarrExecCtx::new(
        ZarrVarCtx::new(&store, &caches, &sel_var),
        None,
        None,
        "mem://packed",
        &test_rev,
    );
    let target = |fmt| ZarrCoordsTarget {
        geo: &geo,
        selection: &selection,
        dst_crs: &dst_crs,
        dst_bounds,
        dst_epsg: 4326,
        out_w: 2,
        out_h: 2,
        poly_mask: None,
        opts: &opts,
        spec: &spec,
        fmt,
    };

    let (npy, _) = render_zarr_coords_with_ctx(ctx, &target(OutputFormat::Npy), &caps)
        .await
        .unwrap();

    let (hdr, body) = parse_npy_header_and_body(&npy);
    assert!(hdr.contains("<f8"));
    let values: Vec<_> = body
        .as_chunks::<8>()
        .0
        .iter()
        .map(|v| f64::from_le_bytes(*v))
        .collect();
    assert_eq!(values[0], 0.);
    assert!(values[1].is_nan());
    assert_eq!(&values[2..], &[4., 6.]);
    let (tif, _) = render_zarr_coords_with_ctx(ctx, &target(OutputFormat::RawF32), &caps)
        .await
        .unwrap();
    let cog = cogzilla_tiff::parse_cog(&tif).unwrap();
    assert!(cog.nodata_f64.is_none_or(f64::is_nan));
    let (offset, len) = cog.ifds[0].tile_byte_range(0, 0, 0).unwrap();
    assert_eq!(&tif[offset as usize..offset as usize + len as usize], body);
}

#[tokio::test]
async fn zarr_unscale_without_cf_transform_preserves_uint32_nodata() {
    let samples = [0, u32::MAX, 42, u32::MAX - 1];
    let raw: Vec<_> = samples.into_iter().flat_map(u32::to_le_bytes).collect();
    let store = build_2x2_v3_store("uint32", &u32::MAX.to_string(), raw.clone());
    let hier = ZarrHierarchy::open(&store).await.unwrap();
    let group = hier.group(None).unwrap();
    let sel_var = select_variable(&hier, None, Some("data")).unwrap();
    let geo = resolve_geo(&store, &group, sel_var.meta).await.unwrap();
    let dst_crs = CrsModel::from_epsg(4326).unwrap();
    let dst_bounds = [0.0, 0.0, 2.0, 2.0];
    let caches = ZarrCaches::new();
    let selection = ZarrBandSelection::Single(vec![]);
    let spec = ZarrRenderSpec::default();
    let opts = ZarrRenderOpts {
        resample: ResampleMode::Nearest,
        return_mask: false,
        unscale: true,
        ..ZarrRenderOpts::default()
    };

    let caps = ZarrCaps::from_env();
    let test_rev = crate::zarr::ZarrSourceRevision::Virtual;
    let ctx = ZarrExecCtx::new(
        ZarrVarCtx::new(&store, &caches, &sel_var),
        None,
        None,
        "mem://uint32",
        &test_rev,
    );
    let target = |fmt| ZarrCoordsTarget {
        geo: &geo,
        selection: &selection,
        dst_crs: &dst_crs,
        dst_bounds,
        dst_epsg: 4326,
        out_w: 2,
        out_h: 2,
        poly_mask: None,
        opts: &opts,
        spec: &spec,
        fmt,
    };

    let (tif, _) = render_zarr_coords_with_ctx(ctx, &target(OutputFormat::RawF32), &caps)
        .await
        .unwrap();
    let cog = cogzilla_tiff::parse_cog(&tif).unwrap();
    let ifd = &cog.ifds[0];
    assert_eq!(ifd.sample_type, SampleType::Uint32);
    assert!(ifd.mask_ifd.is_none());
    assert_eq!(cog.nodata_f64, Some(f64::from(u32::MAX)));
    let (offset, len) = ifd.tile_byte_range(0, 0, 0).unwrap();
    assert_eq!(&tif[offset as usize..offset as usize + len as usize], raw);
}

#[tokio::test]
async fn zarr_wide_u32_and_i32_cast_preserves_exact_values_without_f32_rounding_3392() {
    // Regression for #3392: casting -2 and -257 to uint32 (and 2^24+1 to int32) must not
    // round through intermediate f32 (which turned -2 -> 4_294_967_295 and -257 -> 4_294_967_040).
    let samples: [f64; 4] = [-1.0, -2.0, -257.0, 16_777_217.0];
    let raw: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    let store = build_2x2_v3_store("float64", "\"NaN\"", raw);

    let hier = ZarrHierarchy::open(&store).await.unwrap();
    let group = hier.group(None).unwrap();
    let sel_var = select_variable(&hier, None, Some("data")).unwrap();
    let geo = resolve_geo(&store, &group, sel_var.meta).await.unwrap();
    let dst_crs = CrsModel::from_epsg(4326).unwrap();
    let dst_bounds = [0.0, 0.0, 2.0, 2.0];
    let caches = ZarrCaches::new();
    let selection = ZarrBandSelection::Single(vec![]);
    let caps = ZarrCaps::from_env();
    let test_rev = crate::zarr::ZarrSourceRevision::Virtual;
    let ctx = ZarrExecCtx::new(
        ZarrVarCtx::new(&store, &caches, &sel_var),
        None,
        None,
        "mem://wide-cast",
        &test_rev,
    );

    for return_mask in [false, true] {
        let opts = ZarrRenderOpts {
            resample: ResampleMode::Nearest,
            return_mask,
            ..ZarrRenderOpts::default()
        };
        let u32_spec = ZarrRenderSpec {
            alg: Some(ZarrAlg::Cast {
                target: SampleType::Uint32,
            }),
            ..ZarrRenderSpec::default()
        };
        let make_target = |fmt| ZarrCoordsTarget {
            geo: &geo,
            selection: &selection,
            dst_crs: &dst_crs,
            dst_bounds,
            dst_epsg: 4326,
            out_w: 2,
            out_h: 2,
            poly_mask: None,
            opts: &opts,
            spec: &u32_spec,
            fmt,
        };

        let (npy, _) = render_zarr_coords_with_ctx(ctx, &make_target(OutputFormat::Npy), &caps)
            .await
            .unwrap();
        let (hdr, body) = parse_npy_header_and_body(&npy);
        assert!(hdr.contains("'<u4'"), "expected '<u4', got {hdr}");
        let words: Vec<u32> = body
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            &words[..4],
            &[4_294_967_295, 4_294_967_294, 4_294_967_039, 16_777_217],
            "return_mask={return_mask}"
        );

        let (tif, _) = render_zarr_coords_with_ctx(ctx, &make_target(OutputFormat::RawF32), &caps)
            .await
            .unwrap();
        let cog = cogzilla_tiff::parse_cog(&tif).unwrap();
        assert_eq!(cog.ifds[0].sample_type, SampleType::Uint32);
        let (off, len) = cog.ifds[0].tile_byte_range(0, 0, 0).unwrap();
        let tif_words: Vec<u32> = tif[off as usize..off as usize + len as usize]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            tif_words,
            vec![4_294_967_295, 4_294_967_294, 4_294_967_039, 16_777_217]
        );

        // Also verify direct f32 plane encoding via encode_zarr_plane_with_halo_typed.
        let f32_npy = encode_zarr_plane_with_halo_typed(
            &[-1.0_f32, -2.0, -257.0, f32::NAN],
            2,
            2,
            0,
            dst_bounds,
            4326,
            &opts,
            &u32_spec,
            OutputFormat::Npy,
            SampleType::Float32,
            false,
        )
        .unwrap();
        let (f32_hdr, f32_body) = parse_npy_header_and_body(&f32_npy);
        assert!(f32_hdr.contains("'<u4'"), "expected '<u4', got {f32_hdr}");
        let f32_words: Vec<u32> = f32_body
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            &f32_words[..3],
            &[4_294_967_295, 4_294_967_294, 4_294_967_039]
        );
        if return_mask {
            assert_eq!(&f32_words[4..8], &[u32::MAX, u32::MAX, u32::MAX, 0]);
        }

        // Int32 preserves exact 2^24+1 without rounding.
        let i32_spec = ZarrRenderSpec {
            alg: Some(ZarrAlg::Cast {
                target: SampleType::Int32,
            }),
            ..ZarrRenderSpec::default()
        };
        let i32_target = ZarrCoordsTarget {
            spec: &i32_spec,
            ..make_target(OutputFormat::Npy)
        };
        let (i32_npy, _) = render_zarr_coords_with_ctx(ctx, &i32_target, &caps)
            .await
            .unwrap();
        let (i32_hdr, i32_body) = parse_npy_header_and_body(&i32_npy);
        assert!(i32_hdr.contains("'<i4'"), "expected '<i4', got {i32_hdr}");
        let i32_words: Vec<i32> = i32_body
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(&i32_words[..4], &[-1, -2, -257, 16_777_217]);
    }
}

#[tokio::test]
async fn zarr_derived_wide_expr_clears_source_nodata_tag_so_valid_zero_survives_3393() {
    // Regression for #3393: Float64 [7, 0, 9, 0] with source nodata 0 and expression `b1 - 7`
    // produces valid derived 0 at pixel 0 and missing NaN at pixel 1. The unmasked GeoTIFF
    // must NOT inherit source nodata 0 (which would invalidate pixel 0).
    let samples: [f64; 4] = [7.0, 0.0, 9.0, 0.0];
    let raw: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    let store = build_2x2_v3_store("float64", "0", raw);

    let hier = ZarrHierarchy::open(&store).await.unwrap();
    let group = hier.group(None).unwrap();
    let sel_var = select_variable(&hier, None, Some("data")).unwrap();
    let geo = resolve_geo(&store, &group, sel_var.meta).await.unwrap();
    let dst_crs = CrsModel::from_epsg(4326).unwrap();
    let dst_bounds = [0.0, 0.0, 2.0, 2.0];
    let caches = ZarrCaches::new();
    let selection = ZarrBandSelection::Single(vec![]);
    let caps = ZarrCaps::from_env();
    let test_rev = crate::zarr::ZarrSourceRevision::Virtual;
    let ctx = ZarrExecCtx::new(
        ZarrVarCtx::new(&store, &caches, &sel_var),
        None,
        None,
        "mem://derived-nodata",
        &test_rev,
    );

    let expr_spec = ZarrRenderSpec {
        expr: Some(crate::shims::ExprProgram::compile("b1 - 7").unwrap()),
        ..ZarrRenderSpec::default()
    };
    for return_mask in [false, true] {
        let opts = ZarrRenderOpts {
            resample: ResampleMode::Nearest,
            return_mask,
            ..ZarrRenderOpts::default()
        };
        let target = ZarrCoordsTarget {
            geo: &geo,
            selection: &selection,
            dst_crs: &dst_crs,
            dst_bounds,
            dst_epsg: 4326,
            out_w: 2,
            out_h: 2,
            poly_mask: None,
            opts: &opts,
            spec: &expr_spec,
            fmt: OutputFormat::RawF32,
        };
        let (tif, _) = render_zarr_coords_with_ctx(ctx, &target, &caps)
            .await
            .unwrap();
        let cog = cogzilla_tiff::parse_cog(&tif).unwrap();
        assert_eq!(cog.ifds[0].sample_type, SampleType::Float64);
        assert!(
            cog.nodata.is_none() && cog.nodata_f64.is_none(),
            "derived expression must not inherit source nodata 0 (return_mask={return_mask})"
        );
        let (off, len) = cog.ifds[0].tile_byte_range(0, 0, 0).unwrap();
        let vals: Vec<f64> = tif[off as usize..off as usize + len as usize]
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals[0], 0.0);
        assert!(vals[1].is_nan());
        assert_eq!(vals[2], 2.0);
        assert!(vals[3].is_nan());
    }

    // Control: direct non-derived read still preserves source nodata 0 on unmasked GeoTIFF.
    let direct_opts = ZarrRenderOpts {
        resample: ResampleMode::Nearest,
        return_mask: false,
        ..ZarrRenderOpts::default()
    };
    let direct_spec = ZarrRenderSpec::default();
    let (direct_tif, _) = render_zarr_coords_with_ctx(
        ctx,
        &ZarrCoordsTarget {
            geo: &geo,
            selection: &selection,
            dst_crs: &dst_crs,
            dst_bounds,
            dst_epsg: 4326,
            out_w: 2,
            out_h: 2,
            poly_mask: None,
            opts: &direct_opts,
            spec: &direct_spec,
            fmt: OutputFormat::RawF32,
        },
        &caps,
    )
    .await
    .unwrap();
    let direct_cog = cogzilla_tiff::parse_cog(&direct_tif).unwrap();
    assert_eq!(direct_cog.nodata_f64, Some(0.0));
}
