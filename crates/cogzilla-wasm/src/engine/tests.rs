use super::*;
use crate::build_render_plan;

#[cfg(feature = "zarr")]
#[test]
fn parses_iso8601_and_rfc3339_timestamps_accurately() {
    let utc = parse_iso8601_timestamp("2026-01-01T00:00:00Z").unwrap();
    let plus5 = parse_iso8601_timestamp("2026-01-01T05:00:00+05:00").unwrap();
    let minus5 = parse_iso8601_timestamp("2025-12-31T19:00:00-05:00").unwrap();
    let compact_tz = parse_iso8601_timestamp("2026-01-01T05:00:00+0500").unwrap();
    assert_eq!(utc.nanos_utc, plus5.nanos_utc);
    assert_eq!(utc.nanos_utc, minus5.nanos_utc);
    assert_eq!(utc.nanos_utc, compact_tz.nanos_utc);
    assert!(utc.has_tz);

    let frac_hi = parse_iso8601_timestamp("2026-01-01T00:00:00.5Z").unwrap();
    let frac_lo = parse_iso8601_timestamp("2026-01-01T00:00:00.25Z").unwrap();
    assert!(frac_hi.nanos_utc > frac_lo.nanos_utc);

    let date_only = parse_iso8601_timestamp("2024-02-29").unwrap();
    let space_sep = parse_iso8601_timestamp("2024-02-29 00:00:00").unwrap();
    assert_eq!(date_only.nanos_utc, space_sep.nanos_utc);
    assert!(!date_only.has_tz);

    assert!(parse_iso8601_timestamp("2026-02-29T00:00:00Z").is_err());
    assert!(parse_iso8601_timestamp("2026-13-01").is_err());
    assert!(parse_iso8601_timestamp("not-a-timestamp").is_err());
    assert!(parse_iso8601_timestamp("2026-01-01T00:00:00Zextra").is_err());
}

#[cfg(feature = "zarr")]
#[test]
fn latest_numeric_handles_ascending_descending_and_rejects_ambiguous() {
    assert_eq!(
        resolve_latest_numeric_index("init_time", &[1000.0, 2000.0, 3000.0]).unwrap(),
        2
    );
    assert_eq!(
        resolve_latest_numeric_index("init_time", &[3000.0, 2000.0, 1000.0]).unwrap(),
        0
    );
    assert_eq!(
        resolve_latest_numeric_index("init_time", &[42.0]).unwrap(),
        0
    );

    assert_eq!(
        resolve_latest_numeric_index("init_time", &[])
            .unwrap_err()
            .code,
        WasmError::BAD_REQUEST
    );
    assert_eq!(
        resolve_latest_numeric_index("init_time", &[1000.0, 3000.0, 2000.0])
            .unwrap_err()
            .code,
        WasmError::BAD_REQUEST
    );
    assert_eq!(
        resolve_latest_numeric_index("init_time", &[1000.0, 2000.0, 2000.0])
            .unwrap_err()
            .code,
        WasmError::BAD_REQUEST
    );
    assert_eq!(
        resolve_latest_numeric_index("init_time", &[1000.0, f64::NAN])
            .unwrap_err()
            .code,
        WasmError::BAD_REQUEST
    );
}

#[cfg(feature = "zarr")]
#[test]
fn latest_string_handles_ascending_descending_tz_and_rejects_ambiguous() {
    let asc = vec![
        "2026-01-01T00:00:00Z".to_string(),
        "2026-01-02T00:00:00Z".to_string(),
        "2026-01-03T00:00:00Z".to_string(),
    ];
    assert_eq!(resolve_latest_string_index("init_time", &asc).unwrap(), 2);

    let desc: Vec<String> = asc.iter().rev().cloned().collect();
    assert_eq!(resolve_latest_string_index("init_time", &desc).unwrap(), 0);

    // Chronological order disagrees with lexicographic string order due to timezone offset.
    let tz_asc = vec![
        "2026-01-01T05:00:00+05:00".to_string(),
        "2026-01-01T01:00:00Z".to_string(),
    ];
    assert_eq!(
        resolve_latest_string_index("init_time", &tz_asc).unwrap(),
        1
    );
    let tz_desc: Vec<String> = tz_asc.iter().rev().cloned().collect();
    assert_eq!(
        resolve_latest_string_index("init_time", &tz_desc).unwrap(),
        0
    );

    // Reject non-monotonic, duplicate instant, mixed tz/naive, and unsupported strings.
    let non_mono = vec![
        "2026-01-01T00:00:00Z".to_string(),
        "2026-01-03T00:00:00Z".to_string(),
        "2026-01-02T00:00:00Z".to_string(),
    ];
    assert_eq!(
        resolve_latest_string_index("init_time", &non_mono)
            .unwrap_err()
            .code,
        WasmError::BAD_REQUEST
    );

    let dup_instant = vec![
        "2026-01-01T00:00:00Z".to_string(),
        "2026-01-01T02:00:00+02:00".to_string(),
    ];
    assert_eq!(
        resolve_latest_string_index("init_time", &dup_instant)
            .unwrap_err()
            .code,
        WasmError::BAD_REQUEST
    );

    let mixed_tz = vec![
        "2026-01-01T00:00:00Z".to_string(),
        "2026-01-02T00:00:00".to_string(),
    ];
    assert_eq!(
        resolve_latest_string_index("init_time", &mixed_tz)
            .unwrap_err()
            .code,
        WasmError::BAD_REQUEST
    );

    let non_iso = vec!["run_a".to_string(), "run_b".to_string()];
    assert_eq!(
        resolve_latest_string_index("init_time", &non_iso)
            .unwrap_err()
            .code,
        WasmError::BAD_REQUEST
    );
}

#[test]
fn compiled_handle_wraparound_skips_zero_and_live_entries() {
    let next = AtomicU32::new(u32::MAX);
    let mut table = FxHashMap::default();
    table.insert(1, "live");
    assert_eq!(insert_option(&next, &mut table, "last").unwrap(), u32::MAX);
    assert_eq!(insert_option(&next, &mut table, "wrapped").unwrap(), 2);
    assert_eq!(table[&1], "live");
    assert_eq!(table[&2], "wrapped");
    assert!(!table.contains_key(&0));
}

#[test]
fn compiled_handle_ids_never_reuse_across_clear_caches_or_new_engine() {
    let engine = WasmEngine::default();
    let h1 = engine
        .compile_render_options(RenderOptions::default())
        .unwrap();
    assert_ne!(h1, 0);
    #[cfg(feature = "zarr")]
    {
        let z1 = engine
            .compile_zarr_options(ZarrRenderOptions::default())
            .unwrap();
        assert_ne!(z1, 0);
        assert_ne!(h1, z1);
    }

    engine.clear_caches();
    let h2 = engine
        .compile_render_options(RenderOptions::default())
        .unwrap();
    assert_ne!(h2, h1, "handle ID must not collide after clear_caches()");

    // Replacing the whole engine (as `browser_bindings::clear_caches()` does) must also
    // never re-issue prior handle IDs.
    let fresh_engine = WasmEngine::default();
    let h3 = fresh_engine
        .compile_render_options(RenderOptions::default())
        .unwrap();
    assert_ne!(h3, h1);
    assert_ne!(h3, h2);
}

#[test]
fn block_cache_budget_normalizes_and_configures_engine() {
    assert_eq!(
        normalize_block_cache_bytes(0),
        DEFAULT_WASM_BLOCK_CACHE_BYTES
    );
    assert_eq!(normalize_block_cache_bytes(64), MIN_WASM_BLOCK_CACHE_BYTES);
    assert_eq!(
        normalize_block_cache_bytes(16 * 1024 * 1024),
        16 * 1024 * 1024
    );

    let e_default = WasmEngine::default();
    assert_eq!(
        e_default.block_cache_bytes(),
        DEFAULT_WASM_BLOCK_CACHE_BYTES
    );

    let e_split = WasmEngine::with_block_cache_bytes(WasmByteStore::new(), 16 * 1024 * 1024);
    assert_eq!(e_split.block_cache_bytes(), 16 * 1024 * 1024);
    // Redundant per-worker raw COG and raw Zarr caches are disabled on WASM32;
    // decoded caches receive the full per-worker budget without static partitioning cliffs.
    assert!(!e_split.ctx.raw_block_cache.is_enabled());
    #[cfg(feature = "zarr")]
    {
        e_split
            .ctx
            .zarr_caches
            .remote_chunks
            .put("raw/0".into(), bytes::Bytes::from_static(b"compressed"));
        assert!(
            e_split.ctx.zarr_caches.remote_chunks.get("raw/0").is_none(),
            "raw Zarr chunk cache must decline retention on WASM32"
        );
        e_split.ctx.zarr_caches.decoded_chunks.put(
            "dec/0".into(),
            Arc::new(cogzilla_tiler::zarr::ValidatedChunkEntry::unvalidated(
                vec![1u8; 1024],
            )),
        );
        assert!(
            e_split
                .ctx
                .zarr_caches
                .decoded_chunks
                .get("dec/0")
                .is_some(),
            "decoded Zarr chunk cache must retain entries within budget"
        );
        assert!(
            e_split.cache_stats().cached_blocks >= 1,
            "cache_stats().cached_blocks must reflect decoded Zarr chunks"
        );
    }
}

#[cfg(feature = "zarr")]
#[test]
fn resolve_latest_ord_index_preserves_64bit_integer_precision_above_2_pow_53() {
    let base_i64: i64 = 1_i64 << 53;
    assert_eq!(
        resolve_latest_ord_index("time", &[base_i64, base_i64 + 1]).unwrap(),
        1
    );
    assert_eq!(
        resolve_latest_ord_index("time", &[base_i64 + 1, base_i64]).unwrap(),
        0
    );
    assert_eq!(
        resolve_latest_ord_index("time", &[base_i64, base_i64])
            .unwrap_err()
            .code,
        WasmError::BAD_REQUEST
    );

    let base_u64: u64 = 1_u64 << 53;
    assert_eq!(
        resolve_latest_ord_index("time", &[base_u64, base_u64 + 1]).unwrap(),
        1
    );
    assert_eq!(
        resolve_latest_ord_index("time", &[base_u64 + 1, base_u64]).unwrap(),
        0
    );
}

#[test]
fn colorize_f32_plane_rgba_and_png_special_values_and_rescale_modes() {
    let plane = [
        f32::NAN,
        f32::NEG_INFINITY,
        -10.0,
        0.0,
        50.0,
        100.0,
        150.0,
        f32::INFINITY,
    ];
    let lut = ColormapName::Viridis.lut();
    let px = |idx: usize| {
        [
            lut.rgb_table()[idx][0],
            lut.rgb_table()[idx][1],
            lut.rgb_table()[idx][2],
            255,
        ]
    };

    // Standard rescale [0, 100]: non-finite (NaN, ±Inf) -> transparent; finite out-of-range clamps.
    let rgba = WasmEngine::colorize_f32_plane_rgba(&plane, 0.0, 100.0, Some("viridis"))
        .expect("viridis rgba");
    assert_eq!(rgba.len(), plane.len() * 4);
    assert_eq!(&rgba[0..4], &[0, 0, 0, 0], "NaN must be transparent");
    assert_eq!(&rgba[4..8], &[0, 0, 0, 0], "-inf must be transparent");
    assert_eq!(
        &rgba[8..12],
        &px(0),
        "finite < min must clamp to LUT index 0"
    );
    assert_eq!(&rgba[12..16], &px(0));
    assert_eq!(&rgba[20..24], &px(255));
    assert_eq!(
        &rgba[24..28],
        &px(255),
        "finite > max must clamp to LUT index 255"
    );
    assert_eq!(&rgba[28..32], &[0, 0, 0, 0], "+inf must be transparent");

    // Zero-width rescale [50, 50]: matches scalar_color / rio-tiler all-zero contract
    // (all finite values map to LUT index 0, non-finite stays transparent).
    let zero_w = WasmEngine::colorize_f32_plane_rgba(&plane, 50.0, 50.0, Some("viridis"))
        .expect("zero-width rescale");
    assert_eq!(&zero_w[0..4], &[0, 0, 0, 0]);
    assert_eq!(&zero_w[4..8], &[0, 0, 0, 0]);
    assert_eq!(&zero_w[8..12], &px(0));
    assert_eq!(&zero_w[12..16], &px(0));
    assert_eq!(&zero_w[16..20], &px(0));
    assert_eq!(&zero_w[20..24], &px(0));
    assert_eq!(&zero_w[24..28], &px(0));
    assert_eq!(&zero_w[28..32], &[0, 0, 0, 0]);

    // Inverted rescale [100, 0]: finite <= 0 -> 255, finite >= 100 -> 0, non-finite -> transparent.
    let inv = WasmEngine::colorize_f32_plane_rgba(&plane, 100.0, 0.0, Some("viridis"))
        .expect("inverted rescale");
    assert_eq!(&inv[0..4], &[0, 0, 0, 0]);
    assert_eq!(&inv[4..8], &[0, 0, 0, 0]);
    assert_eq!(&inv[8..12], &px(255));
    assert_eq!(&inv[12..16], &px(255));
    assert_eq!(&inv[20..24], &px(0));
    assert_eq!(&inv[24..28], &px(0));
    assert_eq!(&inv[28..32], &[0, 0, 0, 0]);

    // PNG encoding succeeds with valid PNG signature and rejects dimension mismatch / bad cmap.
    let png = WasmEngine::colorize_f32_plane_png(&plane, 4, 2, 0.0, 100.0, Some("viridis"))
        .expect("viridis png");
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert!(WasmEngine::colorize_f32_plane_png(&plane, 2, 2, 0.0, 100.0, None).is_err());
    assert!(WasmEngine::colorize_f32_plane_rgba(&plane, 0.0, 100.0, Some("nope")).is_err());
    assert!(
        WasmEngine::colorize_f32_plane_rgba(&[], 0.0, 100.0, None)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn set_block_cache_bytes_resizes_in_place_without_wiping_tables() {
    let engine = WasmEngine::new(WasmByteStore::new());
    let cog_opts = engine
        .compile_render_options(crate::RenderOptions {
            colormap_name: Some("viridis".to_string()),
            ..Default::default()
        })
        .expect("compile cog render options");
    #[cfg(feature = "zarr")]
    let zarr_opts = engine
        .compile_zarr_options(crate::ZarrRenderOptions {
            variable: "temp".to_string(),
            ..Default::default()
        })
        .expect("compile zarr render options");
    engine.register_local_cog("local://keep.tif".to_string(), Bytes::from_static(b"II*\0"));

    #[cfg(feature = "zarr")]
    {
        // Populate Zarr decoded chunk cache and shard index cache above the 1 MiB target.
        let big = Arc::new(cogzilla_tiler::zarr::ValidatedChunkEntry::unvalidated(
            vec![42u8; 768 * 1024],
        ));
        engine
            .ctx
            .zarr_caches
            .decoded_chunks
            .put(Arc::from("chunk-1"), Arc::clone(&big));
        engine
            .ctx
            .zarr_caches
            .decoded_chunks
            .put(Arc::from("chunk-2"), Arc::clone(&big));
        assert!(engine.ctx.zarr_caches.decoded_chunks.current_bytes() > 1024 * 1024);
    }

    let effective = engine.set_block_cache_bytes(1024 * 1024);
    assert_eq!(effective, 1024 * 1024);
    assert_eq!(engine.block_cache_bytes(), 1024 * 1024);
    #[cfg(feature = "zarr")]
    assert!(
        engine.ctx.zarr_caches.decoded_chunks.current_bytes() <= 1024 * 1024,
        "decoded_chunks should shrink to new budget"
    );

    // Both compiled handles and registered local:// source must remain intact.
    engine.with_tables(|t| {
        assert!(t.compiled_render_opts.contains_key(&cog_opts));
        #[cfg(feature = "zarr")]
        assert!(t.compiled_zarr_opts.contains_key(&zarr_opts));
        assert!(t.local_aliases.contains_key("local://keep.tif"));
    });
}

#[test]
fn local_alias_generation_stays_monotonic_and_bounded_across_clears_1686() {
    let engine = WasmEngine::default();
    let a1 = engine.bump_local_alias("local://a.tif");
    let b1 = engine.bump_local_alias("local://b.tif");
    assert_ne!(a1, b1);
    engine.clear_caches();
    engine.with_tables(|t| assert!(t.local_aliases.is_empty()));
    let a2 = engine.bump_local_alias("local://a.tif");
    assert_ne!(
        a1, a2,
        "generation must stay monotonic across clear_caches()"
    );
}

#[test]
fn cache_stats_includes_decoded_block_cache_hits_and_misses() {
    let engine = WasmEngine::default();
    assert_eq!(engine.cache_stats().cache_hits, 0);
    assert_eq!(engine.cache_stats().cache_misses, 0);

    engine.ctx.block_cache.hits.fetch_add(7, Ordering::Relaxed);
    engine
        .ctx
        .block_cache
        .misses
        .fetch_add(3, Ordering::Relaxed);

    let stats = engine.cache_stats();
    assert_eq!(stats.cache_hits, 7);
    assert_eq!(stats.cache_misses, 3);
}

#[test]
fn wasm_error_maps_tiler_work_errors_to_bad_request_1759() {
    use cogzilla_tiler::WorkError;
    let too_large = WasmError::from(TilerError::Work(WorkError::TooLarge {
        needed: 512,
        limit: 256,
    }));
    assert_eq!(too_large.code, WasmError::BAD_REQUEST);

    let busy = WasmError::from(TilerError::Work(WorkError::Busy {
        needed: 128,
        available: 64,
        limit: 256,
    }));
    assert_eq!(busy.code, WasmError::BAD_REQUEST);

    #[cfg(feature = "zarr")]
    {
        let cap = WasmError::from(ZarrError::CapExceeded {
            kind: "chunks",
            computed: 1000,
            cap: 256,
        });
        assert_eq!(cap.code, WasmError::BAD_REQUEST);
    }
}

#[test]
fn custom_colormap_parsing_normalization_and_style_rejection() {
    // Valid discrete and interval colormaps parse cleanly; blank/empty returns None.
    let discrete = parse_custom_colormap(Some(r#"{"1":[255,0,0,255]}"#), false)
        .unwrap()
        .expect("discrete custom_colormap");
    // Raw key lookup ignores rescale bounds and matches only exact discrete class 1.
    assert_eq!(discrete.color(1.0, 0.0, 1000.0), [255, 0, 0, 255]);
    assert_eq!(discrete.color(2.0, 0.0, 1000.0), [0, 0, 0, 0]);

    let interval = parse_custom_colormap(Some(r#"[[[0,10],[0,255,0,255]]]"#), true)
        .unwrap()
        .expect("interval custom_colormap");
    // Rescaled lookup maps [0, 100] -> [0, 255]: 1.0 -> 2.55 in [0, 10), 5.0 -> 12.75 outside.
    assert_eq!(interval.color(1.0, 0.0, 100.0), [0, 255, 0, 255]);
    assert_eq!(interval.color(5.0, 0.0, 100.0), [0, 0, 0, 0]);

    assert!(parse_custom_colormap(None, false).unwrap().is_none());
    assert!(parse_custom_colormap(Some(""), false).unwrap().is_none());
    assert!(
        parse_custom_colormap(Some("   \n\t "), false)
            .unwrap()
            .is_none()
    );

    let invalid = parse_custom_colormap(Some("not json"), false).unwrap_err();
    assert_eq!(invalid.code, WasmError::BAD_REQUEST);

    // SingleBand accepts custom_colormap.
    let mut single_plan = build_render_plan(&RenderOptions::default(), 1, 1).unwrap();
    attach_custom_colormap(&mut single_plan, Some(&discrete)).unwrap();
    assert!(single_plan.custom_colormap.is_some());

    // Non-single-band styles reject custom_colormap with BAD_REQUEST.
    let rgb_opts: RenderOptions = serde_json::from_str(r#"{"bidx":[1,2,3]}"#).unwrap();
    let mut rgb_plan = build_render_plan(&rgb_opts, 4, 1).unwrap();
    assert_eq!(
        attach_custom_colormap(&mut rgb_plan, Some(&discrete))
            .unwrap_err()
            .code,
        WasmError::BAD_REQUEST
    );

    let default_rgb_plan = build_render_plan(&RenderOptions::default(), 4, 1).unwrap();
    assert!(!supports_custom_colormap(&default_rgb_plan.style));

    let expr_rgb_opts: RenderOptions =
        serde_json::from_str(r#"{"expression":"b1;b2;b3"}"#).unwrap();
    let mut expr_rgb_plan = build_render_plan(&expr_rgb_opts, 3, 1).unwrap();
    assert_eq!(
        attach_custom_colormap(&mut expr_rgb_plan, Some(&discrete))
            .unwrap_err()
            .code,
        WasmError::BAD_REQUEST
    );

    let sar_rgb_opts: RenderOptions = serde_json::from_str(r#"{"expression":"sar_rgb"}"#).unwrap();
    let mut sar_rgb_plan = build_render_plan(&sar_rgb_opts, 2, 1).unwrap();
    assert_eq!(
        attach_custom_colormap(&mut sar_rgb_plan, Some(&discrete))
            .unwrap_err()
            .code,
        WasmError::BAD_REQUEST
    );

    let multiband_opts: RenderOptions = serde_json::from_str(r#"{"bidx":[1,2]}"#).unwrap();
    let mut multiband_plan = build_render_plan(&multiband_opts, 4, 1).unwrap();
    assert_eq!(
        attach_custom_colormap(&mut multiband_plan, Some(&discrete))
            .unwrap_err()
            .code,
        WasmError::BAD_REQUEST
    );
}

#[test]
fn compile_render_and_zarr_options_validate_upfront_and_cache_custom_colormap() {
    let engine = WasmEngine::default();

    // Reject invalid color_formula, custom_colormap, expression, bidx, and RGB+custom_colormap.
    let over_limit =
        serde_json::json!({"bidx": vec![1; cogzilla_tiler::MAX_BIDX_BANDS + 1]}).to_string();
    for bad_json in [
        r#"{"color_formula":"NotAFormula 9"}"#,
        r#"{"custom_colormap":"not json"}"#,
        r#"{"expression":"b1+"}"#,
        r#"{"bidx":[1,2],"colormap":"viridis"}"#,
        r#"{"bidx":[1,2,3],"custom_colormap":"{\"1\":[255,0,0,255]}"}"#,
        r#"{"expression":"sar_rgb","custom_colormap":"{\"1\":[255,0,0,255]}"}"#,
        r#"{"bidx":0}"#,
        r#"{"bidx":[]}"#,
        &over_limit,
    ] {
        let opts: RenderOptions = serde_json::from_str(bad_json).unwrap();
        let err = engine.compile_render_options(opts).unwrap_err();
        assert_eq!(
            err.code,
            WasmError::BAD_REQUEST,
            "expected BAD_REQUEST for {bad_json}"
        );
    }

    // Valid custom_colormap is pre-parsed and cached in the compiled handle.
    let valid_opts: RenderOptions =
        serde_json::from_str(r#"{"bidx":1,"custom_colormap":"{\"1\":[255,0,0,255]}"}"#).unwrap();
    let h = engine.compile_render_options(valid_opts).unwrap();
    engine.with_tables(|t| {
        let entry = t.compiled_render_opts.get(&h).expect("compiled handle");
        assert!(entry.custom_colormap.is_some());
    });

    // Blank custom_colormap compiles cleanly to None.
    let blank_opts: RenderOptions =
        serde_json::from_str(r#"{"bidx":[1,2,3],"custom_colormap":"   "}"#).unwrap();
    let hb = engine.compile_render_options(blank_opts).unwrap();
    engine.with_tables(|t| {
        let entry = t
            .compiled_render_opts
            .get(&hb)
            .expect("compiled blank handle");
        assert!(entry.custom_colormap.is_none());
    });

    #[cfg(feature = "zarr")]
    {
        // Zarr upfront validation and pre-parsing.
        let bad_zarr: ZarrRenderOptions =
            serde_json::from_str(r#"{"variable":"t2m","custom_colormap":"{bad"}"#).unwrap();
        assert_eq!(
            engine.compile_zarr_options(bad_zarr).unwrap_err().code,
            WasmError::BAD_REQUEST
        );

        let good_zarr: ZarrRenderOptions = serde_json::from_str(
            r#"{"variable":"t2m","custom_colormap":"{\"10\":[0,128,255,255]}"}"#,
        )
        .unwrap();
        let zh = engine.compile_zarr_options(good_zarr).unwrap();
        engine.with_tables(|t| {
            let entry = t.compiled_zarr_opts.get(&zh).expect("compiled zarr handle");
            assert!(entry.custom_colormap.is_some());
        });
    }
}

#[test]
fn embedded_palette_forces_nearest_by_default_and_skips_raw_f32() {
    let palette = [[0u8, 0, 0, 255], [255, 0, 0, 255], [0, 255, 0, 255]];

    // Default single-band PNG: applies palette and forces Nearest.
    let default_opts = RenderOptions::default();
    let mut plan = build_render_plan(&default_opts, 1, 1).unwrap();
    apply_embedded_palette_if_applicable(
        &mut plan,
        &default_opts,
        OutputFormat::Png,
        Some(&palette),
    );
    assert!(plan.custom_colormap.is_some());
    assert_eq!(plan.resample, ResampleMode::Nearest);

    // Blank colormap_name / custom_colormap / reproject must NOT suppress palette or Nearest.
    let blank_opts = RenderOptions {
        colormap_name: Some("  ".into()),
        custom_colormap: Some("".into()),
        reproject: Some("  ".into()),
        ..Default::default()
    };
    let mut blank_plan = build_render_plan(&blank_opts, 1, 1).unwrap();
    apply_embedded_palette_if_applicable(
        &mut blank_plan,
        &blank_opts,
        OutputFormat::RawRgba,
        Some(&palette),
    );
    assert!(blank_plan.custom_colormap.is_some());
    assert_eq!(blank_plan.resample, ResampleMode::Nearest);

    // Empty JSON object / array custom_colormap deserializes to None and falls through to
    // the embedded palette instead of rendering transparent tiles.
    for empty_cm_json in [
        r#"{"custom_colormap":{}}"#,
        r#"{"custom_colormap":[]}"#,
        r#"{"custom_colormap":"{}"}"#,
        r#"{"custom_colormap":"[]"}"#,
    ] {
        let empty_opts: RenderOptions = serde_json::from_str(empty_cm_json).unwrap();
        let mut empty_plan = build_render_plan(&empty_opts, 1, 1).unwrap();
        apply_embedded_palette_if_applicable(
            &mut empty_plan,
            &empty_opts,
            OutputFormat::Png,
            Some(&palette),
        );
        assert!(
            empty_plan.custom_colormap.is_some(),
            "embedded palette should apply for {empty_cm_json}"
        );
        assert_eq!(empty_plan.resample, ResampleMode::Nearest);
    }

    // Explicit reproject is preserved even when palette is auto-applied.
    let explicit_resamp = RenderOptions {
        reproject: Some("bilinear".into()),
        ..Default::default()
    };
    let mut resamp_plan = build_render_plan(&explicit_resamp, 1, 1).unwrap();
    apply_embedded_palette_if_applicable(
        &mut resamp_plan,
        &explicit_resamp,
        OutputFormat::Png,
        Some(&palette),
    );
    assert!(resamp_plan.custom_colormap.is_some());
    assert_eq!(resamp_plan.resample, ResampleMode::Bilinear);

    // OutputFormat::RawF32 skips auto-palette and leaves resample unchanged.
    let mut f32_plan = build_render_plan(&default_opts, 1, 1).unwrap();
    let initial_resample = f32_plan.resample;
    apply_embedded_palette_if_applicable(
        &mut f32_plan,
        &default_opts,
        OutputFormat::RawF32,
        Some(&palette),
    );
    assert!(f32_plan.custom_colormap.is_none());
    assert_eq!(f32_plan.resample, initial_resample);

    // Explicit rescale or colormap_name suppresses auto-palette.
    let rescaled_opts = RenderOptions {
        rescale: Some([0.0, 255.0]),
        ..Default::default()
    };
    let mut rescaled_plan = build_render_plan(&rescaled_opts, 1, 1).unwrap();
    apply_embedded_palette_if_applicable(
        &mut rescaled_plan,
        &rescaled_opts,
        OutputFormat::Png,
        Some(&palette),
    );
    assert!(rescaled_plan.custom_colormap.is_none());
}

#[test]
fn compile_options_accepts_raw_json_object_and_array_custom_colormap() {
    let engine = WasmEngine::default();

    let obj_opts: RenderOptions =
        serde_json::from_str(r#"{"bidx":1,"custom_colormap":{"1":[255,0,0,255]}}"#).unwrap();
    let h_obj = engine.compile_render_options(obj_opts).unwrap();
    engine.with_tables(|t| {
        let entry = t.compiled_render_opts.get(&h_obj).unwrap();
        let lut = entry
            .custom_colormap
            .as_ref()
            .expect("discrete custom_colormap");
        assert_eq!(lut.color(1.0, 0.0, 255.0), [255, 0, 0, 255]);
        assert_eq!(lut.color(2.0, 0.0, 255.0), [0, 0, 0, 0]);
    });

    let arr_opts: RenderOptions =
        serde_json::from_str(r#"{"bidx":1,"custom_colormap":[[[0,10],[0,255,0,255]]]}"#).unwrap();
    let h_arr = engine.compile_render_options(arr_opts).unwrap();
    engine.with_tables(|t| {
        let entry = t.compiled_render_opts.get(&h_arr).unwrap();
        let lut = entry
            .custom_colormap
            .as_ref()
            .expect("interval custom_colormap");
        assert_eq!(lut.color(5.0, 0.0, 255.0), [0, 255, 0, 255]);
        assert_eq!(lut.color(15.0, 0.0, 255.0), [0, 0, 0, 0]);
    });

    #[cfg(feature = "zarr")]
    {
        let z_obj: ZarrRenderOptions =
            serde_json::from_str(r#"{"variable":"t2m","custom_colormap":{"10":[0,128,255,255]}}"#)
                .unwrap();
        let zh = engine.compile_zarr_options(z_obj).unwrap();
        engine.with_tables(|t| {
            let entry = t.compiled_zarr_opts.get(&zh).unwrap();
            let lut = entry
                .custom_colormap
                .as_ref()
                .expect("zarr discrete custom_colormap");
            assert_eq!(lut.color(10.0, 0.0, 255.0), [0, 128, 255, 255]);
            assert_eq!(lut.color(11.0, 0.0, 255.0), [0, 0, 0, 0]);
        });
    }
}

#[test]
fn compiled_handles_preparse_resample_colormap_and_pixel_selection() {
    let engine = WasmEngine::default();

    let opts: RenderOptions = serde_json::from_str(
        r#"{"reproject":"lanczos","colormap_name":"inferno","pixel_selection":"medoid"}"#,
    )
    .unwrap();
    let h = engine.compile_render_options(opts).unwrap();
    engine.with_tables(|t| {
        let entry = t.compiled_render_opts.get(&h).unwrap();
        assert_eq!(entry.resample, ResampleMode::Lanczos);
        assert_eq!(entry.colormap, Some(ColormapName::Inferno));
        #[cfg(feature = "mosaic")]
        assert_eq!(entry.pixel_selection, Some(Selection::Medoid));
    });

    // Omitted colormap stays None so automatic RGB selection is preserved.
    let h_default = engine
        .compile_render_options(RenderOptions::default())
        .unwrap();
    engine.with_tables(|t| {
        let entry = t.compiled_render_opts.get(&h_default).unwrap();
        assert_eq!(entry.colormap, None);
    });

    // Invalid colormap fails fast at compile time even for multi-band RGB options.
    let bad_rgb: RenderOptions =
        serde_json::from_str(r#"{"bidx":[1,2,3],"colormap_name":"not_a_colormap"}"#).unwrap();
    assert!(engine.compile_render_options(bad_rgb).is_err());

    #[cfg(feature = "zarr")]
    {
        let z_opts: ZarrRenderOptions = serde_json::from_str(
            r#"{"variable":"t2m","reproject":"cubic","colormap_name":"plasma"}"#,
        )
        .unwrap();
        let zh = engine.compile_zarr_options(z_opts).unwrap();
        engine.with_tables(|t| {
            let entry = t.compiled_zarr_opts.get(&zh).unwrap();
            assert_eq!(entry.resample, ResampleMode::Cubic);
            assert_eq!(entry.colormap, Some(ColormapName::Plasma));
        });
    }
}

#[cfg(feature = "zarr")]
#[test]
fn zarr_unscale_transforms_default_rescale_including_negative_scale() {
    // Positive scale + offset
    assert_eq!(
        resolve_zarr_default_rescale(Some(0.0), Some(10_000.0), true, Some((0.01, 273.15))),
        (273.15, 373.15)
    );
    // Negative scale orders (min, max) properly
    assert_eq!(
        resolve_zarr_default_rescale(Some(0.0), Some(100.0), true, Some((-0.5, 50.0))),
        (0.0, 50.0)
    );
    // unscale=false leaves packed bounds intact
    assert_eq!(
        resolve_zarr_default_rescale(Some(0.0), Some(10_000.0), false, Some((0.01, 273.15))),
        (0.0, 10_000.0)
    );
    // No scale_offset leaves bounds intact
    assert_eq!(
        resolve_zarr_default_rescale(Some(-10.0), Some(40.0), true, None),
        (-10.0, 40.0)
    );
    // Missing valid_min/valid_max keeps generic (0.0, 1.0) fallback
    assert_eq!(
        resolve_zarr_default_rescale(None, None, true, Some((0.01, 273.15))),
        (0.0, 1.0)
    );
}

fn remote_cog_fixture(size: u32, value: u8) -> Bytes {
    remote_cog_fixture_typed(size, value, cogzilla_tiler::geotiff::GeoTiffSample::U8)
}

fn remote_cog_fixture_typed(
    size: u32,
    value: u8,
    sample: cogzilla_tiler::geotiff::GeoTiffSample,
) -> Bytes {
    use cogzilla_tiler::geotiff::{
        GeoTiffLayout, GeoTiffPhotometric, GeoTiffSpec, GeoTiffWriteOptions,
        write_geotiff_with_options,
    };
    let spec = GeoTiffSpec {
        width: size,
        height: size,
        bands: 1,
        sample,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        bbox: [-20037508.34, -20037508.34, 20037508.34, 20037508.34],
        epsg: 3857,
        nodata: None,
    };
    let options = GeoTiffWriteOptions {
        compression: cogzilla_tiler::Compression::Deflate,
        tile_size: Some(256),
        overviews: true,
        ..Default::default()
    };
    write_geotiff_with_options(&spec, options, |pixels| {
        pixels.resize((size * size) as usize * sample.byte_width(), value);
    })
}

#[tokio::test]
async fn open_cog_reports_dtype_variant_name() {
    use cogzilla_tiler::geotiff::GeoTiffSample;
    let store = WasmByteStore::new();
    let engine = WasmEngine::new(store.clone());
    for (sample, dtype) in [
        (GeoTiffSample::U8, "Uint8"),
        (GeoTiffSample::I8, "Int8"),
        (GeoTiffSample::U16, "Uint16"),
        (GeoTiffSample::I16, "Int16"),
        (GeoTiffSample::U32, "Uint32"),
        (GeoTiffSample::I32, "Int32"),
        (GeoTiffSample::F32, "Float32"),
        (GeoTiffSample::F64, "Float64"),
    ] {
        let url = format!("https://example.test/{dtype}.tif");
        store.insert_remote(&url, remote_cog_fixture_typed(256, 0, sample));
        assert_eq!(engine.open_cog(&url).await.unwrap().dtype, dtype);
    }
}

#[tokio::test]
async fn fully_warm_remote_cog_revalidates_metadata_and_pixels() {
    let url = "https://example.test/live.tif";
    let store = WasmByteStore::new();
    let engine = WasmEngine::new(store.clone());
    let opts = RenderOptions {
        rescale: Some([0., 255.]),
        ..Default::default()
    };
    let tile = || engine.render_tile_rgba(url, 0, 0, 0, &opts);

    store.set_remote_headers(url, "no-store", true);
    // MemoryByteStore has no HTTP cache and issues a new strong ETag per insertion.
    store.insert_remote(url, remote_cog_fixture(1024, 17));
    assert_eq!(engine.open_cog(url).await.unwrap().width, 1024);
    let warm = tile().await.unwrap();
    assert_eq!(&warm[..4], &[17, 17, 17, 255]);
    let before = engine.cache_stats();
    assert_eq!(tile().await.unwrap(), warm);
    let after = engine.cache_stats();
    assert_eq!(after.remote_bytes_fetched - before.remote_bytes_fetched, 1);
    assert_eq!(before.cache_misses, after.cache_misses);
    assert!(after.cache_hits > before.cache_hits);

    let replacement = remote_cog_fixture(512, 187);
    store.insert_remote(url, replacement.clone());
    assert_eq!(&tile().await.unwrap()[..4], &[187, 187, 187, 255]);
    assert_eq!(engine.open_cog(url).await.unwrap().width, 512);

    store.insert_remote(url, remote_cog_fixture(1024, 17));
    assert_eq!(engine.open_cog(url).await.unwrap().width, 1024);
    store.insert_remote(url, replacement);
    assert_eq!(engine.open_cog(url).await.unwrap().width, 512);
    assert_eq!(&tile().await.unwrap()[..4], &[187, 187, 187, 255]);
}

#[tokio::test]
async fn source_change_found_while_rendering_reaches_the_transport_hook_3513() {
    let url = "https://example.test/rotated.tif?sig=1";
    let store = WasmByteStore::new();
    store.insert_remote(url, remote_cog_fixture(1024, 17));
    let engine = WasmEngine::new(store.clone());
    engine.open_cog(url).await.unwrap();
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = std::sync::Arc::clone(&seen);
    store.set_invalidation_hook(Some(std::sync::Arc::new(
        move |what: crate::store::Invalidation<'_>| log.lock().unwrap().push(format!("{what:?}")),
    )));

    let opts = RenderOptions {
        rescale: Some([0., 255.]),
        ..Default::default()
    };
    store.insert_remote(url, remote_cog_fixture(512, 187));
    let rgba = engine.render_tile_rgba(url, 0, 0, 0, &opts).await.unwrap();
    assert_eq!(&rgba[..4], &[187, 187, 187, 255]);
    let seen = seen.lock().unwrap();
    assert!(!seen.is_empty());
    assert!(seen.iter().all(|what| *what == format!("Uri({url:?})")));
}

#[tokio::test]
async fn cacheable_cog_skips_probes_until_ttl_expires() {
    let store = WasmByteStore::new();
    let url = "https://example.test/cacheable.tif";
    store.insert_remote(url, remote_cog_fixture(512, 17));
    store.set_remote_headers(url, "public, max-age=300", true);
    let engine = WasmEngine::new(store.clone());
    let opts = RenderOptions::default();
    let tile = || engine.render_tile_rgba(url, 0, 0, 0, &opts);
    let warm = tile().await.unwrap();
    let before = engine.cache_stats();
    assert_eq!(tile().await.unwrap(), warm);
    assert_eq!(
        engine.cache_stats().remote_bytes_fetched,
        before.remote_bytes_fetched
    );
    assert!(store.reload_uris().is_empty());
    store.set_remote_headers(url, "public, max-age=0", true);
    store.set_cog_latest_ttl(std::time::Duration::ZERO);
    assert_eq!(tile().await.unwrap(), warm);
    let after = engine.cache_stats();
    assert_eq!(after.remote_bytes_fetched, before.remote_bytes_fetched + 1);
    assert_eq!(after.cache_misses, before.cache_misses);
    store.set_cog_latest_ttl(std::time::Duration::from_secs(60));
    assert_eq!(tile().await.unwrap(), warm);
    assert_eq!(store.reload_uris(), vec![url, url]);
}

#[tokio::test]
async fn unexposed_cog_validator_preserves_warm_blocks_until_size_changes() {
    let store = WasmByteStore::new();
    let url = "https://example.test/cors.tif";
    store.insert_remote(url, remote_cog_fixture(1024, 17));
    store.set_remote_headers(url, "no-cache", false);
    let engine = WasmEngine::new(store.clone());
    let opts = RenderOptions::default();
    let tile = || engine.render_tile_rgba(url, 0, 0, 0, &opts);
    let warm = tile().await.unwrap();
    let before = engine.cache_stats();
    for _ in 0..3 {
        assert_eq!(tile().await.unwrap(), warm);
    }
    let after = engine.cache_stats();
    assert_eq!(after.cache_misses, before.cache_misses);
    assert_eq!(after.remote_bytes_fetched, before.remote_bytes_fetched + 3);
    store.insert_remote(url, remote_cog_fixture(512, 187));
    assert_eq!(engine.open_cog(url).await.unwrap().width, 512);
}

#[tokio::test]
async fn register_local_cog_overwrite_evicts_superseded_opened_cog_and_blocks() {
    let store = WasmByteStore::new();
    let engine = WasmEngine::new(store);
    let url = "local://overwrite.tif";
    let opts = RenderOptions {
        rescale: Some([0., 255.]),
        ..Default::default()
    };

    engine.register_local_cog(url.to_string(), remote_cog_fixture(1024, 17));
    assert_eq!(engine.open_cog(url).await.unwrap().width, 1024);
    assert_eq!(
        &engine.render_tile_rgba(url, 0, 0, 0, &opts).await.unwrap()[..4],
        &[17, 17, 17, 255]
    );
    let first_stats = engine.cache_stats();
    assert_eq!(first_stats.opened_cogs, 1);

    for v in [42u8, 99, 187] {
        engine.register_local_cog(url.to_string(), remote_cog_fixture(512, v));
        assert_eq!(engine.open_cog(url).await.unwrap().width, 512);
        assert_eq!(
            &engine.render_tile_rgba(url, 0, 0, 0, &opts).await.unwrap()[..4],
            &[v, v, v, 255]
        );
        let stats = engine.cache_stats();
        assert_eq!(
            stats.opened_cogs, 1,
            "re-registering local COG must evict superseded #gen=N OpenedCog entries"
        );
        assert!(
            stats.cached_blocks <= first_stats.cached_blocks,
            "re-registering local COG must not accumulate zombie decoded blocks ({} > {})",
            stats.cached_blocks,
            first_stats.cached_blocks
        );
    }
}

#[tokio::test]
async fn batch_render_revalidates_warm_no_store_cog_once_and_caches_compiled_base_plans() {
    use crate::batch::BatchTileFormat;

    let url = "https://example.test/batch_no_store_1323.tif";
    let store = WasmByteStore::new();
    store.set_remote_headers(url, "no-store", true);
    store.insert_remote(url, remote_cog_fixture(512, 42));

    let engine = WasmEngine::new(store);
    let handle = engine
        .compile_render_options(RenderOptions {
            rescale: Some([0.0, 255.0]),
            ..Default::default()
        })
        .unwrap();

    let mut coords = Vec::with_capacity(16);
    for y in 0..4_u32 {
        for x in 0..4_u32 {
            coords.push([2, x, y]);
        }
    }

    let warm = engine
        .render_tiles_batch_with_handle(url, &coords, handle, BatchTileFormat::Rgba)
        .await
        .unwrap();
    assert_eq!(warm.ok_count(), 16);

    // Confirm base_plans memoized `(band_count=1, asset_count=1)` on the compiled handle.
    engine.with_tables(|t| {
        let entry = t.compiled_render_opts.get(&handle).unwrap();
        let plans = entry.base_plans.read().unwrap();
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].0, (1.into(), 1));
    });

    // Warm repeat of 16 tiles on a `no-store` COG opens CogReader ONCE -> 1-byte probe total!
    let before = engine.cache_stats();
    let repeat = engine
        .render_tiles_batch_with_handle(url, &coords, handle, BatchTileFormat::Rgba)
        .await
        .unwrap();
    let after = engine.cache_stats();
    assert_eq!(repeat.ok_count(), 16);
    assert_eq!(
        after.remote_bytes_fetched - before.remote_bytes_fetched,
        1,
        "16-tile warm no-store batch must issue 1 revalidation byte probe, not 16"
    );
    assert_eq!(after.cache_misses, before.cache_misses);
    assert_eq!(after.tiles_rendered - before.tiles_rendered, 16);
}

#[cfg(feature = "zarr")]
#[test]
fn zarr_open_key_preserves_selector_boundaries_and_never_collides() {
    use std::collections::HashSet;

    let url = "https://example.test/data.zarr";
    let variants: Vec<ZarrOpenKey> = vec![
        ZarrOpenKey::new(url, "temp", &[]),
        ZarrOpenKey::new(url, "temp", &[String::new()]),
        ZarrOpenKey::new(url, "temp", &[String::new(), String::new()]),
        // Delimiter `&` embedded inside one selector vs split across two selectors (#2965)
        ZarrOpenKey::new(url, "temp", &["a=1&b=2".into()]),
        ZarrOpenKey::new(url, "temp", &["a=1".into(), "b=2".into()]),
        // Reordered & repeated selectors
        ZarrOpenKey::new(url, "temp", &["b=2".into(), "a=1".into()]),
        ZarrOpenKey::new(url, "temp", &["a=1".into(), "a=1".into()]),
        // Embedded `,`, `=`, `&`, Unicode
        ZarrOpenKey::new(url, "temp", &["time=2024-01,2024-02".into()]),
        ZarrOpenKey::new(url, "temp", &["time=2024-01".into(), "2024-02".into()]),
        ZarrOpenKey::new(url, "temp", &["dim==1&2=3".into()]),
        ZarrOpenKey::new(url, "temp", &["dim==1".into(), "2=3".into()]),
        ZarrOpenKey::new(url, "temp", &["🌍=α&β".into()]),
        ZarrOpenKey::new(url, "temp", &["🌍=α".into(), "β".into()]),
        // Distinct URLs / variables remain distinct
        ZarrOpenKey::new("https://example.test/data.zarr?a=1&b=2", "temp", &[]),
        ZarrOpenKey::new(url, "temp&x", &[]),
        ZarrOpenKey::new(url, "", &["temp".into()]),
    ];

    let set: HashSet<&ZarrOpenKey> = variants.iter().collect();
    assert_eq!(set.len(), variants.len(), "distinct ZarrOpenKeys collided");

    // Normalization equivalence: trailing slash on URL and whitespace around variable.
    assert_eq!(
        ZarrOpenKey::new("https://example.test/data.zarr/", " temp ", &["a=1".into()]),
        ZarrOpenKey::new("https://example.test/data.zarr", "temp", &["a=1".into()]),
    );

    // Exhaustive pairwise partition check: splitting any token containing `&` or `,`
    // into two tokens must never collide with the single token.
    let alphabet = ["", "&", ",", "=", "a=1", "b=2", "a&b", "x,y", "日本語=1&2"];
    let mut keys = HashSet::new();
    let mut expected = 0usize;
    for a in alphabet {
        assert!(keys.insert(ZarrOpenKey::new(url, "v", &[a.to_string()])));
        expected += 1;
        for b in alphabet {
            assert!(keys.insert(ZarrOpenKey::new(url, "v", &[a.to_string(), b.to_string()])));
            expected += 1;
        }
    }
    assert_eq!(keys.len(), expected);
}
