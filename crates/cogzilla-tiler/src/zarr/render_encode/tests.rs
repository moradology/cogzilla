use super::*;
use crate::ExprProgram;
use crate::zarr::selection::TemporalPlan;
use cogzilla_kernel::{ColorFormula, CustomColormapLookup, DemAlgorithm, SpeckleAlgorithm};
use cogzilla_raster::{BandData, BlockStats, DecodedBand};
use cogzilla_zarr::{ChunkWindow, TemporalOp, TemporalParams};

fn parse_npy(npy: &[u8]) -> (&str, &[u8]) {
    assert!(npy.len() >= 10, "npy too short: {}", npy.len());
    assert_eq!(&npy[..6], b"\x93NUMPY");
    let hlen = u16::from_le_bytes([npy[8], npy[9]]) as usize;
    let hdr = std::str::from_utf8(&npy[10..10 + hlen]).expect("valid utf8 npy header");
    (hdr, &npy[10 + hlen..])
}

fn make_v3_meta(dtype_str: &str, scale_offset: Option<(f64, f64)>) -> ArrayMeta {
    let attrs = match scale_offset {
        Some((s, o)) => format!(r#"{{"scale_factor": {s}, "add_offset": {o}}}"#),
        None => "{}".to_string(),
    };
    let fill = if dtype_str.starts_with("complex") {
        "[0.0, 0.0]"
    } else {
        "0"
    };
    let json = format!(
        r#"{{
                "zarr_format": 3,
                "node_type": "array",
                "shape": [4, 4],
                "data_type": "{dtype_str}",
                "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [4, 4]}}}},
                "chunk_key_encoding": {{"name": "default", "configuration": {{"separator": "/"}}}},
                "fill_value": {fill},
                "codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}],
                "attributes": {attrs}
            }}"#
    );
    ArrayMeta::from_v3(json.as_bytes()).expect("valid v3 meta")
}

fn dummy_temporal_selection() -> ZarrBandSelection {
    ZarrBandSelection::Temporal(TemporalPlan {
        op: TemporalOp::Mean,
        params: TemporalParams::default(),
        time_axis: 0,
        pinned: Vec::new(),
        slices: Vec::new(),
    })
}

#[test]
fn zarr_exact_int64_dtype_covers_all_guards() {
    let i64_plain = make_v3_meta("int64", None);
    let u64_plain = make_v3_meta("uint64", None);
    let i64_scaled = make_v3_meta("int64", Some((2.0, 1.0)));
    let f32_meta = make_v3_meta("float32", None);
    let single = ZarrBandSelection::Single(vec![]);
    let temporal = dummy_temporal_selection();

    let nearest = ZarrRenderOpts {
        resample: ResampleMode::Nearest,
        ..ZarrRenderOpts::default()
    };
    let empty_spec = ZarrRenderSpec::default();
    assert_eq!(
        zarr_exact_int64_dtype(&i64_plain, &nearest, &empty_spec, &single),
        Some(SampleType::Int64)
    );
    assert_eq!(
        zarr_exact_int64_dtype(&u64_plain, &nearest, &empty_spec, &single),
        Some(SampleType::Uint64)
    );
    assert_eq!(
        zarr_exact_int64_dtype(&f32_meta, &nearest, &empty_spec, &single),
        None
    );
    assert_eq!(
        zarr_exact_int64_dtype(&i64_plain, &nearest, &empty_spec, &temporal),
        None
    );

    // unscale with NO scale_offset still allowed; with scale_offset -> None
    let unscale_opts = ZarrRenderOpts {
        unscale: true,
        ..nearest.clone()
    };
    assert_eq!(
        zarr_exact_int64_dtype(&i64_plain, &unscale_opts, &empty_spec, &single),
        Some(SampleType::Int64)
    );
    assert_eq!(
        zarr_exact_int64_dtype(&i64_scaled, &unscale_opts, &empty_spec, &single),
        None
    );

    // Every single disqualifying opts/spec combination returns None
    let opt_cases = [
        ZarrRenderOpts {
            resample: ResampleMode::Bilinear,
            ..nearest.clone()
        },
        ZarrRenderOpts {
            rescale: Some((0.0, 10.0)),
            ..nearest.clone()
        },
        ZarrRenderOpts {
            colormap_explicit: true,
            ..nearest.clone()
        },
    ];
    for opts in &opt_cases {
        assert_eq!(
            zarr_exact_int64_dtype(&i64_plain, opts, &empty_spec, &single),
            None
        );
    }
    let spec_cases = [
        ZarrRenderSpec {
            expr: Some(ZarrRenderSpec::compile_single_band_expr("b1 + 1.0").unwrap()),
            ..ZarrRenderSpec::default()
        },
        ZarrRenderSpec {
            alg: Some(ZarrAlg::Ceil),
            ..ZarrRenderSpec::default()
        },
        ZarrRenderSpec {
            custom_cmap: cogzilla_kernel::CustomColormapLookup::from_json(
                r#"{"0":[0,0,0,255]}"#,
                cogzilla_kernel::colormap::JsonKind::Linear(cogzilla_kernel::ColormapSpace::Srgb),
                cogzilla_kernel::ColormapKeys::Rescaled,
            )
            .unwrap(),
            ..ZarrRenderSpec::default()
        },
        ZarrRenderSpec {
            color_formula: Some(
                "gamma RGB 1.5"
                    .parse::<cogzilla_kernel::ColorFormula>()
                    .unwrap(),
            ),
            ..ZarrRenderSpec::default()
        },
    ];
    for spec in &spec_cases {
        assert_eq!(
            zarr_exact_int64_dtype(&i64_plain, &nearest, spec, &single),
            None
        );
    }
}

#[test]
fn encode_zarr_exact_int64_plane_preserves_64bit_values_and_masks() {
    let i64_vals = vec![
        i64::MIN,
        -9_007_199_254_740_993,
        9_007_199_254_740_993,
        i64::MAX,
    ];
    let valid = vec![true, false, true, true];
    let plane_i64 = ZarrExactInt64Plane::I64 {
        vals: i64_vals.clone(),
        valid: valid.clone(),
    };

    // NPY without mask
    let npy_nomask = encode_zarr_exact_int64_plane(&ZarrExactInt64EncodeParams {
        plane: &plane_i64,
        out_w: 2,
        out_h: 2,
        dst_bounds: [0.0, 0.0, 2.0, 2.0],
        dst_epsg: 4326,
        return_mask: false,
        tiff_options: GeoTiffWriteOptions::default(),
        fmt: OutputFormat::Npy,
    });
    let (hdr, body) = parse_npy(&npy_nomask);
    assert!(hdr.contains("'<i8'"), "hdr={hdr}");
    assert!(hdr.contains("(1, 2, 2)"), "hdr={hdr}");
    let decoded: Vec<i64> = body
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(decoded, vec![i64::MIN, 0, 9_007_199_254_740_993, i64::MAX]);

    // NPY with mask
    let npy_mask = encode_zarr_exact_int64_plane(&ZarrExactInt64EncodeParams {
        plane: &plane_i64,
        out_w: 2,
        out_h: 2,
        dst_bounds: [0.0, 0.0, 2.0, 2.0],
        dst_epsg: 4326,
        return_mask: true,
        tiff_options: GeoTiffWriteOptions::default(),
        fmt: OutputFormat::Npy,
    });
    let (hdr, body) = parse_npy(&npy_mask);
    assert!(hdr.contains("(2, 2, 2)"), "hdr={hdr}");
    let decoded: Vec<i64> = body
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        decoded,
        vec![
            i64::MIN,
            0,
            9_007_199_254_740_993,
            i64::MAX,
            i64::MAX,
            i64::MIN,
            i64::MAX,
            i64::MAX,
        ]
    );

    // U64 with mask + GeoTIFF + unsupported PNG
    let plane_u64 = ZarrExactInt64Plane::U64 {
        vals: vec![0, 9_007_199_254_740_995, 42, u64::MAX],
        valid: vec![false, true, true, true],
    };
    let npy_u64 = encode_zarr_exact_int64_plane(&ZarrExactInt64EncodeParams {
        plane: &plane_u64,
        out_w: 2,
        out_h: 2,
        dst_bounds: [0.0, 0.0, 2.0, 2.0],
        dst_epsg: 4326,
        return_mask: true,
        tiff_options: GeoTiffWriteOptions::default(),
        fmt: OutputFormat::Npy,
    });
    let (hdr_u, body_u) = parse_npy(&npy_u64);
    assert!(hdr_u.contains("'<u8'"), "hdr={hdr_u}");
    let decoded_u: Vec<u64> = body_u
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        decoded_u,
        vec![
            0,
            9_007_199_254_740_995,
            42,
            u64::MAX,
            u64::MIN,
            u64::MAX,
            u64::MAX,
            u64::MAX
        ]
    );

    let tif = encode_zarr_exact_int64_plane(&ZarrExactInt64EncodeParams {
        plane: &plane_u64,
        out_w: 2,
        out_h: 2,
        dst_bounds: [0.0, 0.0, 2.0, 2.0],
        dst_epsg: 4326,
        return_mask: false,
        tiff_options: GeoTiffWriteOptions::default(),
        fmt: OutputFormat::RawF32,
    });
    assert!(tif.len() > 8 && &tif[..2] == b"II");

    let png_empty = encode_zarr_exact_int64_plane(&ZarrExactInt64EncodeParams {
        plane: &plane_u64,
        out_w: 2,
        out_h: 2,
        dst_bounds: [0.0, 0.0, 2.0, 2.0],
        dst_epsg: 4326,
        return_mask: false,
        tiff_options: GeoTiffWriteOptions::default(),
        fmt: OutputFormat::Png,
    });
    assert!(png_empty.is_empty());
}

#[test]
fn zarr_wide_f64_dtype_and_encode_zarr_f64_plane_handle_wide_cf_unscale_and_formats() {
    let single = ZarrBandSelection::Single(vec![]);
    let temporal = dummy_temporal_selection();
    let default_opts = ZarrRenderOpts::default();
    let empty_spec = ZarrRenderSpec::default();

    let f64_meta = make_v3_meta("float64", None);
    let i32_meta = make_v3_meta("int32", None);
    let f32_meta = make_v3_meta("float32", None);
    let u16_scaled = make_v3_meta("uint16", Some((0.01, -273.15)));
    let cf32_scaled = make_v3_meta("complex64", Some((2.0, 0.0)));

    assert_eq!(
        zarr_wide_f64_dtype(&f64_meta, &default_opts, &empty_spec, &single),
        Some(SampleType::Float64)
    );
    assert_eq!(
        zarr_wide_f64_dtype(&i32_meta, &default_opts, &empty_spec, &single),
        Some(SampleType::Int32)
    );
    assert_eq!(
        zarr_wide_f64_dtype(&f32_meta, &default_opts, &empty_spec, &single),
        None
    );
    assert_eq!(
        zarr_wide_f64_dtype(&f64_meta, &default_opts, &empty_spec, &temporal),
        None
    );

    // CF unscale upgrades narrow non-complex dtype to Float64, but excludes complex
    let unscale_opts = ZarrRenderOpts {
        unscale: true,
        ..default_opts.clone()
    };
    assert_eq!(
        zarr_wide_f64_dtype(&u16_scaled, &unscale_opts, &empty_spec, &single),
        Some(SampleType::Float64)
    );
    assert_eq!(
        zarr_wide_f64_dtype(&cf32_scaled, &unscale_opts, &empty_spec, &single),
        None
    );

    // Disqualifying opts/spec combinations return None
    for opts in [
        ZarrRenderOpts {
            rescale: Some((0.0, 1.0)),
            ..default_opts.clone()
        },
        ZarrRenderOpts {
            colormap_explicit: true,
            ..default_opts.clone()
        },
    ] {
        assert_eq!(
            zarr_wide_f64_dtype(&f64_meta, &opts, &empty_spec, &single),
            None
        );
    }
    let math = ZarrRenderSpec {
        expr: Some(ZarrRenderSpec::compile_single_band_expr("b1 + 1.0").unwrap()),
        ..ZarrRenderSpec::default()
    };
    assert_eq!(
        zarr_wide_f64_dtype(&i32_meta, &default_opts, &math, &single),
        Some(SampleType::Float64)
    );
    for spec in [
        ZarrRenderSpec {
            expr: Some(ZarrRenderSpec::compile_single_band_expr("focal_mean(b1, 1)").unwrap()),
            ..ZarrRenderSpec::default()
        },
        ZarrRenderSpec {
            alg: Some(ZarrAlg::Ceil),
            ..ZarrRenderSpec::default()
        },
        ZarrRenderSpec {
            custom_cmap: cogzilla_kernel::CustomColormapLookup::from_json(
                r#"{"0":[0,0,0,255]}"#,
                cogzilla_kernel::colormap::JsonKind::Linear(cogzilla_kernel::ColormapSpace::Srgb),
                cogzilla_kernel::ColormapKeys::Rescaled,
            )
            .unwrap(),
            ..ZarrRenderSpec::default()
        },
        ZarrRenderSpec {
            color_formula: Some(
                "gamma RGB 1.5"
                    .parse::<cogzilla_kernel::ColorFormula>()
                    .unwrap(),
            ),
            ..ZarrRenderSpec::default()
        },
    ] {
        assert_eq!(
            zarr_wide_f64_dtype(&f64_meta, &default_opts, &spec, &single),
            None
        );
    }

    // encode_zarr_f64_plane: NPY, RawF32 (GeoTIFF), and unsupported Png
    let vals = [1.25_f64, f64::NAN, -3.5, 42.0];
    let npy = encode_zarr_f64_plane(&ZarrF64EncodeParams {
        vals: &vals,
        out_w: 2,
        out_h: 2,
        dst_bounds: [0.0, 0.0, 2.0, 2.0],
        dst_epsg: 4326,
        out_dtype: SampleType::Float64,
        nodata: None,
        return_mask: true,
        tiff_options: GeoTiffWriteOptions::default(),
        fmt: OutputFormat::Npy,
    });
    let (hdr, body) = parse_npy(&npy);
    assert!(hdr.contains("'<f8'"), "hdr={hdr}");
    assert!(hdr.contains("(2, 2, 2)"), "hdr={hdr}");
    assert_eq!(body.len(), 2 * 4 * 8);

    let tif = encode_zarr_f64_plane(&ZarrF64EncodeParams {
        vals: &vals,
        out_w: 2,
        out_h: 2,
        dst_bounds: [0.0, 0.0, 2.0, 2.0],
        dst_epsg: 4326,
        out_dtype: SampleType::Float64,
        nodata: None,
        return_mask: false,
        tiff_options: GeoTiffWriteOptions::default(),
        fmt: OutputFormat::RawF32,
    });
    assert!(tif.len() > 8 && &tif[..2] == b"II");

    let empty = encode_zarr_f64_plane(&ZarrF64EncodeParams {
        vals: &vals,
        out_w: 2,
        out_h: 2,
        dst_bounds: [0.0, 0.0, 2.0, 2.0],
        dst_epsg: 4326,
        out_dtype: SampleType::Float64,
        nodata: None,
        return_mask: false,
        tiff_options: GeoTiffWriteOptions::default(),
        fmt: OutputFormat::Png,
    });
    assert!(empty.is_empty());
}

#[test]
fn configure_band_source_toggles_scale_offset_by_unscale_and_temporal() {
    let mut slab = cogzilla_raster::AlignedF32Slab::new_uninit(4);
    slab.as_mut_slice()
        .copy_from_slice(&[10.0, 20.0, 30.0, 40.0]);
    let block = DecodedBand {
        data: BandData::F32(slab),
        width: 2,
        height: 2,
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 10.0,
            max: 40.0,
        },
    };
    let wb = ZarrWindowBlocks {
        window: ChunkWindow {
            ifd_w: 2,
            ifd_h: 2,
            tile_w: 2,
            tile_h: 2,
            tx0: 0,
            ty0: 0,
            grid_w: 1,
            grid_h: 1,
        },
        blocks: vec![Some(block.into())],
        scale_offset: Some((2.0, 5.0)),
    };
    let refs = wb.block_refs();
    let single = ZarrBandSelection::Single(vec![]);
    let temporal = dummy_temporal_selection();

    // window_blocks_as_band_source applies scale_offset: 10 * 2 + 5 = 25
    let raw_src = window_blocks_as_band_source(&wb, &refs);
    assert!((raw_src.sample_f64_checked(0, 0) - 25.0).abs() < 1e-9);

    // Single + unscale=false strips scale_offset -> raw 10.0
    let src_no_unscale =
        configure_band_source(&wb, &refs, SampleType::Float32, false, None, &single);
    assert!((src_no_unscale.sample_f64_checked(0, 0) - 10.0).abs() < 1e-9);

    // Single + unscale=true preserves scale_offset -> 25.0
    let src_unscale = configure_band_source(&wb, &refs, SampleType::Float32, true, None, &single);
    assert!((src_unscale.sample_f64_checked(0, 0) - 25.0).abs() < 1e-9);

    // Temporal + unscale=false preserves scale_offset -> 25.0
    let src_temporal =
        configure_band_source(&wb, &refs, SampleType::Float32, false, None, &temporal);
    assert!((src_temporal.sample_f64_checked(0, 0) - 25.0).abs() < 1e-9);
}

#[test]
fn f32_plane_to_le_bytes_encode_zarr_npy_and_resolve_zarr_tif_dtype() {
    let plane = [1.0f32, -2.5, f32::NAN, 42.0];
    let le = f32_plane_to_le_bytes(&plane);
    assert_eq!(le.len(), 16);
    assert_eq!(f32::from_le_bytes(le[0..4].try_into().unwrap()), 1.0);
    assert_eq!(f32::from_le_bytes(le[4..8].try_into().unwrap()), -2.5);
    assert!(f32::from_le_bytes(le[8..12].try_into().unwrap()).is_nan());
    assert_eq!(f32::from_le_bytes(le[12..16].try_into().unwrap()), 42.0);

    let npy1 = encode_zarr_npy(&plane, 2, 2, false);
    let (h1, b1) = parse_npy(&npy1);
    assert!(h1.contains("'<f4'") && h1.contains("(1, 2, 2)"), "h1={h1}");
    assert_eq!(b1.len(), 16);

    let npy2 = encode_zarr_npy(&plane, 2, 2, true);
    let (h2, b2) = parse_npy(&npy2);
    assert!(h2.contains("(2, 2, 2)"), "h2={h2}");
    assert_eq!(b2.len(), 32);

    // resolve_zarr_tif_dtype mapping table
    let opts = ZarrRenderOpts::default();
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Bool, &opts, None, false),
        SampleType::Uint8
    );
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Uint1, &opts, None, false),
        SampleType::Uint8
    );
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Uint4, &opts, None, false),
        SampleType::Uint8
    );
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Uint8, &opts, None, false),
        SampleType::Uint8
    );
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Int8, &opts, None, false),
        SampleType::Int8
    );
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Uint12, &opts, None, false),
        SampleType::Uint16
    );
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Uint16, &opts, None, false),
        SampleType::Uint16
    );
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Int16, &opts, None, false),
        SampleType::Int16
    );
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Uint32, &opts, None, false),
        SampleType::Uint32
    );
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Int32, &opts, None, false),
        SampleType::Int32
    );
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Float16, &opts, None, false),
        SampleType::Float32
    );
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Float64, &opts, None, false),
        SampleType::Float32
    );
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Uint64, &opts, None, false),
        SampleType::Float32
    );

    // Temporal, unscale, complex_mode, expr, and alg all promote to Float32
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Uint8, &opts, None, true),
        SampleType::Float32
    );
    let unscale_opts = ZarrRenderOpts {
        unscale: true,
        ..opts.clone()
    };
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Uint8, &unscale_opts, None, false),
        SampleType::Float32
    );
    let complex_opts = ZarrRenderOpts {
        complex_mode: Some(ComplexMode::Phase),
        ..opts.clone()
    };
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Uint8, &complex_opts, None, false),
        SampleType::Float32
    );
    let spec_expr = ZarrRenderSpec {
        expr: Some(ExprProgram::compile("b1 * 2").unwrap()),
        ..ZarrRenderSpec::default()
    };
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Uint8, &opts, Some(&spec_expr), false),
        SampleType::Float32
    );
    let spec_alg = ZarrRenderSpec {
        alg: Some(ZarrAlg::Ceil),
        ..ZarrRenderSpec::default()
    };
    assert_eq!(
        resolve_zarr_tif_dtype(SampleType::Uint8, &opts, Some(&spec_alg), false),
        SampleType::Uint8
    );
}

#[test]
fn encode_zarr_raw_tif_handles_float_and_typed_with_and_without_mask() {
    let raw = f32_plane_to_le_bytes(&[10.0, f32::NAN, 30.0, 40.0]);
    let opts_nomask = ZarrRenderOpts {
        return_mask: false,
        ..ZarrRenderOpts::default()
    };
    let opts_mask = ZarrRenderOpts {
        return_mask: true,
        ..ZarrRenderOpts::default()
    };

    for (kind, opts) in [
        (SampleType::Float32, &opts_nomask),
        (SampleType::Float32, &opts_mask),
        (SampleType::Uint8, &opts_nomask),
        (SampleType::Int16, &opts_mask),
    ] {
        let tif = encode_zarr_raw_tif(&raw, 2, 2, [0.0, 0.0, 2.0, 2.0], 4326, opts, kind);
        assert!(tif.len() > 8 && &tif[..2] == b"II", "kind={kind:?}");
    }
}

#[test]
fn zarr_ground_meters_dxy_scales_geographic_mercator_and_leaves_utm_in_meters() {
    use crate::algorithms::ResolvedDemGrid;
    use cogzilla_kernel::DemAlgorithm;
    let slope = DemAlgorithm::Slope { z_factor: 1.0 };
    let svf = DemAlgorithm::Svf {
        radius: 8,
        directions: 8,
        z_factor: 1.0,
    };

    // Geographic EPSG:4326 always converts degrees to meters regardless of algorithm
    let eq_slope = ResolvedDemGrid::from_bbox_epsg(slope, [0.0, -1.0, 2.0, 1.0], 4326, 2, 2);
    let eq_svf = ResolvedDemGrid::from_bbox_epsg(svf, [0.0, -1.0, 2.0, 1.0], 4326, 2, 2);
    assert!((eq_slope.dx_m - eq_svf.dx_m).abs() < 1e-3);
    assert!((eq_slope.dy_m - eq_svf.dy_m).abs() < 1e-3);

    // Geographic EPSG:4326 at equator vs 60 deg N
    let g60 = ResolvedDemGrid::from_bbox_epsg(slope, [0.0, 59.0, 2.0, 61.0], 4326, 2, 2);
    assert!(eq_svf.dx_m > 100_000.0 && eq_svf.dy_m > 100_000.0);
    assert!((g60.dx_m / eq_svf.dx_m - 0.5).abs() < 0.02);
    assert!((g60.dy_m / eq_svf.dy_m - 1.0).abs() < 0.02);

    // EPSG:3857 preserves raw projection meters for Slope (gdaldem parity),
    // and scales by cos(lat) at mid_y for ground-meter algorithms (SVF).
    let mhi_raw = ResolvedDemGrid::from_bbox_epsg(
        slope,
        [0.0, 6_000_000.0, 100.0, 6_000_100.0],
        3857,
        10,
        10,
    );
    assert!((mhi_raw.dx_m - 10.0).abs() < 1e-5);
    assert!((mhi_raw.dy_m - 10.0).abs() < 1e-5);
    let m0 = ResolvedDemGrid::from_bbox_epsg(svf, [0.0, 0.0, 100.0, 100.0], 3857, 10, 10);
    let mhi =
        ResolvedDemGrid::from_bbox_epsg(svf, [0.0, 6_000_000.0, 100.0, 6_000_100.0], 3857, 10, 10);
    assert!((m0.dx_m - 10.0).abs() < 1e-3);
    assert!(mhi.dx_m < m0.dx_m && mhi.dx_m > 4.0);

    // Projected UTM (EPSG:32610) is already in meters -> unchanged
    let utm = ResolvedDemGrid::from_bbox_epsg(
        svf,
        [500_000.0, 4_000_000.0, 500_100.0, 4_000_200.0],
        32610,
        10,
        20,
    );
    assert!((utm.dx_m - 10.0).abs() < 1e-5);
    assert!((utm.dy_m - 10.0).abs() < 1e-5);

    // Degenerate zero-size bbox respects min_clamp (1e-6)
    let zero = ResolvedDemGrid::from_bbox_epsg(svf, [1.0, 1.0, 1.0, 1.0], 4326, 0, 0);
    assert!(zero.dx_m >= 1e-6 && zero.dy_m >= 1e-6);
}

#[test]
fn encode_zarr_plane_typed_handles_pointwise_algs_expr_styling_and_formats() {
    let plane = [1.2f32, 3.8, f32::NAN, -0.3];
    let bounds = [0.0, 0.0, 2.0, 2.0];
    let opts = ZarrRenderOpts {
        return_mask: true,
        ..ZarrRenderOpts::default()
    };

    // Ceil via unstyled NPY (#3297: TiTiler Floor/Ceil/Bitonal emit uint8 with wrapping cast).
    let spec_ceil = ZarrRenderSpec {
        alg: Some(ZarrAlg::Ceil),
        ..ZarrRenderSpec::default()
    };
    let npy_ceil = encode_zarr_plane_typed(
        &plane,
        2,
        2,
        bounds,
        4326,
        &opts,
        &spec_ceil,
        OutputFormat::Npy,
        SampleType::Float32,
        false,
    )
    .unwrap();
    let (hdr, body) = parse_npy(&npy_ceil);
    assert!(hdr.contains("|u1"), "ceil NPY must be uint8 (#3297): {hdr}");
    assert_eq!(&body[0..4], &[2, 4, 0, 0]);
    assert_eq!(&body[4..8], &[255, 255, 0, 255]);

    // Floor via unstyled NPY (including wrapping: floor(-0.5) = -1 -> 255, floor(843.4) -> 75).
    let spec_floor = ZarrRenderSpec {
        alg: Some(ZarrAlg::Floor),
        ..ZarrRenderSpec::default()
    };
    let npy_floor = encode_zarr_plane_typed(
        &plane,
        2,
        2,
        bounds,
        4326,
        &opts,
        &spec_floor,
        OutputFormat::Npy,
        SampleType::Float32,
        false,
    )
    .unwrap();
    let (hdr, body) = parse_npy(&npy_floor);
    assert!(
        hdr.contains("|u1"),
        "floor NPY must be uint8 (#3297): {hdr}"
    );
    assert_eq!(&body[0..4], &[1, 3, 0, 255]);
    assert_eq!(&body[4..8], &[255, 255, 0, 255]);

    // #3297 / #3355 wrapping check: 843.04 -> floor=75, ceil=76, default cast(uint8)=75,
    // explicit cast(int16)=843 (<i2).
    let wrap_plane = [843.04_f32, 843.04, 843.04, 843.04];
    for (alg, exp) in [
        (ZarrAlg::Floor, 75u8),
        (ZarrAlg::Ceil, 76u8),
        (
            ZarrAlg::Cast {
                target: SampleType::Uint8,
            },
            75u8,
        ),
    ] {
        let npy = encode_zarr_plane_typed(
            &wrap_plane,
            2,
            2,
            bounds,
            4326,
            &opts,
            &ZarrRenderSpec {
                alg: Some(alg),
                ..ZarrRenderSpec::default()
            },
            OutputFormat::Npy,
            SampleType::Float32,
            false,
        )
        .unwrap();
        let (hdr, body) = parse_npy(&npy);
        assert!(hdr.contains("|u1"), "expected uint8 NPY: {hdr}");
        assert_eq!(&body[0..4], &[exp; 4]);
    }
    let npy_i16 = encode_zarr_plane_typed(
        &wrap_plane,
        2,
        2,
        bounds,
        4326,
        &opts,
        &ZarrRenderSpec {
            alg: Some(ZarrAlg::Cast {
                target: SampleType::Int16,
            }),
            ..ZarrRenderSpec::default()
        },
        OutputFormat::Npy,
        SampleType::Float32,
        false,
    )
    .unwrap();
    let (hdr_i16, body_i16) = parse_npy(&npy_i16);
    assert!(
        hdr_i16.contains("<i2"),
        "explicit int16 cast must emit <i2 (#3355): {hdr_i16}"
    );
    let i16_vals: Vec<i16> = body_i16[0..8]
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    assert_eq!(i16_vals, vec![843i16; 4]);

    // 32-bit modular wrap and >i32::MAX uint8 wrap (#3355):
    // -1 -> uint32 = 4294967295, 2147483648 -> int32 = -2147483648, 2147483648 -> uint8 = 0.
    assert_eq!(
        crate::array_type::astype_exact_f64(SampleType::Uint32, -1.0),
        4_294_967_295.0
    );
    assert_eq!(
        crate::array_type::astype_exact_f64(SampleType::Int32, 2_147_483_648.0),
        -2_147_483_648.0
    );
    assert_eq!(
        crate::array_type::astype_exact_f64(SampleType::Uint8, 2_147_483_648.0),
        0.0
    );

    // Bitonal via unstyled NPY (#3297: uint8 0/255).
    let spec_bitonal = ZarrRenderSpec {
        alg: Some(ZarrAlg::Bitonal { threshold: 2.0 }),
        ..ZarrRenderSpec::default()
    };
    let npy_bit = encode_zarr_plane_typed(
        &plane,
        2,
        2,
        bounds,
        4326,
        &opts,
        &spec_bitonal,
        OutputFormat::Npy,
        SampleType::Float32,
        false,
    )
    .unwrap();
    let (hdr, body) = parse_npy(&npy_bit);
    assert!(
        hdr.contains("|u1"),
        "bitonal NPY must be uint8 (#3297): {hdr}"
    );
    assert_eq!(&body[0..4], &[0, 255, 0, 0]);
    assert_eq!(&body[4..8], &[255, 255, 0, 255]);

    // Expression b1 * 2 + 1 via unstyled NPY
    let spec_expr = ZarrRenderSpec {
        expr: Some(ExprProgram::compile("b1 * 2 + 1").unwrap()),
        ..ZarrRenderSpec::default()
    };
    let npy_expr = encode_zarr_plane_typed(
        &plane,
        2,
        2,
        bounds,
        4326,
        &opts,
        &spec_expr,
        OutputFormat::Npy,
        SampleType::Float32,
        false,
    )
    .unwrap();
    let (_, body) = parse_npy(&npy_expr);
    let vals: Vec<f32> = body
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert!((vals[0] - 3.4).abs() < 1e-5);
    assert!((vals[1] - 8.6).abs() < 1e-5);
    assert!(vals[2].is_nan());
    assert!((vals[3] - 0.4).abs() < 1e-5);
    assert_eq!(&vals[4..8], &[f32::MAX, f32::MAX, f32::MIN, f32::MAX]);

    // Styled Grayscale NPY (with return_mask=true) -> |u1 with shape (2, 2, 2)
    let grey_opts = ZarrRenderOpts {
        rescale: Some((0.0, 4.0)),
        colormap: ColormapName::Grayscale,
        return_mask: true,
        ..ZarrRenderOpts::default()
    };
    let npy_grey = encode_zarr_plane_typed(
        &plane,
        2,
        2,
        bounds,
        4326,
        &grey_opts,
        &ZarrRenderSpec::default(),
        OutputFormat::Npy,
        SampleType::Float32,
        false,
    )
    .unwrap();
    let (hdr_g, body_g) = parse_npy(&npy_grey);
    assert!(
        hdr_g.contains("'|u1'") && hdr_g.contains("(2, 2, 2)"),
        "hdr={hdr_g}"
    );
    assert_eq!(body_g.len(), 8);
    // Mask plane: pixel 2 (NaN) -> 0, others -> 255
    assert_eq!(&body_g[4..8], &[255, 255, 0, 255]);

    // Styled Viridis NPY -> 3-band RGB (+ optional mask) |u1
    let viridis_opts = ZarrRenderOpts {
        rescale: Some((0.0, 4.0)),
        colormap: ColormapName::Viridis,
        colormap_explicit: true,
        return_mask: false,
        ..ZarrRenderOpts::default()
    };
    let npy_rgb = encode_zarr_plane_typed(
        &plane,
        2,
        2,
        bounds,
        4326,
        &viridis_opts,
        &ZarrRenderSpec::default(),
        OutputFormat::Npy,
        SampleType::Float32,
        false,
    )
    .unwrap();
    let (hdr_rgb, body_rgb) = parse_npy(&npy_rgb);
    assert!(
        hdr_rgb.contains("'|u1'") && hdr_rgb.contains("(3, 2, 2)"),
        "hdr={hdr_rgb}"
    );
    assert_eq!(body_rgb.len(), 12);

    // Styled PNG with custom colormap + color formula, and styled RGBA GeoTIFF
    let custom_spec = ZarrRenderSpec {
        custom_cmap: CustomColormapLookup::from_json(
            r#"{"0":[0,0,0,255],"255":[255,0,0,255]}"#,
            cogzilla_kernel::colormap::JsonKind::Discrete,
            cogzilla_kernel::ColormapKeys::Rescaled,
        )
        .unwrap(),
        color_formula: Some("Gamma RGB 1.2".parse::<ColorFormula>().unwrap()),
        ..ZarrRenderSpec::default()
    };
    let png = encode_zarr_plane_typed(
        &plane,
        2,
        2,
        bounds,
        4326,
        &viridis_opts,
        &custom_spec,
        OutputFormat::Png,
        SampleType::Float32,
        false,
    )
    .unwrap();
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

    let rgba_tif = encode_zarr_plane_typed(
        &plane,
        2,
        2,
        bounds,
        4326,
        &viridis_opts,
        &ZarrRenderSpec::default(),
        OutputFormat::RawF32,
        SampleType::Float32,
        false,
    )
    .unwrap();
    assert!(rgba_tif.len() > 8 && &rgba_tif[..2] == b"II");

    // ComplexMode::Phase default colormap & rescale -> valid PNG
    let phase_opts = ZarrRenderOpts {
        complex_mode: Some(ComplexMode::Phase),
        ..ZarrRenderOpts::default()
    };
    let phase_png = encode_zarr_plane_typed(
        &[-3.0, 0.0, 1.5, 3.0],
        2,
        2,
        bounds,
        4326,
        &phase_opts,
        &ZarrRenderSpec::default(),
        OutputFormat::Png,
        SampleType::CFloat32,
        false,
    )
    .unwrap();
    assert!(phase_png.starts_with(b"\x89PNG\r\n\x1a\n"));
}

#[test]
fn encode_zarr_plane_with_halo_typed_handles_dem_shaded_relief_terrain_and_speckle() {
    let bounds = [0.0, 0.0, 40.0, 40.0];
    let opts = ZarrRenderOpts {
        return_mask: false,
        ..ZarrRenderOpts::default()
    };

    // 4x4 elevation ramp (16 pixels) for halo=0 algorithms
    let elev_4x4: Vec<f32> = (0..16).map(|i| (i as f32) * 10.0).collect();

    // 3x3 DEM stencil (Slope) with halo=0
    let spec_slope = ZarrRenderSpec {
        alg: Some(ZarrAlg::DemStencil {
            alg: DemAlgorithm::Slope { z_factor: 1.0 },
            default_rescale: (0.0, 90.0),
            default_cmap: Some(ColormapName::Viridis),
        }),
        ..ZarrRenderSpec::default()
    };
    let npy_slope = encode_zarr_plane_with_halo_typed(
        &elev_4x4,
        4,
        4,
        0,
        bounds,
        32610,
        &opts,
        &spec_slope,
        OutputFormat::Npy,
        SampleType::Float32,
        false,
    )
    .unwrap();
    let (h_s, b_s) = parse_npy(&npy_slope);
    assert!(h_s.contains("(1, 4, 4)"), "h_s={h_s}");
    assert_eq!(b_s.len(), 16 * 4);

    // Windowed TPI with radius=2, normalize=true, halo=0 (exercises padding branch)
    let spec_tpi = ZarrRenderSpec {
        alg: Some(ZarrAlg::DemStencil {
            alg: DemAlgorithm::Tpi {
                radius: 2,
                radius_m: None,
                normalize: true,
            },
            default_rescale: (-10.0, 10.0),
            default_cmap: None,
        }),
        ..ZarrRenderSpec::default()
    };
    let npy_tpi = encode_zarr_plane_with_halo_typed(
        &elev_4x4,
        4,
        4,
        0,
        bounds,
        32610,
        &opts,
        &spec_tpi,
        OutputFormat::Npy,
        SampleType::Float32,
        false,
    )
    .unwrap();
    let (_, b_tpi) = parse_npy(&npy_tpi);
    assert_eq!(b_tpi.len(), 16 * 4);

    // ShadedRelief (3x3 standard) -> PNG
    let spec_sr = ZarrRenderSpec {
        alg: Some(ZarrAlg::ShadedRelief {
            alg: DemAlgorithm::ShadedRelief {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
                blend_intensity: 0.6,
                multidirectional: false,
                cast_shadows: false,
                ambient_svf: 0.0,
                shadow_radius: 0,
                penumbra_deg: 0.53,
            },
            default_rescale: (0.0, 200.0),
        }),
        ..ZarrRenderSpec::default()
    };
    let sr_png = encode_zarr_plane_with_halo_typed(
        &elev_4x4,
        4,
        4,
        0,
        bounds,
        32610,
        &opts,
        &spec_sr,
        OutputFormat::Png,
        SampleType::Float32,
        false,
    )
    .unwrap();
    assert!(sr_png.starts_with(b"\x89PNG\r\n\x1a\n"));

    // TerrainRgb with nodata pixel -> PNG
    let mut elev_with_nan = elev_4x4.clone();
    elev_with_nan[0] = f32::NAN;
    let spec_terrain = ZarrRenderSpec {
        alg: Some(ZarrAlg::TerrainRgb(DemAlgorithm::TerrainRgb {
            nodata_height: Some(0.0),
        })),
        ..ZarrRenderSpec::default()
    };
    let terrain_png = encode_zarr_plane_typed(
        &elev_with_nan,
        4,
        4,
        bounds,
        32610,
        &opts,
        &spec_terrain,
        OutputFormat::Png,
        SampleType::Float32,
        false,
    )
    .unwrap();
    assert!(terrain_png.starts_with(b"\x89PNG\r\n\x1a\n"));

    // Speckle (Lee) standalone and paired with expr (exercises with_to_db(false) branch)
    let sar_plane: Vec<f32> = (1..=16).map(|i| (i as f32) * 0.05).collect();
    let spec_speckle = ZarrRenderSpec {
        alg: Some(ZarrAlg::Speckle(SpeckleAlgorithm::Lee {
            window: 3,
            looks: 4.0,
            to_db: true,
        })),
        expr: Some(ExprProgram::compile("b1").unwrap()),
        ..ZarrRenderSpec::default()
    };
    let speckle_png = encode_zarr_plane_typed(
        &sar_plane,
        4,
        4,
        bounds,
        32610,
        &opts,
        &spec_speckle,
        OutputFormat::Png,
        SampleType::Float32,
        false,
    )
    .unwrap();
    assert!(speckle_png.starts_with(b"\x89PNG\r\n\x1a\n"));
}

#[test]
fn zarr_geographic_dem_slope_scales_degrees_to_meters_at_60n_and_preserves_3857_1823() {
    let w = 8u32;
    let h = 8u32;
    let halo = 1usize;
    let rw = w as usize + 2 * halo;
    let rh = h as usize + 2 * halo;
    let bounds = [9.7, 59.7, 10.3, 60.3];
    let dx_deg = (bounds[2] - bounds[0]) / w as f64;
    let dy_deg = (bounds[3] - bounds[1]) / h as f64;
    let cos60 = 60.0_f64.to_radians().cos();
    let expected_slope = 0.5_f32.atan().to_degrees(); // 26.565°

    let mut east = vec![0.0f32; rw * rh];
    let mut north = vec![0.0f32; rw * rh];
    for r in 0..rh {
        let lat = bounds[3] - (r as f64 - halo as f64 + 0.5) * dy_deg;
        for c in 0..rw {
            let lon = bounds[0] + (c as f64 - halo as f64 + 0.5) * dx_deg;
            east[r * rw + c] = (0.5 * (lon - 10.0) * 111_320.0 * cos60) as f32;
            north[r * rw + c] = (0.5 * (lat - 60.0) * 111_320.0) as f32;
        }
    }

    let opts = ZarrRenderOpts {
        return_mask: false,
        ..ZarrRenderOpts::default()
    };
    let spec = ZarrRenderSpec {
        alg: Some(ZarrAlg::DemStencil {
            alg: DemAlgorithm::Slope { z_factor: 1.0 },
            default_rescale: (0.0, 90.0),
            default_cmap: None,
        }),
        ..ZarrRenderSpec::default()
    };

    let read_center = |raw: &[u8]| -> f32 {
        let idx = (h as usize / 2) * w as usize + (w as usize / 2);
        f32::from_le_bytes(raw[idx * 4..idx * 4 + 4].try_into().unwrap())
    };

    let out_east = encode_zarr_plane_raw_f32(&east, w, h, halo, bounds, 4326, &opts, &spec);
    let s_east = read_center(&out_east);
    assert!(
        (s_east - expected_slope).abs() < 0.25,
        "Zarr east-facing EPSG:4326 slope at 60N: expected ~{expected_slope:.3}°, got {s_east:.4}°"
    );

    let out_north = encode_zarr_plane_raw_f32(&north, w, h, halo, bounds, 4326, &opts, &spec);
    let s_north = read_center(&out_north);
    assert!(
        (s_north - expected_slope).abs() < 0.25,
        "Zarr north-facing EPSG:4326 slope at 60N: expected ~{expected_slope:.3}°, got {s_north:.4}°"
    );

    // Web Mercator EPSG:3857 at 60°N stays in projection meters (26.565°, not 45°)
    let bounds_3857 = [1_111_000.0, 8_397_000.0, 1_115_000.0, 8_401_000.0];
    let dx_3857 = (bounds_3857[2] - bounds_3857[0]) / w as f64;
    let mut east_3857 = vec![0.0f32; rw * rh];
    for r in 0..rh {
        for c in 0..rw {
            let x = bounds_3857[0] + (c as f64 - halo as f64 + 0.5) * dx_3857;
            east_3857[r * rw + c] = (0.5 * (x - bounds_3857[0])) as f32;
        }
    }
    let out_3857 =
        encode_zarr_plane_raw_f32(&east_3857, w, h, halo, bounds_3857, 3857, &opts, &spec);
    let s_3857 = read_center(&out_3857);
    assert!(
        (s_3857 - expected_slope).abs() < 0.25,
        "Zarr EPSG:3857 projection-meter parity slope at 60N: expected ~{expected_slope:.3}°, got {s_3857:.4}°"
    );
}

#[test]
fn integer_npy_rounds_and_saturates_without_changing_missing_pixels() {
    macro_rules! check {
        ($kind:ident, $ty:ty, $negative:expr) => {{
            let npy = encode_zarr_f64_plane(&ZarrF64EncodeParams {
                vals: &[-1.5, 1.5, -1e30, 1e30, f64::NAN],
                out_w: 5,
                out_h: 1,
                dst_bounds: [0., 0., 5., 1.],
                dst_epsg: 4326,
                out_dtype: SampleType::$kind,
                nodata: Some(7.),
                return_mask: true,
                tiff_options: GeoTiffWriteOptions::default(),
                fmt: OutputFormat::Npy,
            });
            let (_, body) = parse_npy(&npy);
            let lo = <$ty>::MIN;
            let hi = <$ty>::MAX;
            let expected = [$negative, 2, lo, hi, 7, hi, hi, hi, hi, lo];
            assert_eq!(
                body,
                expected
                    .into_iter()
                    .flat_map(<$ty>::to_le_bytes)
                    .collect::<Vec<_>>()
            );
        }};
    }
    check!(Int8, i8, -2);
    check!(Uint8, u8, 0);
    check!(Int16, i16, -2);
    check!(Uint16, u16, 0);
    check!(Int32, i32, -2);
    check!(Uint32, u32, 0);
    check!(Int64, i64, -2);
    check!(Uint64, u64, 0);
}

#[test]
fn zarr_terrain_nodata_height_not_mutated_by_color_formula() {
    let alg = cogzilla_kernel::DemAlgorithm::TerrainRgb {
        nodata_height: Some(-9999.0),
    };
    let spec = ZarrRenderSpec {
        alg: Some(ZarrAlg::TerrainRgb(alg)),
        color_formula: Some(
            "Gamma RGB 2.0"
                .parse::<cogzilla_kernel::ColorFormula>()
                .unwrap(),
        ),
        ..Default::default()
    };
    let opts = ZarrRenderOpts::default();
    let plane = [100.0_f32, f32::NAN];
    let bytes = encode_zarr_plane_typed(
        &plane,
        2,
        1,
        [0.0, 0.0, 2.0, 1.0],
        4326,
        &opts,
        &spec,
        OutputFormat::RawRgba,
        SampleType::Float32,
        false,
    )
    .expect("zarr terrain encode");
    let expected_nodata = cogzilla_kernel::terrain_missing_rgba(alg);
    assert_eq!(
        &bytes[4..8],
        &expected_nodata,
        "zarr missing terrain pixel must keep exact nodata_height fill unaffected by color_formula"
    );
}

#[test]
fn zarr_hillshade_cpu_npy_header_is_uint8_baseline() {
    let spec = ZarrRenderSpec {
        alg: Some(ZarrAlg::DemStencil {
            alg: cogzilla_kernel::DemAlgorithm::Hillshade {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
            },
            default_rescale: (0.0, 255.0),
            default_cmap: None,
        }),
        ..Default::default()
    };
    let opts = ZarrRenderOpts::default();
    let plane = [100.0_f32; 9];
    let npy = encode_zarr_plane_with_halo_typed(
        &plane,
        1,
        1,
        1,
        [0.0, 0.0, 1.0, 1.0],
        3857,
        &opts,
        &spec,
        OutputFormat::Npy,
        SampleType::Float32,
        false,
    )
    .expect("zarr hillshade npy");
    let (hdr, _) = parse_npy(&npy);
    assert!(
        hdr.contains("'|u1'"),
        "CPU Zarr hillshade NPY must emit uint8 ('|u1'), got header: {hdr}"
    );
    // Shared CPU/GPU scalar NPY sink honors `ZarrAlg::output_dtype` consistently.
    let shared_npy = encode_zarr_scalar_npy_for_spec(&[128.0_f32], 1, 1, &spec, false);
    assert!(parse_npy(&shared_npy).0.contains("'|u1'"));
    let slope_spec = ZarrRenderSpec {
        alg: Some(ZarrAlg::DemStencil {
            alg: cogzilla_kernel::DemAlgorithm::Slope { z_factor: 1.0 },
            default_rescale: (0.0, 90.0),
            default_cmap: None,
        }),
        ..Default::default()
    };
    let slope_npy = encode_zarr_scalar_npy_for_spec(&[12.5_f32], 1, 1, &slope_spec, false);
    assert!(parse_npy(&slope_npy).0.contains("'<f4'"));
}
