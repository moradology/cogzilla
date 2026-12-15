use cogzilla_raster::{Affine2D, AlignedF32Slab, BandData, BlockStats, DecodedBand};
use cogzilla_zarr::{ChunkWindow, ExactInt64Block, ExactInt64BlockData, ZarrCrs, ZarrGrid};

use super::*;

fn regular_geo_wgs84(
    width: u32,
    height: u32,
    origin_x: f64,
    origin_y: f64,
    dx: f64,
    dy: f64,
    lon_0_360: bool,
) -> ZarrGeo {
    let aff = Affine2D {
        a: dx,
        b: 0.0,
        c: origin_x,
        d: 0.0,
        e: dy,
        f: origin_y,
    };
    let x1 = origin_x + dx * (width as f64);
    let y1 = origin_y + dy * (height as f64);
    ZarrGeo {
        crs: ZarrCrs {
            model: CrsModel::WGS84,
            epsg: Some(4326),
            description: "EPSG:4326".to_string(),
        },
        grid: ZarrGrid::Regular(aff),
        width,
        height,
        bounds: [
            origin_x.min(x1),
            origin_y.min(y1),
            origin_x.max(x1),
            origin_y.max(y1),
        ],
        x_dim: "lon".to_string(),
        y_dim: "lat".to_string(),
        lon_0_360,
        lon_wrap_shift: 0,
    }
}

fn make_f32_band(width: u32, height: u32, vals: &[f32]) -> DecodedBand {
    let mut slab = AlignedF32Slab::new_uninit(vals.len());
    slab.as_mut_slice().copy_from_slice(vals);
    DecodedBand {
        width,
        height,
        data: BandData::F32(slab),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: vals.iter().all(|v| v.is_finite()),
            min: vals.iter().copied().fold(f32::INFINITY, f32::min),
            max: vals.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        },
    }
}

#[test]
fn zarr_resample_pad_covers_nearest_lanczos_reductions_widened_and_non_finite() {
    assert_eq!(zarr_resample_pad(ResampleMode::Nearest, 1.0, 1.0), (2, 2));
    assert_eq!(zarr_resample_pad(ResampleMode::Bilinear, 1.0, 1.0), (2, 2));
    assert_eq!(zarr_resample_pad(ResampleMode::Lanczos, 1.0, 1.0), (3, 3));

    // Non-finite scale safely defaults to 1.0.
    assert_eq!(
        zarr_resample_pad(ResampleMode::Bilinear, f32::NAN, f32::INFINITY),
        (2, 2)
    );

    // Footprint reduction modes scale as ceil(0.5 * s) + 1 (min 2).
    for mode in [
        ResampleMode::Average,
        ResampleMode::Min,
        ResampleMode::Max,
        ResampleMode::Sum,
        ResampleMode::Rms,
        ResampleMode::Med,
        ResampleMode::Q1,
        ResampleMode::Q3,
        ResampleMode::Mode,
    ] {
        assert_eq!(zarr_resample_pad(mode, 6.0, 4.0), (4, 3));
    }

    // Widened downsampling kernels grow beyond baseline padding.
    let (wx, wy) = zarr_resample_pad(ResampleMode::Bilinear, 8.0, 1.0);
    assert!(wx > 2, "expected widened x pad > 2, got {wx}");
    assert_eq!(wy, 2);
}

#[test]
fn axis_steps_1d_handles_uniform_nonuniform_branch_cuts_and_nans() {
    // Uniform spacing
    let uniform = axis_steps_1d(&[0.0, 2.0, 4.0, 6.0], 4, 100, 1.0, AxisTopology::Bounded);
    assert_eq!(uniform, vec![2.0, 2.0, 2.0, 2.0]);

    // Non-uniform spacing: interior uses average of left/right diffs
    let nonunif = axis_steps_1d(&[0.0, 1.0, 3.0, 7.0], 4, 100, 1.0, AxisTopology::Bounded);
    assert!((nonunif[0] - 1.0).abs() < 1e-6);
    assert!((nonunif[1] - 1.5).abs() < 1e-6);
    assert!((nonunif[2] - 3.0).abs() < 1e-6);
    assert!((nonunif[3] - 4.0).abs() < 1e-6);

    // Interior branch-cut jump guard (src_dim=100 => jump_thresh=25.0)
    let jump_mid = axis_steps_1d(&[98.0, 99.0, 0.0, 1.0], 4, 100, 1.0, AxisTopology::Bounded);
    assert_eq!(jump_mid, vec![1.0, 1.0, 1.0, 1.0]);

    // Endpoint jump guards (both trailing and leading)
    let jump_tail = axis_steps_1d(&[0.0, 1.0, 99.0], 3, 100, 1.0, AxisTopology::Bounded);
    assert_eq!(jump_tail, vec![1.0, 1.0, 1.0]);
    let jump_head = axis_steps_1d(&[99.0, 1.0, 2.0], 3, 100, 1.0, AxisTopology::Bounded);
    assert_eq!(jump_head, vec![1.0, 1.0, 1.0]);

    // Isolated finite value and NaN entries fall back cleanly.
    let with_nans = axis_steps_1d(
        &[f32::NAN, 5.0, f32::NAN],
        3,
        100,
        2.5,
        AxisTopology::Bounded,
    );
    assert_eq!(with_nans, vec![2.5, 2.5, 2.5]);

    // Unusable fallback (0.0) clamps to 1.0.
    let bad_fb = axis_steps_1d(&[5.0], 1, 100, 0.0, AxisTopology::Bounded);
    assert_eq!(bad_fb, vec![1.0]);
}

#[test]
fn exact2d_pixel_scale_handles_affine_rotated_jumps_and_nans() {
    // 3x3 affine grid: u = 2*px, v = 3*py
    let mut u_map = Vec::new();
    let mut v_map = Vec::new();
    for py in 0..3 {
        for px in 0..3 {
            u_map.push((px * 2) as f32);
            v_map.push((py * 3) as f32);
        }
    }
    let (sx, sy) = exact2d_pixel_scale(
        &u_map,
        &v_map,
        3,
        3,
        1,
        1,
        100,
        100,
        (1.0, 1.0),
        AxisTopology::Bounded,
    );
    assert!((sx - 2.0).abs() < 1e-5);
    assert!((sy - 3.0).abs() < 1e-5);

    // 90-degree rotated grid: u = 2*py, v = 3*px
    let mut ru = Vec::new();
    let mut rv = Vec::new();
    for py in 0..3 {
        for px in 0..3 {
            ru.push((py * 2) as f32);
            rv.push((px * 3) as f32);
        }
    }
    let (rsx, rsy) = exact2d_pixel_scale(
        &ru,
        &rv,
        3,
        3,
        1,
        1,
        100,
        100,
        (1.0, 1.0),
        AxisTopology::Bounded,
    );
    assert!((rsx - 2.0).abs() < 1e-5);
    assert!((rsy - 3.0).abs() < 1e-5);

    // Seam jump across x in u_map is suppressed by diff_2d_axis.
    let seam_u = vec![
        98.0, 99.0, 0.0, 1.0, // row 0
        98.0, 99.0, 0.0, 1.0, // row 1
    ];
    let seam_v = vec![
        0.0, 0.0, 0.0, 0.0, // row 0
        1.0, 1.0, 1.0, 1.0, // row 1
    ];
    let (ssx, ssy) = exact2d_pixel_scale(
        &seam_u,
        &seam_v,
        4,
        2,
        1,
        0,
        100,
        100,
        (1.0, 1.0),
        AxisTopology::Bounded,
    );
    assert!((ssx - 1.0).abs() < 1e-5);
    assert!((ssy - 1.0).abs() < 1e-5);

    // Isolated finite pixel with NaN neighbors falls back to provided fallback.
    let nan_u = vec![f32::NAN; 9];
    let nan_v = vec![f32::NAN; 9];
    let (fx, fy) = exact2d_pixel_scale(
        &nan_u,
        &nan_v,
        3,
        3,
        1,
        1,
        100,
        100,
        (4.0, 5.0),
        AxisTopology::Bounded,
    );
    assert_eq!((fx, fy), (4.0, 5.0));
}

#[test]
fn zarr_rect_coords_cpu_samplers_and_bbox_source_variants() {
    let band = make_f32_band(2, 2, &[10.0, 20.0, 30.0, 40.0]);
    let blocks = [Some(&band)];
    let src = BandSource::try_new(2, 2, 2, 2, 0, 0, 1, 1, &blocks).expect("band source");

    // Separable
    let sep = ZarrRectCoords::Separable {
        u_cols: vec![0.0, 1.0],
        v_rows: vec![0.0, 1.0],
    };
    assert_eq!(
        sep.max_scale(2, 2, (2, 2), AxisTopology::Bounded, (1.0, 1.0)),
        (1.0, 1.0)
    );
    assert_eq!(
        sep.sample_plane_cpu(&src, 2, 2, ResampleMode::Nearest, None),
        vec![10.0, 20.0, 30.0, 40.0]
    );
    assert_eq!(
        sep.sample_plane_cpu_f64(&src, 2, 2, ResampleMode::Nearest),
        vec![10.0, 20.0, 30.0, 40.0]
    );
    assert!(matches!(
        sep.as_bbox_coord_source(2, 2),
        crate::gpu::BboxCoordSource::Separable { .. }
    ));

    // SeparableMasked: enable only pixels 0 and 3 (bitmask 0b1001 = 9)
    let masked = ZarrRectCoords::SeparableMasked {
        u_cols: vec![0.0, 1.0],
        v_rows: vec![0.0, 1.0],
        mask_bits: vec![0b1001],
    };
    let masked_out = masked.sample_plane_cpu(&src, 2, 2, ResampleMode::Nearest, None);
    assert!((masked_out[0] - 10.0).abs() < 1e-5);
    assert!(masked_out[1].is_nan());
    assert!(masked_out[2].is_nan());
    assert!((masked_out[3] - 40.0).abs() < 1e-5);
    assert!(matches!(
        masked.as_bbox_coord_source(2, 2),
        crate::gpu::BboxCoordSource::SeparableMasked { .. }
    ));

    // Exact2D
    let exact = ZarrRectCoords::Exact2D {
        u_map: vec![1.0, 0.0, f32::NAN, 1.0],
        v_map: vec![0.0, 1.0, 0.0, 1.0],
    };
    let exact_out = exact.sample_plane_cpu(&src, 2, 2, ResampleMode::Nearest, None);
    assert!((exact_out[0] - 20.0).abs() < 1e-5);
    assert!((exact_out[1] - 30.0).abs() < 1e-5);
    assert!(exact_out[2].is_nan());
    assert!((exact_out[3] - 40.0).abs() < 1e-5);
    assert!(matches!(
        exact.as_bbox_coord_source(2, 2),
        crate::gpu::BboxCoordSource::Exact2D { .. }
    ));
}

#[test]
fn sample_plane_cpu_exact_int64_preserves_64bit_precision_and_nodata() {
    let big_i64_a = (1i64 << 55) + 7;
    let big_i64_b = -(1i64 << 56) - 19;
    let nodata_i64 = -9999i64;
    let win_i64 = ZarrExactInt64Window::new(
        ChunkWindow {
            ifd_w: 2,
            ifd_h: 2,
            tile_w: 2,
            tile_h: 2,
            tx0: 0,
            ty0: 0,
            grid_w: 1,
            grid_h: 1,
        },
        SampleType::Int64,
        vec![Some(ExactInt64Block {
            data: ExactInt64BlockData::I64 {
                data: vec![big_i64_a, nodata_i64, big_i64_b, 42].into_boxed_slice(),
                nodata: vec![nodata_i64],
                nodata_override: None,
            },
            width: 2,
            height: 2,
        })],
    );

    let coords = ZarrRectCoords::SeparableMasked {
        u_cols: vec![0.0, 1.0],
        v_rows: vec![0.0, 1.0],
        mask_bits: vec![0b0111], // pixel 3 masked out
    };
    match coords.sample_plane_cpu_exact_int64(&win_i64, 2, 2) {
        ZarrExactInt64Plane::I64 { vals, valid } => {
            assert_eq!(vals, vec![big_i64_a, 0, big_i64_b, 0]);
            assert_eq!(valid, vec![true, false, true, false]);
        }
        ZarrExactInt64Plane::U64 { .. } => panic!("expected I64 plane"),
    }

    let big_u64 = (1u64 << 60) + 13;
    let win_u64 = ZarrExactInt64Window::new(
        ChunkWindow {
            ifd_w: 2,
            ifd_h: 1,
            tile_w: 2,
            tile_h: 1,
            tx0: 0,
            ty0: 0,
            grid_w: 1,
            grid_h: 1,
        },
        SampleType::Uint64,
        vec![Some(ExactInt64Block {
            data: ExactInt64BlockData::U64 {
                data: vec![big_u64, u64::MAX].into_boxed_slice(),
                nodata: vec![u64::MAX],
                nodata_override: None,
            },
            width: 2,
            height: 1,
        })],
    );
    let sep = ZarrRectCoords::Separable {
        u_cols: vec![0.0, 1.0],
        v_rows: vec![0.0],
    };
    match sep.sample_plane_cpu_exact_int64(&win_u64, 2, 1) {
        ZarrExactInt64Plane::U64 { vals, valid } => {
            assert_eq!(vals, vec![big_u64, 0]);
            assert_eq!(valid, vec![true, false]);
        }
        ZarrExactInt64Plane::I64 { .. } => panic!("expected U64 plane"),
    }
}

#[test]
fn irregular_axis_max_uses_mapped_cell_edges() {
    let xs: Vec<f64> = std::iter::once(0.0)
        .chain((10..=20).map(|v| f64::from(v) / 10.0))
        .collect();
    let mut geo = regular_geo_wgs84(12, 2, -0.5, 1.5, 1.0, -1.0, false);
    geo.grid = ZarrGrid::Rectilinear1D(cogzilla_zarr::RectilinearGrid {
        x: cogzilla_zarr::RectilinearAxis::from_centers("x", &xs).unwrap(),
        y: cogzilla_zarr::RectilinearAxis::from_centers("y", &[1.0, 0.0]).unwrap(),
    });
    geo.bounds = [-0.5, -0.5, 2.05, 1.5];
    let built = build_zarr_rect_coords(&ZarrRectCoordsParams {
        geo: &geo,
        dst_crs: &CrsModel::WGS84,
        dst_bounds: [-0.5, -0.5, 2.5, 1.5],
        out_w: 3,
        out_h: 2,
        halo: 0,
        poly_mask: None,
        resample: ResampleMode::Max,
    })
    .unwrap()
    .unwrap();
    let mut vals = vec![0.0; 24];
    vals[4] = 100.0; // x = 1.3 falls within the middle cell [0.5, 1.5].
    vals[7] = 200.0; // x = 1.6 belongs to the last cell.
    let band = make_f32_band(12, 2, &vals);
    let blocks = [Some(&band)];
    let src = BandSource::try_new(12, 2, 12, 2, 0, 0, 1, 1, &blocks).unwrap();
    assert_eq!(
        built.sample_plane_cpu(&src, ResampleMode::Max, None)[..3],
        [0.0, 100.0, 200.0]
    );
    assert_eq!(
        built.sample_plane_cpu_f64(&src, ResampleMode::Max)[..3],
        [0.0, 100.0, 200.0]
    );
}

#[test]
fn build_zarr_rect_coords_estimates_1x1_fallback_scale_and_expands_window() {
    let geo = regular_geo_wgs84(16, 16, 0.0, 16.0, 1.0, -1.0, true);

    // Disjoint bounds return Ok(None).
    let disjoint = build_zarr_rect_coords(&ZarrRectCoordsParams {
        dst_crs: &CrsModel::WGS84,
        dst_bounds: [100.0, 100.0, 110.0, 110.0],
        geo: &geo,
        out_w: 4,
        out_h: 4,
        halo: 0,
        poly_mask: None,
        resample: ResampleMode::Nearest,
    })
    .expect("no error");
    assert!(disjoint.is_none());

    // 1x1 output over a 6x4 source sub-region triggers estimate_fallback_scale.
    let single = build_zarr_rect_coords(&ZarrRectCoordsParams {
        dst_crs: &CrsModel::WGS84,
        dst_bounds: [5.0, 6.0, 11.0, 10.0],
        geo: &geo,
        out_w: 1,
        out_h: 1,
        halo: 0,
        poly_mask: None,
        resample: ResampleMode::Average,
    })
    .expect("ok")
    .expect("built");

    assert!(single.lon_wrap_shift);
    assert_eq!((single.grid_w, single.grid_h), (1, 1));
    assert!((single.fallback_scale.0 - 6.0).abs() < 1e-4);
    assert!((single.fallback_scale.1 - 4.0).abs() < 1e-4);
    // Average with sx=6 => pad_x=4 (extra=2), sy=4 => pad_y=3 (extra=1).
    assert!(single.wx0 < single.wx1 && single.wx1 <= 16);
    assert!(single.wy0 < single.wy1 && single.wy1 <= 16);

    // End-to-end sample_plane_cpu & sample_plane_cpu_f64 via BuiltZarrRectCoords.
    let vals: Vec<f32> = (0..256).map(|i| i as f32).collect();
    let band = make_f32_band(16, 16, &vals);
    let blocks = [Some(&band)];
    let src = BandSource::try_new(16, 16, 16, 16, 0, 0, 1, 1, &blocks).expect("src");
    let p32 = single.sample_plane_cpu(&src, ResampleMode::Nearest, None);
    let p64 = single.sample_plane_cpu_f64(&src, ResampleMode::Nearest);
    assert_eq!(p32.len(), 1);
    assert_eq!(p64.len(), 1);
    assert!(p32[0].is_finite() && (p32[0] as f64 - p64[0]).abs() < 1e-5);
}

#[test]
fn window_layout_validates_dimensions_slices_halos_and_overflow() {
    let layout = WindowLayout::new(4, 3, 1).expect("valid 4x3 halo=1 layout");
    assert_eq!(layout.core_w(), 4);
    assert_eq!(layout.core_h(), 3);
    assert_eq!(layout.halo(), 1);
    assert_eq!(layout.sampled_w(), 6);
    assert_eq!(layout.sampled_h(), 5);
    assert_eq!(layout.stride(), 6);
    assert_eq!(layout.sampled_len(), 30);
    assert_eq!(layout.core_len(), 12);

    // Overflow checks: 2*halo overflow, core+2*halo overflow, and area multiplication overflow.
    assert!(matches!(
        WindowLayout::new(1, 1, usize::MAX / 2 + 1),
        Err(WindowLayoutError::Overflow { .. })
    ));
    assert!(matches!(
        WindowLayout::new(usize::MAX, 1, 1),
        Err(WindowLayoutError::Overflow { .. })
    ));
    assert!(matches!(
        WindowLayout::new(usize::MAX / 2, 3, 0),
        Err(WindowLayoutError::Overflow { .. })
    ));

    // PaddedPlane rejects short and oversized slices as well as halo mismatch.
    let short = vec![0.0_f32; 29];
    assert_eq!(
        PaddedPlane::new(&short, layout).unwrap_err(),
        WindowLayoutError::LengthMismatch {
            expected: 30,
            actual: 29,
        }
    );
    let long = vec![0.0_f32; 31];
    assert_eq!(
        PaddedPlane::new(&long, layout).unwrap_err(),
        WindowLayoutError::LengthMismatch {
            expected: 30,
            actual: 31,
        }
    );
    let exact = vec![1.0_f32; 30];
    assert_eq!(
        PaddedPlane::with_halo(&exact, layout, 2).unwrap_err(),
        WindowLayoutError::HaloMismatch {
            expected: 2,
            actual: 1,
        }
    );
    let padded = PaddedPlane::with_halo(&exact, layout, 1).expect("valid padded plane");
    assert_eq!(padded.as_slice().len(), 30);
    assert_eq!(padded.layout(), layout);

    // CorePlane validates length on from_vec and allocates exact core_len on new_nan.
    let core_nan = CorePlane::new_nan(layout);
    assert_eq!(core_nan.as_slice().len(), 12);
    assert!(core_nan.as_slice().iter().all(|v| v.is_nan()));
    assert_eq!(
        CorePlane::from_vec(vec![0.0_f32; 11], layout).unwrap_err(),
        WindowLayoutError::LengthMismatch {
            expected: 12,
            actual: 11,
        }
    );

    // BuiltZarrRectCoords carries the checked WindowLayout matching grid_w/grid_h.
    let geo = regular_geo_wgs84(10, 5, 0.0, 5.0, 1.0, -1.0, false);
    let built = build_zarr_rect_coords(&ZarrRectCoordsParams {
        dst_crs: &CrsModel::WGS84,
        dst_bounds: [1.0, 1.0, 5.0, 4.0],
        geo: &geo,
        out_w: 4,
        out_h: 3,
        halo: 1,
        poly_mask: None,
        resample: ResampleMode::Nearest,
    })
    .expect("ok")
    .expect("built");
    assert_eq!(built.layout, layout);
    assert_eq!(built.grid_w, built.layout.sampled_w());
    assert_eq!(built.grid_h, built.layout.sampled_h());
}

#[test]
fn periodic_stencils_and_bounded_longitude_controls() {
    let band = make_f32_band(2, 2, &[0., 100., 0., 100.]);
    let blocks = [Some(&band)];
    let bounded = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &blocks);
    let topo = AxisTopology::Periodic {
        period: 360.,
        unique_samples: 2,
    };
    assert_eq!(
        sample_f64_scaled(&bounded, 1.25, 0.5, 1., 1., ResampleMode::Bilinear),
        100.
    );
    let src = bounded.with_x_topology(topo);
    for mode in [ResampleMode::Bilinear, ResampleMode::Average] {
        assert_eq!(sample_f64_scaled(&src, 1.25, 0.5, 1., 1., mode), 75.);
        assert_eq!(sample_general_scaled(&src, -0.25, 0.5, 1., 1., mode), 25.);
    }
    assert_eq!(
        axis_steps_1d(&[1.375, -0.375], 2, 2, 1., topo),
        [0.25, 0.25]
    );
    let clamped = regular_geo_wgs84(1440, 2, -180.125, 1., 0.25, -1., false);
    let (col, _) = clamped.crs_to_pixel(179.96, 0.).unwrap();
    assert_eq!(col.floor(), 1439.);
    assert_eq!(clamped.x_topology(), AxisTopology::Bounded);
    let shifted = regular_geo_wgs84(360, 2, -360., 1., 1., -1., false);
    assert_eq!(shifted.crs_to_pixel(-270., 0.), Some((90., 1.)));
    assert_eq!(shifted.crs_to_pixel(90., 0.), Some((90., 1.)));
    let regional = regular_geo_wgs84(20, 2, 170., 1., 1., -1., true);
    assert_eq!(regional.x_topology(), AxisTopology::Bounded);
    assert_eq!(regional.crs_to_pixel(-175., 0.), Some((15., 1.)));
}
