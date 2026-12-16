use super::*;
use cogzilla_raster::{AlignedF32Slab, BandData, BlockStats, ComplexMode};

fn make_f32_band(w: u32, h: u32, values: &[f32]) -> DecodedBand {
    assert_eq!(values.len(), (w * h) as usize);
    let mut slab = AlignedF32Slab::filled(values.len(), 0.0);
    slab.as_mut_slice().copy_from_slice(values);
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut any_nan = false;
    let mut any_fin = false;
    for &v in values {
        if v.is_nan() {
            any_nan = true;
        } else {
            any_fin = true;
            min = min.min(v);
            max = max.max(v);
        }
    }
    DecodedBand {
        data: BandData::F32(slab),
        width: w,
        height: h,
        stats: BlockStats {
            all_nodata: !any_fin,
            no_nodata: !any_nan,
            min: if any_fin { min } else { 0.0 },
            max: if any_fin { max } else { 0.0 },
        },
    }
}

fn make_const_band(w: u32, h: u32, val: f32) -> DecodedBand {
    make_f32_band(w, h, &vec![val; (w * h) as usize])
}

fn make_complex_band(w: u32, h: u32, re_vals: &[f32], im_vals: &[f32]) -> DecodedBand {
    assert_eq!(re_vals.len(), (w * h) as usize);
    assert_eq!(im_vals.len(), (w * h) as usize);
    let mut re = AlignedF32Slab::filled(re_vals.len(), 0.0);
    let mut im = AlignedF32Slab::filled(im_vals.len(), 0.0);
    re.as_mut_slice().copy_from_slice(re_vals);
    im.as_mut_slice().copy_from_slice(im_vals);
    DecodedBand {
        data: BandData::ComplexF32 { re, im },
        width: w,
        height: h,
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 0.0,
            max: 1.0,
        },
    }
}

fn default_params<'a>(
    w: usize,
    h: usize,
    ifd_w: u32,
    ifd_h: u32,
    coord_map: &'a BboxCoordMap,
    cog_tiles: &'a [Vec<Option<Arc<DecodedTile>>>],
) -> BboxSamplerParams<'a> {
    BboxSamplerParams {
        probe: Default::default(),
        w,
        h,
        ifd_width: ifd_w,
        ifd_height: ifd_h,
        ifd_tile_width: ifd_w,
        ifd_tile_height: ifd_h,
        tx0: 0,
        ty0: 0,
        grid_w: 1,
        grid_h: 1,
        num_cogs: cog_tiles.len(),
        is_single_planar: false,
        planar_bands: &[],
        band_scale_offsets: &[],
        apply_source_unscale: false,
        nodata_override: None,
        resample: ResampleMode::Nearest,
        direct_grid: false,
        integer_source: false,
        footprint_sx: 1.0,
        footprint_sy: 1.0,
        oblique: None,
        widen_kernel: false,
        native_dem_dxy: None,
        dlx: 1.0,
        dly: 1.0,
        ground_meters_scale: None,
        is_geographic_crs: false,
        coord_map,
        halo_ring: None,
        cog_tiles,
    }
}

#[test]
fn sample_halo_ring_with_extrapolates_separable_rotated_and_1x1() {
    // 3x2 separable grid: u = [10, 12, 14], v = [20, 23] with halo = 2
    let sep = BboxCoordMap::Separable {
        u_cols: vec![10.0, 12.0, 14.0],
        v_rows: vec![20.0, 23.0],
    };
    let halo = 2usize;
    let (w, h) = (3usize, 2usize);
    let rw = w + 2 * halo;
    let rh = h + 2 * halo;
    // Encode (u, v) uniquely as u * 1000.0 + v
    let ring = sample_halo_ring_with(w, h, &sep, None, halo, |_, u, v| u * 1000.0 + v);
    assert_eq!(ring.len(), rw * rh);
    for ry in 0..rh {
        let expected_v = 20.0 + (ry as isize - halo as isize) as f32 * 3.0;
        for rx in 0..rw {
            let expected_u = 10.0 + (rx as isize - halo as isize) as f32 * 2.0;
            let expected = expected_u * 1000.0 + expected_v;
            let got = ring[ry * rw + rx];
            assert!(
                (got - expected).abs() < 1e-3,
                "sep mismatch at ({rx},{ry}): got {got}, expected {expected}"
            );
        }
    }

    // Rotated/sheared Exact2D: u(x,y) = 1 + 2x + 0.5y, v(x,y) = 5 - 0.25x + 3y
    let (ew, eh) = (2usize, 2usize);
    let mut u_map = Vec::with_capacity(ew * eh);
    let mut v_map = Vec::with_capacity(ew * eh);
    for py in 0..eh {
        for px in 0..ew {
            u_map.push(1.0 + 2.0 * px as f32 + 0.5 * py as f32);
            v_map.push(5.0 - 0.25 * px as f32 + 3.0 * py as f32);
        }
    }
    let exact = BboxCoordMap::Exact2D { u_map, v_map };
    let h_exact = 1usize;
    let rw_e = ew + 2 * h_exact;
    let rh_e = eh + 2 * h_exact;
    let ring_e = sample_halo_ring_with(ew, eh, &exact, None, h_exact, |_, u, v| u * 100.0 + v);
    for ry in 0..rh_e {
        let sy = ry as f32 - h_exact as f32;
        for rx in 0..rw_e {
            let sx = rx as f32 - h_exact as f32;
            let eu = 1.0 + 2.0 * sx + 0.5 * sy;
            let ev = 5.0 - 0.25 * sx + 3.0 * sy;
            let expected = eu * 100.0 + ev;
            let got = ring_e[ry * rw_e + rx];
            assert!(
                (got - expected).abs() < 1e-3,
                "rotated mismatch at ({rx},{ry}): got {got}, expected {expected}"
            );
        }
    }

    // Degenerate 1x1 image: all halo pixels clamp/repeat the single (u0, v0)
    let one = BboxCoordMap::Separable {
        u_cols: vec![7.5],
        v_rows: vec![-2.5],
    };
    let ring_1 = sample_halo_ring_with(1, 1, &one, None, 1, |_, u, v| u * 10.0 + v);
    assert_eq!(ring_1.len(), 9);
    for &val in &ring_1 {
        assert!((val - 72.5).abs() < 1e-5, "got {val}");
    }
}

#[test]
fn band_refs_handles_chunky_planar_and_multi_cog_layouts_and_unscale() {
    let cmap = BboxCoordMap::Separable {
        u_cols: vec![0.0, 1.0],
        v_rows: vec![0.0, 1.0],
    };
    let scale_offsets = [(2.0f64, 10.0f64), (0.5, -3.0)];

    // 1. Single-COG chunky with 2 bands
    let chunky_tile = Arc::new(DecodedTile {
        bands: vec![make_const_band(2, 2, 5.0), make_const_band(2, 2, 9.0)],
    });
    let chunky_tiles = vec![vec![Some(chunky_tile)]];
    let mut p = default_params(2, 2, 2, 2, &cmap, &chunky_tiles);
    p.band_scale_offsets = &scale_offsets;
    p.apply_source_unscale = false;
    let sampler_no_unscale = BboxSampler::new(p);
    let (r1, so1) = sampler_no_unscale.band_refs(1);
    assert_eq!(so1, (1.0, 0.0));
    assert_eq!(r1[0].unwrap().data.get_f32(0), 5.0);
    let (r3, _) = sampler_no_unscale.band_refs(3);
    assert!(r3[0].is_none());

    let mut p2 = default_params(2, 2, 2, 2, &cmap, &chunky_tiles);
    p2.band_scale_offsets = &scale_offsets;
    p2.apply_source_unscale = true;
    let sampler_unscale = BboxSampler::new(p2);
    let (r2, so2) = sampler_unscale.band_refs(2);
    assert_eq!(so2, (0.5, -3.0));
    assert_eq!(r2[0].unwrap().data.get_f32(0), 9.0);
    // Out-of-bounds scale_offset falls back to (1.0, 0.0)
    assert_eq!(sampler_unscale.band_refs(4).1, (1.0, 0.0));

    // 2. Single-COG planar with grid_len = 2 and planar_bands = [0, 2] (bands 1 and 3)
    let planar_tiles = vec![vec![
        Some(Arc::new(DecodedTile {
            bands: vec![make_const_band(2, 2, 11.0)],
        })),
        Some(Arc::new(DecodedTile {
            bands: vec![make_const_band(2, 2, 12.0)],
        })),
        Some(Arc::new(DecodedTile {
            bands: vec![make_const_band(2, 2, 31.0)],
        })),
        Some(Arc::new(DecodedTile {
            bands: vec![make_const_band(2, 2, 32.0)],
        })),
    ]];
    let planar_bands = [0u16, 2u16];
    let mut pp = default_params(2, 2, 4, 2, &cmap, &planar_tiles);
    pp.ifd_tile_width = 2;
    pp.ifd_tile_height = 2;
    pp.grid_w = 2;
    pp.grid_h = 1;
    pp.is_single_planar = true;
    pp.planar_bands = &planar_bands;
    let sampler_planar = BboxSampler::new(pp);
    let (pb1, _) = sampler_planar.band_refs(1);
    assert_eq!(pb1.len(), 2);
    assert_eq!(pb1[0].unwrap().data.get_f32(0), 11.0);
    assert_eq!(pb1[1].unwrap().data.get_f32(0), 12.0);
    let (pb3, _) = sampler_planar.band_refs(3);
    assert_eq!(pb3[0].unwrap().data.get_f32(0), 31.0);
    assert_eq!(pb3[1].unwrap().data.get_f32(0), 32.0);
    // Band 2 (b0=1) not in planar_bands -> all None
    let (pb2, _) = sampler_planar.band_refs(2);
    assert_eq!(pb2.len(), 2);
    assert!(pb2.iter().all(Option::is_none));

    // 3. Multi-COG (2 COGs)
    let multi_tiles = vec![
        vec![Some(Arc::new(DecodedTile {
            bands: vec![make_const_band(2, 2, 100.0)],
        }))],
        vec![Some(Arc::new(DecodedTile {
            bands: vec![make_const_band(2, 2, 200.0)],
        }))],
    ];
    let mut mp = default_params(2, 2, 2, 2, &cmap, &multi_tiles);
    mp.band_scale_offsets = &scale_offsets;
    mp.apply_source_unscale = true;
    let sampler_multi = BboxSampler::new(mp);
    let (m1, mso1) = sampler_multi.band_refs(1);
    assert_eq!(mso1, (2.0, 10.0));
    assert_eq!(m1[0].unwrap().data.get_f32(0), 100.0);
    let (m2, mso2) = sampler_multi.band_refs(2);
    assert_eq!(mso2, (0.5, -3.0));
    assert_eq!(m2[0].unwrap().data.get_f32(0), 200.0);
    // Clamps slot to num_cogs - 1 when b_1based > num_cogs
    let (m5, mso5) = sampler_multi.band_refs(5);
    assert_eq!(mso5, (0.5, -3.0));
    assert_eq!(m5[0].unwrap().data.get_f32(0), 200.0);
}

#[test]
fn fixed_point_sampling_at_cell_and_raster_edges() {
    let map = BboxCoordMap::Exact2D {
        u_map: vec![0.0],
        v_map: vec![0.0],
    };
    let tiles = vec![vec![Some(Arc::new(DecodedTile {
        bands: vec![make_f32_band(1, 1, &[7.0])],
    }))]];
    let sampler = BboxSampler::new(default_params(1, 1, 1, 1, &map, &tiles));
    let refs = sampler.band_refs(1);
    let src = sampler.make_src(&refs);
    assert_eq!(
        sampler.sample_mode(&src, -0.5, 0.0, ResampleMode::Bilinear),
        7.0
    );
    assert!(
        sampler
            .sample_mode(&src, -0.75, 0.0, ResampleMode::Bilinear)
            .is_nan()
    );
    let lo = 0.5_f32.next_down();
    assert_eq!(NearestGrid::nearest_index(lo, 1), 0);
    assert_eq!(
        sampler.sample_mode(&src, lo, 0.0, ResampleMode::Nearest),
        7.0
    );
}

#[test]
fn fixed_separable_cubic_falls_back_on_a_missing_tap() {
    let map = BboxCoordMap::Separable {
        u_cols: vec![1.5],
        v_rows: vec![0.0],
    };
    let band = make_f32_band(4, 1, &[f32::NAN, 0.0, 16.0, 0.0]);
    let tiles = vec![vec![Some(Arc::new(DecodedTile { bands: vec![band] }))]];
    let mut params = default_params(1, 1, 4, 1, &map, &tiles);
    params.resample = ResampleMode::Cubic;
    let sampler = BboxSampler::new(params);
    let refs = sampler.band_refs(1);
    let src = sampler.make_src(&refs);
    assert_eq!(sampler.sample(&src, 1.5, 0.0), 8.0);
}

#[test]
fn sample_mode_covers_nonfinite_nearest_bilinear_partial_nan_cubic_widened_and_complex() {
    // 4x4 ramp: val(x, y) = 10*y + x, with (3, 3) set to NaN for partial-NaN bilinear test
    let mut ramp = Vec::with_capacity(16);
    for y in 0..4 {
        for x in 0..4 {
            ramp.push((y * 10 + x) as f32);
        }
    }
    ramp[3 * 4 + 3] = f32::NAN;
    let tile = Arc::new(DecodedTile {
        bands: vec![make_f32_band(4, 4, &ramp)],
    });
    let tiles = vec![vec![Some(tile)]];
    let exact_cmap = BboxCoordMap::Exact2D {
        u_map: vec![0.0, 1.0, 0.0, 1.0],
        v_map: vec![0.0, 0.0, 1.0, 1.0],
    };

    // Unwidened Exact2D sampler
    let mut p = default_params(2, 2, 4, 4, &exact_cmap, &tiles);
    p.resample = ResampleMode::Bilinear;
    let sampler = BboxSampler::new(p);
    let refs = sampler.band_refs(1);
    let src = sampler.make_src(&refs);

    // Non-finite coords -> NaN
    assert!(sampler.sample(&src, f32::NAN, 1.0).is_nan());
    assert!(sampler.sample(&src, 1.0, f32::INFINITY).is_nan());
    assert!(sampler.plane_of(&src).is_none());

    // Nearest inbounds & out-of-bounds
    assert_eq!(
        sampler.sample_mode(&src, 1.4, 2.2, ResampleMode::Nearest),
        21.0
    );
    assert!(
        sampler
            .sample_mode(&src, -2.0, 0.0, ResampleMode::Nearest)
            .is_nan()
    );

    // Nearest with nodata_override
    let mut p_nd = default_params(2, 2, 4, 4, &exact_cmap, &tiles);
    p_nd.nodata_override = Some(21.0);
    let sampler_nd = BboxSampler::new(p_nd);
    let refs_nd = sampler_nd.band_refs(1);
    let src_nd = sampler_nd.make_src(&refs_nd);
    assert!(
        sampler_nd
            .sample_mode(&src_nd, 1.0, 2.0, ResampleMode::Nearest)
            .is_nan()
    );
    assert_eq!(
        sampler_nd.sample_mode(&src_nd, 2.0, 2.0, ResampleMode::Nearest),
        22.0
    );

    // Bilinear exact inbounds: at (0.5, 0.5), avg of (0, 1, 10, 11) = 5.5
    let b_mid = sampler.sample_mode(&src, 0.5, 0.5, ResampleMode::Bilinear);
    assert!((b_mid - 5.5).abs() < 1e-5, "got {b_mid}");

    // Bilinear partial NaN at (2.2, 2.2): (3,3) is NaN with weight 0.2*0.2 = 0.04 < 0.5 -> valid weighted avg
    let b_partial_ok = sampler.sample_mode(&src, 2.2, 2.2, ResampleMode::Bilinear);
    assert!(
        b_partial_ok.is_finite(),
        "expected finite partial bilinear, got {b_partial_ok}"
    );
    // At (2.9, 2.9): (3,3) is NaN with weight 0.81 > 0.5 -> wsum = 0.19 < 0.5 * wtot -> NaN
    let b_partial_nan = sampler.sample_mode(&src, 2.9, 2.9, ResampleMode::Bilinear);
    assert!(
        b_partial_nan.is_nan(),
        "expected NaN when NaN weight > 0.5, got {b_partial_nan}"
    );

    // Unwidened Cubic & Average fallback
    let c_val = sampler.sample_mode(&src, 1.5, 1.5, ResampleMode::Cubic);
    assert!((c_val - 16.5).abs() < 1e-2, "got {c_val}");
    let avg_val = sampler.sample_mode(&src, 1.5, 1.5, ResampleMode::Average);
    assert!(avg_val.is_finite(), "got {avg_val}");

    // Separable + Bilinear -> activates WidenedSampler with cached grid_plane
    let sep_cmap = BboxCoordMap::Separable {
        u_cols: vec![0.5, 1.5],
        v_rows: vec![0.5, 1.5],
    };
    let mut p_sep = default_params(2, 2, 4, 4, &sep_cmap, &tiles);
    p_sep.resample = ResampleMode::Bilinear;
    let sampler_sep = BboxSampler::new(p_sep);
    let refs_sep = sampler_sep.band_refs(1);
    let src_sep = sampler_sep.make_src(&refs_sep);
    let plane = sampler_sep
        .plane_of(&src_sep)
        .expect("separable plane cached");
    assert_eq!(plane.len(), 4);
    assert!((plane[0] - 5.5).abs() < 1e-4, "got {}", plane[0]);
    assert!((sampler_sep.sample(&src_sep, 0.5, 0.5) - 5.5).abs() < 1e-4);

    // Exact2D + widen_kernel = true -> uncached WidenedSampler (plane_of is None, sample works)
    let mut p_wide = default_params(2, 2, 4, 4, &exact_cmap, &tiles);
    p_wide.resample = ResampleMode::Bilinear;
    p_wide.widen_kernel = true;
    p_wide.footprint_sx = 2.0;
    p_wide.footprint_sy = 2.0;
    let sampler_wide = BboxSampler::new(p_wide);
    let refs_w = sampler_wide.band_refs(1);
    let src_w = sampler_wide.make_src(&refs_w);
    assert!(sampler_wide.plane_of(&src_w).is_none());
    assert!(sampler_wide.sample(&src_w, 1.0, 1.0).is_finite());

    // Complex band: sample_mode returns amplitude hypot(3, 4) = 5.0
    let ctile = Arc::new(DecodedTile {
        bands: vec![make_complex_band(2, 2, &[3.0; 4], &[4.0; 4])],
    });
    let ctiles = vec![vec![Some(ctile)]];
    let p_c = default_params(2, 2, 2, 2, &exact_cmap, &ctiles);
    let sampler_c = BboxSampler::new(p_c);
    let refs_c = sampler_c.band_refs(1);
    let src_c = sampler_c.make_src(&refs_c);
    assert!((sampler_c.sample(&src_c, 0.0, 0.0) - 5.0).abs() < 1e-5);
}

#[cfg(feature = "expr-vm")]
#[test]
fn dem_dxy_and_dem_math_refs_cache_and_scale_correctly() {
    let cmap = BboxCoordMap::Separable {
        u_cols: vec![0.0, 1.0],
        v_rows: vec![0.0, 1.0],
    };
    let tile = Arc::new(DecodedTile {
        bands: vec![make_const_band(2, 2, 3.0), make_const_band(2, 2, 4.0)],
    });
    let tiles = vec![vec![Some(tile)]];
    let so = [(2.0f64, 1.0f64), (1.0f64, 0.0f64)];
    let mut p = default_params(2, 2, 2, 2, &cmap, &tiles);
    p.band_scale_offsets = &so;
    p.apply_source_unscale = true;
    p.dlx = -0.5;
    p.dly = 0.25;
    p.ground_meters_scale = Some((100.0, 200.0));
    let sampler = BboxSampler::new(p);

    // Slope does NOT use ground_meters_scale -> raw |dlx|, |dly|
    let (dx_s, dy_s) = sampler.dem_dxy(DemAlgorithm::Slope { z_factor: 1.0 });
    assert!((dx_s - 0.5).abs() < 1e-6);
    assert!((dy_s - 0.25).abs() < 1e-6);

    // Curvature DOES use ground_meters_scale -> (0.5 * 100, 0.25 * 200) = (50, 50)
    let (dx_c, dy_c) = sampler.dem_dxy(DemAlgorithm::Curvature {
        kind: cogzilla_raster::CurvatureKind::Mean,
        z_factor: 1.0,
    });
    assert!((dx_c - 50.0).abs() < 1e-5);
    assert!((dy_c - 50.0).abs() < 1e-5);

    // native_dem_dxy overrides dlx/dly
    let mut p_nat = default_params(2, 2, 2, 2, &cmap, &tiles);
    p_nat.native_dem_dxy = Some((3.0, 4.0));
    p_nat.ground_meters_scale = Some((10.0, 10.0));
    let sampler_nat = BboxSampler::new(p_nat);
    assert_eq!(
        sampler_nat.dem_dxy(DemAlgorithm::Slope { z_factor: 1.0 }),
        (3.0, 4.0)
    );
    assert_eq!(
        sampler_nat.dem_dxy(DemAlgorithm::Curvature {
            kind: cogzilla_raster::CurvatureKind::Mean,
            z_factor: 1.0,
        }),
        (30.0, 40.0)
    );

    // Geographic CRS ALWAYS scales by ground_meters_scale (even for Slope / Hillshade)
    let mut p_geo = default_params(2, 2, 2, 2, &cmap, &tiles);
    p_geo.dlx = 0.01;
    p_geo.dly = 0.01;
    p_geo.ground_meters_scale = Some((55_800.0, 111_412.0));
    p_geo.is_geographic_crs = true;
    let sampler_geo = BboxSampler::new(p_geo);
    let (dx_g, dy_g) = sampler_geo.dem_dxy(DemAlgorithm::Slope { z_factor: 1.0 });
    assert!((dx_g - 558.0).abs() < 1e-3);
    assert!((dy_g - 1114.12).abs() < 1e-2);

    // native_dem_dxy on a geographic CRS also applies ground_meters_scale
    let mut p_geo_nat = default_params(2, 2, 2, 2, &cmap, &tiles);
    p_geo_nat.native_dem_dxy = Some((0.01, 0.01));
    p_geo_nat.ground_meters_scale = Some((55_800.0, 111_412.0));
    p_geo_nat.is_geographic_crs = true;
    let sampler_geo_nat = BboxSampler::new(p_geo_nat);
    let (dx_gn, dy_gn) = sampler_geo_nat.dem_dxy(DemAlgorithm::Slope { z_factor: 1.0 });
    assert!((dx_gn - 558.0).abs() < 1e-3);
    assert!((dy_gn - 1114.12).abs() < 1e-2);

    // dem_math_refs: None -> None; Some(b1 + b2) with b1_phys = 3*2+1 = 7, b2 = 4 => 11.0
    assert!(sampler.dem_math_refs(None).is_none());
    let prog1 = ExprProgram::compile("b1 + b2").unwrap();
    let refs1 = sampler.dem_math_refs(Some(&prog1)).unwrap();
    assert!((refs1[0].unwrap().data.get_f32(0) - 11.0).abs() < 1e-5);
    // OnceCell caches first evaluation
    let prog2 = ExprProgram::compile("b1 * 100").unwrap();
    let refs2 = sampler.dem_math_refs(Some(&prog2)).unwrap();
    assert!((refs2[0].unwrap().data.get_f32(0) - 11.0).abs() < 1e-5);
}

#[test]
fn sample_continuous_alpha_detects_binary_vs_intermediate_alpha() {
    let sep_cmap = BboxCoordMap::Separable {
        u_cols: vec![0.0, 1.0],
        v_rows: vec![0.0, 1.0],
    };
    // Binary alpha (0 and 255 only) -> returns None
    let bin_tile = Arc::new(DecodedTile {
        bands: vec![make_f32_band(2, 2, &[0.0, 255.0, 255.0, 0.0])],
    });
    let bin_tiles = vec![vec![Some(bin_tile)]];
    let sampler_bin = BboxSampler::new(default_params(2, 2, 2, 2, &sep_cmap, &bin_tiles));
    assert!(sampler_bin.sample_continuous_alpha(None).is_none());
    assert!(
        sampler_bin
            .sample_continuous_alpha(Some((1, 255.0)))
            .is_none()
    );

    // Intermediate alpha (127.5 out of 255.0) on Exact2D with one NaN coordinate -> 0.0
    let inter_tile = Arc::new(DecodedTile {
        bands: vec![make_f32_band(2, 2, &[0.0, 127.5, 255.0, 64.0])],
    });
    let inter_tiles = vec![vec![Some(inter_tile)]];
    let exact_cmap = BboxCoordMap::Exact2D {
        u_map: vec![0.0, 1.0, 0.0, f32::NAN],
        v_map: vec![0.0, 0.0, 1.0, f32::NAN],
    };
    let sampler_exact = BboxSampler::new(default_params(2, 2, 2, 2, &exact_cmap, &inter_tiles));
    let alpha = sampler_exact
        .sample_continuous_alpha(Some((1, 255.0)))
        .expect("intermediate alpha");
    assert_eq!(alpha.len(), 4);
    assert!((alpha[0] - 0.0).abs() < 1e-4);
    assert!((alpha[1] - 127.5).abs() < 1e-4);
    assert!((alpha[2] - 255.0).abs() < 1e-4);
    assert!((alpha[3] - 0.0).abs() < 1e-4, "NaN coord should map to 0.0");

    // Intermediate alpha on Separable + Bilinear -> exercises plane_of fast path
    let mut p_sep = default_params(2, 2, 2, 2, &sep_cmap, &inter_tiles);
    p_sep.resample = ResampleMode::Bilinear;
    let sampler_sep = BboxSampler::new(p_sep);
    let alpha_sep = sampler_sep
        .sample_continuous_alpha(Some((1, 255.0)))
        .expect("separable intermediate alpha");
    assert_eq!(alpha_sep.len(), 4);
    assert!((alpha_sep[1] - 127.5).abs() < 1e-3);
}

#[cfg(feature = "expr-vm")]
#[test]
fn eval_expr_spectral_dem_complex_speckle_and_pansharpen_planes() {
    // 8x8 tilted elevation ramp z(x,y) = 10*x + 20*y (large enough that halo=2 around [3,4] stays inbounds)
    let mut elev = Vec::with_capacity(64);
    for y in 0..8 {
        for x in 0..8 {
            elev.push((10 * x + 20 * y) as f32);
        }
    }
    let tile = Arc::new(DecodedTile {
        bands: vec![
            make_f32_band(8, 8, &elev),
            make_const_band(8, 8, 20.0),
            make_const_band(8, 8, 60.0),
            make_const_band(8, 8, 40.0),
            make_const_band(8, 8, 50.0),
        ],
    });
    let tiles = vec![vec![Some(tile)]];
    let exact_cmap = BboxCoordMap::Exact2D {
        u_map: vec![3.0, 4.0, 3.0, f32::NAN],
        v_map: vec![3.0, 3.0, 4.0, f32::NAN],
    };
    let sampler = BboxSampler::new(default_params(2, 2, 8, 8, &exact_cmap, &tiles));

    // 1. Non-halo ExprProgram: b2 + b3 = 80, masked pixel stays NaN
    let prog = ExprProgram::compile("b2 + b3").unwrap();
    let expr_out = sampler.eval_expr_plane(&prog);
    assert_eq!(expr_out.len(), 4);
    assert!((expr_out[0] - 80.0).abs() < 1e-5);
    assert!(expr_out[3].is_nan());

    // 2. Halo ExprProgram: focal_mean(b2, 1) on constant 20.0 -> 20.0, masked pixel stays NaN
    let halo_prog = ExprProgram::compile("focal_mean(b2, 1)").unwrap();
    assert!(halo_prog.halo_pixels() > 0);
    let halo_out = sampler.eval_expr_plane(&halo_prog);
    assert_eq!(halo_out.len(), 4);
    assert!((halo_out[0] - 20.0).abs() < 1e-4);
    assert!(halo_out[3].is_nan());

    // 3. SpectralExpr::NormalizedDiff on (b3=60, b2=20) => (60-20)/(60+20) = 0.5
    let spec_out = sampler.eval_spectral_plane(SpectralExpr::NormalizedDiff, &[3, 2, 1, 1]);
    assert!((spec_out[0] - 0.5).abs() < 1e-5);
    assert!(spec_out[3].is_nan());

    // 4. DEM scalar (Slope & windowed TPI radius=2) + ShadedRelief on separable 2x2 interior
    let sep_cmap = BboxCoordMap::Separable {
        u_cols: vec![3.0, 4.0],
        v_rows: vec![3.0, 4.0],
    };
    let dem_sampler = BboxSampler::new(default_params(2, 2, 8, 8, &sep_cmap, &tiles));
    let dem_refs = dem_sampler.band_refs(1);
    let dem_src = dem_sampler.make_src(&dem_refs);
    let slope = dem_sampler.eval_dem_scalar_plane(&dem_src, DemAlgorithm::Slope { z_factor: 1.0 });
    assert_eq!(slope.len(), 4);
    assert!(slope.iter().all(|v| v.is_finite() && *v > 0.0 && *v < 90.0));

    let tpi = dem_sampler.eval_dem_scalar_plane(
        &dem_src,
        DemAlgorithm::Tpi {
            radius: 2,
            radius_m: None,
            normalize: true,
        },
    );
    assert_eq!(tpi.len(), 4);
    assert!(tpi.iter().all(|v| v.is_finite() && v.abs() < 1e-3));

    let sr = dem_sampler.eval_dem_shaded_relief(
        &dem_src,
        DemAlgorithm::ShadedRelief {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
            blend_intensity: 0.5,
            multidirectional: false,
            cast_shadows: false,
            ambient_svf: 0.0,
            shadow_radius: 0,
            penumbra_deg: 0.0,
        },
        (0.0, 100.0),
        ColormapName::Terrain,
        None,
    );
    assert_eq!(sr.len(), 4);
    assert!(sr.iter().all(|px| px[3] == 255));

    // 5. Speckle filter with & without post (and to_db stripping when post is Some)
    let sp_plain = dem_sampler.eval_speckle_planes(
        &[2],
        SpeckleAlgorithm::Lee {
            window: 3,
            looks: 1.0,
            to_db: false,
        },
        None,
    );
    assert_eq!(sp_plain.len(), 1);
    assert_eq!(sp_plain[0].len(), 4);
    assert!((sp_plain[0][0] - 20.0).abs() < 1e-3);

    let sp_post = dem_sampler.eval_speckle_planes(
        &[3, 2],
        SpeckleAlgorithm::Lee {
            window: 3,
            looks: 1.0,
            to_db: true,
        },
        Some(SpectralExpr::Ratio),
    );
    assert_eq!(sp_post.len(), 1);
    // Ratio of 60 / 20 = 3.0 (proves to_db was stripped before Ratio)
    assert!((sp_post[0][0] - 3.0).abs() < 1e-3, "got {}", sp_post[0][0]);

    // 6. Pansharpen: Brovey (4-band) and HPM (5-band)
    let brovey_params = PansharpenParams::default();
    let [br, bg, bb] = dem_sampler.eval_pansharpen_planes(
        &[2, 3, 4, 5, 0],
        4,
        &brovey_params,
        ResampleMode::Nearest,
    );
    assert_eq!((br.len(), bg.len(), bb.len()), (4, 4, 4));
    assert!(br.iter().chain(&bg).chain(&bb).all(|v| v.is_finite()));

    let hpm_params = PansharpenParams {
        method: PansharpenMethod::Hpm,
        weights: [0.25, 0.25, 0.25, 0.25],
        has_nir: true,
        hpm_ratio: 2.0,
    };
    let [hr, hg, hb] =
        dem_sampler.eval_pansharpen_planes(&[2, 3, 4, 1, 5], 5, &hpm_params, ResampleMode::Nearest);
    assert_eq!((hr.len(), hg.len(), hb.len()), (4, 4, 4));
    assert!(hr.iter().chain(&hg).chain(&hb).all(|v| v.is_finite()));

    // 7. Complex plane & complex coherence plane
    let ctile = Arc::new(DecodedTile {
        bands: vec![
            make_complex_band(8, 8, &[3.0; 64], &[4.0; 64]),
            make_complex_band(8, 8, &[3.0; 64], &[4.0; 64]),
        ],
    });
    let ctiles = vec![vec![Some(ctile)]];
    let c_sampler = BboxSampler::new(default_params(2, 2, 8, 8, &sep_cmap, &ctiles));
    let amp = c_sampler.eval_complex_plane(1, ComplexMode::Amplitude);
    let inten = c_sampler.eval_complex_plane(1, ComplexMode::Intensity);
    assert!((amp[0] - 5.0).abs() < 1e-5);
    assert!((inten[0] - 25.0).abs() < 1e-4);
    let coh = c_sampler.eval_complex_coherence_plane([1, 2], 3);
    assert_eq!(coh.len(), 4);
    assert!(
        (coh[0] - 1.0).abs() < 1e-4,
        "identical complex bands must have coherence 1.0, got {}",
        coh[0]
    );
}

fn assert_plane_bit_identical_to_sample_mode(sampler: &BboxSampler<'_>, src: &BandSource<'_>) {
    let plane = sampler
        .plane_of(src)
        .expect("eligible separable nearest request must produce plane");
    assert_eq!(plane.len(), sampler.w * sampler.h);
    sampler.coord_map.for_each_uv(sampler.w, sampler.h, |i, u, v| {
        let expected = sampler.sample_mode(src, u, v, ResampleMode::Nearest);
        let actual = plane[i];
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "bit mismatch at px={} py={} (u={u:?}, v={v:?}): plane={actual:?} ({:#010x}) vs sample_mode={expected:?} ({:#010x})",
            i % sampler.w,
            i / sampler.w,
            actual.to_bits(),
            expected.to_bits()
        );
    });
}

#[test]
fn nearest_grid_bit_identical_edges_nonmonotonic_payloads_and_row_dedup() {
    let custom_nan = f32::from_bits(0x7fc0_1234);
    // 4x4 F32 tile with -0.0, custom NaN payload, and distinct finite values
    let vals = [
        -0.0,
        1.0,
        2.0,
        3.0,
        10.0,
        custom_nan,
        12.0,
        13.0,
        20.0,
        21.0,
        f32::NAN,
        23.0,
        30.0,
        31.0,
        32.0,
        33.0,
    ];
    let tile = Arc::new(DecodedTile {
        bands: vec![make_f32_band(4, 4, &vals)],
    });
    let tiles = vec![vec![Some(tile)]];

    // Edge coords: below -0.5, exact -0.5, just below 3.5, exact 3.5 (rounds to 4 -> OOB),
    // non-finite, reversed & repeated columns, non-adjacent repeated rows.
    let just_below_neg_half = f32::from_bits((-0.5f32).to_bits() + 1);
    let just_below_hi_edge = f32::from_bits(3.5f32.to_bits() - 1);
    let u_cols = vec![
        just_below_neg_half,
        -0.5,
        3.0,
        1.0,
        f32::NAN,
        0.0,
        just_below_hi_edge,
        3.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.4999,
    ];
    let v_rows = vec![
        2.0,
        0.0,
        f32::NAN,
        2.0,  // non-adjacent repeat of row 0
        -0.5, // rounds to 0 -> repeat of row 1
        3.5,  // rounds to 4 -> invalid
        1.0,
        just_below_hi_edge, // rounds to 3
        1.2,                // repeat of row 6
    ];

    // Verify NearestGrid row deduplication: exactly one Gather per distinct valid yi {2, 0, 1, 3}.
    let grid = NearestGrid::new(&u_cols, &v_rows, 4, 4).unwrap();
    let gather_count = grid
        .row_ops
        .iter()
        .filter(|op| matches!(op, NearestRowOp::Gather(_)))
        .count();
    assert_eq!(gather_count, 4);
    assert_eq!(grid.row_ops[3], NearestRowOp::Copy(0));
    assert_eq!(grid.row_ops[4], NearestRowOp::Copy(1));
    assert_eq!(grid.row_ops[5], NearestRowOp::Invalid);
    assert_eq!(grid.row_ops[8], NearestRowOp::Copy(6));

    let cmap = BboxCoordMap::Separable {
        u_cols: u_cols.clone(),
        v_rows: v_rows.clone(),
    };
    let mut p = default_params(u_cols.len(), v_rows.len(), 4, 4, &cmap, &tiles);
    p.resample = ResampleMode::Nearest;
    let sampler = BboxSampler::new(p);
    let refs = sampler.band_refs(1);
    let src = sampler.make_src(&refs);
    assert_plane_bit_identical_to_sample_mode(&sampler, &src);

    // All-invalid axes
    let empty_cmap = BboxCoordMap::Separable {
        u_cols: vec![f32::NAN, -1.0, 4.0],
        v_rows: vec![-0.6, 3.5],
    };
    let mut p_empty = default_params(3, 2, 4, 4, &empty_cmap, &tiles);
    p_empty.resample = ResampleMode::Nearest;
    let s_empty = BboxSampler::new(p_empty);
    let r_empty = s_empty.band_refs(1);
    let src_empty = s_empty.make_src(&r_empty);
    assert_plane_bit_identical_to_sample_mode(&s_empty, &src_empty);
}

#[test]
fn nearest_grid_bit_identical_across_dtypes_seams_missing_blocks_scale_override_and_sparse() {
    let stats_ok = BlockStats {
        min: 0.0,
        max: 100.0,
        all_nodata: false,
        no_nodata: false,
    };
    // 2x2 grid of 4x4 tiles (8x8 IFD), with top-right block missing (`None`)
    let make_block_f32 = |base: f32| {
        let vals: Vec<f32> = (0..16).map(|i| base + i as f32).collect();
        make_f32_band(4, 4, &vals)
    };
    let tiles_grid: Vec<Vec<Option<Arc<DecodedTile>>>> = vec![vec![
        Some(Arc::new(DecodedTile {
            bands: vec![make_block_f32(0.0)],
        })),
        None, // missing sparse block
        Some(Arc::new(DecodedTile {
            bands: vec![make_block_f32(100.0)],
        })),
        Some(Arc::new(DecodedTile {
            bands: vec![make_block_f32(200.0)],
        })),
    ]];

    // Test 3 column regimes on the 2x2 tile grid:
    // 1. Contiguous ascending across seam
    // 2. Dense upsampling across seam (10 cols spanning 8 source cols)
    // 3. Sparse wide span (2 cols spanning 8 source cols: span=8 > 2*2=4 -> sample_inbounds)
    let cases: &[(&str, Vec<f32>, Vec<f32>)] = &[
        (
            "contiguous_asc",
            (0..8).map(|i| i as f32).collect(),
            (0..8).map(|i| i as f32).collect(),
        ),
        (
            "dense_upsample",
            (0..11).map(|i| i as f32 * 0.7).collect(),
            (0..11).map(|i| i as f32 * 0.7).collect(),
        ),
        ("sparse_wide", vec![0.0, 7.0], vec![0.0, 3.0, 4.0, 7.0]),
    ];

    for &(_label, ref us, ref vs) in cases {
        for (nodata_ov, unscale) in [(None, false), (Some(5.0), false), (Some(102.0), true)] {
            let cmap = BboxCoordMap::Separable {
                u_cols: us.clone(),
                v_rows: vs.clone(),
            };
            let so = [(2.5f64, -10.0f64)];
            let mut p = default_params(us.len(), vs.len(), 8, 8, &cmap, &tiles_grid);
            p.ifd_tile_width = 4;
            p.ifd_tile_height = 4;
            p.grid_w = 2;
            p.grid_h = 2;
            p.resample = ResampleMode::Nearest;
            p.nodata_override = nodata_ov;
            p.band_scale_offsets = &so;
            p.apply_source_unscale = unscale;
            let sampler = BboxSampler::new(p);
            let refs = sampler.band_refs(1);
            let src = sampler.make_src(&refs);
            assert_plane_bit_identical_to_sample_mode(&sampler, &src);
        }
    }

    // Exercise every scalar BandData variant: F64 (with override sensitive to f32 narrowing),
    // U8, U16, I64 (with valid mask), U64 (with valid mask), RgbU8Channel.
    let f64_near_one = 1.0_f64 + 1e-12; // rounds to 1.0f32 when narrowed!
    let scalar_bands = vec![
        DecodedBand {
            width: 4,
            height: 2,
            data: BandData::F64(vec![f64_near_one, 2.0, f64::NAN, 4.0, 5.0, 6.0, 7.0, 8.0].into()),
            stats: stats_ok,
        },
        DecodedBand {
            width: 4,
            height: 2,
            data: BandData::U8 {
                data: vec![0, 1, 2, 255, 4, 5, 6, 7].into(),
                nodata: Some(255),
            },
            stats: stats_ok,
        },
        DecodedBand {
            width: 4,
            height: 2,
            data: BandData::U16 {
                data: vec![0, 10, 65535, 30, 40, 50, 60, 70].into(),
                nodata: Some(65535),
            },
            stats: stats_ok,
        },
        DecodedBand {
            width: 4,
            height: 2,
            data: BandData::I64 {
                data: vec![-5, 1, 2, 3, 4, 5, 6, 7].into(),
                nodata: Some(-5),
                valid: Some(vec![1u8, 0, 1, 1, 1, 1, 1, 1].into()),
            },
            stats: stats_ok,
        },
        DecodedBand {
            width: 4,
            height: 2,
            data: BandData::U64 {
                data: vec![0, 10, 20, 30, 40, 50, 60, 70].into(),
                nodata: Some(0),
                valid: Some(vec![1u8, 1, 0, 1, 1, 1, 1, 1].into()),
            },
            stats: stats_ok,
        },
        DecodedBand {
            width: 4,
            height: 2,
            data: BandData::RgbU8Channel {
                rgb: Arc::from((0..24u8).collect::<Vec<_>>()),
                channel: 1,
                nodata: Some(4),
            },
            stats: stats_ok,
        },
    ];
    let dtype_tiles = vec![vec![Some(Arc::new(DecodedTile {
        bands: scalar_bands,
    }))]];
    let dtype_cmap = BboxCoordMap::Separable {
        u_cols: vec![-0.6, 0.0, 0.4, 1.2, 2.0, 3.0, 3.6],
        v_rows: vec![0.0, 0.2, 1.0, 1.6],
    };
    let so = [(0.5f64, 3.0f64); 6];
    let mut p_dt = default_params(7, 4, 4, 2, &dtype_cmap, &dtype_tiles);
    p_dt.ifd_tile_width = 4;
    p_dt.ifd_tile_height = 2;
    p_dt.resample = ResampleMode::Nearest;
    p_dt.nodata_override = Some(1.0); // matches narrowed f64_near_one
    p_dt.band_scale_offsets = &so;
    p_dt.apply_source_unscale = true;
    let s_dt = BboxSampler::new(p_dt);
    for b1 in 1..=6 {
        let refs = s_dt.band_refs(b1);
        let src = s_dt.make_src(&refs);
        assert_plane_bit_identical_to_sample_mode(&s_dt, &src);
    }

    // Complex source must decline plane_of (both Nearest and Bilinear) and preserve
    // component-wise override, scale/offset, and complex interpolation.
    let ctile = Arc::new(DecodedTile {
        bands: vec![make_complex_band(
            2,
            2,
            &[3.0, 9.0, 1.0, -1.0],
            &[4.0, 0.0, 0.0, 0.0],
        )],
    });
    let ctiles = vec![vec![Some(ctile)]];
    let c_cmap = BboxCoordMap::Separable {
        u_cols: vec![0.0, 1.0],
        v_rows: vec![0.0, 1.0],
    };
    let c_so = [(2.0f64, 1.0f64)];
    let mut p_c = default_params(2, 2, 2, 2, &c_cmap, &ctiles);
    p_c.resample = ResampleMode::Nearest;
    p_c.nodata_override = Some(9.0);
    p_c.band_scale_offsets = &c_so;
    p_c.apply_source_unscale = true;
    let s_c = BboxSampler::new(p_c);
    let r_c = s_c.band_refs(1);
    let src_c = s_c.make_src(&r_c);
    assert!(s_c.plane_of(&src_c).is_none());
    assert!(s_c.sample(&src_c, 1.0, 0.0).is_nan());
    // (3*2 + 1, 4*2) = (7, 8) -> hypot(7, 8)
    assert!((s_c.sample(&src_c, 0.0, 0.0) - 7.0f32.hypot(8.0)).abs() < 1e-5);

    // Bilinear on complex also declines plane_of so midpoint of (1+0i) and (-1+0i) is 0, not 1.
    let mut p_cb = default_params(2, 2, 2, 2, &c_cmap, &ctiles);
    p_cb.resample = ResampleMode::Bilinear;
    let s_cb = BboxSampler::new(p_cb);
    let r_cb = s_cb.band_refs(1);
    let src_cb = s_cb.make_src(&r_cb);
    assert!(s_cb.plane_of(&src_cb).is_none());
    assert!(s_cb.sample(&src_cb, 0.5, 1.0).abs() < 1e-5);

    // SeparableMasked must decline plane_of.
    let masked_cmap = BboxCoordMap::SeparableMasked {
        u_cols: vec![0.0, 1.0],
        v_rows: vec![0.0, 1.0],
        mask_bits: vec![0b0101],
    };
    let mut p_m = default_params(2, 2, 4, 2, &masked_cmap, &dtype_tiles);
    p_m.ifd_tile_width = 4;
    p_m.ifd_tile_height = 2;
    p_m.resample = ResampleMode::Nearest;
    let s_m = BboxSampler::new(p_m);
    let r_m = s_m.band_refs(1);
    let src_m = s_m.make_src(&r_m);
    assert!(s_m.plane_of(&src_m).is_none());
}

#[test]
fn widened_separable_matches_general_bbox_read_for_bilinear_and_cubic() {
    // 16x16 smooth + steep surface with an interior NaN pixel so nodata-weight renorm is tested.
    let (sw, sh) = (16usize, 16usize);
    let mut vals = Vec::with_capacity(sw * sh);
    for y in 0..sh {
        for x in 0..sw {
            let v = (x as f32) * 3.25 + (y as f32) * 7.5 + ((x * y) as f32 * 0.25).sin() * 20.0;
            vals.push(v);
        }
    }
    vals[7 * sw + 8] = f32::NAN;
    let tile = Arc::new(DecodedTile {
        bands: vec![make_f32_band(sw as u32, sh as u32, &vals)],
    });
    let tiles = vec![vec![Some(tile)]];

    let u_cols = vec![1.25f32, 3.7, 6.4, 8.1, 11.3, 13.8];
    let v_rows = vec![1.5f32, 4.2, 7.1, 10.6, 13.4];
    let (ow, oh) = (u_cols.len(), v_rows.len());
    let sep_cmap = BboxCoordMap::Separable {
        u_cols: u_cols.clone(),
        v_rows: v_rows.clone(),
    };
    let mut u_map = Vec::with_capacity(ow * oh);
    let mut v_map = Vec::with_capacity(ow * oh);
    for &v in &v_rows {
        for &u in &u_cols {
            u_map.push(u);
            v_map.push(v);
        }
    }
    let exact_cmap = BboxCoordMap::Exact2D { u_map, v_map };

    for mode in [
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::Lanczos,
    ] {
        for (widen, sx, sy) in [(false, 1.0f32, 1.0f32), (true, 2.5f32, 2.25f32)] {
            let mut p_sep = default_params(ow, oh, sw as u32, sh as u32, &sep_cmap, &tiles);
            p_sep.resample = mode;
            p_sep.widen_kernel = widen;
            p_sep.footprint_sx = sx;
            p_sep.footprint_sy = sy;
            let s_sep = BboxSampler::new(p_sep);
            let r_sep = s_sep.band_refs(1);
            let src_sep = s_sep.make_src(&r_sep);

            let mut p_gen = default_params(ow, oh, sw as u32, sh as u32, &exact_cmap, &tiles);
            p_gen.resample = mode;
            p_gen.widen_kernel = widen;
            p_gen.footprint_sx = sx;
            p_gen.footprint_sy = sy;
            let s_gen = BboxSampler::new(p_gen);
            let r_gen = s_gen.band_refs(1);
            let src_gen = s_gen.make_src(&r_gen);

            let plane = s_sep.plane_of(&src_sep);
            if widen || mode != ResampleMode::Cubic {
                assert!(
                    plane.is_some(),
                    "separable {mode:?} widen={widen} should produce cached plane"
                );
            }
            assert!(
                s_gen.plane_of(&src_gen).is_none(),
                "general Exact2D path must not use separable plane cache"
            );

            for (py, &v) in v_rows.iter().enumerate() {
                for (px, &u) in u_cols.iter().enumerate() {
                    let idx = py * ow + px;
                    let expected = s_gen.sample(&src_gen, u, v);
                    let got_sample = s_sep.sample(&src_sep, u, v);
                    if expected.is_nan() {
                        assert!(
                            got_sample.is_nan(),
                            "NaN mismatch (sample) mode={mode:?} widen={widen} ({px},{py})"
                        );
                    } else {
                        assert!(
                            (got_sample - expected).abs() < 1e-4,
                            "sample mismatch mode={mode:?} widen={widen} ({px},{py}): sep={got_sample} gen={expected}"
                        );
                    }
                    if let Some(ref p) = plane {
                        let got_plane = p[idx];
                        if expected.is_nan() {
                            assert!(
                                got_plane.is_nan(),
                                "NaN mismatch (plane) mode={mode:?} widen={widen} ({px},{py})"
                            );
                        } else {
                            assert!(
                                (got_plane - expected).abs() < 1e-4,
                                "plane mismatch mode={mode:?} widen={widen} ({px},{py}): plane={got_plane} gen={expected}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// HPM-pansharpen a `w x h` output whose pixel `(px, py)` maps to source
/// `(u0 + px, v0 + py)`, sampling PAN through the halo ring like the bbox renderer.
fn hpm_through_halo_ring(
    (u0, v0, w, h): (f32, f32, usize, usize),
    r: usize,
    pan: &impl Fn(f32, f32) -> f32,
    rgb: &impl Fn(f32, f32) -> f32,
) -> [Vec<f32>; 3] {
    let cmap = BboxCoordMap::Separable {
        u_cols: (0..w).map(|x| u0 + x as f32).collect(),
        v_rows: (0..h).map(|y| v0 + y as f32).collect(),
    };
    let (rw, rh) = (w + 2 * r, h + 2 * r);
    let projected = crate::bbox::geom::HaloRingUv {
        halo: r,
        uv: (0..rw * rh)
            .map(|i| {
                let (rx, ry) = ((i % rw) as f32 - r as f32, (i / rw) as f32 - r as f32);
                (u0 + rx, v0 + ry)
            })
            .collect(),
    };
    let ring = sample_halo_ring_with(w, h, &cmap, Some(&projected), r, |_, u, v| pan(u, v));
    let mut ms = vec![0.0f32; w * h];
    cmap.for_each_uv(w, h, |i, u, v| ms[i] = rgb(u, v));
    let params = cogzilla_kernel::PansharpenParams::from_weights(
        cogzilla_kernel::PansharpenMethod::Hpm,
        None,
        false,
    )
    .unwrap()
    .with_hpm_ratio((2 * r) as f32);
    assert_eq!(params.hpm_halo(), r);
    let mut out = [
        vec![0.0f32; w * h],
        vec![0.0f32; w * h],
        vec![0.0f32; w * h],
    ];
    let [or, og, ob] = &mut out;
    cogzilla_kernel::pansharpen_hpm_strip(
        [&ms, &ms, &ms],
        None,
        &ring,
        (w, h, r),
        &params,
        [or, og, ob],
    );
    out
}

#[test]
fn hpm_single_row_column_and_pixel_requests_match_the_full_grid() {
    // Minimal reproducer: PAN `[0, 1]` then nodata; a 1x1 request on the `1` must see its
    // `0` neighbour (low-pass 0.5, gain 2), not a halo that repeats its own pixel.
    let pan01 = |u: f32, _v: f32| match u.round() as i32 {
        0 => 0.0,
        1 => 1.0,
        _ => f32::NAN,
    };
    let one = hpm_through_halo_ring((1.0, 1.0, 1, 1), 1, &pan01, &|_, _| 1.0);
    assert_eq!(one, [vec![2.0], vec![2.0], vec![2.0]]);

    let pan = |u: f32, v: f32| {
        let (x, y) = (u.round(), v.round());
        if !(0.0..16.0).contains(&x) || !(0.0..16.0).contains(&y) {
            return f32::NAN;
        }
        100.0 + 37.0 * ((x * 1.7 + y * 0.3).sin() + (y * 2.1 - x * 0.4).cos()) + 5.0 * x
    };
    let rgb = |u: f32, v: f32| 50.0 + u + 2.0 * v;
    for r in [1usize, 2] {
        // Full grid covers source `[4, 12)` in both axes; requests sit well inside it.
        let full_n = 8;
        let full = hpm_through_halo_ring((4.0, 4.0, full_n, full_n), r, &pan, &rgb);
        for (sw, sh) in [(1, 1), (1, 3), (3, 1), (3, 3)] {
            let (ox, oy) = (3usize, 2usize);
            let sub =
                hpm_through_halo_ring((4.0 + ox as f32, 4.0 + oy as f32, sw, sh), r, &pan, &rgb);
            for (band, (s, f)) in sub.iter().zip(&full).enumerate() {
                for y in 0..sh {
                    for x in 0..sw {
                        let got = s[y * sw + x];
                        let want = f[(oy + y) * full_n + ox + x];
                        assert!(
                            (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                            "r={r} {sw}x{sh} band {band} px ({x},{y}): {got} vs full {want}"
                        );
                    }
                }
            }
        }
    }
}
