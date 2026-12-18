use super::*;

#[test]
fn scalar_plane_halo_edges() {
    let alg = DemAlgorithm::Tpi {
        radius: 1,
        radius_m: None,
        normalize: false,
    };
    let g0 = DemPlaneGrid {
        w: 2,
        h: 1,
        halo: 0,
        dx_m: 1.0,
        dy_m: 1.0,
    };
    let out_h0 = eval_dem_scalar_plane(&[2.0, 8.0], g0, alg);
    assert_eq!(out_h0, vec![-6.0, 6.0]);

    let g1 = DemPlaneGrid {
        w: 2,
        h: 1,
        halo: 1,
        dx_m: 1.0,
        dy_m: 1.0,
    };
    let nan_border = [
        f32::NAN,
        f32::NAN,
        f32::NAN,
        f32::NAN,
        f32::NAN,
        2.0,
        8.0,
        f32::NAN,
        f32::NAN,
        f32::NAN,
        f32::NAN,
        f32::NAN,
    ];
    assert_eq!(eval_dem_scalar_plane(&nan_border, g1, alg), out_h0);

    let zero_border = [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(
        eval_dem_scalar_plane(&zero_border, g1, alg),
        vec![1.0, 7.75]
    );
}

#[test]
fn windowed_tpi_resolves_radius_and_preserves_halo() {
    let make_rings = |halo: usize| -> Vec<f32> {
        let side = 1 + 2 * halo;
        let mut buf = vec![0.0f32; side * side];
        for r in 0..side {
            for c in 0..side {
                let ring = r.abs_diff(halo).max(c.abs_diff(halo));
                buf[r * side + c] = match ring {
                    0 => 30.0,
                    1 => 0.0,
                    2 => 15.0,
                    _ => 9999.0,
                };
            }
        }
        buf
    };
    // dx=2, dy=6 -> mean_dxy=4; radius_m=8 resolves radius=2 (overriding fallback radius=1).
    for (normalize, expected) in [
        (false, [0.0f32, 30.0, 20.0, 20.0]),
        (true, [0.0f32, 3.75, 2.5, 2.5]),
    ] {
        let alg = DemAlgorithm::Tpi {
            radius: 1,
            radius_m: Some(8.0),
            normalize,
        };
        for (halo, want) in expected.into_iter().enumerate() {
            let grid = DemPlaneGrid {
                w: 1,
                h: 1,
                halo,
                dx_m: 2.0,
                dy_m: 6.0,
            };
            let got = eval_dem_scalar_plane(&make_rings(halo), grid, alg);
            assert!(
                (got[0] - want).abs() < 1e-5,
                "normalize={normalize} halo={halo}: got {} want {want}",
                got[0],
            );
        }
    }
}

#[test]
fn shaded_relief_plane_dispatch() {
    let (w, h, halo) = (3usize, 3usize, 8usize);
    let (rw, rh) = (w + 2 * halo, h + 2 * halo);
    let mut padded = vec![100.0f32; rw * rh];
    // Tall ridge east of center (1, 1) (padded (9, 9)): outside the 5-tap cross, within shadow_radius = 8.
    for pr in 4..=14 {
        for pc in 13..=16 {
            padded[pr * rw + pc] = 500.0;
        }
    }
    let grid = DemPlaneGrid {
        w,
        h,
        halo,
        dx_m: 10.0,
        dy_m: 10.0,
    };
    let lut_rgb = crate::colormap::ColormapName::Terrain.lut().rgb_table();
    let make_sr = |cast_shadows| DemAlgorithm::ShadedRelief {
        azimuth_deg: 90.0,
        altitude_deg: 25.0,
        z_factor: 1.0,
        blend_intensity: 0.75,
        multidirectional: false,
        cast_shadows,
        ambient_svf: 0.0,
        shadow_radius: 8,
        penumbra_deg: 0.0,
    };
    let style_cross = ShadedReliefStyle {
        ramp: cogzilla_raster::RescaleSpec::new(0.0, 600.0),
        lut_rgb,
        custom: None,
        alg: make_sr(false),
    };
    let cross_px = eval_shaded_relief_plane(&padded, grid, style_cross);
    let cross_rgba = eval_shaded_relief_plane_rgba(&padded, grid, style_cross);
    assert_eq!(
        cross_rgba,
        cross_px.iter().flatten().copied().collect::<Vec<u8>>()
    );

    let (cr, cc) = (1usize, 1usize);
    let (r0, r1, r2, c) = (
        (cr + halo - 1) * rw,
        (cr + halo) * rw,
        (cr + halo + 1) * rw,
        cc + halo,
    );
    let want_center = eval_shaded_relief_pixel(
        [
            padded[r0 + c],
            padded[r1 + c - 1],
            padded[r1 + c],
            padded[r1 + c + 1],
            padded[r2 + c],
        ],
        style_cross,
    );
    assert_eq!(cross_px[cr * w + cc], want_center);

    let horizon_alg = make_sr(true);
    let style_horizon = ShadedReliefStyle {
        alg: horizon_alg,
        ..style_cross
    };
    let horiz_px = eval_shaded_relief_plane(&padded, grid, style_horizon);
    let horiz_rgba = eval_shaded_relief_plane_rgba(&padded, grid, style_horizon);
    assert_eq!(
        horiz_rgba,
        horiz_px.iter().flatten().copied().collect::<Vec<u8>>()
    );
    let want_horiz = super::super::horizon::eval_shaded_relief_horizon_plane(
        &padded,
        super::super::horizon::HorizonPlaneGrid {
            w,
            h,
            halo,
            dx_m: 10.0,
            dy_m: 10.0,
        },
        style_horizon,
        true,
    );
    assert_eq!(horiz_px, want_horiz);
    assert_ne!(
        horiz_px[cr * w + cc],
        cross_px[cr * w + cc],
        "ridge should cast shadow on center"
    );

    let shadow_alg = DemAlgorithm::Shadows {
        azimuth_deg: 90.0,
        altitude_deg: 25.0,
        radius: 8,
        z_factor: 1.0,
        penumbra_deg: 0.0,
    };
    let scalar_shadows = eval_dem_scalar_plane(&padded, grid, shadow_alg);
    let direct_shadows =
        super::super::horizon::eval_horizon_plane(&padded, w, h, halo, 10.0, 10.0, shadow_alg);
    assert_eq!(scalar_shadows, direct_shadows);
}

#[test]
fn terrain_plane_alpha_and_nodata() {
    let elev = [0.0f32, 0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    let alpha = [73u8, 0, 255, 255, 255];

    let alg_clear = DemAlgorithm::TerrainRgb {
        nodata_height: None,
    };
    let mut rgba = vec![0xAAu8; elev.len() * 4];
    write_terrain_plane_rgba(
        &mut rgba,
        &elev,
        Some(&alpha),
        alg_clear,
        terrain_missing_rgba(alg_clear),
    );
    assert_eq!(&rgba[0..4], &[1, 134, 160, 73]);
    for i in 1..elev.len() {
        assert_eq!(&rgba[i * 4..i * 4 + 4], &[0, 0, 0, 0]);
    }

    let miss_f32 = terrain_missing_planes(alg_clear);
    assert_eq!(
        terrain_sample_f32(alg_clear, elev[0], alpha[0], miss_f32),
        [1.0, 134.0, 160.0]
    );
    for i in 1..elev.len() {
        let s = terrain_sample_f32(alg_clear, elev[i], alpha[i], miss_f32);
        assert!(
            s.iter().all(|v| v.is_nan()),
            "pixel {i} expected all NaN, got {s:?}"
        );
    }

    let alg_fill = DemAlgorithm::TerrainRgb {
        nodata_height: Some(-9999.0),
    };
    let fill_rgba = terrain_missing_rgba(alg_fill);
    assert_eq!(fill_rgba, [0, 0, 10, 255]);
    write_terrain_plane_rgba(&mut rgba, &elev, Some(&alpha), alg_fill, fill_rgba);
    assert_eq!(&rgba[0..4], &[1, 134, 160, 73]);
    for i in 1..elev.len() {
        assert_eq!(&rgba[i * 4..i * 4 + 4], &[0, 0, 10, 255]);
    }

    let fill_f32 = terrain_missing_planes(alg_fill);
    assert_eq!(
        terrain_sample_f32(alg_fill, elev[0], alpha[0], fill_f32),
        [1.0, 134.0, 160.0]
    );
    for i in 1..elev.len() {
        assert_eq!(
            terrain_sample_f32(alg_fill, elev[i], alpha[i], fill_f32),
            [0.0, 0.0, 10.0]
        );
    }

    // Allocating wrapper with absent alpha: valid pixels get alpha 255, missing get fill.
    let packed = encode_terrain_plane_rgba(&elev, alg_fill);
    assert_eq!(&packed[0..4], &[1, 134, 160, 255]);
    assert_eq!(&packed[4..8], &[1, 134, 160, 255]);
    for i in 2..elev.len() {
        assert_eq!(&packed[i * 4..i * 4 + 4], &[0, 0, 10, 255]);
    }

    // Mosaic writer path: configured nodata_height with explicit `[0; 4]` keeps missing clear
    // so color_formula runs before post-formula nodata fill.
    write_terrain_plane_rgba(&mut rgba, &elev, Some(&alpha), alg_fill, [0; 4]);
    assert_eq!(&rgba[0..4], &[1, 134, 160, 73]);
    for i in 1..elev.len() {
        assert_eq!(&rgba[i * 4..i * 4 + 4], &[0, 0, 0, 0]);
    }

    // Tile renderer parity: +/-Inf treated identically to NaN in RawRgba and RawF32.
    let mut slab = crate::AlignedF32Slab::filled(4, 0.0);
    slab.as_mut_slice()
        .copy_from_slice(&[0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
    let band = crate::DecodedBand {
        data: crate::BandData::F32(slab),
        width: 2,
        height: 2,
        stats: crate::BlockStats {
            min: 0.0,
            max: 0.0,
            no_nodata: false,
            all_nodata: false,
        },
    };
    let bands_ref = [Some(&band)];
    let src = crate::BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &bands_ref);
    let plan = crate::CoordPlan::<2>::Separable1D {
        origin: Default::default(),
        u: Box::new([0.0, 1.0]),
        v: Box::new([0.0, 1.0]),
        src_min_col: 0,
        src_max_col: 1,
        src_min_row: 0,
        src_max_row: 1,
        all_in_bounds: true,
    };
    let rgba_tile = render_terrain_tile(
        &plan,
        &src,
        alg_clear,
        crate::ResampleMode::Nearest,
        OutputFormat::RawRgba,
    );
    assert_eq!(&rgba_tile[0..4], &[1, 134, 160, 255]);
    assert_eq!(&rgba_tile[4..16], &[0u8; 12]);

    let f32_tile = render_terrain_tile(
        &plan,
        &src,
        alg_clear,
        crate::ResampleMode::Nearest,
        OutputFormat::RawF32,
    );
    let planes: Vec<f32> = f32_tile
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!([planes[0], planes[4], planes[8]], [1.0, 134.0, 160.0]);
    for px in 1..4 {
        assert!(planes[px].is_nan() && planes[4 + px].is_nan() && planes[8 + px].is_nan());
    }
}
