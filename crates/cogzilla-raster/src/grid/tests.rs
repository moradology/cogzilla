use super::*;

#[test]
fn all_extents_match_shader_divmod_and_visit_each_pixel_once() {
    let u = std::array::from_fn(|i| (i % GRID_DIM) as f32);
    let v = std::array::from_fn(|i| (i / GRID_DIM) as f32);
    for n in 1..=513 {
        let axis: Vec<_> = (0..n)
            .map(|i| {
                let (cell, frac) = grid_axis(i, n);
                let scaled = i as u32 * 16;
                let gx = scaled / n as u32;
                let rem = scaled - gx * n as u32;
                assert_eq!((cell, frac as f32), (gx as usize, rem as f32 / n as f32));
                assert!(cell < GRID_CELLS && (0.0..1.0).contains(&frac));
                (f64::from(gx) + frac) as f32
            })
            .collect();
        let mut next = 0;
        for py in 0..n {
            for_each_grid_row_uv(&u, &v, py, n, n, |px, uu, vv| {
                assert_eq!(py * n + px, next);
                assert_eq!((uu, vv), (axis[px], axis[py]));
                next += 1;
            });
        }
        assert_eq!(next, n * n);
    }
}

#[test]
fn compact_only_steps_back_from_a_promoted_half() {
    let below = 256.5 - 1e-6;
    assert_eq!(below as f32, 256.5);
    assert_eq!(compact(below), 256.5_f32.next_down());
    assert_eq!(compact(-below), -256.5);
    for x in [256.5, -0.5, 7.0, 256.5 + 1e-6, 1e30, f64::INFINITY] {
        assert_eq!(compact(x), x as f32);
    }
    assert!(compact(f64::NAN).is_nan());
}

#[test]
fn aligned_row_fractions_match_direct_division_even_for_non_power_of_two_steps() {
    let u = std::array::from_fn(|i| (i % GRID_DIM % 2) as f32);
    let v = u.map(|x| 1.0 - x);
    for n in (16..=513).step_by(16) {
        for_each_grid_row_uv(&u, &v, 0, n, n, |px, uu, vv| {
            let (gx, tx) = grid_axis(px, n);
            assert_eq!(if gx % 2 == 0 { uu } else { vv }, tx as f32);
        });
    }
}

#[test]
fn last_row_and_column_intersection_and_bounds_for_every_extent() {
    for n in 1..=513 {
        let axis = |i: usize| (i as f32 * n as f32 / 16.0) - n as f32 + 0.75;
        let u = std::array::from_fn(|i| axis(i % GRID_DIM));
        let v = std::array::from_fn(|i| axis(i / GRID_DIM));
        let (u0, u1, v0, v1) = grid_uv_bounds(&u, &v, n, n);
        assert_eq!((u0, v0), (axis(0), axis(0)));
        assert_eq!((u1, v1), eval_grid_uv(&u, &v, n - 1, n - 1, n, n));
        assert!((u1 + 0.25).abs() < 1e-5 && (v1 + 0.25).abs() < 1e-5);
        assert!(
            grid_touches_raster(&u, &v, n, n, [-0.5, 0.5], [-0.5, 0.5]),
            "corner missed at {n}"
        );
        assert!(
            !grid_touches_raster(&u.map(|x| x - 0.5), &v, n, n, [-0.5, 0.5], [-0.5, 0.5]),
            "unused knot counted at {n}"
        );
    }
}
