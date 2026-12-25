use super::BboxCoordMap;

fn assert_uv_eq(a: (f32, f32), b: (f32, f32)) {
    if a.0.is_nan() {
        assert!(b.0.is_nan(), "expected NaN u, got {}", b.0);
    } else {
        assert!((a.0 - b.0).abs() < 1e-5, "u mismatch: {} vs {}", a.0, b.0);
    }
    if a.1.is_nan() {
        assert!(b.1.is_nan(), "expected NaN v, got {}", b.1);
    } else {
        assert!((a.1 - b.1).abs() < 1e-5, "v mismatch: {} vs {}", a.1, b.1);
    }
}

#[test]
fn separable_and_masked_uv_and_for_each_parity() {
    let map = BboxCoordMap::Separable {
        u_cols: vec![0.5, f32::NAN, 2.5, 3.5],
        v_rows: vec![1.0, f32::NAN, 3.0],
    };
    let mut visited = Vec::new();
    map.for_each_uv(4, 3, |idx, u, v| visited.push((idx, u, v)));
    assert_eq!(visited.len(), 12);
    for py in 0..3 {
        for px in 0..4 {
            let idx = py * 4 + px;
            assert_eq!(visited[idx].0, idx);
            assert_uv_eq(map.uv(px, py, 4, 3), (visited[idx].1, visited[idx].2));
        }
    }
    assert_uv_eq(map.uv(0, 0, 4, 3), (0.5, 1.0));
    assert!(map.uv(1, 0, 4, 3).0.is_nan());
    assert!(map.uv(0, 1, 4, 3).1.is_nan());

    // Mask bit 0 and bit 10 set; all others masked out to NaN
    let mask_bits = vec![(1u32 << 0) | (1u32 << 10)];
    let masked = BboxCoordMap::SeparableMasked {
        u_cols: vec![0.5, 1.5, 2.5, 3.5],
        v_rows: vec![1.0, 2.0, 3.0],
        mask_bits,
    };
    let mut m_visited = Vec::new();
    masked.for_each_uv(4, 3, |idx, u, v| m_visited.push((idx, u, v)));
    for py in 0..3 {
        for px in 0..4 {
            let idx = py * 4 + px;
            assert_uv_eq(
                masked.uv(px, py, 4, 3),
                (m_visited[idx].1, m_visited[idx].2),
            );
            if idx == 0 {
                assert_uv_eq((m_visited[idx].1, m_visited[idx].2), (0.5, 1.0));
            } else if idx == 10 {
                assert_uv_eq((m_visited[idx].1, m_visited[idx].2), (2.5, 3.0));
            } else {
                assert!(m_visited[idx].1.is_nan() && m_visited[idx].2.is_nan());
            }
        }
    }
}

#[test]
fn grid2d_and_masked_bilinear_interpolation_and_exact2d() {
    let mut grid_u = [0.0; 289];
    let mut grid_v = [0.0; 289];
    for gy in 0..17 {
        for gx in 0..17 {
            // Linear ramp u = gx * 2, v = gy * 4
            grid_u[gy * 17 + gx] = (gx as f64) * 2.0;
            grid_v[gy * 17 + gx] = (gy as f64) * 4.0;
        }
    }
    let g = BboxCoordMap::Grid2D {
        grid_u: Box::new(grid_u),
        grid_v: Box::new(grid_v),
    };
    // At (w=32, h=16), px=16 => gx_f = 8.0 => u = 16.0; py=4 => gy_f = 4.0 => v = 16.0
    assert_uv_eq(g.uv(16, 4, 32, 16), (16.0, 16.0));
    let mut seen = Vec::new();
    g.for_each_uv(8, 4, |idx, u, v| seen.push((idx, u, v)));
    for py in 0..4 {
        for px in 0..8 {
            let idx = py * 8 + px;
            assert_uv_eq(g.uv(px, py, 8, 4), (seen[idx].1, seen[idx].2));
        }
    }

    // Grid2DMasked masks out cleared bits
    let gm = BboxCoordMap::Grid2DMasked {
        grid_u: Box::new(grid_u),
        grid_v: Box::new(grid_v),
        mask_bits: vec![1u32 << 5],
    };
    let mut seen_m = Vec::new();
    gm.for_each_uv(8, 4, |idx, u, v| seen_m.push((idx, u, v)));
    for i in 0..32 {
        let (u, v) = (seen_m[i].1, seen_m[i].2);
        if i == 5 {
            assert!(u.is_finite() && v.is_finite());
        } else {
            assert!(u.is_nan() && v.is_nan());
        }
    }

    // Exact2D direct lookup
    let exact = BboxCoordMap::Exact2D {
        u_map: vec![1.0, 2.0, 3.0, 4.0],
        v_map: vec![10.0, 20.0, 30.0, 40.0],
    };
    assert_uv_eq(exact.uv(1, 1, 2, 2), (4.0, 40.0));
    let mut seen_e = Vec::new();
    exact.for_each_uv(2, 2, |idx, u, v| seen_e.push((idx, u, v)));
    assert_eq!(
        seen_e,
        vec![
            (0, 1.0, 10.0),
            (1, 2.0, 20.0),
            (2, 3.0, 30.0),
            (3, 4.0, 40.0)
        ]
    );
}

#[test]
fn cancellation_stops_sampling_at_the_next_scanline() {
    let owner = cogzilla_rt::work::CancelTrigger::default();
    let probe = owner.probe();
    let mut owner = Some(owner);
    let mut visited = 0;
    let map = BboxCoordMap::Separable {
        u_cols: vec![0.0; 8],
        v_rows: vec![0.0; 3],
    };
    let result = map.for_each_uv_checked(&probe, 8, 3, |_, _, _| {
        visited += 1;
        drop(owner.take());
    });
    assert_eq!(result, Err(cogzilla_rt::WorkError::Cancelled));
    assert_eq!(visited, 8);
}
