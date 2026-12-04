//! Empirical Oracle #4: Polygonize & MVT clipping topology oracle.
//!
//! Verifies that:
//! 1. Clipping a concave U-polygon whose connecting bar lies outside the clip box splits into
//!    two disjoint, positive-area CW exterior rings (not one degenerate self-touching ring
//!    retracing the clip edge).
//! 2. Round-tripping an 8x8 categorical grid with holes, nested islands, border shapes, and
//!    nodata through `polygonize_grid` -> `encode_polygons_mvt` -> MVT command decoding ->
//!    independent point-in-ring rasterization recovers the exact class and multiplicity 1 at
//!    every cell center.

use cogzilla_kernel::vector::contours::ContourGrid;
use cogzilla_kernel::vector::mvt::{encode_polygons_mvt, shoelace_2x_i64};
use cogzilla_kernel::vector::polygonize::polygonize_grid;

fn unzigzag(n: u32) -> i32 {
    ((n >> 1) as i32) ^ -((n & 1) as i32)
}

/// Independent MVT 2.1 Polygon command decoder returning closed rings (`first == last`).
fn decode_mvt_polygon_rings(cmds: &[u32]) -> Vec<Vec<[i32; 2]>> {
    let mut rings = Vec::new();
    let mut cur: Vec<[i32; 2]> = Vec::new();
    let mut cx = 0i32;
    let mut cy = 0i32;
    let mut i = 0usize;
    while i < cmds.len() {
        let cmd_int = cmds[i];
        let id = cmd_int & 0x7;
        let count = (cmd_int >> 3) as usize;
        i += 1;
        match id {
            1 => {
                // MoveTo
                assert_eq!(count, 1, "Polygon MoveTo must have count=1");
                assert!(cur.is_empty(), "unclosed ring before MoveTo");
                cx += unzigzag(cmds[i]);
                cy += unzigzag(cmds[i + 1]);
                i += 2;
                cur.push([cx, cy]);
            }
            2 => {
                // LineTo
                for _ in 0..count {
                    let dx = unzigzag(cmds[i]);
                    let dy = unzigzag(cmds[i + 1]);
                    i += 2;
                    assert!(dx != 0 || dy != 0, "zero-length LineTo forbidden in MVT");
                    cx += dx;
                    cy += dy;
                    cur.push([cx, cy]);
                }
            }
            7 => {
                // ClosePath
                assert_eq!(count, 1, "ClosePath must have count=1");
                assert!(cur.len() >= 3, "ring must have >= 3 vertices before ClosePath");
                rings.push(std::mem::take(&mut cur));
            }
            other => panic!("unexpected MVT command id {other}"),
        }
    }
    assert!(cur.is_empty(), "dangling unclosed ring at end of MVT commands");
    rings
}

fn ring_bbox(ring: &[[i32; 2]]) -> ([i32; 2], [i32; 2]) {
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    for &[x, y] in ring {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    ([min_x, min_y], [max_x, max_y])
}

/// Independent ray-casting point-in-ring test (for half-integer cell centers, no vertex hits).
fn point_in_ring(px: f64, py: f64, ring: &[[i32; 2]]) -> bool {
    let n = ring.len();
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let xi = f64::from(ring[i][0]);
        let yi = f64::from(ring[i][1]);
        let xj = f64::from(ring[j][0]);
        let yj = f64::from(ring[j][1]);
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

#[test]
fn mvt_clipping_concave_u_polygon_splits_into_two_disjoint_exteriors() {
    // U-shaped polygon whose connecting bar lies in y in [-2, -1], outside clip box [0,8]x[0,8].
    // GEOS intersection with [0,8]x[0,8] is MultiPolygon of two 2x6 rectangles (area 12 each):
    //   rect 1: [1, 0]..[3, 6]
    //   rect 2: [5, 0]..[7, 6]
    let u_ring = vec![
        [1.0, -2.0],
        [7.0, -2.0],
        [7.0, 6.0],
        [5.0, 6.0],
        [5.0, -1.0],
        [3.0, -1.0],
        [3.0, 6.0],
        [1.0, 6.0],
        [1.0, -2.0],
    ];
    let cmds = encode_polygons_mvt(&[vec![u_ring]], 8, 0);
    let rings = decode_mvt_polygon_rings(&cmds);

    assert_eq!(
        rings.len(),
        2,
        "clipped U-polygon must emit 2 disjoint exterior rings (not 1 ring retracing clip edge), got {rings:?}"
    );

    let mut bboxes: Vec<([i32; 2], [i32; 2])> = Vec::new();
    for ring in &rings {
        let area2 = shoelace_2x_i64(ring);
        assert_eq!(
            area2, 24,
            "each clipped U-arm must be CW (area2=+24, area=12), got area2={area2} ring={ring:?}"
        );
        bboxes.push(ring_bbox(ring));
    }
    bboxes.sort();
    assert_eq!(
        bboxes,
        vec![([1, 0], [3, 6]), ([5, 0], [7, 6])],
        "clipped U-arm bboxes must match GEOS exact intersection"
    );
}

#[test]
fn mvt_clipping_point_contact_pinch_and_boundary_touching_hole_rotation_invariance() {
    // 1. Point-contact pinch: vertex `(4,0)` lands strictly inside clip boundary edge `(1,0)->(7,0)`.
    let pinch = vec![
        [1.0, -2.0],
        [7.0, -2.0],
        [7.0, 6.0],
        [6.0, 6.0],
        [4.0, 0.0],
        [2.0, 6.0],
        [1.0, 6.0],
        [1.0, -2.0],
    ];
    let pinch_cmds = encode_polygons_mvt(&[vec![pinch]], 8, 0);
    let pinch_rings = decode_mvt_polygon_rings(&pinch_cmds);
    assert_eq!(
        pinch_rings.len(),
        2,
        "point-contact pinch along y=0 must split into 2 disjoint CW lobes, got {pinch_rings:?}"
    );
    for r in &pinch_rings {
        assert!(shoelace_2x_i64(r) > 0, "each pinched lobe must be CW: {r:?}");
    }

    // 2. Widened U with a hole whose first vertex quantizes onto the bottom edge midpoint `(5, 10)`:
    // emitting the hole must NOT depend on which vertex starts the hole ring!
    let wide_u = vec![
        [1.0, -2.0],
        [15.0, -2.0],
        [15.0, 10.0],
        [11.0, 10.0],
        [11.0, -1.0],
        [9.0, -1.0],
        [9.0, 10.0],
        [1.0, 10.0],
        [1.0, -2.0],
    ];
    let hole_v0 = vec![[5.0, 9.8], [6.0, 7.0], [4.0, 7.0], [5.0, 9.8]];
    let hole_v1 = vec![[6.0, 7.0], [4.0, 7.0], [5.0, 9.8], [6.0, 7.0]];

    let rings_v0 = decode_mvt_polygon_rings(&encode_polygons_mvt(&[vec![wide_u.clone(), hole_v0]], 16, 0));
    let rings_v1 = decode_mvt_polygon_rings(&encode_polygons_mvt(&[vec![wide_u, hole_v1]], 16, 0));

    let hole_count = |rs: &[Vec<[i32; 2]>]| rs.iter().filter(|r| shoelace_2x_i64(r) < 0).count();
    assert_eq!(hole_count(&rings_v0), 1, "hole starting on quantized edge midpoint must be preserved: {rings_v0:?}");
    assert_eq!(hole_count(&rings_v1), 1, "rotated hole must also be preserved: {rings_v1:?}");
}

#[test]
fn polygonize_to_mvt_roundtrip_recovers_exact_cells_holes_and_nested_islands() {
    // 8x8 categorical grid:
    // - Class 1: outer ring [1..7, 1..7] with a 3x3 hole [2..5, 2..5]
    // - Class 2: nested island at (3,3) inside class 1's hole (surrounded by NaN moat)
    // - Class 3: L-shape touching the top-left border
    // - NaN: background and moat around island
    let n = f64::NAN;
    #[rustfmt::skip]
    let grid_vals: Vec<f64> = vec![
        3.0, 3.0,   n,   n,   n,   n,   n,   n,
        3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,   n,
          n, 1.0,   n,   n,   n, 1.0, 1.0,   n,
          n, 1.0,   n, 2.0,   n, 1.0, 1.0,   n,
          n, 1.0,   n,   n,   n, 1.0, 1.0,   n,
          n, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,   n,
          n, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,   n,
          n,   n,   n,   n,   n,   n,   n,   n,
    ];
    let grid = ContourGrid::from_pixel_centers([0.0, 0.0, 8.0, 8.0], 8, 8, grid_vals.clone()).unwrap();
    let classes = polygonize_grid(&grid, 0).unwrap();
    assert_eq!(classes.len(), 3, "expected 3 discrete classes (1, 2, 3)");

    // Map polygonized world coords [0..8] (north-up y=8..0) to MVT Y-down [0..8].
    let mut decoded_by_class: Vec<(i64, Vec<Vec<[i32; 2]>>)> = Vec::new();
    for cls in &classes {
        let tile_polys: Vec<Vec<Vec<[f64; 2]>>> = cls
            .polygons
            .iter()
            .map(|poly| {
                poly.iter()
                    .map(|ring| ring.iter().map(|&[x, y]| [x, 8.0 - y]).collect())
                    .collect()
            })
            .collect();
        let cmds = encode_polygons_mvt(&tile_polys, 8, 0);
        let rings = decode_mvt_polygon_rings(&cmds);
        assert!(!rings.is_empty(), "class {} produced empty MVT", cls.value);
        decoded_by_class.push((cls.value, rings));
    }

    // Verify class 1 has at least 1 CW exterior AND 1 CCW hole.
    let (_, cls1_rings) = decoded_by_class.iter().find(|(v, _)| *v == 1).unwrap();
    assert!(
        cls1_rings.iter().any(|r| shoelace_2x_i64(r) > 0)
            && cls1_rings.iter().any(|r| shoelace_2x_i64(r) < 0),
        "class 1 donut must have both CW exterior and CCW hole, got {cls1_rings:?}"
    );

    // Rasterize decoded MVT rings at every cell center (c + 0.5, r + 0.5) and verify exact
    // class identity and multiplicity == 1 (or 0 for NaN).
    for r in 0..8usize {
        for c in 0..8usize {
            let px = c as f64 + 0.5;
            let py = r as f64 + 0.5;
            let expected = if grid_vals[r * 8 + c].is_nan() {
                None
            } else {
                Some(grid_vals[r * 8 + c] as i64)
            };
            let mut hits: Vec<i64> = Vec::new();
            for (cls_val, rings) in &decoded_by_class {
                // MVT polygon coverage = (# enclosing CW exteriors) - (# enclosing CCW holes)
                let mut cov = 0i32;
                for ring in rings {
                    if point_in_ring(px, py, ring) {
                        if shoelace_2x_i64(ring) > 0 {
                            cov += 1;
                        } else {
                            cov -= 1;
                        }
                    }
                }
                assert!(
                    cov == 0 || cov == 1,
                    "cell ({r},{c}) class {cls_val} invalid multiplicity {cov}"
                );
                if cov == 1 {
                    hits.push(*cls_val);
                }
            }
            match expected {
                None => assert!(
                    hits.is_empty(),
                    "nodata cell ({r},{c}) should not be covered, got classes {hits:?}"
                ),
                Some(exp_cls) => assert_eq!(
                    hits,
                    vec![exp_cls],
                    "cell ({r},{c}) expected class {exp_cls}, got {hits:?}"
                ),
            }
        }
    }
}

#[test]
fn mvt_u_clip_handles_over_100k_vertex_ring_without_shredding() {
    // Build a U-shaped polygon whose bottom bar extends above y=0 (into y=-10) so clipping to
    // [0, 60_000] splits it into 2 arms, with >110k distinct integer vertices along the arms.
    let extent = 60_000u32;
    let mut ext = Vec::with_capacity(112_000);
    // Left arm outer edge going down (y = 0 -> 55_000) with 55_000 steps
    for y in 0..=55_000 {
        ext.push([1000.0 + (y % 2) as f64, y as f64]);
    }
    ext.push([10_000.0, 55_000.0]);
    // Left arm inner edge going up (y = 55_000 -> 1000) with 54_000 steps
    for y in (1000..=55_000).rev() {
        ext.push([10_000.0 - (y % 2) as f64, y as f64]);
    }
    // Bridge outside clip box (y = -10) over to right arm
    ext.push([10_000.0, -10.0]);
    ext.push([40_000.0, -10.0]);
    ext.push([40_000.0, 55_000.0]);
    ext.push([50_000.0, 55_000.0]);
    ext.push([50_000.0, -20.0]);
    ext.push([1000.0, -20.0]);

    let cmds = encode_polygons_mvt(&[vec![ext]], extent, 0);
    let rings = decode_mvt_polygon_rings(&cmds);
    assert_eq!(
        rings.len(),
        2,
        "110k-vertex U-ring must split into exactly 2 clean exterior arms, got {} rings",
        rings.len()
    );
    for ring in &rings {
        assert!(shoelace_2x_i64(ring) > 0, "each arm must be CW exterior");
    }
}

#[test]
fn mvt_u_clip_preserves_hole_whose_first_vertex_snaps_onto_arm_edge() {
    // U-shape clipped at y=0 into left arm [1..=3, 0..=7] and right arm [5..=7, 0..=7].
    // The hole inside the left arm has its first vertex at x=2.8, which rounds to x=3 (on the
    // arm's right vertical edge). Point-on-segment boundary matching must keep this hole.
    let poly = vec![
        vec![
            [1.0, -2.0],
            [7.0, -2.0],
            [7.0, 7.0],
            [5.0, 7.0],
            [5.0, -1.0],
            [3.0, -1.0],
            [3.0, 7.0],
            [1.0, 7.0],
        ],
        vec![
            [2.8, 3.0], // rounds to (3, 3), right on the left arm's vertical edge x=3!
            [2.8, 5.0],
            [1.6, 5.0],
            [1.6, 3.0],
        ],
    ];
    let cmds = encode_polygons_mvt(&[poly], 8, 0);
    let rings = decode_mvt_polygon_rings(&cmds);
    let exteriors: Vec<_> = rings.iter().filter(|r| shoelace_2x_i64(r) > 0).collect();
    let holes: Vec<_> = rings.iter().filter(|r| shoelace_2x_i64(r) < 0).collect();
    assert_eq!(exteriors.len(), 2, "expected 2 split exterior arms, got {rings:?}");
    assert_eq!(
        holes.len(),
        1,
        "edge-snapped hole must not be silently dropped, got {rings:?}"
    );
}

#[test]
fn mvt_narrow_mouthed_bay_stays_open_as_hole_not_solid_exterior() {
    // Reviewer reproduction: valid simple polygon whose narrow bay mouth (y 9.8..10.2 at x=2)
    // snaps to the single integer vertex (2, 10) while the top notch at (16, 0) triggers
    // bridge/pinch splitting. The bay triangle (10,6)-(10,14)-(2,10) is a VOID and must be
    // emitted as a CCW interior hole (never reversed into a solid CW exterior that fills the bay).
    let poly = vec![vec![
        [2.0, -4.0],
        [30.0, -4.0],
        [30.0, 20.0],
        [20.0, 20.0],
        [16.0, 0.0],
        [12.0, 20.0],
        [2.0, 20.0],
        [2.0, 10.2],
        [10.0, 14.0],
        [10.0, 6.0],
        [2.0, 9.8],
        [2.0, -4.0],
    ]];
    let cmds = encode_polygons_mvt(&[poly], 32, 0);
    let rings = decode_mvt_polygon_rings(&cmds);
    let exteriors: Vec<_> = rings.iter().filter(|r| shoelace_2x_i64(r) > 0).collect();
    let holes: Vec<_> = rings.iter().filter(|r| shoelace_2x_i64(r) < 0).collect();
    assert!(!exteriors.is_empty(), "expected solid exterior components, got {rings:?}");
    assert_eq!(
        holes.len(),
        1,
        "pinched bay void must be emitted as 1 CCW hole, not flipped to an exterior; rings={rings:?}"
    );

    // Net signed coverage at (8.0, 10.0) inside the bay must be 0 (open void, NOT filled!).
    let cov_at = |px: f64, py: f64| -> i32 {
        rings
            .iter()
            .filter(|r| point_in_ring(px, py, r))
            .map(|r| if shoelace_2x_i64(r) > 0 { 1 } else { -1 })
            .sum()
    };
    assert_eq!(cov_at(8.0, 10.0), 0, "narrow-mouthed bay must stay open (cov=0), got rings={rings:?}");
    assert_eq!(cov_at(25.0, 10.0), 1, "right solid body must be covered");
    assert_eq!(cov_at(5.0, 18.0), 1, "left solid body outside bay must be covered");
}
