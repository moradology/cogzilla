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
