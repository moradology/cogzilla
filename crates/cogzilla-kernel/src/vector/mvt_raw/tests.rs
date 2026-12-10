//! Tests vendored with the encoders from `isoline` 0.0.

use super::*;
use crate::vector::ring::orient_ring_y_up;

fn unzigzag_i32(u: u32) -> i32 {
    ((u >> 1) as i32) ^ -((u & 1) as i32)
}

fn decode_polygon_rings(geom: &[u32]) -> Vec<Vec<[i32; 2]>> {
    let mut rings = Vec::new();
    let mut cur_ring = Vec::new();
    let mut cx = 0i32;
    let mut cy = 0i32;
    let mut i = 0;
    while i < geom.len() {
        let cmd_int = geom[i];
        i += 1;
        let cmd = cmd_int & 0x7;
        let count = (cmd_int >> 3) as usize;
        match cmd {
            CMD_MOVE_TO => {
                assert_eq!(count, 1);
                cx += unzigzag_i32(geom[i]);
                cy += unzigzag_i32(geom[i + 1]);
                i += 2;
                cur_ring.push([cx, cy]);
            }
            CMD_LINE_TO => {
                assert!(count >= 1);
                for _ in 0..count {
                    let dx = unzigzag_i32(geom[i]);
                    let dy = unzigzag_i32(geom[i + 1]);
                    i += 2;
                    assert!(dx != 0 || dy != 0, "zero-delta LineTo(0, 0) forbidden");
                    cx += dx;
                    cy += dy;
                    cur_ring.push([cx, cy]);
                }
            }
            CMD_CLOSE_PATH => {
                assert_eq!(count, 1);
                rings.push(std::mem::take(&mut cur_ring));
            }
            other => panic!("unexpected MVT cmd {other}"),
        }
    }
    assert!(cur_ring.is_empty());
    rings
}

#[test]
fn clipping_cancels_full_and_partial_hole_edges() {
    let rect = |lo, hi, y0, y1| vec![[lo, y0], [hi, y0], [hi, y1], [lo, y1]];
    let shell = rect(-5.0, 15.0, -5.0, 15.0);
    assert!(
        encode_polygons_mvt(&[vec![shell.clone(), rect(-2.0, 12.0, -2.0, 12.0)]], 10, 0).is_empty()
    );
    let commands = encode_polygons_mvt(&[vec![shell, rect(2.0, 8.0, -2.0, 4.0)]], 10, 0);
    let rings = decode_polygon_rings(&commands);
    assert_eq!(rings.len(), 1);
    assert_eq!(shoelace_2x_i64(&rings[0]), 2 * (100 - 24));
}

#[test]
fn interior_quantized_pinch_splits_into_two_squares() {
    let ring = vec![
        [2.0, 2.0],
        [5.0, 2.0],
        [5.2, 4.8],
        [8.0, 5.0],
        [8.0, 8.0],
        [5.0, 8.0],
        [4.8, 5.2],
        [2.0, 5.0],
    ];
    let rings = decode_polygon_rings(&encode_polygons_mvt(&[vec![ring]], 10, 0));
    assert_eq!(rings.len(), 2);
    for r in rings {
        assert_eq!(r.len(), 4);
        assert_eq!(shoelace_2x_i64(&r), 18);
    }
}

#[test]
fn tiny_translated_geojson_shell_is_rewound() {
    let (x, y, s) = (100.0, 45.0, 1e-7);
    let mut ring = [[x, y], [x, y + s], [x + s, y + s], [x + s, y], [x, y]];
    orient_ring_y_up(&mut ring, true);
    assert_eq!(ring[1], [x + s, y]);
}

#[test]
fn command_integers_and_zigzag_match_mvt_2_1() {
    assert_eq!(zigzag_i32(0), 0);
    assert_eq!(zigzag_i32(-1), 1);
    assert_eq!(zigzag_i32(1), 2);
    assert_eq!(zigzag_i32(-2), 3);
    assert_eq!(command_integer(CMD_MOVE_TO, 1), 9);
    assert_eq!(command_integer(CMD_LINE_TO, 3), 26);
    assert_eq!(command_integer(CMD_CLOSE_PATH, 1), 15);
    // The second segment is clipped at x = 1064 (y = 106.4): MoveTo(0, 100), LineTo(+1000, 0), (+64, +6).
    let cmds = encode_lines_mvt(
        &[vec![[0.0, 100.0], [1000.0, 100.0], [2000.0, 200.0]]],
        1000,
        64,
    );
    assert_eq!(cmds, [9, 0, 200, 18, 2000, 0, 128, 12]);
}

#[test]
fn line_sanitizer_never_emits_zero_delta_lineto_and_drops_spikes() {
    // Sub-unit steps collapse to identical integer points, plus a 180-deg spike.
    let lines = [
        vec![[10.1, 10.2], [10.3, 10.1], [20.0, 10.0], [10.2, 10.4]],
        vec![[50.0, 50.0], [50.2, 50.1]],
    ];
    assert!(encode_lines_mvt(&lines, 4096, 64).is_empty());

    let geom = encode_lines_mvt(
        &[vec![
            [10.1, 10.2],
            [10.3, 10.4],
            [50.0, 60.0],
            [50.2, 60.1],
            [100.0, 80.0],
        ]],
        4096,
        64,
    );
    let (mut cx, mut cy, mut i) = (0i32, 0i32, 0);
    let mut pts = Vec::new();
    while i < geom.len() {
        let (cmd, cnt) = (geom[i] & 0x7, (geom[i] >> 3) as usize);
        i += 1;
        for _ in 0..cnt {
            let (dx, dy) = (unzigzag_i32(geom[i]), unzigzag_i32(geom[i + 1]));
            i += 2;
            if cmd == CMD_LINE_TO {
                assert!(dx != 0 || dy != 0);
            }
            cx += dx;
            cy += dy;
            pts.push([cx, cy]);
        }
    }
    assert_eq!(pts, vec![[10, 10], [50, 60], [100, 80]]);
}

#[test]
fn polygon_encoder_clips_to_the_buffer_and_orients_cw_exterior_ccw_hole() {
    // Exterior CCW in Y-down, spanning outside [-64, 4160]; hole CW (both the wrong way round).
    let ext = vec![
        [-200.0, 100.0],
        [-200.0, 5000.0],
        [2000.0, 5000.0],
        [2000.0, 100.0],
        [-200.0, 100.0],
    ];
    let hole = vec![
        [500.0, 500.0],
        [1500.0, 500.0],
        [1500.0, 1500.0],
        [500.0, 1500.0],
        [500.0, 500.0],
    ];
    let rings = decode_polygon_rings(&encode_polygons_mvt(&[vec![ext, hole]], 4096, 64));
    assert_eq!(rings.len(), 2);
    assert!(
        shoelace_2x_i64(&rings[0]) > 0,
        "exterior must be CW in Y-down"
    );
    for &[x, y] in &rings[0] {
        assert!(
            (-64..=4160).contains(&x) && (-64..=4160).contains(&y),
            "({x}, {y})"
        );
    }
    for corner in [[-64, 100], [-64, 4160], [2000, 4160], [2000, 100]] {
        assert!(rings[0].contains(&corner), "{corner:?}");
    }
    assert!(shoelace_2x_i64(&rings[1]) < 0, "hole must be CCW in Y-down");
    let xs = rings[1].iter().map(|p| p[0]);
    let ys = rings[1].iter().map(|p| p[1]);
    assert_eq!(
        (xs.clone().min(), xs.max(), ys.clone().min(), ys.max()),
        (Some(500), Some(1500), Some(500), Some(1500))
    );
}
