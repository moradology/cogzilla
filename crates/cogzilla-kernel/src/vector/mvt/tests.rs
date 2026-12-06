use super::*;

fn decode_varint(bytes: &[u8], pos: &mut usize) -> u64 {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let b = bytes[*pos];
        *pos += 1;
        val |= u64::from(b & 0x7F) << shift;
        if b & 0x80 == 0 {
            return val;
        }
        shift += 7;
    }
}

fn unzigzag_i32(u: u32) -> i32 {
    ((u >> 1) as i32) ^ -((u & 1) as i32)
}

#[derive(Debug)]
struct DecodedFeature {
    id: Option<u64>,
    tags: Vec<u32>,
    geom_type: u32,
    geometry: Vec<u32>,
}

#[derive(Debug)]
struct DecodedLayer {
    version: u32,
    name: String,
    extent: u32,
    keys: Vec<String>,
    values: Vec<MvtValue>,
    features: Vec<DecodedFeature>,
}

fn decode_mvt_tile(bytes: &[u8]) -> Vec<DecodedLayer> {
    let mut layers = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let tag = decode_varint(bytes, &mut pos) as u32;
        let field = tag >> 3;
        let wire = tag & 0x7;
        assert_eq!(field, 3, "Tile must only emit field 3 (layers)");
        assert_eq!(wire, 2);
        let len = decode_varint(bytes, &mut pos) as usize;
        layers.push(decode_layer(&bytes[pos..pos + len]));
        pos += len;
    }
    layers
}

fn decode_layer(bytes: &[u8]) -> DecodedLayer {
    let mut out = DecodedLayer {
        version: 0,
        name: String::new(),
        extent: 4096,
        keys: Vec::new(),
        values: Vec::new(),
        features: Vec::new(),
    };
    let mut pos = 0;
    while pos < bytes.len() {
        let tag = decode_varint(bytes, &mut pos) as u32;
        let field = tag >> 3;
        let wire = tag & 0x7;
        match (field, wire) {
            (1, 2) => {
                let l = decode_varint(bytes, &mut pos) as usize;
                out.name = String::from_utf8(bytes[pos..pos + l].to_vec()).unwrap();
                pos += l;
            }
            (2, 2) => {
                let l = decode_varint(bytes, &mut pos) as usize;
                out.features.push(decode_feature(&bytes[pos..pos + l]));
                pos += l;
            }
            (3, 2) => {
                let l = decode_varint(bytes, &mut pos) as usize;
                out.keys
                    .push(String::from_utf8(bytes[pos..pos + l].to_vec()).unwrap());
                pos += l;
            }
            (4, 2) => {
                let l = decode_varint(bytes, &mut pos) as usize;
                out.values.push(decode_value(&bytes[pos..pos + l]));
                pos += l;
            }
            (5, 0) => out.extent = decode_varint(bytes, &mut pos) as u32,
            (15, 0) => out.version = decode_varint(bytes, &mut pos) as u32,
            other => panic!("unexpected layer tag {other:?}"),
        }
    }
    out
}

fn decode_feature(bytes: &[u8]) -> DecodedFeature {
    let mut f = DecodedFeature {
        id: None,
        tags: Vec::new(),
        geom_type: 0,
        geometry: Vec::new(),
    };
    let mut pos = 0;
    while pos < bytes.len() {
        let tag = decode_varint(bytes, &mut pos) as u32;
        match (tag >> 3, tag & 0x7) {
            (1, 0) => f.id = Some(decode_varint(bytes, &mut pos)),
            (2, 2) => {
                let l = decode_varint(bytes, &mut pos) as usize;
                let end = pos + l;
                while pos < end {
                    f.tags.push(decode_varint(bytes, &mut pos) as u32);
                }
            }
            (3, 0) => f.geom_type = decode_varint(bytes, &mut pos) as u32,
            (4, 2) => {
                let l = decode_varint(bytes, &mut pos) as usize;
                let end = pos + l;
                while pos < end {
                    f.geometry.push(decode_varint(bytes, &mut pos) as u32);
                }
            }
            other => panic!("unexpected feature tag {other:?}"),
        }
    }
    f
}

fn decode_value(bytes: &[u8]) -> MvtValue {
    let mut pos = 0;
    let tag = decode_varint(bytes, &mut pos) as u32;
    match (tag >> 3, tag & 0x7) {
        (1, 2) => {
            let l = decode_varint(bytes, &mut pos) as usize;
            MvtValue::String(String::from_utf8(bytes[pos..pos + l].to_vec()).unwrap())
        }
        (3, 1) => {
            let raw: [u8; 8] = bytes[pos..pos + 8].try_into().unwrap();
            MvtValue::Double(f64::from_le_bytes(raw))
        }
        (4, 0) => MvtValue::Int(decode_varint(bytes, &mut pos) as i64),
        (5, 0) => MvtValue::Uint(decode_varint(bytes, &mut pos)),
        (6, 0) => {
            let u = decode_varint(bytes, &mut pos);
            let s = ((u >> 1) as i64) ^ -((u & 1) as i64);
            MvtValue::Sint(s)
        }
        (7, 0) => MvtValue::Bool(decode_varint(bytes, &mut pos) != 0),
        other => panic!("unexpected value tag {other:?}"),
    }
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
    assert!(encode_polygons_mvt(&[vec![shell.clone(), rect(-2.0, 12.0, -2.0, 12.0)]], 10, 0).is_empty());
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
fn wire_schema_varints_zigzag_and_deduplication_match_mvt_2_1() {
    assert_eq!(zigzag_i32(0), 0);
    assert_eq!(zigzag_i32(-1), 1);
    assert_eq!(zigzag_i32(1), 2);
    assert_eq!(zigzag_i32(-2), 3);
    assert_eq!(command_integer(CMD_MOVE_TO, 1), 9);
    assert_eq!(command_integer(CMD_LINE_TO, 3), 26);
    assert_eq!(command_integer(CMD_CLOSE_PATH, 1), 15);

    let mut layer = MvtLayer::new("contours", DEFAULT_MVT_EXTENT);
    layer.add_lines_clipped(
        Some(1),
        &[vec![[0.0, 100.0], [1000.0, 100.0], [2000.0, 200.0]]],
        DEFAULT_MVT_BUFFER,
        &[("elevation", MvtValue::Double(500.0))],
    );
    layer.add_lines_clipped(
        Some(2),
        &[vec![[100.0, 300.0], [200.0, 400.0]]],
        DEFAULT_MVT_BUFFER,
        &[("elevation", MvtValue::Double(500.0))],
    );

    let wire = encode_mvt_tile(&[layer]);
    let decoded = decode_mvt_tile(&wire);
    assert_eq!(decoded.len(), 1);
    let l = &decoded[0];
    assert_eq!(l.version, 2);
    assert_eq!(l.name, "contours");
    assert_eq!(l.extent, 4096);
    assert_eq!(l.keys, vec!["elevation"]);
    assert_eq!(l.values, vec![MvtValue::Double(500.0)]);
    assert_eq!(l.features.len(), 2);
    assert_eq!(l.features[0].id, Some(1));
    assert_eq!(l.features[0].geom_type, GeomType::LineString as u32);
    assert_eq!(l.features[0].tags, vec![0, 0]);
    assert_eq!(l.features[1].tags, vec![0, 0]);
}

#[test]
fn line_sanitizer_never_emits_zero_delta_lineto_and_drops_spikes() {
    let mut layer = MvtLayer::new("contours", 4096);
    // Sub-unit steps collapse to identical integer points, plus a 180-deg spike.
    layer.add_lines_clipped(
        Some(7),
        &[
            vec![[10.1, 10.2], [10.3, 10.1], [20.0, 10.0], [10.2, 10.4]],
            vec![[50.0, 50.0], [50.2, 50.1]],
        ],
        64,
        &[("elevation", MvtValue::Double(100.0))],
    );
    // First line [10,10] -> [20,10] -> [10,10] collapses to a spike and drops;
    // second line [50,50] -> [50,50] drops.
    assert!(layer.features.is_empty());

    // Valid multi-segment line with repeated midpoints must strip duplicates and keep non-zero deltas.
    layer.add_lines_clipped(
        Some(8),
        &[vec![[10.1, 10.2], [10.3, 10.4], [50.0, 60.0], [50.2, 60.1], [100.0, 80.0]]],
        64,
        &[("elevation", MvtValue::Double(200.0))],
    );
    assert_eq!(layer.features.len(), 1);
    let geom = &layer.features[0].geometry;
    let mut cx = 0i32;
    let mut cy = 0i32;
    let mut i = 0;
    let mut pts = Vec::new();
    while i < geom.len() {
        let ci = geom[i];
        i += 1;
        let cmd = ci & 0x7;
        let cnt = (ci >> 3) as usize;
        for _ in 0..cnt {
            let dx = unzigzag_i32(geom[i]);
            let dy = unzigzag_i32(geom[i + 1]);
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
fn polygon_clipper_enforces_buffer_bounds_cw_exterior_ccw_hole_and_cursor_persistence() {
    // Exterior supplied CCW in Y-down, spanning outside [-64, 4160] on the left and bottom.
    let ext = vec![
        [-200.0, 100.0],
        [-200.0, 5000.0],
        [2000.0, 5000.0],
        [2000.0, 100.0],
        [-200.0, 100.0],
    ];
    // Hole supplied CW in Y-down (opposite of required CCW) inside the clipped area.
    let hole = vec![
        [500.0, 500.0],
        [1500.0, 500.0],
        [1500.0, 1500.0],
        [500.0, 1500.0],
        [500.0, 500.0],
    ];

    let mut layer = MvtLayer::new("isobands", 4096);
    layer.add_polygons_clipped(
        Some(1),
        &[vec![ext, hole]],
        64,
        &[
            ("min_elevation", MvtValue::Double(100.0)),
            ("max_elevation", MvtValue::Double(200.0)),
        ],
    );

    let wire = encode_mvt_tile(&[layer]);
    let decoded = decode_mvt_tile(&wire);
    assert_eq!(decoded[0].features.len(), 1);
    let feat = &decoded[0].features[0];
    assert_eq!(feat.geom_type, GeomType::Polygon as u32);
    let rings = decode_polygon_rings(&feat.geometry);
    assert_eq!(rings.len(), 2);

    // Exterior must be clipped to [-64, 4160] and oriented CW (area > 0 in Y-down).
    assert!(shoelace_2x_i64(&rings[0]) > 0, "exterior must be CW in Y-down");
    for &[x, y] in &rings[0] {
        assert!((-64..=4160).contains(&x), "x={x} outside [-64, 4160]");
        assert!((-64..=4160).contains(&y), "y={y} outside [-64, 4160]");
    }
    assert!(rings[0].contains(&[-64, 100]));
    assert!(rings[0].contains(&[-64, 4160]));
    assert!(rings[0].contains(&[2000, 4160]));
    assert!(rings[0].contains(&[2000, 100]));

    // Hole must be oriented CCW (area < 0 in Y-down) and match exact coordinates (verifying cursor persistence).
    assert!(shoelace_2x_i64(&rings[1]) < 0, "hole must be CCW in Y-down");
    let min_x = rings[1].iter().map(|p| p[0]).min().unwrap();
    let max_x = rings[1].iter().map(|p| p[0]).max().unwrap();
    let min_y = rings[1].iter().map(|p| p[1]).min().unwrap();
    let max_y = rings[1].iter().map(|p| p[1]).max().unwrap();
    assert_eq!((min_x, max_x, min_y, max_y), (500, 1500, 500, 1500));
}
