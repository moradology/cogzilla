//! Zero-dependency, `#![forbid(unsafe_code)]` Mapbox Vector Tile (MVT 2.1) protobuf wire encoder,
//! Sutherland-Hodgman polygon clipper, Liang-Barsky polyline clipper, and integer-grid geometry sanitizer (#788).
//!
//! Wire schema (MVT 2.1):
//! - `Tile { repeated Layer layers = 3 }`
//! - `Layer { required string name = 1; repeated Feature features = 2; repeated string keys = 3; repeated Value values = 4; optional uint32 extent = 5; required uint32 version = 15 }`
//! - `Feature { optional uint64 id = 1; repeated uint32 tags = 2 [packed]; optional GeomType type = 3; repeated uint32 geometry = 4 [packed] }`
//! - `Value { string_value = 1; float_value = 2; double_value = 3; int_value = 4; uint_value = 5; sint_value = 6; bool_value = 7 }`

use std::collections::HashMap;

use cogzilla_codec::{encode_varint_u32, encode_varint_u64};

/// Default MVT 2.1 layer coordinate extent (`0..=4096`).
pub const DEFAULT_MVT_EXTENT: u32 = 4096;

/// Default clip buffer around `[0, 4096]` in MVT extent units (`64` units = `4` px at `tile_size = 256`).
pub const DEFAULT_MVT_BUFFER: i32 = 64;

const CMD_MOVE_TO: u32 = 1;
const CMD_LINE_TO: u32 = 2;
const CMD_CLOSE_PATH: u32 = 7;

const WIRE_VARINT: u32 = 0;
const WIRE_64BIT: u32 = 1;
const WIRE_LEN: u32 = 2;

/// MVT 2.1 feature geometry type (`Feature.type = 3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GeomType {
    Point = 1,
    LineString = 2,
    Polygon = 3,
}

/// Property value encodable into MVT `Layer.values`.
#[derive(Debug, Clone, PartialEq)]
pub enum MvtValue {
    String(String),
    Double(f64),
    Int(i64),
    Uint(u64),
    Sint(i64),
    Bool(bool),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ValueKey {
    String(String),
    Double(u64),
    Int(i64),
    Uint(u64),
    Sint(i64),
    Bool(bool),
}

impl MvtValue {
    fn key(&self) -> ValueKey {
        match self {
            Self::String(s) => ValueKey::String(s.clone()),
            Self::Double(v) => {
                let norm = if *v == 0.0 { 0.0 } else { *v };
                ValueKey::Double(norm.to_bits())
            }
            Self::Int(v) => ValueKey::Int(*v),
            Self::Uint(v) => ValueKey::Uint(*v),
            Self::Sint(v) => ValueKey::Sint(*v),
            Self::Bool(v) => ValueKey::Bool(*v),
        }
    }

    fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Self::String(s) => {
                encode_tag(1, WIRE_LEN, out);
                encode_varint_u64(s.len() as u64, out);
                out.extend_from_slice(s.as_bytes());
            }
            Self::Double(v) => {
                encode_tag(3, WIRE_64BIT, out);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Self::Int(v) => {
                encode_tag(4, WIRE_VARINT, out);
                encode_varint_u64(*v as u64, out);
            }
            Self::Uint(v) => {
                encode_tag(5, WIRE_VARINT, out);
                encode_varint_u64(*v, out);
            }
            Self::Sint(v) => {
                encode_tag(6, WIRE_VARINT, out);
                encode_varint_u64(zigzag_i64(*v), out);
            }
            Self::Bool(b) => {
                encode_tag(7, WIRE_VARINT, out);
                encode_varint_u64(u64::from(*b), out);
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MvtFeature {
    pub id: Option<u64>,
    pub tags: Vec<u32>,
    pub geom_type: GeomType,
    pub geometry: Vec<u32>,
}

/// Builder for a single MVT 2.1 `Layer` with deduplicated `keys` and `values` tables.
#[derive(Debug, Clone)]
pub struct MvtLayer {
    pub name: String,
    pub extent: u32,
    pub keys: Vec<String>,
    pub values: Vec<MvtValue>,
    pub features: Vec<MvtFeature>,
    key_index: HashMap<String, u32>,
    value_index: HashMap<ValueKey, u32>,
}

impl MvtLayer {
    /// Create an empty MVT 2.1 layer (`version = 2`, given `extent`).
    pub fn new(name: impl Into<String>, extent: u32) -> Self {
        Self {
            name: name.into(),
            extent,
            keys: Vec::new(),
            values: Vec::new(),
            features: Vec::new(),
            key_index: HashMap::new(),
            value_index: HashMap::new(),
        }
    }

    /// Intern a key string into `Layer.keys` and return its index.
    pub fn intern_key(&mut self, key: &str) -> u32 {
        if let Some(&idx) = self.key_index.get(key) {
            return idx;
        }
        let idx = self.keys.len() as u32;
        let owned = key.to_string();
        self.keys.push(owned.clone());
        self.key_index.insert(owned, idx);
        idx
    }

    /// Intern a property value into `Layer.values` and return its index.
    pub fn intern_value(&mut self, val: MvtValue) -> u32 {
        let vk = val.key();
        if let Some(&idx) = self.value_index.get(&vk) {
            return idx;
        }
        let idx = self.values.len() as u32;
        self.values.push(val);
        self.value_index.insert(vk, idx);
        idx
    }

    /// Append a pre-encoded feature with property `(key, value)` pairs.
    pub fn add_feature(
        &mut self,
        id: Option<u64>,
        geom_type: GeomType,
        geometry: Vec<u32>,
        props: &[(&str, MvtValue)],
    ) {
        if geometry.is_empty() {
            return;
        }
        let mut tags = Vec::with_capacity(props.len() * 2);
        for (k, v) in props {
            let ki = self.intern_key(k);
            let vi = self.intern_value(v.clone());
            tags.push(ki);
            tags.push(vi);
        }
        self.features.push(MvtFeature {
            id,
            tags,
            geom_type,
            geometry,
        });
    }

    /// Quantize, clip, sanitize, and append a multi-polyline feature (`GeomType::LineString`).
    pub fn add_lines_clipped(
        &mut self,
        id: Option<u64>,
        lines: &[Vec<[f64; 2]>],
        buffer: i32,
        props: &[(&str, MvtValue)],
    ) {
        let geom = encode_lines_mvt(lines, self.extent, buffer);
        if !geom.is_empty() {
            self.add_feature(id, GeomType::LineString, geom, props);
        }
    }

    /// Quantize, clip, sanitize, orient (MVT 2.1 CW exterior / CCW hole in Y-down), and append
    /// a multi-polygon feature (`GeomType::Polygon`). Each polygon is `[exterior, hole1, ...]`.
    pub fn add_polygons_clipped(
        &mut self,
        id: Option<u64>,
        polygons: &[Vec<Vec<[f64; 2]>>],
        buffer: i32,
        props: &[(&str, MvtValue)],
    ) {
        let geom = encode_polygons_mvt(polygons, self.extent, buffer);
        if !geom.is_empty() {
            self.add_feature(id, GeomType::Polygon, geom, props);
        }
    }

    /// Serialize this `Layer` as raw protobuf message bytes (without outer `Tile.layers` field tag).
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        // Layer.version = 15 (required uint32, MVT 2.1 => 2)
        encode_tag(15, WIRE_VARINT, &mut out);
        encode_varint_u64(2, &mut out);

        // Layer.name = 1 (required string)
        encode_tag(1, WIRE_LEN, &mut out);
        encode_varint_u64(self.name.len() as u64, &mut out);
        out.extend_from_slice(self.name.as_bytes());

        // Layer.features = 2 (repeated Feature)
        let mut feat_buf = Vec::with_capacity(128);
        let mut packed_buf = Vec::with_capacity(128);
        for feat in &self.features {
            feat_buf.clear();
            if let Some(fid) = feat.id {
                encode_tag(1, WIRE_VARINT, &mut feat_buf);
                encode_varint_u64(fid, &mut feat_buf);
            }
            if !feat.tags.is_empty() {
                packed_buf.clear();
                for &t in &feat.tags {
                    encode_varint_u32(t, &mut packed_buf);
                }
                encode_tag(2, WIRE_LEN, &mut feat_buf);
                encode_varint_u64(packed_buf.len() as u64, &mut feat_buf);
                feat_buf.extend_from_slice(&packed_buf);
            }
            encode_tag(3, WIRE_VARINT, &mut feat_buf);
            encode_varint_u64(feat.geom_type as u64, &mut feat_buf);

            if !feat.geometry.is_empty() {
                packed_buf.clear();
                for &g in &feat.geometry {
                    encode_varint_u32(g, &mut packed_buf);
                }
                encode_tag(4, WIRE_LEN, &mut feat_buf);
                encode_varint_u64(packed_buf.len() as u64, &mut feat_buf);
                feat_buf.extend_from_slice(&packed_buf);
            }

            encode_tag(2, WIRE_LEN, &mut out);
            encode_varint_u64(feat_buf.len() as u64, &mut out);
            out.extend_from_slice(&feat_buf);
        }

        // Layer.keys = 3 (repeated string)
        for key in &self.keys {
            encode_tag(3, WIRE_LEN, &mut out);
            encode_varint_u64(key.len() as u64, &mut out);
            out.extend_from_slice(key.as_bytes());
        }

        // Layer.values = 4 (repeated Value)
        let mut val_buf = Vec::with_capacity(32);
        for val in &self.values {
            val_buf.clear();
            val.encode(&mut val_buf);
            encode_tag(4, WIRE_LEN, &mut out);
            encode_varint_u64(val_buf.len() as u64, &mut out);
            out.extend_from_slice(&val_buf);
        }

        // Layer.extent = 5 (optional uint32)
        encode_tag(5, WIRE_VARINT, &mut out);
        encode_varint_u64(u64::from(self.extent), &mut out);

        out
    }
}

/// Encode one or more [`MvtLayer`]s into a complete MVT 2.1 `Tile` protobuf payload.
pub fn encode_mvt_tile(layers: &[MvtLayer]) -> Vec<u8> {
    let mut out = Vec::with_capacity(512);
    for layer in layers {
        let layer_bytes = layer.encode_bytes();
        // Tile.layers = 3 (repeated Layer)
        encode_tag(3, WIRE_LEN, &mut out);
        encode_varint_u64(layer_bytes.len() as u64, &mut out);
        out.extend_from_slice(&layer_bytes);
    }
    out
}

#[inline(always)]
fn encode_tag(field_number: u32, wire_type: u32, out: &mut Vec<u8>) {
    encode_varint_u32((field_number << 3) | wire_type, out);
}

#[inline(always)]
pub(crate) const fn zigzag_i32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline(always)]
pub(crate) const fn zigzag_i64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline(always)]
pub(crate) const fn command_integer(cmd: u32, count: u32) -> u32 {
    (cmd & 0x7) | (count << 3)
}

/// Signed `2 * area` in integer coordinates via the shoelace formula:
/// `> 0` is CW in Y-down screen space (`0..4096`), `< 0` is CCW in Y-down screen space.
#[inline]
pub fn shoelace_2x_i64(ring: &[[i32; 2]]) -> i64 {
    let n = ring.len();
    if n < 3 {
        return 0;
    }
    let mut sum = 0i64;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        sum += i64::from(a[0]) * i64::from(b[1]) - i64::from(b[0]) * i64::from(a[1]);
    }
    sum
}

/// Signed `2 * area` in floating-point coordinates via the shoelace formula.
#[inline]
pub fn shoelace_2x_f64(ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    sum
}

/// Orient a closed ring (`first == last` or open) for RFC 7946 GeoJSON (Y-up coordinate space):
/// `is_exterior == true` -> CCW (`area > 0`), `is_exterior == false` (hole) -> CW (`area < 0`).
pub fn orient_ring_y_up(ring: &mut [[f64; 2]], is_exterior: bool) {
    if ring.len() < 4 {
        return;
    }
    let open_len = if ring.first() == ring.last() {
        ring.len() - 1
    } else {
        ring.len()
    };
    let area2 = shoelace_2x_f64(&ring[..open_len]);
    let flip = if is_exterior { area2 < 0.0 } else { area2 > 0.0 };
    if flip {
        ring.reverse();
    }
}

/// Liang-Barsky clip of a single segment `p0 -> p1` against `[min_x, min_y, max_x, max_y]`.
fn clip_segment_rect(
    p0: [f64; 2],
    p1: [f64; 2],
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> Option<([f64; 2], [f64; 2])> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;
    for (p, q) in [
        (-dx, p0[0] - min_x),
        (dx, max_x - p0[0]),
        (-dy, p0[1] - min_y),
        (dy, max_y - p0[1]),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    Some((
        [p0[0] + t0 * dx, p0[1] + t0 * dy],
        [p0[0] + t1 * dx, p0[1] + t1 * dy],
    ))
}

/// Clip a polyline against `[min_x, min_y, max_x, max_y]`, splitting at exits into contiguous pieces.
pub(crate) fn clip_polyline_rect(
    pts: &[[f64; 2]],
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> Vec<Vec<[f64; 2]>> {
    if pts.len() < 2 {
        return Vec::new();
    }
    let mut chains: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut cur: Vec<[f64; 2]> = Vec::new();
    for seg in pts.windows(2) {
        if let Some((a, b)) = clip_segment_rect(seg[0], seg[1], min_x, min_y, max_x, max_y) {
            if let Some(&last) = cur.last() {
                if (last[0] - a[0]).abs() <= 1e-9 && (last[1] - a[1]).abs() <= 1e-9 {
                    cur.push(b);
                } else {
                    if cur.len() >= 2 {
                        chains.push(std::mem::take(&mut cur));
                    } else {
                        cur.clear();
                    }
                    cur.push(a);
                    cur.push(b);
                }
            } else {
                cur.push(a);
                cur.push(b);
            }
        } else if cur.len() >= 2 {
            chains.push(std::mem::take(&mut cur));
        } else {
            cur.clear();
        }
    }
    if cur.len() >= 2 {
        chains.push(cur);
    }
    chains
}

#[derive(Clone, Copy)]
enum ClipEdge {
    Left(f64),
    Right(f64),
    Top(f64),
    Bottom(f64),
}

impl ClipEdge {
    #[inline]
    fn inside(self, p: [f64; 2]) -> bool {
        match self {
            Self::Left(x) => p[0] >= x,
            Self::Right(x) => p[0] <= x,
            Self::Top(y) => p[1] >= y,
            Self::Bottom(y) => p[1] <= y,
        }
    }

    #[inline]
    fn intersect(self, a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
        match self {
            Self::Left(x) | Self::Right(x) => {
                let dx = b[0] - a[0];
                let t = if dx.abs() <= 1e-30 {
                    0.5
                } else {
                    ((x - a[0]) / dx).clamp(0.0, 1.0)
                };
                [x, a[1] + t * (b[1] - a[1])]
            }
            Self::Top(y) | Self::Bottom(y) => {
                let dy = b[1] - a[1];
                let t = if dy.abs() <= 1e-30 {
                    0.5
                } else {
                    ((y - a[1]) / dy).clamp(0.0, 1.0)
                };
                [a[0] + t * (b[0] - a[0]), y]
            }
        }
    }
}

/// Sutherland-Hodgman polygon ring clipper against `[min_x, min_y, max_x, max_y]`.
/// Returns an open ring (without duplicate closing vertex), or empty if clipped away.
pub(crate) fn sutherland_hodgman_clip_ring(
    ring: &[[f64; 2]],
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> Vec<[f64; 2]> {
    let open_len = if ring.len() >= 2 && ring.first() == ring.last() {
        ring.len() - 1
    } else {
        ring.len()
    };
    if open_len < 3 {
        return Vec::new();
    }
    let mut output: Vec<[f64; 2]> = ring[..open_len].to_vec();
    for edge in [
        ClipEdge::Left(min_x),
        ClipEdge::Right(max_x),
        ClipEdge::Top(min_y),
        ClipEdge::Bottom(max_y),
    ] {
        if output.len() < 3 {
            return Vec::new();
        }
        let input = std::mem::take(&mut output);
        let Some(&last) = input.last() else {
            return Vec::new();
        };
        let mut prev = last;
        let mut prev_in = edge.inside(prev);
        for &curr in &input {
            let curr_in = edge.inside(curr);
            if curr_in {
                if !prev_in {
                    output.push(edge.intersect(prev, curr));
                }
                output.push(curr);
            } else if prev_in {
                output.push(edge.intersect(prev, curr));
            }
            prev = curr;
            prev_in = curr_in;
        }
    }
    output
}

/// Sanitize a quantized integer polyline:
/// deduplicate consecutive points and iteratively remove 180-degree backtracking spikes (`p[i-1] == p[i+1]`).
pub(crate) fn sanitize_int_line(raw: &[[i32; 2]]) -> Vec<[i32; 2]> {
    let mut pts: Vec<[i32; 2]> = Vec::with_capacity(raw.len());
    for &p in raw {
        while pts.len() >= 2 && pts[pts.len() - 2] == p {
            pts.pop();
        }
        if pts.last().copied() != Some(p) {
            pts.push(p);
        }
    }
    if pts.len() < 2 {
        pts.clear();
    }
    pts
}

/// Sanitize a quantized integer polygon ring (open loop, without closing duplicate):
/// deduplicate consecutive/wrap-around identical points, iteratively remove 180-degree spikes and
/// collinear midpoints, and return empty if degenerate (`len < 3` or zero shoelace area).
pub(crate) fn sanitize_int_ring(raw: &[[i32; 2]]) -> Vec<[i32; 2]> {
    let mut pts = raw.to_vec();
    loop {
        let mut changed = false;
        // 1. Deduplicate consecutive identical points (and wrap-around last == first).
        let mut dedup: Vec<[i32; 2]> = Vec::with_capacity(pts.len());
        for p in pts {
            if dedup.last().copied() != Some(p) {
                dedup.push(p);
            } else {
                changed = true;
            }
        }
        while dedup.len() > 1 && dedup.first() == dedup.last() {
            dedup.pop();
            changed = true;
        }
        if dedup.len() < 3 {
            return Vec::new();
        }

        // 2. Remove collinear midpoints and 180-degree backtracking spikes (`cross == 0`).
        let n = dedup.len();
        let mut filtered: Vec<[i32; 2]> = Vec::with_capacity(n);
        for i in 0..n {
            let prev = dedup[(i + n - 1) % n];
            let curr = dedup[i];
            let next = dedup[(i + 1) % n];
            let dx1 = i64::from(curr[0]) - i64::from(prev[0]);
            let dy1 = i64::from(curr[1]) - i64::from(prev[1]);
            let dx2 = i64::from(next[0]) - i64::from(curr[0]);
            let dy2 = i64::from(next[1]) - i64::from(curr[1]);
            if dx1 * dy2 - dy1 * dx2 == 0 {
                changed = true;
                continue;
            }
            filtered.push(curr);
        }
        pts = filtered;
        if pts.len() < 3 {
            return Vec::new();
        }
        if !changed {
            break;
        }
    }
    if shoelace_2x_i64(&pts) == 0 {
        return Vec::new();
    }
    pts
}

/// Quantize, clip to `[-buffer, extent + buffer]`, sanitize, and encode MVT `LineString` commands.
pub fn encode_lines_mvt(lines: &[Vec<[f64; 2]>], extent: u32, buffer: i32) -> Vec<u32> {
    let min_b = -f64::from(buffer);
    let max_b = f64::from(extent) + f64::from(buffer);
    let mut cmds = Vec::new();
    let mut cx = 0i32;
    let mut cy = 0i32;

    for line in lines {
        for piece in clip_polyline_rect(line, min_b, min_b, max_b, max_b) {
            let quantized: Vec<[i32; 2]> = piece
                .into_iter()
                .map(|[x, y]| [x.round() as i32, y.round() as i32])
                .collect();
            let clean = sanitize_int_line(&quantized);
            if clean.len() < 2 {
                continue;
            }
            // MoveTo(1)
            cmds.push(command_integer(CMD_MOVE_TO, 1));
            cmds.push(zigzag_i32(clean[0][0] - cx));
            cmds.push(zigzag_i32(clean[0][1] - cy));
            cx = clean[0][0];
            cy = clean[0][1];

            // LineTo(len - 1)
            cmds.push(command_integer(CMD_LINE_TO, (clean.len() - 1) as u32));
            for &[px, py] in &clean[1..] {
                let dx = px - cx;
                let dy = py - cy;
                debug_assert!(dx != 0 || dy != 0, "MVT LineTo(0, 0) forbidden");
                cmds.push(zigzag_i32(dx));
                cmds.push(zigzag_i32(dy));
                cx = px;
                cy = py;
            }
        }
    }
    cmds
}

/// Quantize, Sutherland-Hodgman clip to `[-buffer, extent + buffer]`, sanitize, orient
/// (MVT 2.1 §4.3.4.4 Y-down: CW exterior `area > 0`, CCW hole `area < 0`), and encode `Polygon` commands.
pub fn encode_polygons_mvt(
    polygons: &[Vec<Vec<[f64; 2]>>],
    extent: u32,
    buffer: i32,
) -> Vec<u32> {
    let min_b = -f64::from(buffer);
    let max_b = f64::from(extent) + f64::from(buffer);
    let mut cmds = Vec::new();
    let mut cx = 0i32;
    let mut cy = 0i32;

    for poly in polygons {
        let Some(raw_ext) = poly.first() else {
            continue;
        };
        let clipped_ext = sutherland_hodgman_clip_ring(raw_ext, min_b, min_b, max_b, max_b);
        if clipped_ext.len() < 3 {
            continue;
        }
        let q_ext: Vec<[i32; 2]> = clipped_ext
            .into_iter()
            .map(|[x, y]| [x.round() as i32, y.round() as i32])
            .collect();
        let mut ext = sanitize_int_ring(&q_ext);
        if ext.len() < 3 {
            continue;
        }
        // Exterior must be CW (`area > 0` in Y-down tile coordinates).
        if shoelace_2x_i64(&ext) < 0 {
            ext.reverse();
        }

        let ext_components = split_clip_bridge_rings(&ext, min_b.round() as i32, max_b.round() as i32);
        if ext_components.is_empty() {
            continue;
        }

        let mut sanitized_holes: Vec<Vec<[i32; 2]>> = Vec::new();
        for raw_hole in &poly[1..] {
            let clipped_hole = sutherland_hodgman_clip_ring(raw_hole, min_b, min_b, max_b, max_b);
            if clipped_hole.len() < 3 {
                continue;
            }
            let q_hole: Vec<[i32; 2]> = clipped_hole
                .into_iter()
                .map(|[x, y]| [x.round() as i32, y.round() as i32])
                .collect();
            let mut hole = sanitize_int_ring(&q_hole);
            if hole.len() < 3 {
                continue;
            }
            // Hole must be CCW (`area < 0` in Y-down tile coordinates).
            if shoelace_2x_i64(&hole) > 0 {
                hole.reverse();
            }
            for mut h_comp in split_clip_bridge_rings(&hole, min_b.round() as i32, max_b.round() as i32) {
                if shoelace_2x_i64(&h_comp) > 0 {
                    h_comp.reverse();
                }
                if shoelace_2x_i64(&h_comp) < 0 {
                    sanitized_holes.push(h_comp);
                }
            }
        }

        if ext_components.len() == 1 {
            emit_ring_cmds(&ext_components[0], &mut cmds, &mut cx, &mut cy);
            for hole in &sanitized_holes {
                emit_ring_cmds(hole, &mut cmds, &mut cx, &mut cy);
            }
        } else {
            // Multiple disjoint exterior components: assign each hole to the exterior component
            // that contains all of its vertices (interior or boundary), falling back to any
            // vertex inside/on the boundary so integer-snapped holes are never silently dropped.
            let mut hole_owner: Vec<Option<usize>> = vec![None; sanitized_holes.len()];
            for (hi, hole) in sanitized_holes.iter().enumerate() {
                hole_owner[hi] = ext_components
                    .iter()
                    .position(|ext_c| hole.iter().all(|&p| point_in_or_on_int_ring(p, ext_c)))
                    .or_else(|| {
                        ext_components
                            .iter()
                            .position(|ext_c| hole.iter().any(|&p| point_in_or_on_int_ring(p, ext_c)))
                    });
            }
            for (ei, ext_c) in ext_components.iter().enumerate() {
                emit_ring_cmds(ext_c, &mut cmds, &mut cx, &mut cy);
                for (hi, hole) in sanitized_holes.iter().enumerate() {
                    if hole_owner[hi] == Some(ei) {
                        emit_ring_cmds(hole, &mut cmds, &mut cx, &mut cy);
                    }
                }
            }
        }
    }
    cmds
}

/// Split a Sutherland-Hodgman-clipped integer ring at zero-width retracing bridges along the
/// clip box boundaries `[min_i, max_i] x [min_i, max_i]` into disjoint simple components.
///
/// When a concave polygon (e.g., a U-shape) is clipped to a rectangle by Sutherland-Hodgman,
/// the output is a single ring with opposing collinear segments along the clip edge (e.g.,
/// `(1,0)->(7,0)` overlapping `(5,0)->(3,0)`). Subdividing boundary edges at all incident
/// boundary vertices, cancelling exact opposing pairs `(u->v)` / `(v->u)`, and tracing the
/// remaining directed edges recovers the exact disjoint MVT components.
fn split_clip_bridge_rings(ring: &[[i32; 2]], min_i: i32, max_i: i32) -> Vec<Vec<[i32; 2]>> {
    use std::collections::{BTreeMap, BTreeSet};

    let n = ring.len();
    if n < 3 {
        return Vec::new();
    }

    // Collect all ring vertices on each of the 4 clip boundaries for subdivision AND fast-path
    // detection of either opposing boundary edges (U-bridge) or an interior point-contact pinch
    // (e.g. vertex `(4,0)` landing strictly inside boundary edge `(1,0)->(7,0)`).
    let mut on_y_min = BTreeSet::new();
    let mut on_y_max = BTreeSet::new();
    let mut on_x_min = BTreeSet::new();
    let mut on_x_max = BTreeSet::new();
    for &[x, y] in ring {
        if y == min_i { on_y_min.insert(x); }
        if y == max_i { on_y_max.insert(x); }
        if x == min_i { on_x_min.insert(y); }
        if x == max_i { on_x_max.insert(y); }
    }

    let mut needs_split = false;
    let mut has_pos = [false; 4]; // 0: y==min, 1: y==max, 2: x==min, 3: x==max
    let mut has_neg = [false; 4];
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        if a[1] == min_i && b[1] == min_i && a[0] != b[0] {
            if b[0] > a[0] { has_pos[0] = true; } else { has_neg[0] = true; }
            let (lo, hi) = (a[0].min(b[0]), a[0].max(b[0]));
            if on_y_min.range((std::ops::Bound::Excluded(lo), std::ops::Bound::Excluded(hi))).next().is_some() {
                needs_split = true;
            }
        } else if a[1] == max_i && b[1] == max_i && a[0] != b[0] {
            if b[0] > a[0] { has_pos[1] = true; } else { has_neg[1] = true; }
            let (lo, hi) = (a[0].min(b[0]), a[0].max(b[0]));
            if on_y_max.range((std::ops::Bound::Excluded(lo), std::ops::Bound::Excluded(hi))).next().is_some() {
                needs_split = true;
            }
        } else if a[0] == min_i && b[0] == min_i && a[1] != b[1] {
            if b[1] > a[1] { has_pos[2] = true; } else { has_neg[2] = true; }
            let (lo, hi) = (a[1].min(b[1]), a[1].max(b[1]));
            if on_x_min.range((std::ops::Bound::Excluded(lo), std::ops::Bound::Excluded(hi))).next().is_some() {
                needs_split = true;
            }
        } else if a[0] == max_i && b[0] == max_i && a[1] != b[1] {
            if b[1] > a[1] { has_pos[3] = true; } else { has_neg[3] = true; }
            let (lo, hi) = (a[1].min(b[1]), a[1].max(b[1]));
            if on_x_max.range((std::ops::Bound::Excluded(lo), std::ops::Bound::Excluded(hi))).next().is_some() {
                needs_split = true;
            }
        }
    }
    if !needs_split && !(0..4).any(|k| has_pos[k] && has_neg[k]) {
        return vec![ring.to_vec()];
    }

    // Subdivide boundary edges and cancel opposing pairs `(u->v)` with `(v->u)`.
    let mut edge_counts: BTreeMap<([i32; 2], [i32; 2]), usize> = BTreeMap::new();
    let mut add_edge = |u: [i32; 2], v: [i32; 2]| {
        if u == v {
            return;
        }
        if let Some(cnt) = edge_counts.get_mut(&(v, u)) {
            *cnt -= 1;
            if *cnt == 0 {
                edge_counts.remove(&(v, u));
            }
        } else {
            *edge_counts.entry((u, v)).or_insert(0) += 1;
        }
    };

    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        if a[1] == min_i && b[1] == min_i && a[0] != b[0] {
            let (lo, hi) = (a[0].min(b[0]), a[0].max(b[0]));
            let pts: Vec<i32> = on_y_min.range(lo..=hi).copied().collect();
            if b[0] > a[0] {
                for w in pts.windows(2) { add_edge([w[0], min_i], [w[1], min_i]); }
            } else {
                for w in pts.windows(2).rev() { add_edge([w[1], min_i], [w[0], min_i]); }
            }
        } else if a[1] == max_i && b[1] == max_i && a[0] != b[0] {
            let (lo, hi) = (a[0].min(b[0]), a[0].max(b[0]));
            let pts: Vec<i32> = on_y_max.range(lo..=hi).copied().collect();
            if b[0] > a[0] {
                for w in pts.windows(2) { add_edge([w[0], max_i], [w[1], max_i]); }
            } else {
                for w in pts.windows(2).rev() { add_edge([w[1], max_i], [w[0], max_i]); }
            }
        } else if a[0] == min_i && b[0] == min_i && a[1] != b[1] {
            let (lo, hi) = (a[1].min(b[1]), a[1].max(b[1]));
            let pts: Vec<i32> = on_x_min.range(lo..=hi).copied().collect();
            if b[1] > a[1] {
                for w in pts.windows(2) { add_edge([min_i, w[0]], [min_i, w[1]]); }
            } else {
                for w in pts.windows(2).rev() { add_edge([min_i, w[1]], [min_i, w[0]]); }
            }
        } else if a[0] == max_i && b[0] == max_i && a[1] != b[1] {
            let (lo, hi) = (a[1].min(b[1]), a[1].max(b[1]));
            let pts: Vec<i32> = on_x_max.range(lo..=hi).copied().collect();
            if b[1] > a[1] {
                for w in pts.windows(2) { add_edge([max_i, w[0]], [max_i, w[1]]); }
            } else {
                for w in pts.windows(2).rev() { add_edge([max_i, w[1]], [max_i, w[0]]); }
            }
        } else {
            add_edge(a, b);
        }
    }

    // Build adjacency list and trace closed loops.
    let mut adj: BTreeMap<[i32; 2], Vec<[i32; 2]>> = BTreeMap::new();
    let mut total_edges = 0usize;
    for ((u, v), cnt) in edge_counts {
        total_edges = total_edges.saturating_add(cnt);
        let list = adj.entry(u).or_default();
        for _ in 0..cnt {
            list.push(v);
        }
    }

    let emit_if_valid = |pts: &[ [i32; 2] ], out: &mut Vec<Vec<[i32; 2]>>| {
        let mut clean = sanitize_int_ring(pts);
        if clean.len() >= 3 {
            let area = shoelace_2x_i64(&clean);
            if area != 0 {
                if area < 0 {
                    clean.reverse();
                }
                out.push(clean);
            }
        }
    };

    let max_steps = total_edges.saturating_add(1);
    let mut out = Vec::new();
    let mut pos_map: std::collections::HashMap<[i32; 2], usize> = std::collections::HashMap::new();
    while let Some((&start, _)) = adj.iter().find(|(_, vs)| !vs.is_empty()) {
        let mut loop_pts = vec![start];
        pos_map.clear();
        pos_map.insert(start, 0);
        let mut cur = start;
        let mut guard = 0usize;
        let mut closed = false;
        loop {
            guard += 1;
            if guard > max_steps {
                break;
            }
            let next_opt = adj.get_mut(&cur).and_then(Vec::pop);
            let Some(next) = next_opt else {
                break;
            };
            if next == start {
                closed = true;
                break;
            }
            // Pinch / figure-8 vertex: if `next` is already on the active walk at `pos`,
            // split off the simple closed lobe `loop_pts[pos..]` in O(1) lookup so two lobes
            // are emitted as disjoint simple rings rather than one self-touching figure-8!
            if let Some(&pos) = pos_map.get(&next) {
                let lobe = loop_pts.split_off(pos);
                for p in &lobe {
                    pos_map.remove(p);
                }
                emit_if_valid(&lobe, &mut out);
                pos_map.insert(next, loop_pts.len());
                loop_pts.push(next);
                cur = next;
                continue;
            }
            pos_map.insert(next, loop_pts.len());
            loop_pts.push(next);
            cur = next;
        }
        if !closed {
            continue;
        }
        emit_if_valid(&loop_pts, &mut out);
    }
    out
}

fn point_on_int_segment(pt: [i32; 2], a: [i32; 2], b: [i32; 2]) -> bool {
    let cross = i64::from(pt[0] - a[0]) * i64::from(b[1] - a[1])
        - i64::from(pt[1] - a[1]) * i64::from(b[0] - a[0]);
    if cross != 0 {
        return false;
    }
    pt[0] >= a[0].min(b[0])
        && pt[0] <= a[0].max(b[0])
        && pt[1] >= a[1].min(b[1])
        && pt[1] <= a[1].max(b[1])
}

fn point_in_or_on_int_ring(pt: [i32; 2], ring: &[[i32; 2]]) -> bool {
    let n = ring.len();
    let px = f64::from(pt[0]);
    let py = f64::from(pt[1]);
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        if point_on_int_segment(pt, ring[j], ring[i]) {
            return true;
        }
        // Exact integer point-on-segment check so vertices snapped onto a ring's edge are
        // recognized as on the boundary (half-open ray-casting excludes right/top edges).
        let cross = (i64::from(pt[0]) - i64::from(ring[j][0]))
            * (i64::from(ring[i][1]) - i64::from(ring[j][1]))
            - (i64::from(pt[1]) - i64::from(ring[j][1]))
                * (i64::from(ring[i][0]) - i64::from(ring[j][0]));
        if cross == 0
            && pt[0] >= ring[i][0].min(ring[j][0])
            && pt[0] <= ring[i][0].max(ring[j][0])
            && pt[1] >= ring[i][1].min(ring[j][1])
            && pt[1] <= ring[i][1].max(ring[j][1])
        {
            return true;
        }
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

fn emit_ring_cmds(ring: &[[i32; 2]], cmds: &mut Vec<u32>, cx: &mut i32, cy: &mut i32) {
    // MoveTo(1)
    cmds.push(command_integer(CMD_MOVE_TO, 1));
    cmds.push(zigzag_i32(ring[0][0] - *cx));
    cmds.push(zigzag_i32(ring[0][1] - *cy));
    *cx = ring[0][0];
    *cy = ring[0][1];

    // LineTo(ring.len() - 1)
    cmds.push(command_integer(CMD_LINE_TO, (ring.len() - 1) as u32));
    for &[px, py] in &ring[1..] {
        let dx = px - *cx;
        let dy = py - *cy;
        debug_assert!(dx != 0 || dy != 0, "MVT polygon LineTo(0, 0) forbidden");
        cmds.push(zigzag_i32(dx));
        cmds.push(zigzag_i32(dy));
        *cx = px;
        *cy = py;
    }

    // ClosePath(1): cursor remains at `ring.last()` per MVT 2.1 §4.3.4!
    cmds.push(command_integer(CMD_CLOSE_PATH, 1));
}

#[cfg(test)]
mod tests {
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
}
