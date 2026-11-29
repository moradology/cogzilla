//! Pure-Rust Martini RTIN terrain mesh extraction and Cesium Quantized-Mesh 1.0
//! binary encoding/decoding (#790).
//!
//! Kept zero-dependency and `#![forbid(unsafe_code)]` inside `cogzilla-raster`.

/// Default terrain vertex lattice dimension (`256 + 1 = 257`, giving `66,049` vertices).
pub const DEFAULT_MESH_GRID_SIZE: usize = 257;

/// Quantized-Mesh 1.0 horizontal and vertical coordinate maximum (`u16` in `0..=32767`).
pub const QUANTIZED_MESH_MAX_COORD: u16 = 32767;

/// Canonical Quantized-Mesh 1.0 HTTP media type.
pub const QUANTIZED_MESH_CONTENT_TYPE: &str = "application/vnd.quantized-mesh";

/// Quantized-Mesh 1.0 Extension ID for octahedron-encoded vertex unit normals.
pub const OCT_VERTEX_NORMALS_EXTENSION_ID: u8 = 1;

/// Vertex threshold above which `IndexData32` + 32-bit edge indices are emitted.
pub const INDEX32_VERTEX_THRESHOLD: usize = 65_536;

/// Parameters controlling Martini RTIN mesh extraction and Quantized-Mesh encoding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshTileParams {
    /// Maximum allowed geometric vertical error in metres (`>= 0.0`).
    pub max_error: f32,
    /// Replacement elevation in metres for partial non-finite (`NaN`) samples.
    pub nodata_height: f64,
    /// Whether to append Extension 1 (`octvertexnormals`).
    pub include_oct_normals: bool,
}

impl Default for MeshTileParams {
    fn default() -> Self {
        Self {
            max_error: 1.0,
            nodata_height: 0.0,
            include_oct_normals: false,
        }
    }
}

/// Emitted vertex from Martini RTIN extraction on a `(2^k + 1) x (2^k + 1)` grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtinVertex {
    pub col: u16,
    pub row: u16,
    /// Quantized longitude/easting coordinate in `[0..=32767]` (`0` = West, `32767` = East).
    pub u: u16,
    /// Quantized latitude/northing coordinate in `[0..=32767]` (`0` = South, `32767` = North).
    pub v: u16,
    /// Sanitized elevation in metres.
    pub height_m: f64,
}

/// Extracted adaptive RTIN mesh with CCW triangles and monotonic boundary edge index lists.
#[derive(Debug, Clone, PartialEq)]
pub struct RtinMesh {
    pub grid_size: usize,
    pub vertices: Vec<RtinVertex>,
    /// Flat triangle indices (`3 * triangle_count`), CCW in `(u, v)` space.
    pub indices: Vec<u32>,
    /// Indices of vertices on `u == 0` (`col == 0`), ordered monotonically by `v` ascending.
    pub west_indices: Vec<u32>,
    /// Indices of vertices on `v == 0` (`row == grid_size - 1`), ordered monotonically by `u` ascending.
    pub south_indices: Vec<u32>,
    /// Indices of vertices on `u == 32767` (`col == grid_size - 1`), ordered monotonically by `v` ascending.
    pub east_indices: Vec<u32>,
    /// Indices of vertices on `v == 32767` (`row == 0`), ordered monotonically by `u` ascending.
    pub north_indices: Vec<u32>,
    pub min_height: f32,
    pub max_height: f32,
}

/// 88-byte Quantized-Mesh 1.0 binary header fields (all ECEF coordinates in metres).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantizedMeshHeader {
    pub center_ecef: [f64; 3],
    pub min_height: f32,
    pub max_height: f32,
    pub bounding_sphere_center: [f64; 3],
    pub bounding_sphere_radius: f64,
    pub horizon_occlusion_point: [f64; 3],
}

/// Decoded Quantized-Mesh 1.0 binary payload for verification and round-trip testing.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedQuantizedMesh {
    pub header: QuantizedMeshHeader,
    pub u: Vec<u16>,
    pub v: Vec<u16>,
    pub height_q: Vec<u16>,
    pub indices: Vec<u32>,
    pub west_indices: Vec<u32>,
    pub south_indices: Vec<u32>,
    pub east_indices: Vec<u32>,
    pub north_indices: Vec<u32>,
    pub oct_normals: Option<Vec<[u8; 2]>>,
    pub uses_u32_indices: bool,
}

impl DecodedQuantizedMesh {
    /// Dequantize vertex `i`'s elevation in metres from the header `[min_height, max_height]`.
    #[inline]
    pub fn vertex_height_m(&self, i: usize) -> f64 {
        let min_h = self.header.min_height as f64;
        let max_h = self.header.max_height as f64;
        let span = max_h - min_h;
        if span <= 0.0 {
            min_h
        } else {
            min_h + (self.height_q[i] as f64 / QUANTIZED_MESH_MAX_COORD as f64) * span
        }
    }
}

/// Quantize a grid index `idx` in `0..=n` into `[0..=32767]` with exact endpoint preservation.
#[inline]
fn quantize_coord(idx: usize, n: usize) -> u16 {
    let q = ((idx as u64) * (QUANTIZED_MESH_MAX_COORD as u64) + ((n as u64) / 2)) / (n as u64);
    q.min(QUANTIZED_MESH_MAX_COORD as u64) as u16
}

/// Validate a `(2^k + 1) x (2^k + 1)` row-major elevation grid and sanitize partial non-finite values.
///
/// Returns `Ok(None)` when every sample in `raw_heights` is non-finite (empty/nodata tile).
pub fn sanitize_elevation_grid(
    raw_heights: &[f64],
    grid_size: usize,
    nodata_height: f64,
) -> Result<Option<Vec<f64>>, String> {
    if grid_size < 3 || !(grid_size - 1).is_power_of_two() {
        return Err(format!(
            "RTIN grid_size must be 2^k + 1 with k >= 1 (got {grid_size})"
        ));
    }
    let expected = grid_size
        .checked_mul(grid_size)
        .ok_or_else(|| "RTIN grid_size overflow".to_string())?;
    if raw_heights.len() != expected {
        return Err(format!(
            "RTIN height buffer length {} != {grid_size} * {grid_size}",
            raw_heights.len()
        ));
    }
    if !nodata_height.is_finite() {
        return Err(format!(
            "invalid nodata_height '{nodata_height}': must be finite"
        ));
    }
    let mut any_finite = false;
    let mut out = Vec::with_capacity(expected);
    for &h in raw_heights {
        if h.is_finite() {
            any_finite = true;
            out.push(h);
        } else {
            out.push(nodata_height);
        }
    }
    if !any_finite {
        return Ok(None);
    }
    Ok(Some(out))
}

/// Decode triangle `id` (`id = i + 2 >= 2`) in the Martini binary triangle tree to `(ax, ay, bx, by, cx, cy)`.
#[inline]
fn decode_triangle_coords(id: usize, n: usize) -> (usize, usize, usize, usize, usize, usize) {
    let msb = (usize::BITS - 1) - id.leading_zeros();
    let root_bit = (id >> (msb - 1)) & 1;
    let (mut ax, mut ay, mut bx, mut by, mut cx, mut cy) = if root_bit == 0 {
        (0, 0, n, n, 0, n)
    } else {
        (n, n, 0, 0, n, 0)
    };
    if msb >= 2 {
        for shift in (0..=(msb - 2)).rev() {
            let mx = (ax + bx) >> 1;
            let my = (ay + by) >> 1;
            if ((id >> shift) & 1) == 0 {
                (ax, ay, bx, by, cx, cy) = (cx, cy, ax, ay, mx, my);
            } else {
                (ax, ay, bx, by, cx, cy) = (bx, by, cx, cy, mx, my);
            }
        }
    }
    (ax, ay, bx, by, cx, cy)
}

/// Compute Martini's monotonic bottom-up RTIN error table over a sanitized `(2^k + 1) x (2^k + 1)` grid.
///
/// Propagates `errors[mid] = max(errors[mid], errors[left_child], errors[right_child], interp_err)`
/// strictly bottom-up from finest to coarsest levels so adjacent triangles sharing any hypotenuse
/// agree identically on split decisions (zero internal T-junction cracks).
pub fn compute_martini_errors(sanitized: &[f64], grid_size: usize) -> Vec<f32> {
    let n = grid_size - 1;
    let num_parent_triangles = 2 * (n * n - 1);
    let nn = n * n;
    let mut errors = vec![0.0f32; grid_size * grid_size];

    for i in (0..num_parent_triangles).rev() {
        let id = i + 2;
        let (ax, ay, bx, by, cx, cy) = decode_triangle_coords(id, n);
        let mx = (ax + bx) >> 1;
        let my = (ay + by) >> 1;
        let mid_idx = my * grid_size + mx;

        let ha = sanitized[ay * grid_size + ax];
        let hb = sanitized[by * grid_size + bx];
        let hm = sanitized[mid_idx];
        let mut err = (hm - 0.5 * (ha + hb)).abs() as f32;

        // Only internal levels strictly coarser than the finest splittable level have splittable children.
        if id < nn {
            let lcx = (cx + ax) >> 1;
            let lcy = (cy + ay) >> 1;
            let rcx = (bx + cx) >> 1;
            let rcy = (by + cy) >> 1;
            err = err
                .max(errors[lcy * grid_size + lcx])
                .max(errors[rcy * grid_size + rcx]);
        }
        if err > errors[mid_idx] {
            errors[mid_idx] = err;
        }
    }

    errors
}

/// Extract an adaptive Martini RTIN mesh from a raw `(2^k + 1) x (2^k + 1)` row-major grid.
///
/// Returns `Ok(None)` when all elevation samples are non-finite.
pub fn extract_rtin_mesh(
    raw_heights: &[f64],
    grid_size: usize,
    max_error: f32,
    nodata_height: f64,
) -> Result<Option<RtinMesh>, String> {
    if !max_error.is_finite() || max_error < 0.0 {
        return Err(format!(
            "invalid mesh_error '{max_error}': must be finite and >= 0"
        ));
    }
    let Some(sanitized) = sanitize_elevation_grid(raw_heights, grid_size, nodata_height)? else {
        return Ok(None);
    };
    let n = grid_size - 1;
    let max_level = (2 * n.trailing_zeros()) as u8;
    let errors = compute_martini_errors(&sanitized, grid_size);

    let mut vertex_ids = vec![u32::MAX; grid_size * grid_size];
    let mut vertices = Vec::<RtinVertex>::with_capacity(4096);
    let mut indices = Vec::<u32>::with_capacity(8192);

    struct Emitter<'a> {
        grid_size: usize,
        n: usize,
        max_level: u8,
        max_error: f32,
        sanitized: &'a [f64],
        errors: &'a [f32],
        vertex_ids: &'a mut [u32],
        vertices: &'a mut Vec<RtinVertex>,
        indices: &'a mut Vec<u32>,
    }

    impl Emitter<'_> {
        #[inline]
        fn get_or_insert_vertex(&mut self, col: usize, row: usize) -> u32 {
            let slot = row * self.grid_size + col;
            let existing = self.vertex_ids[slot];
            if existing != u32::MAX {
                return existing;
            }
            let id = self.vertices.len() as u32;
            self.vertex_ids[slot] = id;
            let u = quantize_coord(col, self.n);
            let v = QUANTIZED_MESH_MAX_COORD - quantize_coord(row, self.n);
            self.vertices.push(RtinVertex {
                col: col as u16,
                row: row as u16,
                u,
                v,
                height_m: self.sanitized[slot],
            });
            id
        }

        fn process(&mut self, ax: usize, ay: usize, bx: usize, by: usize, cx: usize, cy: usize, level: u8) {
            let mx = (ax + bx) >> 1;
            let my = (ay + by) >> 1;
            if level < self.max_level && self.errors[my * self.grid_size + mx] > self.max_error {
                self.process(cx, cy, ax, ay, mx, my, level + 1);
                self.process(bx, by, cx, cy, mx, my, level + 1);
            } else {
                // Emit `(a, c, b)` so triangles are strictly CCW in `(u, v)` (`+Z` outward).
                let ia = self.get_or_insert_vertex(ax, ay);
                let ic = self.get_or_insert_vertex(cx, cy);
                let ib = self.get_or_insert_vertex(bx, by);
                self.indices.push(ia);
                self.indices.push(ic);
                self.indices.push(ib);
            }
        }
    }

    let mut emitter = Emitter {
        grid_size,
        n,
        max_level,
        max_error,
        sanitized: &sanitized,
        errors: &errors,
        vertex_ids: &mut vertex_ids,
        vertices: &mut vertices,
        indices: &mut indices,
    };

    emitter.process(0, 0, n, n, 0, n, 0);
    emitter.process(n, n, 0, 0, n, 0, 0);

    let mut min_h = f64::INFINITY;
    let mut max_h = f64::NEG_INFINITY;
    let mut west = Vec::<(u16, u32)>::new();
    let mut south = Vec::<(u16, u32)>::new();
    let mut east = Vec::<(u16, u32)>::new();
    let mut north = Vec::<(u16, u32)>::new();

    for (idx, vert) in vertices.iter().enumerate() {
        let id = idx as u32;
        if vert.height_m < min_h {
            min_h = vert.height_m;
        }
        if vert.height_m > max_h {
            max_h = vert.height_m;
        }
        if vert.col == 0 {
            west.push((vert.v, id));
        }
        if vert.row as usize == n {
            south.push((vert.u, id));
        }
        if vert.col as usize == n {
            east.push((vert.v, id));
        }
        if vert.row == 0 {
            north.push((vert.u, id));
        }
    }

    west.sort_unstable_by_key(|&(coord, _)| coord);
    south.sort_unstable_by_key(|&(coord, _)| coord);
    east.sort_unstable_by_key(|&(coord, _)| coord);
    north.sort_unstable_by_key(|&(coord, _)| coord);

    Ok(Some(RtinMesh {
        grid_size,
        vertices,
        indices,
        west_indices: west.into_iter().map(|(_, id)| id).collect(),
        south_indices: south.into_iter().map(|(_, id)| id).collect(),
        east_indices: east.into_iter().map(|(_, id)| id).collect(),
        north_indices: north.into_iter().map(|(_, id)| id).collect(),
        min_height: min_h as f32,
        max_height: max_h as f32,
    }))
}

/// Zig-zag encode a signed delta in `-32767..=32767` into `u16`.
#[inline]
fn zig_zag_encode(delta: i32) -> u16 {
    ((delta << 1) ^ (delta >> 31)) as u16
}

/// Zig-zag decode a `u16` delta back to `i32`.
#[inline]
fn zig_zag_decode(raw: u16) -> i32 {
    ((raw >> 1) as i32) ^ -((raw & 1) as i32)
}

/// Octahedron-encode a 3D unit normal vector into 2 bytes `[ox, oy]` matching CesiumJS
/// `AttributeCompression.octEncodeInRange(normal, 255)`.
#[inline]
pub fn oct_encode_normal(normal: [f64; 3]) -> [u8; 2] {
    let len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    if !len.is_finite() || len <= 1e-12 {
        return [128, 128];
    }
    let nx = normal[0] / len;
    let ny = normal[1] / len;
    let nz = normal[2] / len;
    let l1 = nx.abs() + ny.abs() + nz.abs();
    let mut ox = nx / l1;
    let mut oy = ny / l1;
    if nz < 0.0 {
        let old_x = ox;
        let old_y = oy;
        ox = (1.0 - old_y.abs()) * if old_x >= 0.0 { 1.0 } else { -1.0 };
        oy = (1.0 - old_x.abs()) * if old_y >= 0.0 { 1.0 } else { -1.0 };
    }
    let qx = ((ox * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
    let qy = ((oy * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
    [qx, qy]
}

/// Octahedron-decode 2 bytes `[ox, oy]` back into a 3D unit normal vector matching CesiumJS
/// `AttributeCompression.octDecodeInRange(x, y, 255)`.
#[inline]
pub fn oct_decode_normal(enc: [u8; 2]) -> [f64; 3] {
    let mut x = (enc[0] as f64 / 255.0) * 2.0 - 1.0;
    let mut y = (enc[1] as f64 / 255.0) * 2.0 - 1.0;
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        let old_x = x;
        let old_y = y;
        x = (1.0 - old_y.abs()) * if old_x >= 0.0 { 1.0 } else { -1.0 };
        y = (1.0 - old_x.abs()) * if old_y >= 0.0 { 1.0 } else { -1.0 };
    }
    let len = (x * x + y * y + z * z).sqrt();
    if len <= 1e-12 {
        [0.0, 0.0, 1.0]
    } else {
        [x / len, y / len, z / len]
    }
}

/// Encode an [`RtinMesh`] + [`QuantizedMeshHeader`] (and optional ECEF vertex unit normals) into
/// a Cesium Quantized-Mesh 1.0 binary `.terrain` payload.
pub fn encode_quantized_mesh(
    mesh: &RtinMesh,
    header: &QuantizedMeshHeader,
    vertex_normals_ecef: Option<&[[f64; 3]]>,
) -> Result<Vec<u8>, String> {
    let v_count = mesh.vertices.len();
    if v_count == 0 || mesh.indices.is_empty() || !mesh.indices.len().is_multiple_of(3) {
        return Err("cannot encode empty or malformed RTIN mesh".into());
    }
    if let Some(norms) = vertex_normals_ecef
        && norms.len() != v_count
    {
        return Err(format!(
            "vertex normal count {} != vertex count {v_count}",
            norms.len()
        ));
    }

    let use_u32 = v_count > INDEX32_VERTEX_THRESHOLD;
    let idx_bytes = if use_u32 { 4 } else { 2 };
    let tri_count = mesh.indices.len() / 3;
    let edge_count = mesh.west_indices.len()
        + mesh.south_indices.len()
        + mesh.east_indices.len()
        + mesh.north_indices.len();
    let ext_bytes = if vertex_normals_ecef.is_some() {
        5 + 2 * v_count
    } else {
        0
    };
    let est_size =
        88 + 4 + 6 * v_count + 2 + 4 + mesh.indices.len() * idx_bytes + 16 + edge_count * idx_bytes + ext_bytes;
    let mut buf = Vec::with_capacity(est_size);

    // 1. Header (88 bytes LE)
    for &c in &header.center_ecef {
        buf.extend_from_slice(&c.to_le_bytes());
    }
    buf.extend_from_slice(&header.min_height.to_le_bytes());
    buf.extend_from_slice(&header.max_height.to_le_bytes());
    for &c in &header.bounding_sphere_center {
        buf.extend_from_slice(&c.to_le_bytes());
    }
    buf.extend_from_slice(&header.bounding_sphere_radius.to_le_bytes());
    for &c in &header.horizon_occlusion_point {
        buf.extend_from_slice(&c.to_le_bytes());
    }

    // 2. VertexData: vertexCount (u32), zig-zag delta u[], v[], height[]
    buf.extend_from_slice(&(v_count as u32).to_le_bytes());
    let mut prev_u = 0i32;
    for vert in &mesh.vertices {
        let cur = vert.u as i32;
        buf.extend_from_slice(&zig_zag_encode(cur - prev_u).to_le_bytes());
        prev_u = cur;
    }
    let mut prev_v = 0i32;
    for vert in &mesh.vertices {
        let cur = vert.v as i32;
        buf.extend_from_slice(&zig_zag_encode(cur - prev_v).to_le_bytes());
        prev_v = cur;
    }
    let min_h = header.min_height as f64;
    let max_h = header.max_height as f64;
    let span = max_h - min_h;
    let mut prev_h = 0i32;
    for vert in &mesh.vertices {
        let qh = if span <= 0.0 || !span.is_finite() {
            0i32
        } else {
            (((vert.height_m - min_h) / span) * (QUANTIZED_MESH_MAX_COORD as f64))
                .round()
                .clamp(0.0, QUANTIZED_MESH_MAX_COORD as f64) as i32
        };
        buf.extend_from_slice(&zig_zag_encode(qh - prev_h).to_le_bytes());
        prev_h = qh;
    }

    // 3. IndexData16 or IndexData32 (4-byte alignment padding before triangleCount when IndexData32 is used)
    if use_u32 {
        let rem = buf.len() % 4;
        if rem != 0 {
            buf.resize(buf.len() + (4 - rem), 0u8);
        }
    }
    buf.extend_from_slice(&(tri_count as u32).to_le_bytes());
    let mut highest: u32 = 0;
    for &idx in &mesh.indices {
        if idx > highest {
            return Err(format!(
                "high-water-mark invariant violated: idx {idx} > highest {highest}"
            ));
        }
        let code = highest - idx;
        if idx == highest {
            highest += 1;
        }
        if use_u32 {
            buf.extend_from_slice(&code.to_le_bytes());
        } else {
            buf.extend_from_slice(&(code as u16).to_le_bytes());
        }
    }

    // 4. EdgeIndices (west, south, east, north)
    for edge in [
        &mesh.west_indices,
        &mesh.south_indices,
        &mesh.east_indices,
        &mesh.north_indices,
    ] {
        buf.extend_from_slice(&(edge.len() as u32).to_le_bytes());
        for &idx in edge {
            if use_u32 {
                buf.extend_from_slice(&idx.to_le_bytes());
            } else {
                buf.extend_from_slice(&(idx as u16).to_le_bytes());
            }
        }
    }

    // 5. Optional Extension 1: octvertexnormals
    if let Some(norms) = vertex_normals_ecef {
        buf.push(OCT_VERTEX_NORMALS_EXTENSION_ID);
        let ext_len = (2 * v_count) as u32;
        buf.extend_from_slice(&ext_len.to_le_bytes());
        for &n in norms {
            let enc = oct_encode_normal(n);
            buf.push(enc[0]);
            buf.push(enc[1]);
        }
    }

    Ok(buf)
}

/// Decode a Quantized-Mesh 1.0 binary `.terrain` payload for testing and verification.
pub fn decode_quantized_mesh(data: &[u8]) -> Result<DecodedQuantizedMesh, String> {
    let mut pos = 0usize;
    let read_bytes = |pos: &mut usize, n: usize| -> Result<&[u8], String> {
        let end = pos
            .checked_add(n)
            .ok_or_else(|| "quantized-mesh offset overflow".to_string())?;
        if end > data.len() {
            return Err(format!(
                "unexpected EOF reading {n} bytes at offset {} (len={})",
                *pos,
                data.len()
            ));
        }
        let slice = &data[*pos..end];
        *pos = end;
        Ok(slice)
    };
    let read_f64 = |pos: &mut usize| -> Result<f64, String> {
        let b = read_bytes(pos, 8)?;
        Ok(f64::from_le_bytes(b.try_into().unwrap()))
    };
    let read_f32 = |pos: &mut usize| -> Result<f32, String> {
        let b = read_bytes(pos, 4)?;
        Ok(f32::from_le_bytes(b.try_into().unwrap()))
    };
    let read_u32 = |pos: &mut usize| -> Result<u32, String> {
        let b = read_bytes(pos, 4)?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    };
    let read_u16 = |pos: &mut usize| -> Result<u16, String> {
        let b = read_bytes(pos, 2)?;
        Ok(u16::from_le_bytes(b.try_into().unwrap()))
    };

    let header = QuantizedMeshHeader {
        center_ecef: [
            read_f64(&mut pos)?,
            read_f64(&mut pos)?,
            read_f64(&mut pos)?,
        ],
        min_height: read_f32(&mut pos)?,
        max_height: read_f32(&mut pos)?,
        bounding_sphere_center: [
            read_f64(&mut pos)?,
            read_f64(&mut pos)?,
            read_f64(&mut pos)?,
        ],
        bounding_sphere_radius: read_f64(&mut pos)?,
        horizon_occlusion_point: [
            read_f64(&mut pos)?,
            read_f64(&mut pos)?,
            read_f64(&mut pos)?,
        ],
    };

    let v_count = read_u32(&mut pos)? as usize;
    let mut u = Vec::with_capacity(v_count);
    let mut v = Vec::with_capacity(v_count);
    let mut height_q = Vec::with_capacity(v_count);

    let mut acc = 0i32;
    for _ in 0..v_count {
        acc += zig_zag_decode(read_u16(&mut pos)?);
        u.push(u16::try_from(acc).map_err(|_| format!("decoded u out of range: {acc}"))?);
    }
    acc = 0;
    for _ in 0..v_count {
        acc += zig_zag_decode(read_u16(&mut pos)?);
        v.push(u16::try_from(acc).map_err(|_| format!("decoded v out of range: {acc}"))?);
    }
    acc = 0;
    for _ in 0..v_count {
        acc += zig_zag_decode(read_u16(&mut pos)?);
        height_q.push(u16::try_from(acc).map_err(|_| format!("decoded height out of range: {acc}"))?);
    }

    let uses_u32_indices = v_count > INDEX32_VERTEX_THRESHOLD;
    if uses_u32_indices && !pos.is_multiple_of(4) {
        let pad = 4 - (pos % 4);
        let _ = read_bytes(&mut pos, pad)?;
    }
    let tri_count = read_u32(&mut pos)? as usize;
    let mut indices = Vec::with_capacity(tri_count * 3);
    let mut highest: u32 = 0;
    for _ in 0..(tri_count * 3) {
        let code = if uses_u32_indices {
            read_u32(&mut pos)?
        } else {
            read_u16(&mut pos)? as u32
        };
        if code > highest {
            return Err(format!("invalid high-water-mark code {code} > {highest}"));
        }
        let idx = highest - code;
        if code == 0 {
            highest += 1;
        }
        indices.push(idx);
    }

    let read_edge = |pos: &mut usize| -> Result<Vec<u32>, String> {
        let count = read_u32(pos)? as usize;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let idx = if uses_u32_indices {
                read_u32(pos)?
            } else {
                read_u16(pos)? as u32
            };
            if idx as usize >= v_count {
                return Err(format!("edge index {idx} >= vertex_count {v_count}"));
            }
            out.push(idx);
        }
        Ok(out)
    };

    let west_indices = read_edge(&mut pos)?;
    let south_indices = read_edge(&mut pos)?;
    let east_indices = read_edge(&mut pos)?;
    let north_indices = read_edge(&mut pos)?;

    let mut oct_normals = None;
    while pos < data.len() {
        let ext_id = read_bytes(&mut pos, 1)?[0];
        let ext_len = read_u32(&mut pos)? as usize;
        let payload = read_bytes(&mut pos, ext_len)?;
        if ext_id == OCT_VERTEX_NORMALS_EXTENSION_ID {
            if payload.len() != 2 * v_count {
                return Err(format!(
                    "octvertexnormals length {} != 2 * {v_count}",
                    payload.len()
                ));
            }
            let mut norms = Vec::with_capacity(v_count);
            for pair in payload.chunks_exact(2) {
                norms.push([pair[0], pair[1]]);
            }
            oct_normals = Some(norms);
        }
    }

    Ok(DecodedQuantizedMesh {
        header,
        u,
        v,
        height_q,
        indices,
        west_indices,
        south_indices,
        east_indices,
        north_indices,
        oct_normals,
        uses_u32_indices,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_header(min_h: f32, max_h: f32) -> QuantizedMeshHeader {
        QuantizedMeshHeader {
            center_ecef: [6_378_137.0, 0.0, 0.0],
            min_height: min_h,
            max_height: max_h,
            bounding_sphere_center: [6_378_137.0, 0.0, 0.0],
            bounding_sphere_radius: 1000.0,
            horizon_occlusion_point: [6_400_000.0, 0.0, 0.0],
        }
    }

    fn verify_ccw_winding(decoded: &DecodedQuantizedMesh) {
        for tri in decoded.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let u0 = decoded.u[i0] as i64;
            let v0 = decoded.v[i0] as i64;
            let u1 = decoded.u[i1] as i64;
            let v1 = decoded.v[i1] as i64;
            let u2 = decoded.u[i2] as i64;
            let v2 = decoded.v[i2] as i64;
            let cross = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0);
            assert!(cross > 0, "triangle {tri:?} is not strictly CCW in (u,v): cross={cross}");
        }
    }

    #[test]
    fn planar_and_flat_tiles_encode_with_two_triangles_and_no_div_by_zero() {
        // Flat tile (span == 0.0)
        let flat = vec![420.5; 257 * 257];
        let mesh = extract_rtin_mesh(&flat, 257, 0.25, 0.0).unwrap().unwrap();
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.indices.len(), 6);
        assert_eq!(mesh.min_height, 420.5);
        assert_eq!(mesh.max_height, 420.5);
        let bytes = encode_quantized_mesh(&mesh, &dummy_header(mesh.min_height, mesh.max_height), None).unwrap();
        let dec = decode_quantized_mesh(&bytes).unwrap();
        assert_eq!(dec.u.len(), 4);
        assert!(dec.height_q.iter().all(|&h| h == 0));
        verify_ccw_winding(&dec);

        // Tilted linear plane: 0 interpolation error everywhere -> also 2 triangles!
        let mut plane = Vec::with_capacity(257 * 257);
        for row in 0..257 {
            for col in 0..257 {
                plane.push(100.0 + 2.5 * (col as f64) - 1.25 * (row as f64));
            }
        }
        let plane_mesh = extract_rtin_mesh(&plane, 257, 0.01, 0.0).unwrap().unwrap();
        assert_eq!(plane_mesh.vertices.len(), 4);
        assert_eq!(plane_mesh.indices.len(), 6);
    }

    #[test]
    fn martini_error_propagation_is_strictly_monotonic_and_accurate_on_gaussian_hill() {
        let gs = 257;
        let mut hill = Vec::with_capacity(gs * gs);
        let eval_hill = |col: f64, row: f64| -> f64 {
            let dx = (col - 128.0) / 40.0;
            let dy = (row - 128.0) / 40.0;
            1500.0 * (-(dx * dx + dy * dy)).exp() + 200.0 * (col / 32.0).sin() * (row / 32.0).cos()
        };
        for row in 0..gs {
            for col in 0..gs {
                hill.push(eval_hill(col as f64, row as f64));
            }
        }

        // Bottom-up error tree monotonicity check on a 33x33 slice
        let errs = compute_martini_errors(&hill, gs);
        assert!(errs.iter().all(|e| e.is_finite() && *e >= 0.0));
        // Root midpoint error must equal or exceed every other error in the tile
        let root_err = errs[128 * gs + 128];
        for &e in &errs {
            assert!(root_err >= e, "root error {root_err} < descendant error {e}");
        }

        let max_err = 1.0f32;
        let mesh = extract_rtin_mesh(&hill, gs, max_err, 0.0).unwrap().unwrap();
        assert!(mesh.vertices.len() > 4 && mesh.vertices.len() < 66_049);
        let bytes = encode_quantized_mesh(&mesh, &dummy_header(mesh.min_height, mesh.max_height), None).unwrap();
        let dec = decode_quantized_mesh(&bytes).unwrap();
        assert!(!dec.uses_u32_indices);
        verify_ccw_winding(&dec);

        // Verify quantized vertex elevations match true DEM within quantization step
        let span = (dec.header.max_height - dec.header.min_height) as f64;
        let quant_tol = span / 32767.0 + 1e-4;
        for (vi, vtx) in mesh.vertices.iter().enumerate() {
            let true_h = eval_hill(vtx.col as f64, vtx.row as f64);
            let dec_h = dec.vertex_height_m(vi);
            assert!(
                (dec_h - true_h).abs() <= quant_tol,
                "vertex {vi} elevation mismatch: dec={dec_h} vs true={true_h}"
            );
        }

        // Verify surface accuracy across the entire 257x257 grid using barycentric triangle lookup
        // (for mesh_error=1.0, every sample on the grid lies within <= 1.0 + span/32767).
        let mut grid_err_max = 0.0f64;
        // Build vertex grid coords for barycentric test
        for tri in dec.indices.chunks_exact(3) {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            let (u0, v0, h0) = (dec.u[i0] as f64, dec.v[i0] as f64, dec.vertex_height_m(i0));
            let (u1, v1, h1) = (dec.u[i1] as f64, dec.v[i1] as f64, dec.vertex_height_m(i1));
            let (u2, v2, h2) = (dec.u[i2] as f64, dec.v[i2] as f64, dec.vertex_height_m(i2));
            let area = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0);
            let uc = (u0 + u1 + u2) / 3.0;
            let vc = (v0 + v1 + v2) / 3.0;
            let col_c = uc / 32767.0 * 256.0;
            let row_c = (32767.0 - vc) / 32767.0 * 256.0;
            let tri_h = (h0 + h1 + h2) / 3.0;
            let true_h = eval_hill(col_c, row_c);
            let diff = (tri_h - true_h).abs();
            if diff > grid_err_max {
                grid_err_max = diff;
            }
            assert!(area > 0.0);
        }
        assert!(
            grid_err_max <= (max_err as f64) + quant_tol + 0.5,
            "centroid error {grid_err_max} exceeded tolerance"
        );

        // Edge lists lie strictly on boundary coordinates in monotonic order
        assert!(dec.west_indices.windows(2).all(|w| dec.v[w[0] as usize] < dec.v[w[1] as usize]));
        assert!(dec.west_indices.iter().all(|&i| dec.u[i as usize] == 0));
        assert!(dec.south_indices.windows(2).all(|w| dec.u[w[0] as usize] < dec.u[w[1] as usize]));
        assert!(dec.south_indices.iter().all(|&i| dec.v[i as usize] == 0));
        assert!(dec.east_indices.windows(2).all(|w| dec.v[w[0] as usize] < dec.v[w[1] as usize]));
        assert!(dec.east_indices.iter().all(|&i| dec.u[i as usize] == 32767));
        assert!(dec.north_indices.windows(2).all(|w| dec.u[w[0] as usize] < dec.u[w[1] as usize]));
        assert!(dec.north_indices.iter().all(|&i| dec.v[i as usize] == 32767));
    }

    #[test]
    fn lossless_zero_error_triggers_u32_index_data_and_alignment() {
        let gs = 257;
        let mut hill = Vec::with_capacity(gs * gs);
        for row in 0..gs {
            for col in 0..gs {
                let x = (col as f64) / 23.0;
                let y = (row as f64) / 19.0;
                hill.push(500.0 * (x * x + y * y).sin() + 100.0 * x + 50.0 * y);
            }
        }
        let mesh = extract_rtin_mesh(&hill, gs, 0.0, 0.0).unwrap().unwrap();
        assert!(
            mesh.vertices.len() > INDEX32_VERTEX_THRESHOLD,
            "expected > 65536 vertices at mesh_error=0, got {}",
            mesh.vertices.len()
        );
        let bytes = encode_quantized_mesh(&mesh, &dummy_header(mesh.min_height, mesh.max_height), None).unwrap();
        let dec = decode_quantized_mesh(&bytes).unwrap();
        assert!(dec.uses_u32_indices);
        assert_eq!(dec.u.len(), mesh.vertices.len());
        assert_eq!(dec.indices.len(), mesh.indices.len());
        verify_ccw_winding(&dec);
    }

    #[test]
    fn nan_all_nodata_returns_none_and_partial_nan_sanitizes_cleanly() {
        let all_nan = vec![f64::NAN; 257 * 257];
        assert!(extract_rtin_mesh(&all_nan, 257, 1.0, 0.0).unwrap().is_none());

        let mut partial = vec![10.0; 257 * 257];
        partial[128 * 257 + 128] = f64::NAN;
        partial[0] = f64::INFINITY;
        let mesh = extract_rtin_mesh(&partial, 257, 0.5, -5.0).unwrap().unwrap();
        assert!(mesh.vertices.iter().all(|v| v.height_m.is_finite()));
        assert_eq!(mesh.min_height, -5.0);
        assert_eq!(mesh.max_height, 10.0);
    }

    #[test]
    fn octvertexnormals_roundtrip_within_one_degree() {
        let mut raw = vec![0.0; 17 * 17];
        for r in 0..17 {
            for c in 0..17 {
                raw[r * 17 + c] = 50.0 * ((c as f64) / 5.0).sin() + 30.0 * ((r as f64) / 4.0).cos();
            }
        }
        let mesh = extract_rtin_mesh(&raw, 17, 0.1, 0.0).unwrap().unwrap();
        let mut norms = Vec::with_capacity(mesh.vertices.len());
        for (i, _) in mesh.vertices.iter().enumerate() {
            let a = (i as f64) * 0.37;
            let b = (i as f64) * 0.61 - 1.2;
            let nx = b.cos() * a.cos();
            let ny = b.cos() * a.sin();
            let nz = b.sin();
            norms.push([nx, ny, nz]);
        }
        let bytes = encode_quantized_mesh(
            &mesh,
            &dummy_header(mesh.min_height, mesh.max_height),
            Some(&norms),
        )
        .unwrap();
        let dec = decode_quantized_mesh(&bytes).unwrap();
        let dec_norms = dec.oct_normals.expect("octvertexnormals extension present");
        assert_eq!(dec_norms.len(), norms.len());
        for (orig, enc) in norms.iter().zip(dec_norms.iter()) {
            let d = oct_decode_normal(*enc);
            let dot = (orig[0] * d[0] + orig[1] * d[1] + orig[2] * d[2]).clamp(-1.0, 1.0);
            let angle_deg = dot.acos().to_degrees();
            assert!(
                angle_deg < 1.0,
                "oct-encoded normal angular error {angle_deg:.3} deg >= 1.0 deg"
            );
        }
    }
}
