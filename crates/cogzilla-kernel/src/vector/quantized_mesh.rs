//! Martini right-triangulated irregular network (RTIN) meshing and Cesium
//! [Quantized-Mesh 1.0](https://github.com/CesiumGS/quantized-mesh) `.terrain` encoding.

use cogzilla_proj::Ellipsoid;

/// Default Martini refinement tolerance in metres.
pub const DEFAULT_MESH_MAX_ERROR: f32 = 1.0;

const QMAX: f64 = 32767.0;

#[derive(Debug)]
/// Martini RTIN over a `(2^k + 1) × (2^k + 1)` row-major (north-up) height grid.
pub struct Martini {
    size: usize,
    heights: Vec<f32>,
    errors: Vec<f32>,
}

impl Martini {
    /// Build the per-vertex error pyramid. Returns `None` when `grid` is not `2^k + 1` (k ≥ 1),
    /// `heights.len() != grid²`, or every height is non-finite (all nodata). Remaining non-finite
    /// heights are replaced with `0.0`.
    pub fn new(heights: &[f32], grid: usize) -> Option<Self> {
        let tile = grid.checked_sub(1)?;
        if tile < 2 || !tile.is_power_of_two() || heights.len() != grid * grid {
            return None;
        }
        if !heights.iter().any(|h| h.is_finite()) {
            return None;
        }
        let heights: Vec<f32> = heights.iter().map(|&h| if h.is_finite() { h } else { 0.0 }).collect();
        let mut errors = vec![0.0f32; grid * grid];
        let num_tri = tile * tile * 2 - 2;
        let num_parent = num_tri - tile * tile;
        // Visit triangles finest-first so each midpoint error already folds in its children.
        for i in (0..num_tri).rev() {
            let [ax, ay, bx, by] = triangle_coords(i, tile);
            let (mx, my) = ((ax + bx) >> 1, (ay + by) >> 1);
            let (cx, cy) = (mx + my - ay, my + ax - mx);
            let interp = (heights[ay * grid + ax] + heights[by * grid + bx]) * 0.5;
            let mid = my * grid + mx;
            let mut e = errors[mid].max((interp - heights[mid]).abs());
            if i < num_parent {
                let l = ((ay + cy) >> 1) * grid + ((ax + cx) >> 1);
                let r = ((by + cy) >> 1) * grid + ((bx + cx) >> 1);
                e = e.max(errors[l]).max(errors[r]);
            }
            errors[mid] = e;
        }
        Some(Self { size: grid, heights, errors })
    }

    /// Extract the adaptive mesh: `(vertex grid indices, triangles as vertex indices)`.
    /// Triangles are split while the hypotenuse-midpoint error exceeds `max_error`;
    /// `max_error <= 0` yields the full lattice mesh.
    pub fn mesh(&self, max_error: f32) -> (Vec<u32>, Vec<[u32; 3]>) {
        let mut vmap = vec![u32::MAX; self.size * self.size];
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        let m = self.size - 1;
        let mut stack = vec![[0, 0, m, m, m, 0], [m, m, 0, 0, 0, m]];
        while let Some([ax, ay, bx, by, cx, cy]) = stack.pop() {
            let (mx, my) = ((ax + bx) >> 1, (ay + by) >> 1);
            if ax.abs_diff(cx) + ay.abs_diff(cy) > 1 && (max_error <= 0.0 || self.errors[my * self.size + mx] > max_error) {
                stack.push([bx, by, cx, cy, mx, my]);
                stack.push([cx, cy, ax, ay, mx, my]);
                continue;
            }
            let mut id = |x: usize, y: usize| {
                let g = y * self.size + x;
                if vmap[g] == u32::MAX {
                    vmap[g] = verts.len() as u32;
                    verts.push(g as u32);
                }
                vmap[g]
            };
            // Counter-clockwise with north up, i.e. clockwise in row-down grid space.
            let cross = (bx as isize - ax as isize) * (cy as isize - ay as isize) - (by as isize - ay as isize) * (cx as isize - ax as isize);
            let ((bx, by), (cx, cy)) = if cross > 0 { ((cx, cy), (bx, by)) } else { ((bx, by), (cx, cy)) };
            tris.push([id(ax, ay), id(bx, by), id(cx, cy)]);
        }
        (verts, tris)
    }
}

fn triangle_coords(i: usize, tile: usize) -> [usize; 4] {
    let mut id = i + 2;
    let (mut ax, mut ay, mut bx, mut by, mut cx, mut cy) = (0, 0, 0, 0, 0, 0);
    if id & 1 == 1 {
        (bx, by, cx) = (tile, tile, tile);
    } else {
        (ax, ay, cy) = (tile, tile, tile);
    }
    loop {
        id >>= 1;
        if id <= 1 {
            break;
        }
        let (mx, my) = ((ax + bx) >> 1, (ay + by) >> 1);
        if id & 1 == 1 {
            (bx, by, ax, ay) = (ax, ay, cx, cy);
        } else {
            (ax, ay, bx, by) = (bx, by, cx, cy);
        }
        (cx, cy) = (mx, my);
    }
    [ax, ay, bx, by]
}

#[inline]
fn zigzag(v: i32) -> u16 {
    ((v << 1) ^ (v >> 31)) as u16
}

/// Mesh a corner-aligned `grid × grid` height lattice covering geographic `bounds`
/// (`[west, south, east, north]` degrees, row 0 = north) and encode a Quantized-Mesh 1.0 tile
/// (no extensions). Returns `None` when the grid is invalid or entirely nodata.
pub fn encode_quantized_mesh(heights: &[f32], grid: usize, bounds: [f64; 4], max_error: f32) -> Option<Vec<u8>> {
    let martini = Martini::new(heights, grid)?;
    let (verts, tris) = martini.mesh(max_error.max(0.0));
    let h = &martini.heights;
    let (min_h, max_h) = verts.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &g| {
        (lo.min(h[g as usize]), hi.max(h[g as usize]))
    });
    let span = f64::from(max_h) - f64::from(min_h);
    let m = (grid - 1) as f64;
    let quv = |g: u32| {
        let (col, row) = ((g as usize % grid) as f64, (g as usize / grid) as f64);
        ((col / m * QMAX).round() as i32, (QMAX - (row / m * QMAX).round()) as i32)
    };
    let uvh: Vec<[i32; 3]> = verts
        .iter()
        .map(|&g| {
            let (u, v) = quv(g);
            let hq = if span > 0.0 { ((f64::from(h[g as usize]) - f64::from(min_h)) / span * QMAX).round() as i32 } else { 0 };
            [u, v, hq]
        })
        .collect();
    let [w, s, e, n] = bounds;
    let ell = Ellipsoid::WGS84;
    let ecef: Vec<[f64; 3]> = uvh
        .iter()
        .zip(&verts)
        .map(|(q, &g)| {
            let lon = w + (e - w) * f64::from(q[0]) / QMAX;
            let lat = s + (n - s) * f64::from(q[1]) / QMAX;
            ell.geodetic_to_ecef(lon, lat, f64::from(h[g as usize]))
        })
        .collect();
    let center = ell.geodetic_to_ecef((w + e) * 0.5, (s + n) * 0.5, (f64::from(min_h) + f64::from(max_h)) * 0.5);
    let radius = ecef
        .iter()
        .map(|p| ((p[0] - center[0]).powi(2) + (p[1] - center[1]).powi(2) + (p[2] - center[2]).powi(2)).sqrt())
        .fold(0.0, f64::max);
    let occlusion = ell.horizon_occlusion_point(&ecef, center).unwrap_or([0.0; 3]);

    let nv = verts.len();
    let wide = nv > 65536;
    let mut out = Vec::with_capacity(88 + 4 + nv * 6 + 8 + tris.len() * 3 * if wide { 4 } else { 2 } + 64);
    let f64s = |out: &mut Vec<u8>, xs: &[f64]| xs.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    f64s(&mut out, &center);
    out.extend_from_slice(&min_h.to_le_bytes());
    out.extend_from_slice(&max_h.to_le_bytes());
    f64s(&mut out, &center);
    f64s(&mut out, &[radius]);
    f64s(&mut out, &occlusion);

    out.extend_from_slice(&(nv as u32).to_le_bytes());
    for k in 0..3 {
        let mut prev = 0;
        for q in &uvh {
            out.extend_from_slice(&zigzag(q[k] - prev).to_le_bytes());
            prev = q[k];
        }
    }
    let idx_bytes = if wide { 4 } else { 2 };
    while !out.len().is_multiple_of(idx_bytes) {
        out.push(0);
    }
    let put = |out: &mut Vec<u8>, i: u32| {
        if wide { out.extend_from_slice(&i.to_le_bytes()) } else { out.extend_from_slice(&(i as u16).to_le_bytes()) }
    };
    out.extend_from_slice(&(tris.len() as u32).to_le_bytes());
    let mut highest = 0u32;
    for &i in tris.iter().flatten() {
        let code = highest - i;
        put(&mut out, code);
        if code == 0 {
            highest += 1;
        }
    }
    // Edges: west N→S, south W→E, east S→N, north E→W.
    let edge = |pred: &dyn Fn(&[i32; 3]) -> bool, key: &dyn Fn(&[i32; 3]) -> i32| {
        let mut ids: Vec<u32> = (0..nv as u32).filter(|&i| pred(&uvh[i as usize])).collect();
        ids.sort_by_key(|&i| key(&uvh[i as usize]));
        ids
    };
    let q = QMAX as i32;
    for ids in [
        edge(&|p| p[0] == 0, &|p| -p[1]),
        edge(&|p| p[1] == 0, &|p| p[0]),
        edge(&|p| p[0] == q, &|p| p[1]),
        edge(&|p| p[1] == q, &|p| -p[0]),
    ] {
        out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
        ids.into_iter().for_each(|i| put(&mut out, i));
    }
    // Vertex ids are assigned in first-use order, so the high-water mark visits all of them.
    debug_assert_eq!(highest as usize, nv);
    Some(out)
}

/// Decoded Quantized-Mesh 1.0 tile (test helper).
#[cfg(test)]
#[derive(Debug)]
pub(crate) struct DecodedMesh {
    pub header: [f64; 10],
    pub min_h: f32,
    pub max_h: f32,
    pub uvh: Vec<[u16; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub edges: [Vec<u32>; 4],
}

#[cfg(test)]
fn rd<const N: usize>(b: &[u8], p: &mut usize) -> [u8; N] {
    let s = b[*p..*p + N].try_into().unwrap();
    *p += N;
    s
}

/// Decode a Quantized-Mesh 1.0 tile (header doubles exclude the two `f32` heights).
#[cfg(test)]
pub(crate) fn decode_quantized_mesh(b: &[u8]) -> DecodedMesh {
    let p = &mut 0usize;
    let mut header = [0.0; 10];
    for v in header.iter_mut().take(3) {
        *v = f64::from_le_bytes(rd(b, p));
    }
    let min_h = f32::from_le_bytes(rd(b, p));
    let max_h = f32::from_le_bytes(rd(b, p));
    for v in header.iter_mut().skip(3) {
        *v = f64::from_le_bytes(rd(b, p));
    }
    let nv = u32::from_le_bytes(rd(b, p)) as usize;
    let mut uvh = vec![[0u16; 3]; nv];
    for k in 0..3 {
        let mut acc = 0i32;
        for vtx in uvh.iter_mut() {
            let z = i32::from(u16::from_le_bytes(rd(b, p)));
            acc += (z >> 1) ^ -(z & 1);
            vtx[k] = acc as u16;
        }
    }
    let wide = nv > 65536;
    while !p.is_multiple_of(if wide { 4 } else { 2 }) {
        *p += 1;
    }
    let idx = |p: &mut usize| if wide { u32::from_le_bytes(rd(b, p)) } else { u32::from(u16::from_le_bytes(rd(b, p))) };
    let nt = u32::from_le_bytes(rd(b, p)) as usize;
    let mut highest = 0u32;
    let mut tris = vec![[0u32; 3]; nt];
    for v in tris.iter_mut().flatten() {
        let code = idx(p);
        *v = highest - code;
        if code == 0 {
            highest += 1;
        }
    }
    let mut edges: [Vec<u32>; 4] = Default::default();
    for e in edges.iter_mut() {
        let n = u32::from_le_bytes(rd(b, p)) as usize;
        *e = (0..n).map(|_| idx(p)).collect();
    }
    assert_eq!(*p, b.len(), "trailing bytes");
    DecodedMesh { header, min_h, max_h, uvh, tris, edges }
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: [f64; 4] = [7.0, 45.0, 8.0, 46.0];

    fn check(bytes: &[u8], heights: &[f32], grid: usize, max_err: f32) -> DecodedMesh {
        let d = decode_quantized_mesh(bytes);
        assert!(d.header.iter().all(|v| v.is_finite()));
        assert!(d.header[7..].iter().any(|&v| v != 0.0), "occlusion point present");
        let span = f64::from(d.max_h - d.min_h);
        let height = |v: &[u16; 3]| f64::from(d.min_h) + f64::from(v[2]) / QMAX * span;
        // CCW winding.
        for t in &d.tris {
            let [a, b, c] = t.map(|i| d.uvh[i as usize].map(i64::from));
            assert!((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0, "CCW");
        }
        // Edges: correct side and ordering.
        let side = [(0usize, 0u16, false), (1, 0, true), (0, 32767, true), (1, 32767, false)];
        for (e, (axis, val, asc)) in d.edges.iter().zip(side) {
            assert!(e.len() >= 2);
            let other: Vec<u16> = e.iter().map(|&i| d.uvh[i as usize]).inspect(|v| assert_eq!(v[axis], val)).map(|v| v[1 - axis]).collect();
            assert!(other.windows(2).all(|w| if asc { w[0] < w[1] } else { w[0] > w[1] }));
        }
        // Every lattice point lies within max_error (+ quantisation) of the mesh surface.
        let m = (grid - 1) as f64;
        let tol = f64::from(max_err) + span / QMAX + 1e-3;
        for row in 0..grid {
            for col in 0..grid {
                let (u, v) = (col as f64 / m * QMAX, QMAX - row as f64 / m * QMAX);
                let z = d.tris.iter().find_map(|t| {
                    let [a, b, c] = t.map(|i| d.uvh[i as usize]);
                    let p = |v: &[u16; 3]| (f64::from(v[0]), f64::from(v[1]));
                    let ((x1, y1), (x2, y2), (x3, y3)) = (p(&a), p(&b), p(&c));
                    let den = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3);
                    let l1 = ((y2 - y3) * (u - x3) + (x3 - x2) * (v - y3)) / den;
                    let l2 = ((y3 - y1) * (u - x3) + (x1 - x3) * (v - y3)) / den;
                    let l3 = 1.0 - l1 - l2;
                    (l1 >= -1e-9 && l2 >= -1e-9 && l3 >= -1e-9).then(|| l1 * height(&a) + l2 * height(&b) + l3 * height(&c))
                });
                let z = z.expect("lattice point covered");
                let err = (z - f64::from(heights[row * grid + col])).abs();
                assert!(err <= tol, "err {err} at ({col},{row}) > {tol}");
            }
        }
        d
    }

    fn grid_of(n: usize, f: impl Fn(f32, f32) -> f32) -> Vec<f32> {
        (0..n * n).map(|i| f((i % n) as f32, (i / n) as f32)).collect()
    }

    #[test]
    fn flat_plane_is_two_triangles() {
        let h = vec![100.0; 65 * 65];
        let d = check(&encode_quantized_mesh(&h, 65, B, 1.0).unwrap(), &h, 65, 1.0);
        assert_eq!((d.uvh.len(), d.tris.len()), (4, 2));
        assert!(d.uvh.iter().all(|v| v[2] == 0));
    }

    #[test]
    fn sloped_plane_stays_coarse() {
        let h = grid_of(65, |x, y| 10.0 * x + 3.0 * y);
        let d = check(&encode_quantized_mesh(&h, 65, B, 0.5).unwrap(), &h, 65, 0.5);
        assert_eq!(d.tris.len(), 2);
    }

    #[test]
    fn mountain_respects_max_error() {
        let h = grid_of(65, |x, y| 2000.0 * (-((x - 30.0).powi(2) + (y - 36.0).powi(2)) / 200.0).exp());
        let d = check(&encode_quantized_mesh(&h, 65, B, 1.0).unwrap(), &h, 65, 1.0);
        assert!(d.tris.len() > 2 && d.tris.len() < 64 * 64 * 2);
    }

    #[test]
    fn lossless_257_uses_u32_indices() {
        let h = grid_of(257, |x, y| ((x * 12.9898 + y * 78.233).sin() * 43758.547).fract() * 50.0 + 1.0);
        let bytes = encode_quantized_mesh(&h, 257, B, 0.0).unwrap();
        let d = decode_quantized_mesh(&bytes);
        assert_eq!(d.uvh.len(), 257 * 257);
        assert_eq!(d.tris.len(), 256 * 256 * 2);
        assert!(d.tris.iter().flatten().all(|&i| (i as usize) < d.uvh.len()));
    }

    #[test]
    fn all_nodata_and_bad_grid() {
        assert!(encode_quantized_mesh(&vec![f32::NAN; 65 * 65], 65, B, 1.0).is_none());
        assert!(encode_quantized_mesh(&[0.0; 64 * 64], 64, B, 1.0).is_none());
        let mut h = vec![5.0; 65 * 65];
        h[10] = f32::NAN;
        assert!(encode_quantized_mesh(&h, 65, B, 1.0).is_some());
    }
}
