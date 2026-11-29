//! Server-side Cesium Quantized-Mesh 1.0 terrain builder and `layer.json` metadata helper (#790).
//!
//! Bridges `(256+1) x (256+1)` vertex-aligned elevation grids from COG, STAC, Zarr, PMTiles,
//! and Mosaic backends through `cogzilla_raster::quantized_mesh` + `cogzilla_proj` WGS84 ECEF
//! `BoundingSphere` and `HorizonOcclusionPoint` math.

use cogzilla_proj::{
    CrsModel, geodetic_deg_to_ecef_h, mercator_to_lonlat_deg,
    tile_ecef_bounding_sphere_and_occlusion,
};
use cogzilla_raster::{
    DEFAULT_MESH_GRID_SIZE, MeshTileParams, QuantizedMeshHeader, encode_quantized_mesh,
    extract_rtin_mesh, sanitize_elevation_grid,
};

use crate::engine::EngineError;
use crate::tms::TmsDef;

/// Default cell count per terrain mesh tile (`256`, producing a `257x257` vertex grid).
pub const DEFAULT_TERRAIN_CELLS: u32 = 256;

/// Tile Y-coordinate numbering convention for `.terrain` tiles and `layer.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TerrainScheme {
    /// South-up TMS Y (`y = 0` at south edge), Cesium's native `layer.json` default.
    Tms,
    /// Top-down OGC/XYZ Y (`y = 0` at north edge).
    Xyz,
}

impl TerrainScheme {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tms => "tms",
            Self::Xyz => "xyz",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "tms" => Ok(Self::Tms),
            "xyz" => Ok(Self::Xyz),
            other => Err(format!(
                "unsupported terrain scheme '{other}' (expected 'tms' or 'xyz')"
            )),
        }
    }
}

/// Zoom-adaptive vertical error tolerance in metres (`40_000 / 2^z`, clamped to `>= 0.25 m`).
#[inline]
pub fn default_mesh_error_for_zoom(z: u8) -> f32 {
    let raw = 40_000.0_f64 / ((1u64 << (z.min(30) as u32)) as f64);
    raw.clamp(0.25, 40_000.0) as f32
}

/// Return `true` when the HTTP `Accept` header requests `application/vnd.quantized-mesh`
/// with `extensions=octvertexnormals`.
pub fn accept_requests_octvertexnormals(accept: Option<&str>) -> bool {
    let Some(raw) = accept else {
        return false;
    };
    for media_range in raw.split(',') {
        let mut parts = media_range.split(';').map(str::trim);
        let Some(media_type) = parts.next() else {
            continue;
        };
        if !media_type.eq_ignore_ascii_case("application/vnd.quantized-mesh") {
            continue;
        }
        for param in parts {
            let Some((k, v)) = param.split_once('=') else {
                continue;
            };
            if k.trim().eq_ignore_ascii_case("extensions") {
                let val = v.trim().trim_matches('"');
                for tok in val.split(['-', ',', ' ']) {
                    if tok.trim().eq_ignore_ascii_case("octvertexnormals") {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Convert an incoming `{y}` tile index under `scheme` (`tms` or `xyz`) into the OGC top-down `y`
/// expected by `TmsDef::tile_bounds` and PMTiles lookups.
#[inline]
pub fn resolve_terrain_tile_y(tms_def: &TmsDef, z: u8, y: u32, scheme: TerrainScheme) -> Option<u32> {
    let m = tms_def.matrix(z)?;
    if (y as u64) >= m.matrix_height {
        return None;
    }
    match scheme {
        TerrainScheme::Xyz => Some(y),
        TerrainScheme::Tms => {
            let flipped = (m.matrix_height - 1) - (y as u64);
            u32::try_from(flipped).ok()
        }
    }
}

#[inline]
fn grid_xy_to_lonlat_deg(
    tile_bounds: [f64; 4],
    tile_crs: &CrsModel,
    col: usize,
    row: usize,
    n: f64,
) -> (f64, f64) {
    let dx = (tile_bounds[2] - tile_bounds[0]) / n;
    let dy = (tile_bounds[3] - tile_bounds[1]) / n;
    let x = tile_bounds[0] + (col as f64) * dx;
    let y = tile_bounds[3] - (row as f64) * dy;
    crs_xy_to_lonlat_deg(tile_crs, x, y)
}

#[inline]
fn crs_xy_to_lonlat_deg(tile_crs: &CrsModel, x: f64, y: f64) -> (f64, f64) {
    if tile_crs.is_wgs84_degrees() {
        (x, y)
    } else if tile_crs.is_web_mercator() {
        mercator_to_lonlat_deg(x, y)
    } else {
        tile_crs.to_lonlat_deg(x, y)
    }
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !len.is_finite() || len <= 1e-12 {
        None
    } else {
        Some([v[0] / len, v[1] / len, v[2] / len])
    }
}

/// Build a Quantized-Mesh 1.0 `.terrain` payload from a row-major `(N+1) x (N+1)` vertex-aligned
/// elevation grid (`N+1 = 257` by default) over `tile_bounds` in `tile_crs`.
///
/// Returns `Ok(None)` when all elevation samples are non-finite (all-nodata tile -> `204 No Content`).
pub fn build_quantized_mesh_from_grid(
    raw_heights: &[f64],
    grid_size: usize,
    tile_bounds: [f64; 4],
    tile_crs: &CrsModel,
    params: MeshTileParams,
) -> Result<Option<Vec<u8>>, EngineError> {
    let Some(mesh) = extract_rtin_mesh(raw_heights, grid_size, params.max_error, params.nodata_height)
        .map_err(EngineError::BadRequest)?
    else {
        return Ok(None);
    };

    let n_usize = grid_size - 1;
    let n_f64 = n_usize as f64;

    let mut ecef_verts = Vec::with_capacity(mesh.vertices.len() + 1);
    for v in &mesh.vertices {
        let (lon, lat) =
            grid_xy_to_lonlat_deg(tile_bounds, tile_crs, v.col as usize, v.row as usize, n_f64);
        let lat_clamped = lat.clamp(-90.0, 90.0);
        ecef_verts.push(geodetic_deg_to_ecef_h(lon, lat_clamped, v.height_m));
    }

    let cx = 0.5 * (tile_bounds[0] + tile_bounds[2]);
    let cy = 0.5 * (tile_bounds[1] + tile_bounds[3]);
    let (clon, clat) = crs_xy_to_lonlat_deg(tile_crs, cx, cy);
    let clat_clamped = clat.clamp(-90.0, 90.0);
    let mid_h = 0.5 * (mesh.min_height as f64 + mesh.max_height as f64);
    let center_ecef = geodetic_deg_to_ecef_h(clon, clat_clamped, mid_h);

    // Include the tile center at max_height when computing bounding sphere & horizon occlusion
    // so curved low-zoom tiles (z=0..4) never underestimate ellipsoid bulge.
    let center_top_ecef = geodetic_deg_to_ecef_h(clon, clat_clamped, mesh.max_height as f64);
    ecef_verts.push(center_top_ecef);
    let (bounding_sphere, horizon_occlusion_point) =
        tile_ecef_bounding_sphere_and_occlusion(center_ecef, &ecef_verts);

    let vertex_normals = if params.include_oct_normals {
        let sanitized = sanitize_elevation_grid(raw_heights, grid_size, params.nodata_height)
            .map_err(EngineError::BadRequest)?
            .expect("non-empty grid verified above");
        let mut norms = Vec::with_capacity(mesh.vertices.len());
        for v in &mesh.vertices {
            let col = v.col as usize;
            let row = v.row as usize;
            let c0 = col.saturating_sub(1);
            let c1 = (col + 1).min(n_usize);
            let r0 = row.saturating_sub(1);
            let r1 = (row + 1).min(n_usize);

            let (lon_w, lat_w) = grid_xy_to_lonlat_deg(tile_bounds, tile_crs, c0, row, n_f64);
            let (lon_e, lat_e) = grid_xy_to_lonlat_deg(tile_bounds, tile_crs, c1, row, n_f64);
            let (lon_n, lat_n) = grid_xy_to_lonlat_deg(tile_bounds, tile_crs, col, r0, n_f64);
            let (lon_s, lat_s) = grid_xy_to_lonlat_deg(tile_bounds, tile_crs, col, r1, n_f64);

            let pw = geodetic_deg_to_ecef_h(lon_w, lat_w.clamp(-90.0, 90.0), sanitized[row * grid_size + c0]);
            let pe = geodetic_deg_to_ecef_h(lon_e, lat_e.clamp(-90.0, 90.0), sanitized[row * grid_size + c1]);
            let pn = geodetic_deg_to_ecef_h(lon_n, lat_n.clamp(-90.0, 90.0), sanitized[r0 * grid_size + col]);
            let ps = geodetic_deg_to_ecef_h(lon_s, lat_s.clamp(-90.0, 90.0), sanitized[r1 * grid_size + col]);

            let d_east = sub3(pe, pw);
            let d_north = sub3(pn, ps);
            let n_vec = normalize3(cross3(d_east, d_north)).unwrap_or_else(|| {
                let (lon, lat) = grid_xy_to_lonlat_deg(tile_bounds, tile_crs, col, row, n_f64);
                let (sin_lat, cos_lat) = lat.clamp(-90.0, 90.0).to_radians().sin_cos();
                let (sin_lon, cos_lon) = lon.to_radians().sin_cos();
                [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat]
            });
            norms.push(n_vec);
        }
        Some(norms)
    } else {
        None
    };

    let header = QuantizedMeshHeader {
        center_ecef,
        min_height: mesh.min_height,
        max_height: mesh.max_height,
        bounding_sphere_center: bounding_sphere.center,
        bounding_sphere_radius: bounding_sphere.radius,
        horizon_occlusion_point,
    };

    let bytes = encode_quantized_mesh(&mesh, &header, vertex_normals.as_deref())
        .map_err(EngineError::BadRequest)?;
    Ok(Some(bytes))
}

/// Convenience wrapper for the standard `257 x 257` grid size.
pub fn build_quantized_mesh_257(
    raw_heights: &[f64],
    tile_bounds: [f64; 4],
    tile_crs: &CrsModel,
    params: MeshTileParams,
) -> Result<Option<Vec<u8>>, EngineError> {
    build_quantized_mesh_from_grid(raw_heights, DEFAULT_MESH_GRID_SIZE, tile_bounds, tile_crs, params)
}

/// Filter `raw_query` parameters to preserve dataset/terrain selectors in `layer.json` tile URL
/// templates while stripping `layer.json`-only overrides (`scheme`, `minzoom`, `maxzoom`, `format`, `f`).
pub fn filter_layer_json_query(raw_query: &str, decode_key: impl Fn(&str) -> String) -> String {
    if raw_query.is_empty() {
        return String::new();
    }
    let kept: Vec<&str> = raw_query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .filter(|pair| {
            let k = pair.split_once('=').map_or(*pair, |(k, _)| k);
            let k_dec = decode_key(k);
            !matches!(
                k_dec.as_str(),
                "scheme" | "minzoom" | "maxzoom" | "tile_format" | "tile_scale" | "f" | "format"
            )
        })
        .collect();
    kept.join("&")
}

/// Build a Cesium Quantized-Mesh 1.0 `layer.json` discovery document with `available` ranges
/// aligned to `scheme` (`tms` south-up vs `xyz` top-down) and `projection` (`EPSG:4326` / `EPSG:3857`).
#[allow(clippy::too_many_arguments)]
pub fn build_layer_json(
    origin: &str,
    route_prefix: &str,
    name: &str,
    tms_def: &TmsDef,
    bounds_wgs84: [f64; 4],
    minzoom: u8,
    maxzoom: u8,
    scheme: TerrainScheme,
    available_from_zoom: u8,
    filtered_query: &str,
) -> serde_json::Value {
    let origin = if origin.starts_with("http://") || origin.starts_with("https://") {
        origin.to_string()
    } else {
        format!("http://{origin}")
    };
    let mut query_parts = Vec::new();
    query_parts.push(format!("scheme={}", scheme.as_str()));
    if !filtered_query.is_empty() {
        query_parts.push(filtered_query.to_string());
    }
    let tile_template = format!(
        "{origin}/{route_prefix}/tiles/{}/{{z}}/{{x}}/{{y}}.terrain?{}",
        tms_def.id,
        query_parts.join("&")
    );

    let projection = match tms_def.epsg {
        4326 => "EPSG:4326".to_string(),
        3857 => "EPSG:3857".to_string(),
        code => format!("EPSG:{code}"),
    };

    let lo_z = available_from_zoom.min(maxzoom);
    let mut available = Vec::with_capacity((maxzoom as usize) + 1);
    for z in 0..=maxzoom {
        if z < lo_z {
            available.push(serde_json::json!([]));
            continue;
        }
        if let Some(m) = tms_def.matrix(z) {
            let (min_c, max_c, min_r_ogc, max_r_ogc) =
                tms_def.tile_limits_for_wgs84_bounds(m, bounds_wgs84);
            let (start_y, end_y) = match scheme {
                TerrainScheme::Tms => {
                    let max_row = m.matrix_height.saturating_sub(1);
                    (
                        max_row.saturating_sub(max_r_ogc),
                        max_row.saturating_sub(min_r_ogc),
                    )
                }
                TerrainScheme::Xyz => (min_r_ogc, max_r_ogc),
            };
            available.push(serde_json::json!([{
                "startX": min_c,
                "startY": start_y,
                "endX": max_c,
                "endY": end_y,
            }]));
        } else {
            available.push(serde_json::json!([]));
        }
    }

    serde_json::json!({
        "tilejson": "2.1.0",
        "name": name,
        "description": "",
        "version": "1.1.0",
        "format": "quantized-mesh-1.0",
        "attribution": "",
        "scheme": scheme.as_str(),
        "projection": projection,
        "bounds": bounds_wgs84,
        "minzoom": minzoom,
        "maxzoom": maxzoom,
        "tiles": [tile_template],
        "extensions": ["octvertexnormals"],
        "available": available,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_proj::is_point_visible_from_ecef;
    use cogzilla_raster::{decode_quantized_mesh, oct_decode_normal};

    #[test]
    fn accept_header_parses_octvertexnormals_extension() {
        assert!(!accept_requests_octvertexnormals(None));
        assert!(!accept_requests_octvertexnormals(Some(
            "application/vnd.quantized-mesh,application/*;q=0.9,*/*;q=0.8"
        )));
        assert!(accept_requests_octvertexnormals(Some(
            "application/vnd.quantized-mesh;extensions=octvertexnormals"
        )));
        assert!(accept_requests_octvertexnormals(Some(
            "application/vnd.quantized-mesh;extensions=\"octvertexnormals-watermask\",*/*;q=0.8"
        )));
    }

    #[test]
    fn terrain_scheme_and_tms_y_flip_match_cesium_convention() {
        let crs84 = crate::tms::lookup_tms("WorldCRS84Quad").unwrap();
        // WorldCRS84Quad z=1 has matrix_width=4, matrix_height=2 (y=0 south, y=1 north in TMS)
        assert_eq!(resolve_terrain_tile_y(crs84, 1, 0, TerrainScheme::Tms), Some(1));
        assert_eq!(resolve_terrain_tile_y(crs84, 1, 1, TerrainScheme::Tms), Some(0));
        assert_eq!(resolve_terrain_tile_y(crs84, 1, 0, TerrainScheme::Xyz), Some(0));
        assert_eq!(resolve_terrain_tile_y(crs84, 1, 2, TerrainScheme::Tms), None);

        let wm = crate::tms::lookup_tms("WebMercatorQuad").unwrap();
        // WebMercatorQuad z=12 has matrix_height=4096
        assert_eq!(resolve_terrain_tile_y(wm, 12, 0, TerrainScheme::Tms), Some(4095));
        assert_eq!(resolve_terrain_tile_y(wm, 12, 4095, TerrainScheme::Tms), Some(0));
    }

    #[test]
    fn build_quantized_mesh_257_emits_valid_ecef_and_normals_and_beats_png_by_5x() {
        // Smooth sloped Gaussian terrain over a z=12 WebMercator tile around Mt. Rainier
        let wm = crate::tms::lookup_tms("WebMercatorQuad").unwrap();
        let tb = wm.tile_bounds(12, 659, 1503, 0.0, 256).unwrap();
        let crs = wm.crs_model().unwrap();

        let mut grid = Vec::with_capacity(257 * 257);
        for row in 0..257 {
            for col in 0..257 {
                let dx = (col as f64 - 128.0) / 56.0;
                let dy = (row as f64 - 128.0) / 56.0;
                let h = 1000.0 + 1800.0 * (-(dx * dx + dy * dy)).exp() + 2.0 * (col as f64);
                grid.push(h);
            }
        }

        let payload = build_quantized_mesh_257(
            &grid,
            tb,
            &crs,
            MeshTileParams {
                max_error: default_mesh_error_for_zoom(12),
                nodata_height: 0.0,
                include_oct_normals: true,
            },
        )
        .unwrap()
        .unwrap();

        let dec = decode_quantized_mesh(&payload).unwrap();
        assert!(dec.header.bounding_sphere_radius > 0.0);
        assert!(dec.oct_normals.is_some());

        // Check horizon occlusion against every vertex
        for i in 0..dec.u.len() {
            let fx = dec.u[i] as f64 / 32767.0;
            let fy = dec.v[i] as f64 / 32767.0;
            let mx = tb[0] + fx * (tb[2] - tb[0]);
            let my = tb[1] + fy * (tb[3] - tb[1]);
            let (lon, lat) = mercator_to_lonlat_deg(mx, my);
            let p_ecef = geodetic_deg_to_ecef_h(lon, lat, dec.vertex_height_m(i));
            assert!(is_point_visible_from_ecef(dec.header.horizon_occlusion_point, p_ecef));
        }

        // Check normals are unit vectors pointing roughly outward from ellipsoid
        for (i, &enc) in dec.oct_normals.as_ref().unwrap().iter().enumerate() {
            let n = oct_decode_normal(enc);
            let fx = dec.u[i] as f64 / 32767.0;
            let fy = dec.v[i] as f64 / 32767.0;
            let mx = tb[0] + fx * (tb[2] - tb[0]);
            let my = tb[1] + fy * (tb[3] - tb[1]);
            let (lon, lat) = mercator_to_lonlat_deg(mx, my);
            let (sl, cl) = lat.to_radians().sin_cos();
            let (slo, clo) = lon.to_radians().sin_cos();
            let up = [cl * clo, cl * slo, sl];
            let dot = n[0] * up[0] + n[1] * up[1] + n[2] * up[2];
            assert!(dot > 0.5, "normal should face upward relative to ellipsoid (dot={dot})");
        }

        // Compare planar/smooth tile byte size against lossless 256x256 terrarium PNG
        let planar: Vec<f64> = (0..257 * 257)
            .map(|idx| {
                let r = idx / 257;
                let c = idx % 257;
                500.0 + 3.0 * (c as f64) - 1.5 * (r as f64)
            })
            .collect();
        let mesh_planar = build_quantized_mesh_257(
            &planar,
            tb,
            &crs,
            MeshTileParams {
                max_error: 0.25,
                nodata_height: 0.0,
                include_oct_normals: false,
            },
        )
        .unwrap()
        .unwrap();

        // Encode 256x256 terrarium PNG for size comparison
        let mut rgba = Vec::with_capacity(256 * 256 * 4);
        for r in 0..256 {
            for c in 0..256 {
                let h = 500.0 + 3.0 * (c as f64) - 1.5 * (r as f64) + 32768.0;
                let red = h.floor() as u8;
                let rem = (h - h.floor()) * 256.0;
                let green = rem.floor() as u8;
                let blue = ((rem - rem.floor()) * 256.0).floor() as u8;
                rgba.extend_from_slice(&[red, green, blue, 255]);
            }
        }
        let png_bytes = crate::stats::encode_rgba_output(
            256,
            256,
            &rgba,
            cogzilla_kernel::OutputFormat::Png,
            true,
        );
        assert!(
            mesh_planar.len() * 5 <= png_bytes.len(),
            "expected >= 5x reduction vs terrarium PNG ({} bytes vs {} bytes)",
            mesh_planar.len(),
            png_bytes.len()
        );
    }

    #[test]
    fn build_layer_json_aligns_tms_available_ranges() {
        let crs84 = crate::tms::lookup_tms("WorldCRS84Quad").unwrap();
        let tj = build_layer_json(
            "https://example.com",
            "cog",
            "dem.tif",
            crs84,
            [-122.0, 44.0, -120.0, 46.0],
            8,
            12,
            TerrainScheme::Tms,
            0,
            "url=s3%3A%2F%2Fb%2Fdem.tif",
        );
        assert_eq!(tj["format"], "quantized-mesh-1.0");
        assert_eq!(tj["scheme"], "tms");
        assert_eq!(tj["projection"], "EPSG:4326");
        assert_eq!(tj["extensions"], serde_json::json!(["octvertexnormals"]));
        assert_eq!(
            tj["tiles"][0],
            "https://example.com/cog/tiles/WorldCRS84Quad/{z}/{x}/{y}.terrain?scheme=tms&url=s3%3A%2F%2Fb%2Fdem.tif"
        );
        let avail = tj["available"].as_array().unwrap();
        assert_eq!(avail.len(), 13);
        let z1 = avail[1].as_array().unwrap();
        // Northern hemisphere (-122..44..-120..46): OGC row=0 -> TMS row=1
        assert_eq!(z1[0]["startY"], 1);
        assert_eq!(z1[0]["endY"], 1);
    }
}
