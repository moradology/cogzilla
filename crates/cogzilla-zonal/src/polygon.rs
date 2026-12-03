//! GeoJSON geometry parsing, CRS extraction, and ray-casting / ALL_TOUCHED polygon masking.

use crate::ZonalError;

/// Maximum total vertices permitted across a single parsed polygon/zone geometry.
pub const MAX_POLYGON_VERTICES: usize = 65_536;
/// Maximum total rings or polylines permitted across a single parsed polygon/zone geometry.
pub const MAX_POLYGON_RINGS: usize = 4_096;
/// Maximum nesting depth permitted for `GeometryCollection` containers.
pub const MAX_GEOM_COLLECTION_DEPTH: usize = 8;
/// Maximum flattened leaf geometries permitted in a single parsed polygon/zone geometry.
pub const MAX_LEAF_GEOMETRIES: usize = 64;

/// Simple ray-casting / `ALL_TOUCHED` rasterizer for GeoJSON feature masking and zonal
/// statistics, supporting `Polygon`, `MultiPolygon`, `LineString`, `MultiLineString`,
/// `Point`, `MultiPoint`, and `GeometryCollection`.
#[derive(Debug, Clone)]
pub struct PolygonMask {
    /// List of polygons; each polygon is `[outer_ring, hole1, ...]`, each ring is `Vec<(lon, lat)>`.
    pub polygons: Vec<Vec<Vec<(f64, f64)>>>,
    /// List of polylines (`LineString` / `MultiLineString`) in `(lon, lat)`.
    pub lines: Vec<Vec<(f64, f64)>>,
    /// List of points (`Point` / `MultiPoint`) in `(lon, lat)`.
    pub points: Vec<(f64, f64)>,
    /// Precomputed `[min_lon, min_lat, max_lon, max_lat]` for fast bounding-box rejection.
    pub bbox: [f64; 4],
    /// Raw `[min_x, min_y, max_x, max_y]` in the incoming GeoJSON `coord_crs` (exact before WGS84 round-trip).
    pub raw_bbox: [f64; 4],
    /// True when the incoming GeoJSON coordinates were provided in a projected `coord_crs`.
    pub coord_crs_projected: bool,
}

/// Extract a legacy GeoJSON 2008 `"crs"` member (e.g.
/// `{"type": "name", "properties": {"name": "EPSG:32610"}}` or
/// `{"type": "EPSG", "properties": {"code": 32610}}`) from a GeoJSON object.
///
/// Checks `val["crs"]`, and if `val` is a `Feature` without its own `"crs"`, also checks
/// `val["geometry"]["crs"]`. Returns `Ok(None)` when absent or `null`.
pub fn extract_geojson_crs(
    val: &serde_json::Value,
) -> Result<Option<cogzilla_proj::CrsModel>, ZonalError> {
    let crs_val = val
        .get("crs")
        .filter(|v| !v.is_null())
        .or_else(|| {
            if val.get("type").and_then(|v| v.as_str()) == Some("Feature") {
                val.get("geometry")
                    .and_then(|g| g.get("crs"))
                    .filter(|v| !v.is_null())
            } else {
                None
            }
        });
    let Some(crs_obj) = crs_val else {
        return Ok(None);
    };
    if let Some(s) = crs_obj.as_str() {
        let (model, _) = crate::crs::parse_coord_crs_with_epsg(s)
            .map_err(|e| ZonalError::BadRequest(format!("invalid GeoJSON crs: {e}")))?;
        return Ok(Some(model));
    }
    let crs_type = crs_obj
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let props = crs_obj.get("properties");
    if crs_type == "name" {
        let name = props
            .and_then(|p| p.get("name"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                ZonalError::BadRequest(
                    "invalid GeoJSON crs: type 'name' requires properties.name string".into(),
                )
            })?;
        let (model, _) = crate::crs::parse_coord_crs_with_epsg(name)
            .map_err(|e| ZonalError::BadRequest(format!("invalid GeoJSON crs: {e}")))?;
        return Ok(Some(model));
    }
    if crs_type == "epsg" {
        let code_val = props.and_then(|p| p.get("code"));
        let raw = if let Some(n) = code_val.and_then(|v| v.as_u64()) {
            format!("EPSG:{n}")
        } else if let Some(s) = code_val.and_then(|v| v.as_str()) {
            if s.to_ascii_lowercase().starts_with("epsg:") {
                s.to_string()
            } else {
                format!("EPSG:{s}")
            }
        } else {
            return Err(ZonalError::BadRequest(
                "invalid GeoJSON crs: type 'EPSG' requires properties.code".into(),
            ));
        };
        let (model, _) = crate::crs::parse_coord_crs_with_epsg(&raw)
            .map_err(|e| ZonalError::BadRequest(format!("invalid GeoJSON crs: {e}")))?;
        return Ok(Some(model));
    }
    Err(ZonalError::BadRequest("unsupported GeoJSON crs member (expected type 'name' or 'EPSG'; specify coord_crs)".to_string()))
}

impl PolygonMask {
    /// Empty mask (e.g. RFC 7946 §3.2 Feature with `"geometry": null`), producing zero-count
    /// null statistics identical to a feature outside the dataset.
    pub fn empty() -> Self {
        Self {
            polygons: Vec::new(),
            lines: Vec::new(),
            points: Vec::new(),
            bbox: [0.0; 4],
            raw_bbox: [0.0; 4],
            coord_crs_projected: false,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.polygons.is_empty() && self.lines.is_empty() && self.points.is_empty()
    }

    pub fn from_geojson(val: &serde_json::Value) -> Result<(Self, [f64; 4]), ZonalError> {
        Self::from_geojson_in_crs(val, None)
    }

    pub fn from_geojson_in_crs(
        val: &serde_json::Value,
        coord_crs: Option<&cogzilla_proj::CrsModel>,
    ) -> Result<(Self, [f64; 4]), ZonalError> {
        let owned_geojson_crs = if coord_crs.is_none() {
            extract_geojson_crs(val)?
        } else {
            None
        };
        let effective_crs = coord_crs.or(owned_geojson_crs.as_ref());
        let mut geometries: Vec<&serde_json::Value> = Vec::new();
        match val.get("type").and_then(|v| v.as_str()) {
            Some("FeatureCollection") => {
                let feats = val
                    .get("features")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| {
                        ZonalError::BadRequest("GeoJSON FeatureCollection missing features".into())
                    })?;
                if feats.is_empty() {
                    return Err(ZonalError::BadRequest(
                        "GeoJSON FeatureCollection has no features".into(),
                    ));
                }
                if feats.len() > 64 {
                    return Err(ZonalError::BadRequest(format!(
                        "GeoJSON FeatureCollection has {} features (max 64)",
                        feats.len()
                    )));
                }
                for f in feats {
                    let g = f.get("geometry").ok_or_else(|| {
                        ZonalError::BadRequest("GeoJSON Feature missing geometry".into())
                    })?;
                    geometries.push(g);
                }
            }
            Some("Feature") => {
                let g = val.get("geometry").ok_or_else(|| {
                    ZonalError::BadRequest("GeoJSON Feature missing geometry".into())
                })?;
                geometries.push(g);
            }
            _ => {
                geometries.push(val);
            }
        }

        // Iteratively flatten any GeometryCollection nodes with bounded depth and leaf count.
        let mut flat_geoms: Vec<&serde_json::Value> = Vec::with_capacity(geometries.len());
        let mut stack: Vec<(&serde_json::Value, usize)> =
            geometries.into_iter().rev().map(|g| (g, 0)).collect();
        while let Some((g, depth)) = stack.pop() {
            if g.get("type").and_then(|v| v.as_str()) == Some("GeometryCollection") {
                if depth >= MAX_GEOM_COLLECTION_DEPTH {
                    return Err(ZonalError::BadRequest(format!(
                        "GeoJSON GeometryCollection exceeds max nesting depth {MAX_GEOM_COLLECTION_DEPTH}"
                    )));
                }
                let children = g
                    .get("geometries")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| {
                        ZonalError::BadRequest(
                            "GeoJSON GeometryCollection missing geometries array".into(),
                        )
                    })?;
                if children.len().saturating_add(stack.len()).saturating_add(flat_geoms.len())
                    > MAX_LEAF_GEOMETRIES
                {
                    return Err(ZonalError::BadRequest(format!(
                        "GeoJSON exceeds max {MAX_LEAF_GEOMETRIES} geometries"
                    )));
                }
                for child in children.iter().rev() {
                    stack.push((child, depth + 1));
                }
            } else {
                flat_geoms.push(g);
                if flat_geoms.len() > MAX_LEAF_GEOMETRIES {
                    return Err(ZonalError::BadRequest(format!(
                        "GeoJSON exceeds max {MAX_LEAF_GEOMETRIES} geometries"
                    )));
                }
            }
        }

        let mut total_vertices = 0usize;
        let mut total_rings = 0usize;
        let raw_bounds = std::cell::Cell::new([
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ]);

        let parse_coord = |pt: &serde_json::Value| -> Result<(f64, f64), ZonalError> {
            let p = pt
                .as_array()
                .ok_or_else(|| ZonalError::BadRequest("invalid GeoJSON coord".into()))?;
            if p.len() < 2 {
                return Err(ZonalError::BadRequest("coord needs [lon, lat]".into()));
            }
            let (Some(x), Some(y)) = (p[0].as_f64(), p[1].as_f64()) else {
                return Err(ZonalError::BadRequest(
                    "GeoJSON coordinates must be numeric".into(),
                ));
            };
            if !x.is_finite() || !y.is_finite() {
                return Err(ZonalError::BadRequest(
                    "GeoJSON coordinates must be finite".into(),
                ));
            }
            let mut rb = raw_bounds.get();
            rb[0] = rb[0].min(x);
            rb[1] = rb[1].min(y);
            rb[2] = rb[2].max(x);
            rb[3] = rb[3].max(y);
            raw_bounds.set(rb);
            if let Some(crs) = effective_crs {
                let (lo, la) = crs.to_lonlat_deg(x, y);
                if !lo.is_finite() || !la.is_finite() {
                    return Err(ZonalError::BadRequest(
                        "reprojected GeoJSON coordinates are non-finite".into(),
                    ));
                }
                Ok((lo, la))
            } else {
                if x.abs() > 360.0 || y.abs() > 90.0 {
                    return Err(ZonalError::BadRequest(format!(
                        "GeoJSON coordinate [{x}, {y}] is outside WGS84 lon/lat bounds ([-360, 360] x [-90, 90]); \
                         if coordinates are in a projected CRS, specify coord_crs or include a GeoJSON 'crs' member"
                    )));
                }
                Ok((x, y))
            }
        };

        let parse_ring = |arr: &serde_json::Value,
                          min_len: usize,
                          total_rings: &mut usize,
                          total_vertices: &mut usize|
         -> Result<Vec<(f64, f64)>, ZonalError> {
            let list = arr
                .as_array()
                .ok_or_else(|| ZonalError::BadRequest("invalid GeoJSON coordinate array".into()))?;
            if list.len() < min_len {
                return Err(ZonalError::BadRequest(format!(
                    "GeoJSON geometry ring/line must have at least {min_len} vertices"
                )));
            }
            *total_rings += 1;
            if *total_rings > MAX_POLYGON_RINGS {
                return Err(ZonalError::BadRequest(format!(
                    "GeoJSON geometry exceeds max {MAX_POLYGON_RINGS} rings/lines"
                )));
            }
            *total_vertices = total_vertices.saturating_add(list.len());
            if *total_vertices > MAX_POLYGON_VERTICES {
                return Err(ZonalError::BadRequest(format!(
                    "GeoJSON geometry exceeds max {MAX_POLYGON_VERTICES} vertices"
                )));
            }
            let mut ring = Vec::with_capacity(list.len());
            for pt in list {
                ring.push(parse_coord(pt)?);
            }
            Ok(ring)
        };

        let mut polygons = Vec::new();
        let mut lines = Vec::new();
        let mut points = Vec::new();
        for geom in flat_geoms {
            let gtype = geom
                .get("type")
                .and_then(|v| v.as_str())
                .ok_or_else(|| ZonalError::BadRequest("GeoJSON missing geometry.type".into()))?;
            let coords = geom
                .get("coordinates")
                .ok_or_else(|| ZonalError::BadRequest("GeoJSON missing coordinates".into()))?;
            match gtype {
                "Polygon" => {
                    let rings = coords
                        .as_array()
                        .ok_or_else(|| ZonalError::BadRequest("invalid Polygon coords".into()))?;
                    let mut poly = Vec::new();
                    for r in rings {
                        poly.push(parse_ring(r, 3, &mut total_rings, &mut total_vertices)?);
                    }
                    polygons.push(poly);
                }
                "MultiPolygon" => {
                    let polys = coords.as_array().ok_or_else(|| {
                        ZonalError::BadRequest("invalid MultiPolygon coords".into())
                    })?;
                    for p in polys {
                        let rings = p
                            .as_array()
                            .ok_or_else(|| ZonalError::BadRequest("invalid polygon".into()))?;
                        let mut poly = Vec::new();
                        for r in rings {
                            poly.push(parse_ring(r, 3, &mut total_rings, &mut total_vertices)?);
                        }
                        polygons.push(poly);
                    }
                }
                "LineString" => {
                    lines.push(parse_ring(coords, 2, &mut total_rings, &mut total_vertices)?);
                }
                "MultiLineString" => {
                    let ls = coords.as_array().ok_or_else(|| {
                        ZonalError::BadRequest("invalid MultiLineString coords".into())
                    })?;
                    for l in ls {
                        lines.push(parse_ring(l, 2, &mut total_rings, &mut total_vertices)?);
                    }
                }
                "Point" => {
                    total_vertices = total_vertices.saturating_add(1);
                    if total_vertices > MAX_POLYGON_VERTICES {
                        return Err(ZonalError::BadRequest(format!(
                            "GeoJSON geometry exceeds max {MAX_POLYGON_VERTICES} vertices"
                        )));
                    }
                    points.push(parse_coord(coords)?);
                }
                "MultiPoint" => {
                    let pts = coords.as_array().ok_or_else(|| {
                        ZonalError::BadRequest("invalid MultiPoint coords".into())
                    })?;
                    total_vertices = total_vertices.saturating_add(pts.len());
                    if total_vertices > MAX_POLYGON_VERTICES {
                        return Err(ZonalError::BadRequest(format!(
                            "GeoJSON geometry exceeds max {MAX_POLYGON_VERTICES} vertices"
                        )));
                    }
                    for pt in pts {
                        points.push(parse_coord(pt)?);
                    }
                }
                other => {
                    return Err(ZonalError::BadRequest(format!(
                        "unsupported GeoJSON geometry type '{other}'"
                    )));
                }
            }
        }

        let rb = raw_bounds.get();
        Self::finalize_parts(
            polygons,
            lines,
            points,
            rb,
            effective_crs.is_some_and(|c| !c.is_geographic()),
        )
    }

    fn finalize_parts(
        polygons: Vec<Vec<Vec<(f64, f64)>>>,
        lines: Vec<Vec<(f64, f64)>>,
        points: Vec<(f64, f64)>,
        raw_bounds: [f64; 4],
        coord_crs_projected: bool,
    ) -> Result<(Self, [f64; 4]), ZonalError> {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for poly in &polygons {
            if let Some(outer) = poly.first() {
                for &(x, y) in outer {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                }
            }
        }
        for line in &lines {
            for &(x, y) in line {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
        for &(x, y) in &points {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let has_only_polygons = lines.is_empty() && points.is_empty();
        if !min_x.is_finite()
            || !min_y.is_finite()
            || !max_x.is_finite()
            || !max_y.is_finite()
            || (has_only_polygons && (min_x >= max_x || min_y >= max_y))
        {
            return Err(ZonalError::BadRequest(
                "empty or degenerate GeoJSON geometry".into(),
            ));
        }
        let bbox = [min_x, min_y, max_x, max_y];
        let raw_bbox = if raw_bounds.iter().all(|v| v.is_finite()) {
            raw_bounds
        } else {
            bbox
        };
        Ok((Self { polygons, lines, points, bbox, raw_bbox, coord_crs_projected }, bbox))
    }

    /// Build a [`PolygonMask`] directly from a cloud-native `ZoneGeometry` without a JSON round-trip.
    pub fn from_zone_geometry_in_crs(
        geom: &crate::zones::ZoneGeometry,
        effective_crs: Option<&cogzilla_proj::CrsModel>,
    ) -> Result<(Self, [f64; 4]), ZonalError> {
        use crate::zones::ZoneGeometry;
        if matches!(geom, ZoneGeometry::Null) {
            return Ok((Self::empty(), [0.0, 0.0, 0.0, 0.0]));
        }

        let mut flat: Vec<&ZoneGeometry> = Vec::new();
        let mut stack: Vec<(&ZoneGeometry, usize)> = vec![(geom, 0)];
        while let Some((g, depth)) = stack.pop() {
            match g {
                ZoneGeometry::Null => {}
                ZoneGeometry::GeometryCollection(children) => {
                    if depth >= MAX_GEOM_COLLECTION_DEPTH {
                        return Err(ZonalError::BadRequest(format!(
                            "zone GeometryCollection exceeds max nesting depth {MAX_GEOM_COLLECTION_DEPTH}"
                        )));
                    }
                    if children.len().saturating_add(stack.len()).saturating_add(flat.len())
                        > MAX_LEAF_GEOMETRIES
                    {
                        return Err(ZonalError::BadRequest(format!(
                            "zone geometry exceeds max {MAX_LEAF_GEOMETRIES} components"
                        )));
                    }
                    for c in children.iter().rev() {
                        stack.push((c, depth + 1));
                    }
                }
                other => {
                    flat.push(other);
                    if flat.len() > MAX_LEAF_GEOMETRIES {
                        return Err(ZonalError::BadRequest(format!(
                            "zone geometry exceeds max {MAX_LEAF_GEOMETRIES} components"
                        )));
                    }
                }
            }
        }
        if flat.is_empty() {
            return Ok((Self::empty(), [0.0, 0.0, 0.0, 0.0]));
        }

        let mut total_vertices = 0usize;
        let mut total_rings = 0usize;
        let rb_cell = std::cell::Cell::new([
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ]);

        let map_pt = |[x, y]: [f64; 2]| -> Result<(f64, f64), ZonalError> {
            if !x.is_finite() || !y.is_finite() {
                return Err(ZonalError::BadRequest("zone coordinates must be finite".into()));
            }
            let mut rb = rb_cell.get();
            rb[0] = rb[0].min(x);
            rb[1] = rb[1].min(y);
            rb[2] = rb[2].max(x);
            rb[3] = rb[3].max(y);
            rb_cell.set(rb);
            if let Some(crs) = effective_crs {
                let (lo, la) = crs.to_lonlat_deg(x, y);
                if !lo.is_finite() || !la.is_finite() {
                    return Err(ZonalError::BadRequest(
                        "reprojected zone coordinates are non-finite".into(),
                    ));
                }
                Ok((lo, la))
            } else {
                if x.abs() > 360.0 || y.abs() > 90.0 {
                    return Err(ZonalError::BadRequest(format!(
                        "zone coordinate [{x}, {y}] is outside WGS84 lon/lat bounds ([-360, 360] x [-90, 90]); \
                         specify coord_crs or include CRS metadata in the FlatGeobuf header"
                    )));
                }
                Ok((x, y))
            }
        };

        let convert_seq = |pts: &[[f64; 2]],
                           min_len: usize,
                           total_rings: &mut usize,
                           total_vertices: &mut usize|
         -> Result<Vec<(f64, f64)>, ZonalError> {
            if pts.len() < min_len {
                return Err(ZonalError::BadRequest(format!(
                    "zone geometry ring/line must have at least {min_len} vertices"
                )));
            }
            *total_rings += 1;
            if *total_rings > MAX_POLYGON_RINGS {
                return Err(ZonalError::BadRequest(format!(
                    "zone geometry exceeds max {MAX_POLYGON_RINGS} rings/lines"
                )));
            }
            *total_vertices = total_vertices.saturating_add(pts.len());
            if *total_vertices > MAX_POLYGON_VERTICES {
                return Err(ZonalError::BadRequest(format!(
                    "zone geometry exceeds max {MAX_POLYGON_VERTICES} vertices"
                )));
            }
            let mut out = Vec::with_capacity(pts.len());
            for &pt in pts {
                out.push(map_pt(pt)?);
            }
            Ok(out)
        };

        let mut polygons = Vec::new();
        let mut lines = Vec::new();
        let mut points = Vec::new();
        for g in flat {
            match g {
                ZoneGeometry::Polygon(rings) => {
                    let mut poly = Vec::with_capacity(rings.len());
                    for r in rings {
                        poly.push(convert_seq(r, 3, &mut total_rings, &mut total_vertices)?);
                    }
                    polygons.push(poly);
                }
                ZoneGeometry::MultiPolygon(polys) => {
                    for p in polys {
                        let mut poly = Vec::with_capacity(p.len());
                        for r in p {
                            poly.push(convert_seq(r, 3, &mut total_rings, &mut total_vertices)?);
                        }
                        polygons.push(poly);
                    }
                }
                ZoneGeometry::LineString(pts) => {
                    lines.push(convert_seq(pts, 2, &mut total_rings, &mut total_vertices)?)
                }
                ZoneGeometry::MultiLineString(ls) => {
                    for l in ls {
                        lines.push(convert_seq(l, 2, &mut total_rings, &mut total_vertices)?);
                    }
                }
                ZoneGeometry::Point(pt) => {
                    total_vertices = total_vertices.saturating_add(1);
                    if total_vertices > MAX_POLYGON_VERTICES {
                        return Err(ZonalError::BadRequest(format!(
                            "zone geometry exceeds max {MAX_POLYGON_VERTICES} vertices"
                        )));
                    }
                    points.push(map_pt(*pt)?);
                }
                ZoneGeometry::MultiPoint(pts) => {
                    total_vertices = total_vertices.saturating_add(pts.len());
                    if total_vertices > MAX_POLYGON_VERTICES {
                        return Err(ZonalError::BadRequest(format!(
                            "zone geometry exceeds max {MAX_POLYGON_VERTICES} vertices"
                        )));
                    }
                    for &pt in pts {
                        points.push(map_pt(pt)?);
                    }
                }
                ZoneGeometry::Null | ZoneGeometry::GeometryCollection(_) => {}
            }
        }
        Self::finalize_parts(
            polygons,
            lines,
            points,
            rb_cell.get(),
            effective_crs.is_some_and(|c| !c.is_geographic()),
        )
    }

    /// Compute the exact tight bounding box of this feature's vertices directly in `dst_crs`
    /// (avoiding the area expansion caused by reprojecting an axis-aligned WGS84 envelope).
    pub fn bbox_in_crs(&self, dst_crs: &cogzilla_proj::CrsModel) -> Option<[f64; 4]> {
        let mut x0 = f64::INFINITY;
        let mut y0 = f64::INFINITY;
        let mut x1 = f64::NEG_INFINITY;
        let mut y1 = f64::NEG_INFINITY;
        let mut visit = |lon: f64, lat: f64| {
            let (x, y) = dst_crs.from_lonlat_deg(lon, lat);
            if x.is_finite() && y.is_finite() {
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
        };
        for poly in &self.polygons {
            if let Some(outer) = poly.first() {
                for &(lo, la) in outer {
                    visit(lo, la);
                }
            }
        }
        for line in &self.lines {
            for &(lo, la) in line {
                visit(lo, la);
            }
        }
        for &(lo, la) in &self.points {
            visit(lo, la);
        }
        if x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() && x0 < x1 && y0 < y1 {
            Some([x0, y0, x1, y1])
        } else {
            None
        }
    }

    fn ring_contains(ring: &[(f64, f64)], x: f64, y: f64) -> bool {
        let mut inside = false;
        let n = ring.len();
        if n < 3 {
            return false;
        }
        let mut j = n - 1;
        for i in 0..n {
            let (xi, yi) = ring[i];
            let (xj, yj) = ring[j];
            if ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi) {
                inside = !inside;
            }
            j = i;
        }
        inside
    }

    /// Total number of geometry vertices across all rings, lines, and points.
    pub fn vertex_count(&self) -> usize {
        let poly_v: usize = self
            .polygons
            .iter()
            .flat_map(|rings| rings.iter())
            .map(|ring| ring.len())
            .sum();
        let line_v: usize = self.lines.iter().map(|l| l.len()).sum();
        poly_v + line_v + self.points.len()
    }

    /// Guard against `O(pixels * vertices)` point-in-polygon CPU exhaustion.
    pub fn check_work_budget(&self, pixels: usize) -> Result<(), ZonalError> {
        const MAX_POLYGON_WORK: usize = 256_000_000;
        let verts = self.vertex_count();
        if pixels.saturating_mul(verts) > MAX_POLYGON_WORK {
            return Err(ZonalError::BadRequest(format!(
                "polygon complexity ({verts} vertices x {pixels} pixels) exceeds work budget ({MAX_POLYGON_WORK})"
            )));
        }
        Ok(())
    }

    #[inline(always)]
    pub fn contains(&self, lon: f64, lat: f64) -> bool {
        if lon < self.bbox[0] || lon > self.bbox[2] || lat < self.bbox[1] || lat > self.bbox[3] {
            return false;
        }
        for poly in &self.polygons {
            if let Some(outer) = poly.first()
                && Self::ring_contains(outer, lon, lat) {
                    let in_hole = poly[1..].iter().any(|h| Self::ring_contains(h, lon, lat));
                    if !in_hole {
                        return true;
                    }
                }
        }
        false
    }
}

/// Convert a typed FlatGeobuf/zone attribute value into a `serde_json::Value`.
pub fn zone_value_to_json(val: &crate::zones::ZoneValue) -> serde_json::Value {
    use crate::zones::ZoneValue;
    match val {
        ZoneValue::Null => serde_json::Value::Null,
        ZoneValue::Bool(b) => serde_json::Value::Bool(*b),
        ZoneValue::Int(i) => serde_json::json!(i),
        ZoneValue::UInt(u) => serde_json::json!(u),
        ZoneValue::Float(f) => serde_json::Number::from_f64(*f)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null),
        ZoneValue::String(s) => serde_json::Value::String(s.clone()),
        ZoneValue::Json(raw) => serde_json::from_str(raw)
            .unwrap_or_else(|_| serde_json::Value::String(raw.clone())),
    }
}

/// Serialize a [`crate::zones::ZoneGeometry`] directly to RFC 7946 GeoJSON (reprojected to WGS84
/// when `effective_crs` is `Some`).
pub fn zone_geometry_to_geojson(
    geom: &crate::zones::ZoneGeometry,
    effective_crs: Option<&cogzilla_proj::CrsModel>,
) -> serde_json::Value {
    use crate::zones::ZoneGeometry;
    let map_xy = |[x, y]: &[f64; 2]| -> serde_json::Value {
        let (lon, lat) = match effective_crs {
            Some(crs) => crs.to_lonlat_deg(*x, *y),
            None => (*x, *y),
        };
        serde_json::json!([lon, lat])
    };
    let map_seq = |pts: &[[f64; 2]]| -> serde_json::Value {
        serde_json::Value::Array(pts.iter().map(map_xy).collect())
    };
    match geom {
        ZoneGeometry::Null => serde_json::Value::Null,
        ZoneGeometry::Point(pt) => serde_json::json!({
            "type": "Point",
            "coordinates": map_xy(pt),
        }),
        ZoneGeometry::MultiPoint(pts) => serde_json::json!({
            "type": "MultiPoint",
            "coordinates": map_seq(pts),
        }),
        ZoneGeometry::LineString(pts) => serde_json::json!({
            "type": "LineString",
            "coordinates": map_seq(pts),
        }),
        ZoneGeometry::MultiLineString(ls) => serde_json::json!({
            "type": "MultiLineString",
            "coordinates": ls.iter().map(|l| map_seq(l)).collect::<Vec<_>>(),
        }),
        ZoneGeometry::Polygon(rings) => serde_json::json!({
            "type": "Polygon",
            "coordinates": rings.iter().map(|r| map_seq(r)).collect::<Vec<_>>(),
        }),
        ZoneGeometry::MultiPolygon(polys) => serde_json::json!({
            "type": "MultiPolygon",
            "coordinates": polys
                .iter()
                .map(|p| serde_json::Value::Array(p.iter().map(|r| map_seq(r)).collect()))
                .collect::<Vec<_>>(),
        }),
        ZoneGeometry::GeometryCollection(geoms) => serde_json::json!({
            "type": "GeometryCollection",
            "geometries": geoms
                .iter()
                .map(|g| zone_geometry_to_geojson(g, effective_crs))
                .collect::<Vec<_>>(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zones::{ZoneGeometry, ZoneValue};
    use serde_json::json;

    #[test]
    fn empty_mask_and_null_zone_geometry() {
        let empty = PolygonMask::empty();
        assert!(empty.is_empty());
        assert_eq!(empty.vertex_count(), 0);
        assert!(!empty.contains(0.0, 0.0));
        assert!(empty.bbox_in_crs(&cogzilla_proj::CrsModel::Geographic).is_none());
        assert!(empty.check_work_budget(1_000_000).is_ok());

        let (m_null, bbox_null) =
            PolygonMask::from_zone_geometry_in_crs(&ZoneGeometry::Null, None).unwrap();
        assert!(m_null.is_empty());
        assert_eq!(bbox_null, [0.0, 0.0, 0.0, 0.0]);

        let (m_gc, _) = PolygonMask::from_zone_geometry_in_crs(
            &ZoneGeometry::GeometryCollection(vec![ZoneGeometry::Null]),
            None,
        )
        .unwrap();
        assert!(m_gc.is_empty());
    }

    #[test]
    fn polygon_with_hole_multipolygon_contains_and_work_budget() {
        // Outer [0..10] x [0..10] with inner hole [3..7] x [3..7]
        let donut = json!({
            "type": "Polygon",
            "coordinates": [
                [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]],
                [[3.0, 3.0], [7.0, 3.0], [7.0, 7.0], [3.0, 7.0], [3.0, 3.0]]
            ]
        });
        let (mask, bbox) = PolygonMask::from_geojson(&donut).unwrap();
        assert!(!mask.is_empty());
        assert_eq!(bbox, [0.0, 0.0, 10.0, 10.0]);
        assert_eq!(mask.vertex_count(), 10);
        assert!(mask.contains(1.5, 1.5), "inside outer ring");
        assert!(mask.contains(8.5, 8.5), "inside outer ring");
        assert!(!mask.contains(5.0, 5.0), "inside hole must be excluded");
        assert!(!mask.contains(-1.0, 5.0), "out of bounds must be excluded");
        assert!(!mask.contains(15.0, 15.0), "out of bounds must be excluded");

        // MultiPolygon with two disjoint squares
        let mp = json!({
            "type": "MultiPolygon",
            "coordinates": [
                [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]],
                [[[8.0, 8.0], [10.0, 8.0], [10.0, 10.0], [8.0, 10.0], [8.0, 8.0]]]
            ]
        });
        let (mp_mask, mp_bbox) = PolygonMask::from_geojson(&mp).unwrap();
        assert_eq!(mp_bbox, [0.0, 0.0, 10.0, 10.0]);
        assert!(mp_mask.contains(1.0, 1.0));
        assert!(mp_mask.contains(9.0, 9.0));
        assert!(!mp_mask.contains(5.0, 5.0));

        // Work budget guard
        assert!(mask.check_work_budget(1_000).is_ok());
        assert!(mask.check_work_budget(30_000_000).is_err());
    }

    #[test]
    fn geojson_validation_errors_and_legacy_crs_extraction() {
        // Degenerate / empty polygons and collections are rejected
        assert!(
            PolygonMask::from_geojson(&json!({
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]]]
            }))
            .is_err()
        );
        assert!(
            PolygonMask::from_geojson(&json!({
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [1.0, 1.0]]]
            }))
            .is_err()
        );
        assert!(
            PolygonMask::from_geojson(&json!({
                "type": "FeatureCollection",
                "features": []
            }))
            .is_err()
        );
        // Projected coordinates without CRS are rejected with helpful error
        assert!(
            PolygonMask::from_geojson(&json!({
                "type": "Point",
                "coordinates": [500_000.0, 4_200_000.0]
            }))
            .is_err()
        );
        // Unsupported geometry type
        assert!(
            PolygonMask::from_geojson(&json!({
                "type": "CurvePolygon",
                "coordinates": []
            }))
            .is_err()
        );
        // Deeply nested GeometryCollection exceeds MAX_GEOM_COLLECTION_DEPTH
        let mut nested = json!({"type": "Point", "coordinates": [1.0, 2.0]});
        for _ in 0..=MAX_GEOM_COLLECTION_DEPTH {
            nested = json!({"type": "GeometryCollection", "geometries": [nested]});
        }
        assert!(PolygonMask::from_geojson(&nested).is_err());

        // Legacy GeoJSON CRS extraction
        assert!(extract_geojson_crs(&json!({"type": "Point"})).unwrap().is_none());
        assert!(extract_geojson_crs(&json!({"type": "Point", "crs": null})).unwrap().is_none());
        assert!(
            extract_geojson_crs(&json!({
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [500_000.0, 4_200_000.0],
                    "crs": { "type": "name", "properties": { "name": "EPSG:32610" } }
                }
            }))
            .unwrap()
            .is_some()
        );
        assert!(
            extract_geojson_crs(&json!({
                "crs": { "type": "EPSG", "properties": { "code": 3857 } }
            }))
            .unwrap()
            .is_some()
        );
        assert!(
            extract_geojson_crs(&json!({
                "crs": { "type": "EPSG", "properties": { "code": "4326" } }
            }))
            .unwrap()
            .is_some()
        );
        assert!(
            extract_geojson_crs(&json!({
                "crs": { "type": "link", "properties": { "href": "http://example.test" } }
            }))
            .is_err()
        );
    }

    #[test]
    fn zone_value_and_geometry_to_geojson_conversions() {
        assert_eq!(zone_value_to_json(&ZoneValue::Null), json!(null));
        assert_eq!(zone_value_to_json(&ZoneValue::Bool(true)), json!(true));
        assert_eq!(zone_value_to_json(&ZoneValue::Int(-7)), json!(-7));
        assert_eq!(zone_value_to_json(&ZoneValue::UInt(42)), json!(42));
        assert_eq!(zone_value_to_json(&ZoneValue::Float(1.5)), json!(1.5));
        assert_eq!(zone_value_to_json(&ZoneValue::Float(f64::NAN)), json!(null));
        assert_eq!(zone_value_to_json(&ZoneValue::String("forest".into())), json!("forest"));
        assert_eq!(zone_value_to_json(&ZoneValue::Json(r#"{"a":1}"#.into())), json!({"a": 1}));
        assert_eq!(zone_value_to_json(&ZoneValue::Json("not-json".into())), json!("not-json"));

        assert_eq!(zone_geometry_to_geojson(&ZoneGeometry::Null, None), json!(null));
        assert_eq!(
            zone_geometry_to_geojson(&ZoneGeometry::Point([1.0, 2.0]), None),
            json!({"type": "Point", "coordinates": [1.0, 2.0]})
        );
        let gc = ZoneGeometry::GeometryCollection(vec![
            ZoneGeometry::LineString(vec![[0.0, 0.0], [1.0, 1.0]]),
            ZoneGeometry::MultiPoint(vec![[2.0, 3.0]]),
        ]);
        let gc_json = zone_geometry_to_geojson(&gc, None);
        assert_eq!(gc_json["type"], "GeometryCollection");
        assert_eq!(gc_json["geometries"][0]["type"], "LineString");
        assert_eq!(gc_json["geometries"][1]["type"], "MultiPoint");
    }

    fn web_mercator_xy(lon_deg: f64, lat_deg: f64) -> (f64, f64) {
        const R: f64 = 6_378_137.0;
        let x = R * lon_deg.to_radians();
        let y = R * (std::f64::consts::FRAC_PI_4 + lat_deg.to_radians() / 2.0).tan().ln();
        (x, y)
    }

    #[test]
    fn polygon_with_multiple_holes_excludes_each_hole() {
        let poly = json!({
            "type": "Polygon",
            "coordinates": [
                [[0.0, 0.0], [12.0, 0.0], [12.0, 10.0], [0.0, 10.0], [0.0, 0.0]],
                [[2.0, 2.0], [4.0, 2.0], [4.0, 8.0], [2.0, 8.0], [2.0, 2.0]],
                [[8.0, 2.0], [10.0, 2.0], [10.0, 8.0], [8.0, 8.0], [8.0, 2.0]]
            ]
        });
        let (mask, bbox) = PolygonMask::from_geojson(&poly).unwrap();
        assert_eq!(bbox, [0.0, 0.0, 12.0, 10.0]);
        assert!(mask.contains(1.0, 5.0), "left margin inside outer ring");
        assert!(mask.contains(6.0, 5.0), "bridge between holes is inside");
        assert!(mask.contains(11.0, 5.0), "right margin inside outer ring");
        assert!(!mask.contains(3.0, 5.0), "first hole must be excluded");
        assert!(!mask.contains(9.0, 5.0), "second hole must be excluded");
        assert!(!mask.contains(-0.5, 5.0), "outside outer ring");
    }

    #[test]
    fn polygon_unclosed_ring_closes_implicit_edge() {
        let unclosed = json!({
            "type": "Polygon",
            "coordinates": [
                [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]
            ]
        });
        let (mask, bbox) = PolygonMask::from_geojson(&unclosed).unwrap();
        assert_eq!(bbox, [0.0, 0.0, 4.0, 4.0]);
        assert_eq!(mask.vertex_count(), 4);
        assert!(mask.contains(2.0, 2.0));
        assert!(!mask.contains(5.0, 2.0));
    }

    #[test]
    fn multipolygon_nested_island_in_hole() {
        let island_in_hole = json!({
            "type": "MultiPolygon",
            "coordinates": [
                [
                    [[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0], [0.0, 0.0]],
                    [[4.0, 4.0], [16.0, 4.0], [16.0, 16.0], [4.0, 16.0], [4.0, 4.0]]
                ],
                [
                    [[8.0, 8.0], [12.0, 8.0], [12.0, 12.0], [8.0, 12.0], [8.0, 8.0]]
                ]
            ]
        });
        let (mask, bbox) = PolygonMask::from_geojson(&island_in_hole).unwrap();
        assert_eq!(bbox, [0.0, 0.0, 20.0, 20.0]);
        assert!(mask.contains(2.0, 2.0), "inside outer ring");
        assert!(!mask.contains(6.0, 6.0), "inside hole moat outside island");
        assert!(mask.contains(10.0, 10.0), "inside island nested in hole");
        assert!(!mask.contains(25.0, 10.0), "outside outer ring");
    }

    #[test]
    fn multipolygon_disjoint_parts_union_bbox() {
        let mp = json!({
            "type": "MultiPolygon",
            "coordinates": [
                [[[-10.0, -5.0], [-5.0, -5.0], [-5.0, -1.0], [-10.0, -1.0], [-10.0, -5.0]]],
                [[[5.0, 1.0], [10.0, 1.0], [10.0, 5.0], [5.0, 5.0], [5.0, 1.0]]]
            ]
        });
        let (mask, bbox) = PolygonMask::from_geojson(&mp).unwrap();
        assert_eq!(bbox, [-10.0, -5.0, 10.0, 5.0]);
        assert!(mask.contains(-7.5, -3.0));
        assert!(mask.contains(7.5, 3.0));
        assert!(!mask.contains(0.0, 0.0));
    }

    #[test]
    fn feature_extracts_polygon_geometry() {
        let feature = json!({
            "type": "Feature",
            "properties": { "name": "parcel-1" },
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[1.0, 2.0], [5.0, 2.0], [5.0, 6.0], [1.0, 6.0], [1.0, 2.0]]]
            }
        });
        let (mask, bbox) = PolygonMask::from_geojson(&feature).unwrap();
        assert_eq!(bbox, [1.0, 2.0, 5.0, 6.0]);
        assert_eq!(mask.polygons.len(), 1);
        assert!(mask.contains(3.0, 4.0));
        assert!(!mask.contains(0.5, 4.0));
    }

    #[test]
    fn feature_collection_merges_multiple_features() {
        let fc = json!({
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
                    }
                },
                {
                    "type": "Feature",
                    "properties": {},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[6.0, 6.0], [8.0, 6.0], [8.0, 8.0], [6.0, 8.0], [6.0, 6.0]]]
                    }
                }
            ]
        });
        let (mask, bbox) = PolygonMask::from_geojson(&fc).unwrap();
        assert_eq!(mask.polygons.len(), 2);
        assert_eq!(bbox, [0.0, 0.0, 8.0, 8.0]);
        assert!(mask.contains(1.0, 1.0));
        assert!(mask.contains(7.0, 7.0));
        assert!(!mask.contains(4.0, 4.0));
    }

    #[test]
    fn geometry_collection_flattens_nested_mixed_geometries() {
        let gc = json!({
            "type": "GeometryCollection",
            "geometries": [
                {
                    "type": "Polygon",
                    "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
                },
                {
                    "type": "GeometryCollection",
                    "geometries": [
                        { "type": "LineString", "coordinates": [[5.0, 5.0], [7.0, 7.0]] },
                        { "type": "Point", "coordinates": [10.0, -2.0] }
                    ]
                }
            ]
        });
        let (mask, bbox) = PolygonMask::from_geojson(&gc).unwrap();
        assert_eq!(mask.polygons.len(), 1);
        assert_eq!(mask.lines.len(), 1);
        assert_eq!(mask.points.len(), 1);
        assert_eq!(bbox, [0.0, -2.0, 10.0, 7.0]);
        assert!(mask.contains(2.0, 2.0));
        assert!(!mask.contains(10.0, -2.0));
    }

    #[test]
    fn geometry_collection_at_exact_max_depth_succeeds() {
        let mut nested = json!({ "type": "Point", "coordinates": [1.0, 2.0] });
        for _ in 0..MAX_GEOM_COLLECTION_DEPTH {
            nested = json!({ "type": "GeometryCollection", "geometries": [nested] });
        }
        let (mask, bbox) = PolygonMask::from_geojson(&nested).unwrap();
        assert_eq!(mask.points, vec![(1.0, 2.0)]);
        assert_eq!(bbox, [1.0, 2.0, 1.0, 2.0]);
    }

    #[test]
    fn concave_l_shaped_polygon_contains() {
        let l_shape = json!({
            "type": "Polygon",
            "coordinates": [[
                [0.0, 0.0],
                [10.0, 0.0],
                [10.0, 4.0],
                [4.0, 4.0],
                [4.0, 10.0],
                [0.0, 10.0],
                [0.0, 0.0]
            ]]
        });
        let (mask, bbox) = PolygonMask::from_geojson(&l_shape).unwrap();
        assert_eq!(bbox, [0.0, 0.0, 10.0, 10.0]);
        assert!(mask.contains(2.0, 2.0), "junction corner");
        assert!(mask.contains(8.0, 2.0), "horizontal arm");
        assert!(mask.contains(2.0, 8.0), "vertical arm");
        assert!(!mask.contains(7.0, 7.0), "concave notch inside bbox");
        assert!(!mask.contains(-1.0, 5.0), "outside bbox");
    }

    #[test]
    fn concave_u_shaped_polygon_contains() {
        let u_shape = json!({
            "type": "Polygon",
            "coordinates": [[
                [0.0, 0.0],
                [10.0, 0.0],
                [10.0, 10.0],
                [7.0, 10.0],
                [7.0, 3.0],
                [3.0, 3.0],
                [3.0, 10.0],
                [0.0, 10.0],
                [0.0, 0.0]
            ]]
        });
        let (mask, _) = PolygonMask::from_geojson(&u_shape).unwrap();
        assert!(mask.contains(1.5, 7.0), "left pillar");
        assert!(mask.contains(8.5, 7.0), "right pillar");
        assert!(mask.contains(5.0, 1.5), "bottom base");
        assert!(!mask.contains(5.0, 7.0), "interior bay must be excluded");
    }

    #[test]
    fn antimeridian_0_to_360_longitude_polygon() {
        let crossing = json!({
            "type": "Polygon",
            "coordinates": [[[175.0, -10.0], [185.0, -10.0], [185.0, 10.0], [175.0, 10.0], [175.0, -10.0]]]
        });
        let (mask, bbox) = PolygonMask::from_geojson(&crossing).unwrap();
        assert_eq!(bbox, [175.0, -10.0, 185.0, 10.0]);
        assert!(mask.contains(180.0, 0.0));
        assert!(mask.contains(184.5, 5.0));
        assert!(!mask.contains(174.5, 0.0));
        assert!(!mask.contains(185.5, 0.0));
    }

    #[test]
    fn negative_360_longitude_boundary_accepted() {
        let poly = json!({
            "type": "Polygon",
            "coordinates": [[[-360.0, -90.0], [-350.0, -90.0], [-350.0, -80.0], [-360.0, -80.0], [-360.0, -90.0]]]
        });
        let (mask, bbox) = PolygonMask::from_geojson(&poly).unwrap();
        assert_eq!(bbox, [-360.0, -90.0, -350.0, -80.0]);
        assert!(mask.contains(-355.0, -85.0));
    }

    #[test]
    fn wgs84_longitude_exceeding_360_rejected() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "Point",
            "coordinates": [360.1, 0.0]
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("WGS84")));
    }

    #[test]
    fn wgs84_latitude_exceeding_90_rejected() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "Point",
            "coordinates": [0.0, 90.1]
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("WGS84")));
    }

    #[test]
    fn polygon_3d_coordinates_ignore_elevation() {
        let poly_3d = json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0, 100.0], [4.0, 0.0, 200.0], [4.0, 4.0, 300.0], [0.0, 4.0, 400.0], [0.0, 0.0, 100.0]]]
        });
        let (mask, bbox) = PolygonMask::from_geojson(&poly_3d).unwrap();
        assert_eq!(bbox, [0.0, 0.0, 4.0, 4.0]);
        assert!(mask.contains(2.0, 2.0));
    }

    #[test]
    fn point_populates_points_without_polygon_containment() {
        let (mask, bbox) = PolygonMask::from_geojson(&json!({
            "type": "Point",
            "coordinates": [12.5, -3.5]
        }))
        .unwrap();
        assert!(!mask.is_empty());
        assert_eq!(mask.points, vec![(12.5, -3.5)]);
        assert_eq!(bbox, [12.5, -3.5, 12.5, -3.5]);
        assert!(!mask.contains(12.5, -3.5));
    }

    #[test]
    fn linestring_populates_lines_without_polygon_containment() {
        let (mask, bbox) = PolygonMask::from_geojson(&json!({
            "type": "LineString",
            "coordinates": [[0.0, 0.0], [4.0, 4.0]]
        }))
        .unwrap();
        assert!(!mask.is_empty());
        assert_eq!(mask.lines.len(), 1);
        assert_eq!(bbox, [0.0, 0.0, 4.0, 4.0]);
        assert!(!mask.contains(2.0, 2.0));
    }

    #[test]
    fn from_geojson_in_crs_reprojects_web_mercator_to_wgs84() {
        let merc = cogzilla_proj::CrsModel::from_epsg(3857).unwrap();
        let (x0, y0) = web_mercator_xy(0.0, 0.0);
        let (x1, y1) = web_mercator_xy(10.0, 45.0);
        let poly = json!({
            "type": "Polygon",
            "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]
        });
        let (mask, bbox) = PolygonMask::from_geojson_in_crs(&poly, Some(&merc)).unwrap();
        assert!(mask.coord_crs_projected);
        assert!((mask.raw_bbox[0] - x0).abs() < 1e-6);
        assert!((mask.raw_bbox[1] - y0).abs() < 1e-6);
        assert!((mask.raw_bbox[2] - x1).abs() < 1e-6);
        assert!((mask.raw_bbox[3] - y1).abs() < 1e-6);
        assert!((bbox[0] - 0.0).abs() < 1e-9);
        assert!((bbox[1] - 0.0).abs() < 1e-9);
        assert!((bbox[2] - 10.0).abs() < 1e-9);
        assert!((bbox[3] - 45.0).abs() < 1e-9);
        assert!(mask.contains(5.0, 20.0));
        assert!(!mask.contains(12.0, 20.0));
    }

    #[test]
    fn from_geojson_uses_embedded_crs_member() {
        let (x0, y0) = web_mercator_xy(0.0, 0.0);
        let (x1, y1) = web_mercator_xy(10.0, 45.0);
        let poly = json!({
            "type": "Polygon",
            "crs": { "type": "name", "properties": { "name": "EPSG:3857" } },
            "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]
        });
        let (mask, bbox) = PolygonMask::from_geojson(&poly).unwrap();
        assert!(mask.coord_crs_projected);
        assert!((bbox[2] - 10.0).abs() < 1e-9);
        assert!((bbox[3] - 45.0).abs() < 1e-9);
    }

    #[test]
    fn from_geojson_in_crs_explicit_crs_overrides_embedded_crs() {
        let poly = json!({
            "type": "Polygon",
            "crs": { "type": "name", "properties": { "name": "EPSG:3857" } },
            "coordinates": [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]]
        });
        let (mask, bbox) =
            PolygonMask::from_geojson_in_crs(&poly, Some(&cogzilla_proj::CrsModel::Geographic))
                .unwrap();
        assert!(!mask.coord_crs_projected);
        assert_eq!(bbox, [0.0, 0.0, 10.0, 10.0]);
    }

    #[test]
    fn extract_geojson_crs_string_shorthand() {
        let crs = extract_geojson_crs(&json!({ "crs": "EPSG:3857" }))
            .unwrap()
            .expect("expected Some(CrsModel)");
        assert!(crs.is_web_mercator());
    }

    #[test]
    fn extract_geojson_crs_feature_top_level_overrides_geometry_crs() {
        let crs = extract_geojson_crs(&json!({
            "type": "Feature",
            "crs": "EPSG:3857",
            "geometry": {
                "type": "Point",
                "coordinates": [0.0, 0.0],
                "crs": { "type": "EPSG", "properties": { "code": 4326 } }
            }
        }))
        .unwrap()
        .expect("expected Some(CrsModel)");
        assert!(crs.is_web_mercator());
    }

    #[test]
    fn extract_geojson_crs_epsg_prefixed_string_code() {
        let crs = extract_geojson_crs(&json!({
            "crs": { "type": "EPSG", "properties": { "code": "EPSG:3857" } }
        }))
        .unwrap()
        .expect("expected Some(CrsModel)");
        assert!(crs.is_web_mercator());
    }

    #[test]
    fn extract_geojson_crs_missing_name_property_returns_bad_request() {
        let err = extract_geojson_crs(&json!({
            "crs": { "type": "name", "properties": {} }
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("properties.name")));
    }

    #[test]
    fn extract_geojson_crs_missing_epsg_code_returns_bad_request() {
        let err = extract_geojson_crs(&json!({
            "crs": { "type": "EPSG", "properties": {} }
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("properties.code")));
    }

    #[test]
    fn bbox_in_crs_projects_wgs84_polygon_to_web_mercator() {
        let (mask, _) = PolygonMask::from_geojson(&json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [10.0, 0.0], [10.0, 45.0], [0.0, 45.0], [0.0, 0.0]]]
        }))
        .unwrap();
        let merc = cogzilla_proj::CrsModel::from_epsg(3857).unwrap();
        let proj_bbox = mask.bbox_in_crs(&merc).expect("non-degenerate projected bbox");
        let (x0, y0) = web_mercator_xy(0.0, 0.0);
        let (x1, y1) = web_mercator_xy(10.0, 45.0);
        assert!((proj_bbox[0] - x0).abs() < 1e-4);
        assert!((proj_bbox[1] - y0).abs() < 1e-4);
        assert!((proj_bbox[2] - x1).abs() < 1e-4);
        assert!((proj_bbox[3] - y1).abs() < 1e-4);
    }

    #[test]
    fn bbox_in_crs_returns_none_for_single_point() {
        let (mask, _) = PolygonMask::from_geojson(&json!({
            "type": "Point",
            "coordinates": [5.0, 10.0]
        }))
        .unwrap();
        let merc = cogzilla_proj::CrsModel::from_epsg(3857).unwrap();
        assert!(mask.bbox_in_crs(&merc).is_none());
    }

    #[test]
    fn feature_missing_geometry_returns_bad_request() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "Feature",
            "properties": {}
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("missing geometry")));
    }

    #[test]
    fn feature_null_geometry_returns_bad_request() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "Feature",
            "geometry": null
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("geometry.type")));
    }

    #[test]
    fn feature_collection_missing_features_returns_bad_request() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "FeatureCollection"
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("missing features")));
    }

    #[test]
    fn feature_collection_exceeding_max_features_returns_bad_request() {
        let features: Vec<serde_json::Value> = (0..65)
            .map(|i| {
                json!({
                    "type": "Feature",
                    "geometry": { "type": "Point", "coordinates": [i as f64, 0.0] }
                })
            })
            .collect();
        let err = PolygonMask::from_geojson(&json!({
            "type": "FeatureCollection",
            "features": features
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("max 64")));
    }

    #[test]
    fn geometry_collection_missing_geometries_returns_bad_request() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "GeometryCollection"
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("missing geometries")));
    }

    #[test]
    fn geometry_collection_exceeding_max_leaves_returns_bad_request() {
        let geoms: Vec<serde_json::Value> = (0..=MAX_LEAF_GEOMETRIES)
            .map(|i| json!({ "type": "Point", "coordinates": [i as f64, 0.0] }))
            .collect();
        let err = PolygonMask::from_geojson(&json!({
            "type": "GeometryCollection",
            "geometries": geoms
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("max")));
    }

    #[test]
    fn polygon_empty_rings_returns_bad_request() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "Polygon",
            "coordinates": []
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("empty or degenerate")));
    }

    #[test]
    fn linestring_fewer_than_two_vertices_returns_bad_request() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "LineString",
            "coordinates": [[1.0, 2.0]]
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("at least 2")));
    }

    #[test]
    fn non_numeric_coordinate_returns_bad_request() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "Point",
            "coordinates": ["abc", 1.0]
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("numeric")));
    }

    #[test]
    fn short_coordinate_array_returns_bad_request() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "Point",
            "coordinates": [1.0]
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("[lon, lat]")));
    }

    #[test]
    fn missing_geometry_type_returns_bad_request() {
        let err = PolygonMask::from_geojson(&json!({
            "coordinates": [0.0, 0.0]
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("geometry.type")));
    }

    #[test]
    fn missing_coordinates_returns_bad_request() {
        let err = PolygonMask::from_geojson(&json!({
            "type": "Point"
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("coordinates")));
    }

    #[test]
    fn polygon_exceeding_max_rings_returns_bad_request() {
        let ring = json!([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]);
        let rings = vec![ring; MAX_POLYGON_RINGS + 1];
        let err = PolygonMask::from_geojson(&json!({
            "type": "Polygon",
            "coordinates": rings
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("rings/lines")));
    }

    #[test]
    fn polygon_exceeding_max_vertices_returns_bad_request() {
        let ring: Vec<serde_json::Value> = (0..=MAX_POLYGON_VERTICES)
            .map(|i| {
                let angle = (i as f64) * 2.0 * std::f64::consts::PI / (MAX_POLYGON_VERTICES as f64);
                json!([angle.cos(), angle.sin()])
            })
            .collect();
        let err = PolygonMask::from_geojson(&json!({
            "type": "Polygon",
            "coordinates": [ring]
        }))
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("vertices")));
    }

    #[test]
    fn check_work_budget_exact_boundary() {
        let (mask, _) = PolygonMask::from_geojson(&json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]]
        }))
        .unwrap();
        assert_eq!(mask.vertex_count(), 4);
        assert!(mask.check_work_budget(64_000_000).is_ok());
        let err = mask.check_work_budget(64_000_001).unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("work budget")));
    }

    #[test]
    fn check_work_budget_overflow_rejected() {
        let (mask, _) = PolygonMask::from_geojson(&json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]]
        }))
        .unwrap();
        let err = mask.check_work_budget(usize::MAX).unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("work budget")));
    }

    #[test]
    fn from_zone_geometry_non_finite_coord_returns_bad_request() {
        let err_nan =
            PolygonMask::from_zone_geometry_in_crs(&ZoneGeometry::Point([f64::NAN, 0.0]), None)
                .unwrap_err();
        assert!(matches!(err_nan, ZonalError::BadRequest(ref m) if m.contains("finite")));

        let err_inf = PolygonMask::from_zone_geometry_in_crs(
            &ZoneGeometry::Point([0.0, f64::INFINITY]),
            None,
        )
        .unwrap_err();
        assert!(matches!(err_inf, ZonalError::BadRequest(ref m) if m.contains("finite")));
    }

    #[test]
    fn from_zone_geometry_reprojects_projected_polygon() {
        let merc = cogzilla_proj::CrsModel::from_epsg(3857).unwrap();
        let (x0, y0) = web_mercator_xy(0.0, 0.0);
        let (x1, y1) = web_mercator_xy(10.0, 45.0);
        let geom = ZoneGeometry::Polygon(vec![vec![
            [x0, y0],
            [x1, y0],
            [x1, y1],
            [x0, y1],
            [x0, y0],
        ]]);
        let (mask, bbox) = PolygonMask::from_zone_geometry_in_crs(&geom, Some(&merc)).unwrap();
        assert!(mask.coord_crs_projected);
        assert!((mask.raw_bbox[2] - x1).abs() < 1e-6);
        assert!((mask.raw_bbox[3] - y1).abs() < 1e-6);
        assert!((bbox[0] - 0.0).abs() < 1e-9);
        assert!((bbox[2] - 10.0).abs() < 1e-9);
        assert!((bbox[3] - 45.0).abs() < 1e-9);
        assert!(mask.contains(5.0, 20.0));
    }

    #[test]
    fn from_zone_geometry_out_of_bounds_wgs84_returns_bad_request() {
        let err = PolygonMask::from_zone_geometry_in_crs(
            &ZoneGeometry::Point([500_000.0, 4_200_000.0]),
            None,
        )
        .unwrap_err();
        assert!(matches!(err, ZonalError::BadRequest(ref m) if m.contains("WGS84")));
    }

    #[test]
    fn zone_geometry_to_geojson_reprojects_polygon_to_wgs84() {
        let merc = cogzilla_proj::CrsModel::from_epsg(3857).unwrap();
        let (x1, y1) = web_mercator_xy(10.0, 45.0);
        let geom = ZoneGeometry::Polygon(vec![vec![
            [0.0, 0.0],
            [x1, 0.0],
            [x1, y1],
            [0.0, y1],
            [0.0, 0.0],
        ]]);
        let gj = zone_geometry_to_geojson(&geom, Some(&merc));
        assert_eq!(gj["type"], "Polygon");
        let corner = &gj["coordinates"][0][2];
        assert!((corner[0].as_f64().unwrap() - 10.0).abs() < 1e-9);
        assert!((corner[1].as_f64().unwrap() - 45.0).abs() < 1e-9);
    }

    #[test]
    fn zone_value_to_json_non_finite_floats_become_null() {
        assert_eq!(zone_value_to_json(&ZoneValue::Float(f64::INFINITY)), json!(null));
        assert_eq!(zone_value_to_json(&ZoneValue::Float(f64::NEG_INFINITY)), json!(null));
    }
}
