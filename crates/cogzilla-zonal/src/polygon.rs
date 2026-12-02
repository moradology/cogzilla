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
}
