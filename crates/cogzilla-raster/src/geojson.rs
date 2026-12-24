//! Pure-Rust, zero-`unsafe` streaming GeoJSON (RFC 7946) geometry walker with bounded recursion
//! and strict/lenient error modes.

use std::fmt;

use serde_json::Value;

/// RFC 7946 GeoJSON geometry kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeoJsonKind {
    Point,
    MultiPoint,
    LineString,
    MultiLineString,
    Polygon,
    MultiPolygon,
    GeometryCollection,
}

/// Error-handling policy for [`walk_geojson`] and [`walk_geojson_geometry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeoJsonMode {
    /// Fail immediately on missing/malformed geometry fields, coordinates, or limits.
    Strict,
    /// Emit [`GeoJsonVisitor::on_null`] for invalid, unknown, or over-deep geometries and skip
    /// invalid positions inside coordinate sequences.
    Lenient,
}

/// Depth and leaf-count limits for GeoJSON `GeometryCollection` traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeoJsonLimits {
    /// Maximum node depth (root geometry is depth `0`).
    pub max_node_depth: usize,
    /// Optional maximum `GeometryCollection` nesting level (`depth >= limit` rejects even empty
    /// collections).
    pub max_collection_levels: Option<usize>,
    /// Optional maximum flattened leaf count across all roots and pending `GeometryCollection`
    /// children.
    pub max_leaves: Option<usize>,
}

/// Structured error returned by [`walk_geojson`] and [`walk_geojson_geometry`] in
/// [`GeoJsonMode::Strict`] mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeoJsonError(pub String);

impl fmt::Display for GeoJsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GeoJsonError {}

/// Streaming callback interface for [`walk_geojson`] and [`walk_geojson_geometry`].
pub trait GeoJsonVisitor {
    /// Error type returned by visitor callbacks; must accept walker [`GeoJsonError`]s.
    type Error: From<GeoJsonError>;

    /// Invoked in [`GeoJsonMode::Lenient`] mode when a node is null, malformed, unknown, or
    /// exceeds `max_node_depth`.
    fn on_null(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Invoked when entering a geometry.
    ///
    /// `count` is the immediate child count (`1` for `Point`, raw coordinate count for
    /// `MultiPoint`/`LineString`, ring count for `Polygon`, child geometry count for
    /// `MultiLineString`/`MultiPolygon`/`GeometryCollection`).
    fn begin_geometry(&mut self, _kind: GeoJsonKind, _count: usize) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Invoked before each ring of a `Polygon`, with the raw coordinate array length `len`.
    fn begin_ring(&mut self, _len: usize) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Invoked for each validated 2D `[x, y]` coordinate.
    fn on_xy(&mut self, _xy: [f64; 2]) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Invoked when leaving a geometry started with [`Self::begin_geometry`].
    fn end_geometry(&mut self, _kind: GeoJsonKind) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// Walk a single GeoJSON geometry object, invoking `visitor` for each element.
pub fn walk_geojson_geometry<V: GeoJsonVisitor>(
    geom: &Value,
    mode: GeoJsonMode,
    limits: GeoJsonLimits,
    visitor: &mut V,
) -> Result<(), V::Error> {
    walk_geojson(std::iter::once(geom), mode, limits, visitor)
}

/// Walk one or more root GeoJSON geometries under a shared depth and leaf budget.
pub fn walk_geojson<'a, V: GeoJsonVisitor>(
    mut roots: impl ExactSizeIterator<Item = &'a Value>,
    mode: GeoJsonMode,
    limits: GeoJsonLimits,
    visitor: &mut V,
) -> Result<(), V::Error> {
    if let Some(max_leaves) = limits.max_leaves
        && roots.len() > max_leaves
    {
        return Err(GeoJsonError(format!("GeoJSON exceeds max {max_leaves} geometries")).into());
    }

    let mut stack: Vec<(std::slice::Iter<'a, Value>, usize)> = Vec::new();
    let mut pending_nodes = roots.len();
    let mut seen_leaves = 0usize;
    let charge_leaf = |seen: &mut usize| -> Result<(), V::Error> {
        *seen = seen.saturating_add(1);
        if let Some(max_leaves) = limits.max_leaves
            && *seen > max_leaves
        {
            return Err(
                GeoJsonError(format!("GeoJSON exceeds max {max_leaves} geometries")).into(),
            );
        }
        Ok(())
    };

    loop {
        let (val, depth) = if let Some((iter, depth)) = stack.last_mut() {
            if let Some(child) = iter.next() {
                pending_nodes = pending_nodes.saturating_sub(1);
                (child, *depth)
            } else {
                stack.pop();
                visitor.end_geometry(GeoJsonKind::GeometryCollection)?;
                continue;
            }
        } else if let Some(root) = roots.next() {
            pending_nodes = pending_nodes.saturating_sub(1);
            (root, 0)
        } else {
            break;
        };

        if depth > limits.max_node_depth {
            match mode {
                GeoJsonMode::Strict => {
                    return Err(GeoJsonError(format!(
                        "GeoJSON GeometryCollection exceeds max nesting depth {}",
                        limits.max_node_depth
                    ))
                    .into());
                }
                GeoJsonMode::Lenient => {
                    charge_leaf(&mut seen_leaves)?;
                    visitor.on_null()?;
                    continue;
                }
            }
        }

        let Some(gtype) = val
            .as_object()
            .and_then(|obj| obj.get("type"))
            .and_then(Value::as_str)
        else {
            match mode {
                GeoJsonMode::Strict => {
                    return Err(GeoJsonError("GeoJSON missing geometry.type".into()).into());
                }
                GeoJsonMode::Lenient => {
                    charge_leaf(&mut seen_leaves)?;
                    visitor.on_null()?;
                    continue;
                }
            }
        };

        if gtype == "GeometryCollection" {
            if let Some(max_levels) = limits.max_collection_levels
                && depth >= max_levels
            {
                match mode {
                    GeoJsonMode::Strict => {
                        return Err(GeoJsonError(format!(
                            "GeoJSON GeometryCollection exceeds max nesting depth {max_levels}"
                        ))
                        .into());
                    }
                    GeoJsonMode::Lenient => {
                        charge_leaf(&mut seen_leaves)?;
                        visitor.on_null()?;
                        continue;
                    }
                }
            }
            let Some(children) = val.get("geometries").and_then(Value::as_array) else {
                match mode {
                    GeoJsonMode::Strict => {
                        return Err(GeoJsonError(
                            "GeoJSON GeometryCollection missing geometries array".into(),
                        )
                        .into());
                    }
                    GeoJsonMode::Lenient => {
                        charge_leaf(&mut seen_leaves)?;
                        visitor.on_null()?;
                        continue;
                    }
                }
            };
            if let Some(max_leaves) = limits.max_leaves
                && seen_leaves
                    .saturating_add(pending_nodes)
                    .saturating_add(children.len())
                    > max_leaves
            {
                return Err(
                    GeoJsonError(format!("GeoJSON exceeds max {max_leaves} geometries")).into(),
                );
            }
            visitor.begin_geometry(GeoJsonKind::GeometryCollection, children.len())?;
            stack.push((children.iter(), depth + 1));
            pending_nodes = pending_nodes.saturating_add(children.len());
            continue;
        }

        charge_leaf(&mut seen_leaves)?;

        let Some(coords) = val.get("coordinates") else {
            match mode {
                GeoJsonMode::Strict => {
                    return Err(GeoJsonError("GeoJSON missing coordinates".into()).into());
                }
                GeoJsonMode::Lenient => {
                    visitor.on_null()?;
                    continue;
                }
            }
        };

        walk_leaf(gtype, coords, mode, visitor)?;
    }

    Ok(())
}

fn parse_xy(pt: &Value) -> Result<[f64; 2], GeoJsonError> {
    let p = pt
        .as_array()
        .ok_or_else(|| GeoJsonError("invalid GeoJSON coord".into()))?;
    if p.len() < 2 {
        return Err(GeoJsonError("coord needs [lon, lat]".into()));
    }
    let (Some(x), Some(y)) = (p[0].as_f64(), p[1].as_f64()) else {
        return Err(GeoJsonError("GeoJSON coordinates must be numeric".into()));
    };
    if !x.is_finite() || !y.is_finite() {
        return Err(GeoJsonError("GeoJSON coordinates must be finite".into()));
    }
    Ok([x, y])
}

fn emit_xy_slice<V: GeoJsonVisitor>(
    pts: &[Value],
    mode: GeoJsonMode,
    visitor: &mut V,
) -> Result<(), V::Error> {
    for pt in pts {
        match parse_xy(pt) {
            Ok(xy) => visitor.on_xy(xy)?,
            Err(e) if mode == GeoJsonMode::Strict => return Err(e.into()),
            Err(_) => {}
        }
    }
    Ok(())
}

fn array_or_empty<'a>(
    value: &'a Value,
    mode: GeoJsonMode,
    strict_msg: &'static str,
) -> Result<&'a [Value], GeoJsonError> {
    match value.as_array() {
        Some(a) => Ok(a.as_slice()),
        None if mode == GeoJsonMode::Strict => Err(GeoJsonError(strict_msg.into())),
        None => Ok(&[]),
    }
}

fn walk_rings<V: GeoJsonVisitor>(
    rings: &[Value],
    mode: GeoJsonMode,
    visitor: &mut V,
) -> Result<(), V::Error> {
    visitor.begin_geometry(GeoJsonKind::Polygon, rings.len())?;
    for ring in rings {
        let pts = array_or_empty(ring, mode, "invalid GeoJSON coordinate array")?;
        visitor.begin_ring(pts.len())?;
        emit_xy_slice(pts, mode, visitor)?;
    }
    visitor.end_geometry(GeoJsonKind::Polygon)
}

fn walk_leaf<V: GeoJsonVisitor>(
    gtype: &str,
    coords: &Value,
    mode: GeoJsonMode,
    visitor: &mut V,
) -> Result<(), V::Error> {
    match gtype {
        "Point" => match parse_xy(coords) {
            Ok(xy) => {
                visitor.begin_geometry(GeoJsonKind::Point, 1)?;
                visitor.on_xy(xy)?;
                visitor.end_geometry(GeoJsonKind::Point)
            }
            Err(e) if mode == GeoJsonMode::Strict => Err(e.into()),
            Err(_) => visitor.on_null(),
        },
        "MultiPoint" => {
            let pts = array_or_empty(coords, mode, "invalid MultiPoint coords")?;
            visitor.begin_geometry(GeoJsonKind::MultiPoint, pts.len())?;
            emit_xy_slice(pts, mode, visitor)?;
            visitor.end_geometry(GeoJsonKind::MultiPoint)
        }
        "LineString" => {
            let pts = array_or_empty(coords, mode, "invalid GeoJSON coordinate array")?;
            visitor.begin_geometry(GeoJsonKind::LineString, pts.len())?;
            emit_xy_slice(pts, mode, visitor)?;
            visitor.end_geometry(GeoJsonKind::LineString)
        }
        "MultiLineString" => {
            let lines = array_or_empty(coords, mode, "invalid MultiLineString coords")?;
            visitor.begin_geometry(GeoJsonKind::MultiLineString, lines.len())?;
            for line in lines {
                let pts = array_or_empty(line, mode, "invalid GeoJSON coordinate array")?;
                visitor.begin_geometry(GeoJsonKind::LineString, pts.len())?;
                emit_xy_slice(pts, mode, visitor)?;
                visitor.end_geometry(GeoJsonKind::LineString)?;
            }
            visitor.end_geometry(GeoJsonKind::MultiLineString)
        }
        "Polygon" => {
            let rings = array_or_empty(coords, mode, "invalid Polygon coords")?;
            walk_rings(rings, mode, visitor)
        }
        "MultiPolygon" => {
            let Some(polys) = coords.as_array() else {
                return match mode {
                    GeoJsonMode::Strict => {
                        Err(GeoJsonError("invalid MultiPolygon coords".into()).into())
                    }
                    GeoJsonMode::Lenient => visitor.on_null(),
                };
            };
            visitor.begin_geometry(GeoJsonKind::MultiPolygon, polys.len())?;
            for poly in polys {
                let rings = array_or_empty(poly, mode, "invalid polygon")?;
                walk_rings(rings, mode, visitor)?;
            }
            visitor.end_geometry(GeoJsonKind::MultiPolygon)
        }
        other => match mode {
            GeoJsonMode::Strict => {
                Err(GeoJsonError(format!("unsupported GeoJSON geometry type '{other}'")).into())
            }
            GeoJsonMode::Lenient => visitor.on_null(),
        },
    }
}

/// The `[min_x, min_y, max_x, max_y]` of a well-formed GeoJSON geometry with at least one position.
pub fn geojson_geometry_bbox(geom: &Value) -> Option<[f64; 4]> {
    struct BboxAcc {
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        count: usize,
    }

    impl GeoJsonVisitor for BboxAcc {
        type Error = GeoJsonError;

        fn on_xy(&mut self, [x, y]: [f64; 2]) -> Result<(), GeoJsonError> {
            self.min_x = self.min_x.min(x);
            self.min_y = self.min_y.min(y);
            self.max_x = self.max_x.max(x);
            self.max_y = self.max_y.max(y);
            self.count += 1;
            Ok(())
        }
    }

    let mut acc = BboxAcc {
        min_x: f64::INFINITY,
        min_y: f64::INFINITY,
        max_x: f64::NEG_INFINITY,
        max_y: f64::NEG_INFINITY,
        count: 0,
    };
    let limits = GeoJsonLimits {
        max_node_depth: 32,
        max_collection_levels: None,
        max_leaves: None,
    };
    walk_geojson_geometry(geom, GeoJsonMode::Strict, limits, &mut acc).ok()?;
    (acc.count > 0).then_some([acc.min_x, acc.min_y, acc.max_x, acc.max_y])
}

/// An RFC 7946 `bbox` and geometry for `[west, south, east, north]` degrees. Longitudes outside
/// `[-180, 180]` are wrapped, and a box crossing the antimeridian is split into a `MultiPolygon`
/// with `bbox[0] > bbox[2]`, as TiTiler does. `east < west` already denotes a crossing box.
pub fn wgs84_bbox_geometry(bounds: [f64; 4]) -> ([f64; 4], Value) {
    // Absorbs the rounding of a raster that ends on the antimeridian.
    const EPS: f64 = 1e-8;
    let [mut w, s, mut e, n] = bounds;
    if e < w || w < -180.0 - EPS || e > 180.0 + EPS {
        let span = if e < w { e + 360.0 - w } else { e - w };
        if span >= 360.0 - EPS {
            (w, e) = (-180.0, 180.0);
        } else if w.is_finite() && span.is_finite() {
            let mut turn = 360.0 * ((w + 180.0) / 360.0).floor();
            if w - turn > 180.0 - EPS {
                turn += 360.0;
            }
            e = if e < w { e + 360.0 - turn } else { e - turn };
            w = (w - turn).max(-180.0);
            if e > 180.0 + EPS {
                e -= 360.0;
            } else {
                e = e.min(180.0);
            }
        }
    }
    let ring = |w: f64, e: f64| serde_json::json!([[[w, s], [e, s], [e, n], [w, n], [w, s]]]);
    let geometry = if w > e {
        serde_json::json!({ "type": "MultiPolygon", "coordinates": [ring(-180.0, e), ring(w, 180.0)] })
    } else {
        serde_json::json!({ "type": "Polygon", "coordinates": ring(w, e) })
    };
    ([w, s, e, n], geometry)
}

/// An `info.geojson` Feature over WGS84 `bounds`; see [`wgs84_bbox_geometry`].
pub fn info_feature(bounds: [f64; 4], properties: Value) -> Value {
    let (bbox, geometry) = wgs84_bbox_geometry(bounds);
    serde_json::json!({
        "type": "Feature",
        "bbox": bbox,
        "geometry": geometry,
        "properties": properties,
    })
}

#[cfg(test)]
mod tests;
