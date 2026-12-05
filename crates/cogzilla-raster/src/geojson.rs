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

fn walk_rings<V: GeoJsonVisitor>(
    rings: &[Value],
    mode: GeoJsonMode,
    visitor: &mut V,
) -> Result<(), V::Error> {
    visitor.begin_geometry(GeoJsonKind::Polygon, rings.len())?;
    for ring in rings {
        let pts = match ring.as_array() {
            Some(a) => a.as_slice(),
            None if mode == GeoJsonMode::Strict => {
                return Err(GeoJsonError("invalid GeoJSON coordinate array".into()).into());
            }
            None => &[],
        };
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
            let pts = match coords.as_array() {
                Some(a) => a.as_slice(),
                None if mode == GeoJsonMode::Strict => {
                    return Err(GeoJsonError("invalid MultiPoint coords".into()).into());
                }
                None => &[],
            };
            visitor.begin_geometry(GeoJsonKind::MultiPoint, pts.len())?;
            emit_xy_slice(pts, mode, visitor)?;
            visitor.end_geometry(GeoJsonKind::MultiPoint)
        }
        "LineString" => {
            let pts = match coords.as_array() {
                Some(a) => a.as_slice(),
                None if mode == GeoJsonMode::Strict => {
                    return Err(GeoJsonError("invalid GeoJSON coordinate array".into()).into());
                }
                None => &[],
            };
            visitor.begin_geometry(GeoJsonKind::LineString, pts.len())?;
            emit_xy_slice(pts, mode, visitor)?;
            visitor.end_geometry(GeoJsonKind::LineString)
        }
        "MultiLineString" => {
            let lines = match coords.as_array() {
                Some(a) => a.as_slice(),
                None if mode == GeoJsonMode::Strict => {
                    return Err(GeoJsonError("invalid MultiLineString coords".into()).into());
                }
                None => &[],
            };
            visitor.begin_geometry(GeoJsonKind::MultiLineString, lines.len())?;
            for line in lines {
                let pts = match line.as_array() {
                    Some(a) => a.as_slice(),
                    None if mode == GeoJsonMode::Strict => {
                        return Err(GeoJsonError("invalid GeoJSON coordinate array".into()).into());
                    }
                    None => &[],
                };
                visitor.begin_geometry(GeoJsonKind::LineString, pts.len())?;
                emit_xy_slice(pts, mode, visitor)?;
                visitor.end_geometry(GeoJsonKind::LineString)?;
            }
            visitor.end_geometry(GeoJsonKind::MultiLineString)
        }
        "Polygon" => {
            let rings = match coords.as_array() {
                Some(a) => a.as_slice(),
                None if mode == GeoJsonMode::Strict => {
                    return Err(GeoJsonError("invalid Polygon coords".into()).into());
                }
                None => &[],
            };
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
                let rings = match poly.as_array() {
                    Some(a) => a.as_slice(),
                    None if mode == GeoJsonMode::Strict => {
                        return Err(GeoJsonError("invalid polygon".into()).into());
                    }
                    None => &[],
                };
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

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[derive(Default)]
    struct Recorder {
        events: Vec<String>,
    }

    impl GeoJsonVisitor for Recorder {
        type Error = GeoJsonError;

        fn on_null(&mut self) -> Result<(), GeoJsonError> {
            self.events.push("null".into());
            Ok(())
        }
        fn begin_geometry(&mut self, kind: GeoJsonKind, count: usize) -> Result<(), GeoJsonError> {
            self.events.push(format!("begin:{kind:?}({count})"));
            Ok(())
        }
        fn begin_ring(&mut self, len: usize) -> Result<(), GeoJsonError> {
            self.events.push(format!("ring({len})"));
            Ok(())
        }
        fn on_xy(&mut self, [x, y]: [f64; 2]) -> Result<(), GeoJsonError> {
            self.events.push(format!("xy({x},{y})"));
            Ok(())
        }
        fn end_geometry(&mut self, kind: GeoJsonKind) -> Result<(), GeoJsonError> {
            self.events.push(format!("end:{kind:?}"));
            Ok(())
        }
    }

    #[test]
    fn strict_and_lenient_modes_differ_on_bad_coords_and_unknown_types() {
        let limits = GeoJsonLimits {
            max_node_depth: 8,
            max_collection_levels: None,
            max_leaves: None,
        };
        let ls = json!({
            "type": "LineString",
            "coordinates": [[1.0, 2.0, 99.0], ["bad", 3.0], [4.0], [5.0, 6.0]]
        });
        let mut strict = Recorder::default();
        assert!(walk_geojson_geometry(&ls, GeoJsonMode::Strict, limits, &mut strict).is_err());

        let mut lenient = Recorder::default();
        walk_geojson_geometry(&ls, GeoJsonMode::Lenient, limits, &mut lenient).unwrap();
        assert_eq!(
            lenient.events,
            vec!["begin:LineString(4)", "xy(1,2)", "xy(5,6)", "end:LineString"]
        );

        let unknown = json!({"type": "Circle", "coordinates": [0.0, 0.0]});
        let err = walk_geojson_geometry(&unknown, GeoJsonMode::Strict, limits, &mut strict)
            .unwrap_err();
        assert!(err.to_string().contains("unsupported GeoJSON geometry type"));

        let mut lenient_u = Recorder::default();
        walk_geojson_geometry(&unknown, GeoJsonMode::Lenient, limits, &mut lenient_u).unwrap();
        assert_eq!(lenient_u.events, vec!["null"]);
    }

    #[test]
    fn depth_collection_level_and_leaf_limits() {
        let mut nested = json!({"type": "Point", "coordinates": [1.0, 2.0]});
        for _ in 0..3 {
            nested = json!({"type": "GeometryCollection", "geometries": [nested]});
        }
        // Depth 3 leaf succeeds with max_node_depth=3 and max_collection_levels=Some(3)
        let mut rec = Recorder::default();
        walk_geojson_geometry(
            &nested,
            GeoJsonMode::Strict,
            GeoJsonLimits {
                max_node_depth: 3,
                max_collection_levels: Some(3),
                max_leaves: Some(4),
            },
            &mut rec,
        )
        .unwrap();
        assert!(rec.events.iter().any(|e| e == "xy(1,2)"));

        // Empty GeometryCollection at depth 3 fails when max_collection_levels=Some(3)
        let mut empty_at_3 = json!({"type": "GeometryCollection", "geometries": []});
        for _ in 0..3 {
            empty_at_3 = json!({"type": "GeometryCollection", "geometries": [empty_at_3]});
        }
        let err = walk_geojson_geometry(
            &empty_at_3,
            GeoJsonMode::Strict,
            GeoJsonLimits {
                max_node_depth: 3,
                max_collection_levels: Some(3),
                max_leaves: None,
            },
            &mut Recorder::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("nesting depth"));

        // Combined frontier across multiple roots enforces max_leaves
        let gc = json!({
            "type": "GeometryCollection",
            "geometries": [
                {"type": "Point", "coordinates": [0.0, 0.0]},
                {"type": "Point", "coordinates": [1.0, 1.0]}
            ]
        });
        let pt = json!({"type": "Point", "coordinates": [2.0, 2.0]});
        let roots = [&gc, &pt];
        let err = walk_geojson(
            roots.into_iter(),
            GeoJsonMode::Strict,
            GeoJsonLimits {
                max_node_depth: 8,
                max_collection_levels: Some(8),
                max_leaves: Some(2),
            },
            &mut Recorder::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("max 2 geometries"));
    }
}
