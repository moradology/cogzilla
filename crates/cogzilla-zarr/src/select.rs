//! Variable, group, rank, and dimension selection (#370, #709).
//!
//! Mirrors `titiler.xarray`'s variable lookup, rank >= 2 support, spatial-last dimension
//! arrangement (`_arrange_dims`), and `valid_min`/`valid_max` extraction from `valid_range`.

use serde_json::Value;

use crate::{ArrayMeta, GroupView, ZarrError, ZarrHierarchy};

const X_NAMES: &[&str] = &["x", "X", "lon", "LON", "longitude", "LONGITUDE", "long"];
const Y_NAMES: &[&str] = &["y", "Y", "lat", "LAT", "latitude", "LATITUDE"];

/// One non-spatial axis on an N-D array (`axis != y_axis && axis != x_axis`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NonSpatialAxis {
    pub axis: usize,
    pub name: Option<String>,
    pub len: u64,
}

/// Axis indices after identifying spatial `(y, x)` axes and all non-spatial axes in array order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrangedDims {
    pub rank: usize,
    pub y_axis: usize,
    pub x_axis: usize,
    pub y_name: Option<String>,
    pub x_name: Option<String>,
    pub non_spatial: Vec<NonSpatialAxis>,
}

impl ArrangedDims {
    /// True when spatial axes are the innermost `(rank - 2, rank - 1)` in canonical `(..., y, x)` order.
    pub fn is_canonical(&self) -> bool {
        self.rank >= 2 && self.y_axis == self.rank - 2 && self.x_axis == self.rank - 1
    }

    /// Backwards-compatible accessor when the variable is 3-D (returns `None` for 2-D and 4-D+).
    pub fn extra_axis(&self) -> Option<usize> {
        if self.non_spatial.len() == 1 {
            Some(self.non_spatial[0].axis)
        } else {
            None
        }
    }

    /// Backwards-compatible name accessor when the variable is 3-D.
    pub fn extra_name(&self) -> Option<&str> {
        if self.non_spatial.len() == 1 {
            self.non_spatial[0].name.as_deref()
        } else {
            None
        }
    }
}

/// A resolved variable ready for georeferencing and chunk reading.
#[derive(Debug, Clone)]
pub struct SelectedVariable<'a> {
    pub name: String,
    pub store_prefix: String,
    pub meta: &'a ArrayMeta,
    pub dims: ArrangedDims,
    pub valid_min: Option<f64>,
    pub valid_max: Option<f64>,
}

/// Select a single renderable (2-D or 3-D) variable from `hierarchy` scoped by optional `group`.
///
/// - If `hierarchy` is a bare root array (no enclosing group) and `group`/`variable` are `None`,
///   selects the root array.
/// - If `variable` is `None` and the group has exactly one data variable, auto-selects it.
/// - Otherwise refuses with `VariableNotFound` or `AmbiguousVariable` listing all available
///   variables in the group.
pub fn select_variable<'a>(
    hierarchy: &'a ZarrHierarchy,
    group_path: Option<&str>,
    variable: Option<&str>,
) -> Result<SelectedVariable<'a>, ZarrError> {
    // Handle bare root array (v2 `.zarray` or v3 `node_type: "array"` at root)
    if group_path.is_none_or(|p| p.trim_matches('/').is_empty())
        && let Some(root_arr) = hierarchy.root_array()
    {
        if let Some(req) = variable
            && !req.is_empty()
        {
            return Err(ZarrError::VariableNotFound {
                requested: req.to_string(),
                available: vec!["".to_string()],
            });
        }
        return build_selected(String::new(), String::new(), root_arr);
    }

    let group = hierarchy.group(group_path)?;
    select_variable_in_group(&group, variable)
}

/// Select a single variable inside an already-resolved [`GroupView`].
pub fn select_variable_in_group<'a>(
    group: &GroupView<'a>,
    variable: Option<&str>,
) -> Result<SelectedVariable<'a>, ZarrError> {
    let available = group.data_variables();
    let name = match variable.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) => v.to_string(),
        None => {
            if available.len() == 1 {
                available[0].clone()
            } else {
                return Err(ZarrError::AmbiguousVariable { available });
            }
        }
    };

    let Some(meta) = group.array(&name) else {
        return Err(ZarrError::VariableNotFound {
            requested: name,
            available,
        });
    };

    let prefix = group.child_prefix(&name);
    build_selected(name, prefix, meta)
}

/// Select multiple variables (matching `?variables=a&variables=b` on multi-band routes).
pub fn select_variables<'a>(
    hierarchy: &'a ZarrHierarchy,
    group_path: Option<&str>,
    variables: &[String],
) -> Result<Vec<SelectedVariable<'a>>, ZarrError> {
    let group = hierarchy.group(group_path)?;
    if variables.is_empty() {
        return Err(ZarrError::AmbiguousVariable {
            available: group.data_variables(),
        });
    }
    let mut out = Vec::with_capacity(variables.len());
    for v in variables {
        out.push(select_variable_in_group(&group, Some(v))?);
    }
    Ok(out)
}

fn build_selected<'a>(
    name: String,
    store_prefix: String,
    meta: &'a ArrayMeta,
) -> Result<SelectedVariable<'a>, ZarrError> {
    meta.require_readable()?;
    meta.require_renderable_rank()?;
    meta.numeric_dtype()?;
    let dims = arrange_dims(meta)?;
    let (valid_min, valid_max) = valid_min_max(meta);
    Ok(SelectedVariable {
        name,
        store_prefix,
        meta,
        dims,
        valid_min,
        valid_max,
    })
}

/// Identify `(y, x)` spatial axes and all non-spatial axes on an N-D array (`rank >= 2`).
pub fn arrange_dims(meta: &ArrayMeta) -> Result<ArrangedDims, ZarrError> {
    meta.require_renderable_rank()?;
    let rank = meta.rank();
    let dim_names: Vec<Option<String>> = meta
        .dimension_names
        .clone()
        .unwrap_or_else(|| vec![None; rank]);

    let find_axis = |candidates: &[&str]| -> Option<usize> {
        dim_names.iter().position(|opt| {
            opt.as_deref()
                .is_some_and(|n| candidates.contains(&n))
        })
    };

    let (y_axis, x_axis) = match (find_axis(Y_NAMES), find_axis(X_NAMES)) {
        (Some(y), Some(x)) if y != x => (y, x),
        _ => (rank - 2, rank - 1),
    };

    let mut non_spatial = Vec::with_capacity(rank.saturating_sub(2));
    for ax in 0..rank {
        if ax != y_axis && ax != x_axis {
            non_spatial.push(NonSpatialAxis {
                axis: ax,
                name: dim_names.get(ax).cloned().flatten(),
                len: meta.shape[ax],
            });
        }
    }

    Ok(ArrangedDims {
        rank,
        y_axis,
        x_axis,
        y_name: dim_names.get(y_axis).cloned().flatten(),
        x_name: dim_names.get(x_axis).cloned().flatten(),
        non_spatial,
    })
}

/// Extract `(valid_min, valid_max)` from CF attributes, carrying them out of `valid_range`
/// `[min, max]` when only the range form is present.
pub fn valid_min_max(meta: &ArrayMeta) -> (Option<f64>, Option<f64>) {
    let mut vmin = meta.attributes.get("valid_min").and_then(Value::as_f64);
    let mut vmax = meta.attributes.get("valid_max").and_then(Value::as_f64);
    if (vmin.is_none() || vmax.is_none())
        && let Some(range) = meta.attributes.get("valid_range").and_then(Value::as_array)
        && range.len() == 2
    {
        if vmin.is_none() {
            vmin = range[0].as_f64();
        }
        if vmax.is_none() {
            vmax = range[1].as_f64();
        }
    }
    (vmin, vmax)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryStore;

    fn array_json(shape: &[u64], dims: &[&str], extra_attrs: serde_json::Value) -> serde_json::Value {
        let mut attrs = extra_attrs.as_object().cloned().unwrap_or_default();
        let _ = &mut attrs;
        serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": shape,
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": shape}},
            "codecs": ["bytes"],
            "fill_value": "NaN",
            "dimension_names": dims,
            "attributes": attrs,
        })
    }

    #[tokio::test]
    async fn selects_variables_refuses_ranks_and_extracts_valid_range() {
        let mut store = MemoryStore::new();
        let root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "y": array_json(&[8], &["y"], serde_json::json!({})),
                    "x": array_json(&[8], &["x"], serde_json::json!({})),
                    "a2d": array_json(&[8, 8], &["y", "x"], serde_json::json!({"valid_range": [0.0, 100.0]})),
                    "b3d": array_json(&[8, 8, 3], &["y", "x", "band"], serde_json::json!({})),
                    "c4d": array_json(&[2, 2, 8, 8], &["e", "t", "y", "x"], serde_json::json!({})),
                }
            }
        });
        store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        let h = ZarrHierarchy::open(&store).await.unwrap();

        // Ambiguous when omitted and >1 data variable exists
        let amb = select_variable(&h, None, None).unwrap_err();
        assert!(matches!(&amb, ZarrError::AmbiguousVariable { available } if available.len() == 3));

        // Missing variable lists available ones
        let miss = select_variable(&h, None, Some("nope")).unwrap_err();
        assert!(matches!(&miss, ZarrError::VariableNotFound { requested, available } if requested == "nope" && available.contains(&"a2d".to_string())));

        // 2-D variable carries valid_min/valid_max out of valid_range
        let s2 = select_variable(&h, None, Some("a2d")).unwrap();
        assert!(s2.dims.is_canonical());
        assert_eq!((s2.valid_min, s2.valid_max), (Some(0.0), Some(100.0)));

        // 3-D variable with (y, x, band) identifies extra_axis = 2
        let s3 = select_variable(&h, None, Some("b3d")).unwrap();
        assert!(!s3.dims.is_canonical());
        assert_eq!(s3.dims.y_axis, 0);
        assert_eq!(s3.dims.x_axis, 1);
        assert_eq!(s3.dims.extra_axis(), Some(2));
        assert_eq!(s3.dims.extra_name(), Some("band"));

        // 4-D variable [e, t, y, x] succeeds and preserves both non-spatial axes in order
        let s4 = select_variable(&h, None, Some("c4d")).unwrap();
        assert!(s4.dims.is_canonical());
        assert_eq!((s4.dims.y_axis, s4.dims.x_axis), (2, 3));
        assert_eq!(s4.dims.extra_axis(), None);
        assert_eq!(s4.dims.non_spatial.len(), 2);
        assert_eq!(s4.dims.non_spatial[0].name.as_deref(), Some("e"));
        assert_eq!(s4.dims.non_spatial[1].name.as_deref(), Some("t"));

        // 1-D coordinate array explicitly requested as data variable fails with UnsupportedRank(1)
        let err1 = select_variable(&h, None, Some("y")).unwrap_err();
        assert!(matches!(err1, ZarrError::UnsupportedRank(1)));
    }
}
