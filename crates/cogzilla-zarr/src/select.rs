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

fn unlistable_group_error() -> ZarrError {
    ZarrError::UnsupportedOperation {
        detail: "Zarr store has no consolidated metadata and does not support directory listing; cannot enumerate group children".into(),
    }
}

/// Select a single variable inside an already-resolved [`GroupView`].
pub fn select_variable_in_group<'a>(
    group: &GroupView<'a>,
    variable: Option<&str>,
) -> Result<SelectedVariable<'a>, ZarrError> {
    if let Some(name) = variable.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(meta) = group.array(name) {
            let prefix = group.child_prefix(name);
            return build_selected(name.to_string(), prefix, meta);
        }
        if group.is_unlistable() {
            return Err(unlistable_group_error());
        }
        return Err(ZarrError::VariableNotFound {
            requested: name.to_string(),
            available: group.data_variables(),
        });
    }

    if group.is_unlistable() {
        return Err(unlistable_group_error());
    }

    let available = group.data_variables();
    let name = if available.len() == 1 {
        available[0].clone()
    } else {
        return Err(ZarrError::AmbiguousVariable { available });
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

/// Select multiple variables by name from a Zarr hierarchy for multi-band reads.
pub fn select_variables<'a>(
    hierarchy: &'a ZarrHierarchy,
    group_path: Option<&str>,
    variables: &[String],
) -> Result<Vec<SelectedVariable<'a>>, ZarrError> {
    let group = hierarchy.group(group_path)?;
    if variables.is_empty() {
        if group.is_unlistable() {
            return Err(unlistable_group_error());
        }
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
    if let Some(names) = &meta.dimension_names
        && names.len() != rank
    {
        return Err(ZarrError::BadField {
            field: "dimension_names",
            detail: format!(
                "dimension_names length {} does not match array rank {rank}",
                names.len()
            ),
        });
    }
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

/// Exact CF `valid_min`/`valid_max` bound that preserves full 64-bit integer precision
/// above `2^53` (where `f64` loses 1-ULP integer precision).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ExactValidBound {
    Int(i128),
    Float(f64),
}

impl ExactValidBound {
    fn from_json(v: &Value) -> Option<Self> {
        if let Some(i) = v.as_i64() {
            Some(Self::Int(i128::from(i)))
        } else if let Some(u) = v.as_u64() {
            Some(Self::Int(i128::from(u)))
        } else {
            v.as_f64().map(Self::Float)
        }
    }

    #[inline]
    pub(crate) fn as_f64(self) -> f64 {
        match self {
            Self::Int(i) => i as f64,
            Self::Float(f) => f,
        }
    }

    /// Exact `v < self` for any `i64`/`u64` promoted to `i128`.
    #[inline]
    pub(crate) fn int_is_below(self, v: i128) -> bool {
        match self {
            Self::Int(lo) => v < lo,
            Self::Float(lo) => {
                if lo.is_nan() {
                    false
                } else if !lo.is_finite() {
                    lo.is_sign_positive()
                } else if lo >= 18_446_744_073_709_551_616.0 {
                    // lo >= 2^64 > u64::MAX
                    true
                } else if lo < (i64::MIN as f64) {
                    false
                } else {
                    v < (lo.ceil() as i128)
                }
            }
        }
    }

    /// Exact `v > self` for any `i64`/`u64` promoted to `i128`.
    #[inline]
    pub(crate) fn int_is_above(self, v: i128) -> bool {
        match self {
            Self::Int(hi) => v > hi,
            Self::Float(hi) => {
                if hi.is_nan() {
                    false
                } else if !hi.is_finite() {
                    hi.is_sign_negative()
                } else if hi < (i64::MIN as f64) {
                    true
                } else if hi >= 18_446_744_073_709_551_616.0 {
                    false
                } else {
                    v > (hi.floor() as i128)
                }
            }
        }
    }
    /// Reinterpret a signed integer bound as unsigned at `effective_dtype`'s storage width
    /// for CF `_Unsigned = "true"` arrays (#1857).
    pub(crate) fn reinterpret_cf_unsigned(self, effective_dtype: cogzilla_raster::SampleType) -> Self {
        use cogzilla_raster::SampleType;
        match self {
            Self::Int(v) if v < 0 => match effective_dtype {
                SampleType::Uint8 => Self::Int(i128::from((v as i8) as u8)),
                SampleType::Uint16 => Self::Int(i128::from((v as i16) as u16)),
                SampleType::Uint32 => Self::Int(i128::from((v as i32) as u32)),
                SampleType::Uint64 => Self::Int(i128::from((v as i64) as u64)),
                _ => self,
            },
            Self::Float(f) if f < 0.0 => {
                Self::Float(crate::reinterpret_unsigned_f64(f, effective_dtype))
            }
            other => other,
        }
    }
}

pub(crate) fn exact_valid_min_max(
    meta: &ArrayMeta,
) -> (Option<ExactValidBound>, Option<ExactValidBound>) {
    let mut vmin = meta
        .attributes
        .get("valid_min")
        .and_then(ExactValidBound::from_json);
    let mut vmax = meta
        .attributes
        .get("valid_max")
        .and_then(ExactValidBound::from_json);
    if (vmin.is_none() || vmax.is_none())
        && let Some(range) = meta.attributes.get("valid_range").and_then(Value::as_array)
        && range.len() == 2
    {
        if vmin.is_none() {
            vmin = ExactValidBound::from_json(&range[0]);
        }
        if vmax.is_none() {
            vmax = ExactValidBound::from_json(&range[1]);
        }
    }
    if meta.cf_unsigned {
        vmin = vmin.map(|b| b.reinterpret_cf_unsigned(meta.dtype));
        vmax = vmax.map(|b| b.reinterpret_cf_unsigned(meta.dtype));
    }
    (vmin, vmax)
}

/// Extract `(valid_min, valid_max)` from CF attributes, carrying them out of `valid_range`
/// `[min, max]` when only the range form is present.
pub fn valid_min_max(meta: &ArrayMeta) -> (Option<f64>, Option<f64>) {
    let (vmin, vmax) = exact_valid_min_max(meta);
    (vmin.map(ExactValidBound::as_f64), vmax.map(ExactValidBound::as_f64))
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
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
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

    #[tokio::test]
    async fn arrange_dims_recognizes_aliases_transposed_and_unnamed_axes() {
        let mut store = MemoryStore::new();
        let root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "transposed": array_json(&[10, 20], &["longitude", "latitude"], serde_json::json!({})),
                    "upper": array_json(&[3, 12, 16], &["time", "LAT", "LON"], serde_json::json!({})),
                    "unnamed": {
                        "zarr_format": 3,
                        "node_type": "array",
                        "shape": [4, 8, 12],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 8, 12]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": "NaN",
                        "attributes": {}
                    },
                    "partial_named": array_json(&[4, 8, 12], &["y", "a", "b"], serde_json::json!({})),
                    "scalar0d": {
                        "zarr_format": 3,
                        "node_type": "array",
                        "shape": [],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": 0.0,
                        "attributes": {}
                    }
                }
            }
        });
        store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();

        // Transposed (longitude, latitude) -> y_axis = 1, x_axis = 0
        let tr = arrange_dims(g.array("transposed").unwrap()).unwrap();
        assert!(!tr.is_canonical());
        assert_eq!((tr.y_axis, tr.x_axis), (1, 0));
        assert_eq!(tr.y_name.as_deref(), Some("latitude"));
        assert_eq!(tr.x_name.as_deref(), Some("longitude"));
        assert!(tr.non_spatial.is_empty());
        assert_eq!(tr.extra_axis(), None);
        assert_eq!(tr.extra_name(), None);

        // Uppercase LAT/LON in canonical position
        let up = arrange_dims(g.array("upper").unwrap()).unwrap();
        assert!(up.is_canonical());
        assert_eq!((up.y_axis, up.x_axis), (1, 2));
        assert_eq!(up.extra_axis(), Some(0));
        assert_eq!(up.extra_name(), Some("time"));

        // Unnamed falls back to (rank - 2, rank - 1)
        let un = arrange_dims(g.array("unnamed").unwrap()).unwrap();
        assert!(un.is_canonical());
        assert_eq!((un.y_axis, un.x_axis), (1, 2));
        assert_eq!(un.extra_axis(), Some(0));
        assert_eq!(un.extra_name(), None);

        // Only y named (no x) falls back to (rank - 2, rank - 1)
        let pn = arrange_dims(g.array("partial_named").unwrap()).unwrap();
        assert!(pn.is_canonical());
        assert_eq!((pn.y_axis, pn.x_axis), (1, 2));

        // 0-D scalar refused with UnsupportedRank(0)
        assert!(matches!(
            arrange_dims(g.array("scalar0d").unwrap()),
            Err(ZarrError::UnsupportedRank(0))
        ));
    }

    #[tokio::test]
    async fn select_variable_handles_root_array_auto_select_and_multi_variable() {
        // 1. Bare root array
        let mut root_store = MemoryStore::new();
        root_store.insert(
            "zarr.json",
            serde_json::to_vec(&array_json(&[4, 6], &["y", "x"], serde_json::json!({}))).unwrap(),
        );
        let h_root = ZarrHierarchy::open(&root_store).await.unwrap();
        let sel = select_variable(&h_root, None, None).unwrap();
        assert_eq!(sel.name, "");
        assert_eq!(sel.store_prefix, "");
        assert_eq!(sel.meta.shape, vec![4, 6]);

        let sel_empty = select_variable(&h_root, Some("/"), Some("")).unwrap();
        assert_eq!(sel_empty.name, "");

        let err_named = select_variable(&h_root, None, Some("other")).unwrap_err();
        assert!(matches!(err_named, ZarrError::VariableNotFound { ref requested, .. } if requested == "other"));

        // 2. Single-variable auto-select and multi-variable select_variables in a subgroup
        let mut group_store = MemoryStore::new();
        let root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "solo": {"zarr_format": 3, "node_type": "group", "attributes": {}},
                    "solo/y": array_json(&[4], &["y"], serde_json::json!({})),
                    "solo/x": array_json(&[4], &["x"], serde_json::json!({})),
                    "solo/temp": array_json(&[4, 4], &["y", "x"], serde_json::json!({})),
                    "multi": {"zarr_format": 3, "node_type": "group", "attributes": {}},
                    "multi/r": array_json(&[4, 4], &["y", "x"], serde_json::json!({})),
                    "multi/g": array_json(&[4, 4], &["y", "x"], serde_json::json!({})),
                }
            }
        });
        group_store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        let h = ZarrHierarchy::open(&group_store).await.unwrap();

        let auto = select_variable(&h, Some("solo"), None).unwrap();
        assert_eq!(auto.name, "temp");
        assert_eq!(auto.store_prefix, "solo/temp");

        // Whitespace-trimmed variable name
        let trimmed = select_variable(&h, Some("/solo/"), Some("  temp  ")).unwrap();
        assert_eq!(trimmed.name, "temp");

        // select_variables preserves requested order and rejects empty or unknown
        let multi = select_variables(&h, Some("multi"), &["g".into(), "r".into()]).unwrap();
        assert_eq!(multi.len(), 2);
        assert_eq!(multi[0].name, "g");
        assert_eq!(multi[0].store_prefix, "multi/g");
        assert_eq!(multi[1].name, "r");

        assert!(matches!(
            select_variables(&h, Some("multi"), &[]),
            Err(ZarrError::AmbiguousVariable { .. })
        ));
        assert!(matches!(
            select_variables(&h, Some("multi"), &["r".into(), "missing".into()]),
            Err(ZarrError::VariableNotFound { ref requested, .. }) if requested == "missing"
        ));
    }

    #[tokio::test]
    async fn valid_min_max_precedence_and_partial_fallback() {
        let mut store = MemoryStore::new();
        let root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "explicit": array_json(&[4, 4], &["y", "x"], serde_json::json!({
                        "valid_min": -10.0,
                        "valid_max": 50.0,
                        "valid_range": [0.0, 100.0]
                    })),
                    "min_plus_range": array_json(&[4, 4], &["y", "x"], serde_json::json!({
                        "valid_min": 5.0,
                        "valid_range": [0.0, 99.0]
                    })),
                    "max_plus_range": array_json(&[4, 4], &["y", "x"], serde_json::json!({
                        "valid_max": 42.0,
                        "valid_range": [-5.0, 99.0]
                    })),
                    "bad_range": array_json(&[4, 4], &["y", "x"], serde_json::json!({
                        "valid_range": [1.0, 2.0, 3.0]
                    })),
                    "none": array_json(&[4, 4], &["y", "x"], serde_json::json!({})),
                }
            }
        });
        store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();

        assert_eq!(valid_min_max(g.array("explicit").unwrap()), (Some(-10.0), Some(50.0)));
        assert_eq!(valid_min_max(g.array("min_plus_range").unwrap()), (Some(5.0), Some(99.0)));
        assert_eq!(valid_min_max(g.array("max_plus_range").unwrap()), (Some(-5.0), Some(42.0)));
        assert_eq!(valid_min_max(g.array("bad_range").unwrap()), (None, None));
        assert_eq!(valid_min_max(g.array("none").unwrap()), (None, None));
    }
}
