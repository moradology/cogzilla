//! GeoZarr and OME-Zarr `multiscales` convention reader (#375).
//!
//! Kept in one isolated module so convention field names (`multiscales`, `datasets`, `layout`,
//! `path`, `asset`) do not leak into the rest of the reader as the GeoZarr proposal settles.

use serde_json::Value;

use crate::{ArrayMeta, GroupView, ZarrError, ZarrHierarchy};

/// Declared OME-NGFF `coordinateTransformations` (`scale` and/or `translation`) for a multiscale
/// level, in array axis order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MultiscaleTransform {
    /// Per-axis scale factors from `{"type": "scale", "scale": [...]}`.
    pub scale: Option<Vec<f64>>,
    /// Per-axis translations from `{"type": "translation", "translation": [...]}`.
    pub translation: Option<Vec<f64>>,
}

/// One overview level inside a multiscale pyramid.
#[derive(Debug, Clone)]
pub struct MultiscaleLevel {
    /// Group path of this level relative to the hierarchy root (e.g. `"0"`, `"1"` for GeoZarr
    /// subgroup layouts, or the parent group path `""` / `"img"` for direct OME-NGFF arrays).
    pub group_path: String,
    /// Variable name inside `group_path` (e.g. `"elevation"` for subgroup layouts, or `"0"` /
    /// `"1"` for direct OME-NGFF arrays).
    pub variable: String,
    /// Full store prefix for chunk keys (e.g. `"0/elevation"` or `"0"`).
    pub store_prefix: String,
    pub width: u32,
    pub height: u32,
    /// Relative downsampling factor compared to level 0 (`1.0` for finest level, `2.0` for 2x coarser).
    pub downsample_factor: f64,
    /// Optional declared `coordinateTransformations` (`scale` / `translation`) from the dataset entry.
    pub transform: Option<MultiscaleTransform>,
}

/// Ordered multiscale pyramid (finest level first, coarsest level last).
#[derive(Debug, Clone)]
pub struct MultiscalePyramid {
    pub levels: Vec<MultiscaleLevel>,
}

struct DatasetEntry {
    path: String,
    transform: Option<MultiscaleTransform>,
}

struct RawLevel {
    group_path: String,
    variable: String,
    store_prefix: String,
    width: u32,
    height: u32,
    x_axis: usize,
    y_axis: usize,
    transform: Option<MultiscaleTransform>,
    is_direct_array: bool,
}

impl MultiscalePyramid {
    /// Inspect `group`'s multiscale metadata:
    /// - OME-NGFF 0.4 (`attributes.multiscales` array with `datasets[].path`, direct level arrays
    ///   or subgroup layouts)
    /// - OME-NGFF 0.5 (`attributes.ome.multiscales` array with `datasets[].path`, direct level
    ///   arrays or subgroup layouts)
    /// - GeoZarr Proposal (`attributes.multiscales` object with `layout[].asset` / `datasets[].path`)
    ///
    /// Returns `Ok(None)` if the group does not declare `multiscales` or has `< 2` usable levels.
    pub fn discover(
        hierarchy: &ZarrHierarchy,
        group: &GroupView<'_>,
        requested_variable: Option<&str>,
    ) -> Result<Option<Self>, ZarrError> {
        let Some(ms_val) = find_multiscales_attr(group) else {
            return Ok(None);
        };
        let (entries, group_transform) = extract_dataset_entries(ms_val);
        if entries.len() < 2 {
            return Ok(None);
        }

        let mut raw_levels: Vec<RawLevel> = Vec::new();
        for entry in entries {
            let full_path = group.child_prefix(&entry.path);
            if let Ok(level_group) = hierarchy.group(Some(&full_path)) {
                let var_name = match requested_variable {
                    Some(v) if level_group.array(v).is_some() => v.to_string(),
                    _ => {
                        let vars = level_group.data_variables();
                        if vars.len() == 1 {
                            vars[0].clone()
                        } else {
                            continue;
                        }
                    }
                };
                let Some(meta) = level_group.array(&var_name) else {
                    continue;
                };
                if let Some((w, h, x_axis, y_axis)) = spatial_dims(meta) {
                    let prefix = level_group.child_prefix(&var_name);
                    let transform = compose_transforms(
                        entry.transform.as_ref(),
                        group_transform.as_ref(),
                        meta.shape.len(),
                    );
                    raw_levels.push(RawLevel {
                        group_path: full_path,
                        variable: var_name,
                        store_prefix: prefix,
                        width: w,
                        height: h,
                        x_axis,
                        y_axis,
                        transform,
                        is_direct_array: false,
                    });
                }
            } else if let Some(meta) = hierarchy.array(&full_path)
                && let Some((w, h, x_axis, y_axis)) = spatial_dims(meta)
            {
                let (parent_group, var_name) = match full_path.rsplit_once('/') {
                    Some((parent, name)) => (parent.to_string(), name.to_string()),
                    None => (String::new(), full_path.clone()),
                };
                let transform = compose_transforms(
                    entry.transform.as_ref(),
                    group_transform.as_ref(),
                    meta.shape.len(),
                );
                raw_levels.push(RawLevel {
                    group_path: parent_group,
                    variable: var_name,
                    store_prefix: full_path,
                    width: w,
                    height: h,
                    x_axis,
                    y_axis,
                    transform,
                    is_direct_array: true,
                });
            }
        }

        if raw_levels.len() < 2 {
            return Ok(None);
        }

        if let Some(req) = requested_variable
            && raw_levels.iter().all(|l| l.is_direct_array)
            && !raw_levels
                .iter()
                .any(|l| l.variable == req || l.store_prefix == req)
        {
            return Ok(None);
        }

        // Sort finest (largest pixel count) first.
        raw_levels.sort_by(|a, b| {
            let area_a = (a.width as u64) * (a.height as u64);
            let area_b = (b.width as u64) * (b.height as u64);
            area_b.cmp(&area_a)
        });

        let base_w = raw_levels[0].width.max(1) as f64;
        let base_h = raw_levels[0].height.max(1) as f64;
        let base_scale = raw_levels[0]
            .transform
            .as_ref()
            .and_then(|t| t.scale.clone());
        let base_x_axis = raw_levels[0].x_axis;
        let base_y_axis = raw_levels[0].y_axis;

        let levels = raw_levels
            .into_iter()
            .map(|lvl| {
                let downsample_factor = scale_downsample_factor(
                    base_scale.as_deref(),
                    base_x_axis,
                    base_y_axis,
                    lvl.transform.as_ref().and_then(|t| t.scale.as_deref()),
                    lvl.x_axis,
                    lvl.y_axis,
                )
                .unwrap_or_else(|| {
                    let fx = base_w / (lvl.width.max(1) as f64);
                    let fy = base_h / (lvl.height.max(1) as f64);
                    fx.max(fy)
                });
                MultiscaleLevel {
                    group_path: lvl.group_path,
                    variable: lvl.variable,
                    store_prefix: lvl.store_prefix,
                    width: lvl.width,
                    height: lvl.height,
                    downsample_factor,
                    transform: lvl.transform,
                }
            })
            .collect();

        Ok(Some(Self { levels }))
    }

    /// Select the coarsest overview level whose ground resolution is still at least as fine as
    /// `required_downsample` (with a 5% tolerance matching COG ground-resolution overview selection).
    ///
    /// `required_downsample = requested_ground_m_per_px / base_ground_m_per_px`:
    /// - `<= 1.0` (zoomed in at or beyond native resolution) -> level 0 (finest).
    /// - `>= 2.0` -> picks the 2x coarser overview level if available.
    pub fn select_for_downsample(&self, required_downsample: f64) -> &MultiscaleLevel {
        if !required_downsample.is_finite() || required_downsample <= 1.0 {
            return &self.levels[0];
        }
        let mut chosen = &self.levels[0];
        for lvl in &self.levels {
            if lvl.downsample_factor <= required_downsample * 1.05 {
                chosen = lvl;
            }
        }
        chosen
    }

    /// Maximum downsampling factor across the pyramid (analogous to COG `ov_factor`).
    pub fn max_downsample_factor(&self) -> f64 {
        self.levels
            .last()
            .map(|l| l.downsample_factor)
            .unwrap_or(1.0)
    }
}

fn find_multiscales_attr<'a>(group: &GroupView<'a>) -> Option<&'a Value> {
    group.attributes().get("multiscales").or_else(|| {
        group
            .attributes()
            .get("ome")
            .and_then(Value::as_object)
            .and_then(|ome| ome.get("multiscales"))
    })
}

fn spatial_dims(meta: &ArrayMeta) -> Option<(u32, u32, usize, usize)> {
    let dims = crate::arrange_dims(meta).ok()?;
    Some((
        meta.shape[dims.x_axis] as u32,
        meta.shape[dims.y_axis] as u32,
        dims.x_axis,
        dims.y_axis,
    ))
}

fn scale_downsample_factor(
    base_scale: Option<&[f64]>,
    base_x_axis: usize,
    base_y_axis: usize,
    lvl_scale: Option<&[f64]>,
    lvl_x_axis: usize,
    lvl_y_axis: usize,
) -> Option<f64> {
    let base = base_scale?;
    let lvl = lvl_scale?;
    let bx = *base.get(base_x_axis)?;
    let by = *base.get(base_y_axis)?;
    let lx = *lvl.get(lvl_x_axis)?;
    let ly = *lvl.get(lvl_y_axis)?;
    if !(bx.is_finite()
        && by.is_finite()
        && lx.is_finite()
        && ly.is_finite()
        && bx > 0.0
        && by > 0.0
        && lx > 0.0
        && ly > 0.0)
    {
        return None;
    }
    let fx = lx / bx;
    let fy = ly / by;
    let factor = fx.max(fy);
    factor.is_finite().then_some(factor)
}

fn validate_transform(t: Option<&MultiscaleTransform>, rank: usize) -> Option<MultiscaleTransform> {
    let t = t?;
    let scale = t
        .scale
        .as_ref()
        .filter(|v| v.len() == rank && v.iter().all(|s| s.is_finite() && *s > 0.0))
        .cloned();
    let translation = t
        .translation
        .as_ref()
        .filter(|v| v.len() == rank && v.iter().all(|s| s.is_finite()))
        .cloned();
    if scale.is_none() && translation.is_none() {
        None
    } else {
        Some(MultiscaleTransform { scale, translation })
    }
}

/// Compose dataset-level transform `d` followed by multiscale-level transform `m` (`m ∘ d`),
/// validating rank and strictly positive finite scales against `rank`.
fn compose_transforms(
    dataset: Option<&MultiscaleTransform>,
    multiscale: Option<&MultiscaleTransform>,
    rank: usize,
) -> Option<MultiscaleTransform> {
    let d = validate_transform(dataset, rank);
    let m = validate_transform(multiscale, rank);
    match (d, m) {
        (None, None) => None,
        (Some(d), None) => Some(d),
        (None, Some(m)) => Some(m),
        (Some(d), Some(m)) => {
            let scale = match (d.scale, m.scale.as_ref()) {
                (Some(ds), Some(ms)) => Some(ds.iter().zip(ms).map(|(a, b)| a * b).collect()),
                (Some(ds), None) => Some(ds),
                (None, Some(ms)) => Some(ms.clone()),
                (None, None) => None,
            };
            let scaled_dt = match (d.translation, m.scale.as_ref()) {
                (Some(dt), Some(ms)) => Some(dt.iter().zip(ms).map(|(a, b)| a * b).collect()),
                (Some(dt), None) => Some(dt),
                (None, _) => None,
            };
            let translation = match (scaled_dt, m.translation) {
                (Some(dt), Some(mt)) => Some(dt.iter().zip(mt).map(|(a, b)| a + b).collect()),
                (Some(dt), None) => Some(dt),
                (None, Some(mt)) => Some(mt),
                (None, None) => None,
            };
            validate_transform(Some(&MultiscaleTransform { scale, translation }), rank)
        }
    }
}

fn extract_dataset_entries(ms_val: &Value) -> (Vec<DatasetEntry>, Option<MultiscaleTransform>) {
    // OME-Zarr / NGFF: multiscales is an array of objects, each with `datasets: [{path: ...}]`
    if let Some(arr) = ms_val.as_array()
        && let Some(first) = arr.first()
    {
        let group_transform =
            parse_coordinate_transformations(first.get("coordinateTransformations"));
        return (extract_entries_from_obj(first), group_transform);
    }
    // GeoZarr Proposal: multiscales is an object with `layout: [{asset: ...}]` or `datasets`
    let group_transform = parse_coordinate_transformations(ms_val.get("coordinateTransformations"));
    (extract_entries_from_obj(ms_val), group_transform)
}

fn extract_entries_from_obj(obj: &Value) -> Vec<DatasetEntry> {
    if let Some(datasets) = obj.get("datasets").and_then(Value::as_array) {
        return datasets
            .iter()
            .filter_map(|d| {
                let path = d
                    .get("path")
                    .or_else(|| d.get("asset"))
                    .and_then(Value::as_str)?
                    .trim_matches('/')
                    .to_string();
                if path.is_empty() {
                    return None;
                }
                let transform = parse_coordinate_transformations(d.get("coordinateTransformations"));
                Some(DatasetEntry { path, transform })
            })
            .collect();
    }
    if let Some(layout) = obj.get("layout").and_then(Value::as_array) {
        return layout
            .iter()
            .filter_map(|d| {
                let path = d
                    .get("asset")
                    .or_else(|| d.get("path"))
                    .and_then(Value::as_str)?
                    .trim_matches('/')
                    .to_string();
                if path.is_empty() {
                    return None;
                }
                let transform = parse_coordinate_transformations(d.get("coordinateTransformations"));
                Some(DatasetEntry { path, transform })
            })
            .collect();
    }
    Vec::new()
}

fn parse_coordinate_transformations(val: Option<&Value>) -> Option<MultiscaleTransform> {
    let arr = val?.as_array()?;
    let mut scale: Option<Vec<f64>> = None;
    let mut translation: Option<Vec<f64>> = None;

    for item in arr {
        let Some(kind) = item.get("type").and_then(Value::as_str) else {
            continue;
        };
        match kind {
            "scale" => {
                if let Some(nums) = parse_f64_vec(item.get("scale")) {
                    scale = Some(nums);
                }
            }
            "translation" => {
                if let Some(nums) = parse_f64_vec(item.get("translation")) {
                    translation = Some(nums);
                }
            }
            _ => {}
        }
    }

    if scale.is_none() && translation.is_none() {
        None
    } else {
        Some(MultiscaleTransform { scale, translation })
    }
}

fn parse_f64_vec(val: Option<&Value>) -> Option<Vec<f64>> {
    let arr = val?.as_array()?;
    let nums: Option<Vec<f64>> = arr
        .iter()
        .map(|v| v.as_f64().filter(|f| f.is_finite()))
        .collect();
    let nums = nums?;
    (!nums.is_empty()).then_some(nums)
}

#[cfg(test)]
fn extract_dataset_paths(ms_val: &Value) -> Vec<String> {
    extract_dataset_entries(ms_val)
        .0
        .into_iter()
        .map(|e| e.path)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryStore;

    #[tokio::test]
    async fn discovers_geozarr_layout_and_selects_by_ground_resolution() {
        let mut store = MemoryStore::new();
        let root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {
                "multiscales": {
                    "layout": [
                        {"asset": "0"},
                        {"asset": "1"},
                        {"asset": "2"}
                    ]
                }
            },
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "0": {"zarr_format": 3, "node_type": "group", "attributes": {}},
                    "0/band": {
                        "zarr_format": 3, "node_type": "array", "shape": [512, 512],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [256, 256]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN"
                    },
                    "1": {"zarr_format": 3, "node_type": "group", "attributes": {}},
                    "1/band": {
                        "zarr_format": 3, "node_type": "array", "shape": [256, 256],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [256, 256]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN"
                    },
                    "2": {"zarr_format": 3, "node_type": "group", "attributes": {}},
                    "2/band": {
                        "zarr_format": 3, "node_type": "array", "shape": [128, 128],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [128, 128]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN"
                    }
                }
            }
        });
        store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();
        let pyr = MultiscalePyramid::discover(&h, &g, None).unwrap().unwrap();
        assert_eq!(pyr.levels.len(), 3);
        assert_eq!(pyr.select_for_downsample(0.5).group_path, "0");
        assert_eq!(pyr.select_for_downsample(1.0).group_path, "0");
        assert_eq!(pyr.select_for_downsample(2.0).group_path, "1");
        assert_eq!(pyr.select_for_downsample(4.5).group_path, "2");
        assert_eq!(pyr.max_downsample_factor(), 4.0);
    }

    #[test]
    fn extract_dataset_paths_supports_ome_ngff_and_geozarr_forms() {
        // OME-Zarr / NGFF array of objects with datasets[].path
        let ome = serde_json::json!([
            {
                "name": "image",
                "datasets": [
                    {"path": "/0/"},
                    {"path": "1"},
                    {"path": ""},
                    {"path": "/"},
                    {"asset": "2"}
                ]
            }
        ]);
        assert_eq!(extract_dataset_paths(&ome), vec!["0", "1", "2"]);

        // GeoZarr object with layout[].asset and fallback layout[].path
        let geozarr = serde_json::json!({
            "layout": [
                {"asset": "level_0"},
                {"path": "/level_1/"},
                {"other": "ignored"}
            ]
        });
        assert_eq!(
            extract_dataset_paths(&geozarr),
            vec!["level_0", "level_1"]
        );

        // GeoZarr object with datasets directly
        let obj_ds = serde_json::json!({
            "datasets": [{"path": "a"}, {"path": "b"}]
        });
        assert_eq!(extract_dataset_paths(&obj_ds), vec!["a", "b"]);

        // Empty / invalid inputs
        assert!(extract_dataset_paths(&serde_json::json!([])).is_empty());
        assert!(extract_dataset_paths(&serde_json::json!({})).is_empty());
        assert!(extract_dataset_paths(&serde_json::json!("invalid")).is_empty());
    }

    #[tokio::test]
    async fn discovers_ome_zarr_sorts_finest_first_and_honors_requested_variable() {
        let mut store = MemoryStore::new();
        let make_arr = |h: u64, w: u64| {
            serde_json::json!({
                "zarr_format": 3, "node_type": "array", "shape": [h, w],
                "data_type": "float32",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [h, w]}},
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN"
            })
        };
        // Intentionally list coarsest level first, and include a missing level + multi-variable groups
        let root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "pyr": {
                        "zarr_format": 3,
                        "node_type": "group",
                        "attributes": {
                            "multiscales": [{
                                "datasets": [
                                    {"path": "coarse"},
                                    {"path": "missing_level"},
                                    {"path": "fine"}
                                ]
                            }]
                        }
                    },
                    "pyr/coarse": {"zarr_format": 3, "node_type": "group", "attributes": {}},
                    "pyr/coarse/red": make_arr(100, 50),
                    "pyr/coarse/nir": make_arr(100, 50),
                    "pyr/fine": {"zarr_format": 3, "node_type": "group", "attributes": {}},
                    "pyr/fine/red": make_arr(200, 200),
                    "pyr/fine/nir": make_arr(200, 200),
                }
            }
        });
        store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(Some("pyr")).unwrap();

        // Without requested_variable, multi-variable levels are ambiguous -> None
        assert!(MultiscalePyramid::discover(&h, &g, None).unwrap().is_none());

        // With requested_variable, discovers both levels, sorts finest first, uses max(fx, fy)
        let pyr = MultiscalePyramid::discover(&h, &g, Some("nir"))
            .unwrap()
            .unwrap();
        assert_eq!(pyr.levels.len(), 2);
        assert_eq!(pyr.levels[0].group_path, "pyr/fine");
        assert_eq!(pyr.levels[0].variable, "nir");
        assert_eq!(pyr.levels[0].store_prefix, "pyr/fine/nir");
        assert_eq!((pyr.levels[0].width, pyr.levels[0].height), (200, 200));
        assert_eq!(pyr.levels[0].downsample_factor, 1.0);

        assert_eq!(pyr.levels[1].group_path, "pyr/coarse");
        assert_eq!(pyr.levels[1].store_prefix, "pyr/coarse/nir");
        assert_eq!((pyr.levels[1].width, pyr.levels[1].height), (50, 100));
        // fx = 200/50 = 4.0, fy = 200/100 = 2.0 -> max = 4.0
        assert_eq!(pyr.levels[1].downsample_factor, 4.0);
        assert_eq!(pyr.max_downsample_factor(), 4.0);
    }

    #[tokio::test]
    async fn discover_returns_none_when_no_multiscales_or_fewer_than_two_levels() {
        let mut store = MemoryStore::new();
        let root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "plain": {"zarr_format": 3, "node_type": "group", "attributes": {}},
                    "single": {
                        "zarr_format": 3,
                        "node_type": "group",
                        "attributes": {
                            "multiscales": {"layout": [{"asset": "0"}]}
                        }
                    },
                    "single/0": {"zarr_format": 3, "node_type": "group", "attributes": {}},
                    "single/0/b": {
                        "zarr_format": 3, "node_type": "array", "shape": [64, 64],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [64, 64]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN"
                    }
                }
            }
        });
        store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        let h = ZarrHierarchy::open(&store).await.unwrap();

        assert!(
            MultiscalePyramid::discover(&h, &h.group(Some("plain")).unwrap(), None)
                .unwrap()
                .is_none()
        );
        assert!(
            MultiscalePyramid::discover(&h, &h.group(Some("single")).unwrap(), None)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn select_for_downsample_handles_tolerance_and_non_finite_inputs() {
        let mk = |path: &str, f: f64| MultiscaleLevel {
            group_path: path.into(),
            variable: "b".into(),
            store_prefix: format!("{path}/b"),
            width: (512.0 / f) as u32,
            height: (512.0 / f) as u32,
            downsample_factor: f,
            transform: None,
        };
        let pyr = MultiscalePyramid {
            levels: vec![mk("0", 1.0), mk("1", 2.0), mk("2", 4.0)],
        };

        // Non-finite or <= 1.0 always picks finest level 0
        for req in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -2.0, 0.0, 1.0] {
            assert_eq!(pyr.select_for_downsample(req).group_path, "0", "req={req}");
        }

        // 5% tolerance around 2.0: 1.90 * 1.05 = 1.995 < 2.0 -> "0"; 1.91 * 1.05 = 2.0055 >= 2.0 -> "1"
        assert_eq!(pyr.select_for_downsample(1.90).group_path, "0");
        assert_eq!(pyr.select_for_downsample(1.91).group_path, "1");
        assert_eq!(pyr.select_for_downsample(3.80).group_path, "1");
        assert_eq!(pyr.select_for_downsample(3.81).group_path, "2");
        assert_eq!(pyr.select_for_downsample(100.0).group_path, "2");

        let empty = MultiscalePyramid { levels: Vec::new() };
        assert_eq!(empty.max_downsample_factor(), 1.0);
    }

    #[tokio::test]
    async fn discovers_ome_ngff_04_v2_direct_arrays_and_transforms() {
        // Exact reproducer from #1881: OME-NGFF 0.4 / Zarr v2 with direct 0 (4x4) and 1 (2x2) arrays.
        let mut store = MemoryStore::new();
        store.insert(".zgroup", br#"{"zarr_format": 2}"#.to_vec());
        let root_attrs = serde_json::json!({
            "multiscales": [{
                "version": "0.4",
                "axes": [
                    {"name": "y", "type": "space"},
                    {"name": "x", "type": "space"}
                ],
                "datasets": [
                    {
                        "path": "0",
                        "coordinateTransformations": [
                            {"type": "scale", "scale": [1, 1]}
                        ]
                    },
                    {
                        "path": "1",
                        "coordinateTransformations": [
                            {"type": "scale", "scale": [2, 2]},
                            {"type": "translation", "translation": [0.5, 0.5]}
                        ]
                    }
                ]
            }]
        });
        store.insert(".zattrs", serde_json::to_vec(&root_attrs).unwrap());

        let v2_arr = |h: u64, w: u64| {
            serde_json::json!({
                "zarr_format": 2,
                "shape": [h, w],
                "chunks": [h, w],
                "dtype": "<u2",
                "compressor": null,
                "fill_value": 0,
                "order": "C",
                "filters": null
            })
        };
        let dim_attrs = br#"{"_ARRAY_DIMENSIONS": ["y", "x"]}"#.to_vec();
        store.insert("0/.zarray", serde_json::to_vec(&v2_arr(4, 4)).unwrap());
        store.insert("0/.zattrs", dim_attrs.clone());
        store.insert("1/.zarray", serde_json::to_vec(&v2_arr(2, 2)).unwrap());
        store.insert("1/.zattrs", dim_attrs);

        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();
        assert_eq!(g.data_variables(), vec!["0", "1"]);

        let pyr = MultiscalePyramid::discover(&h, &g, None)
            .unwrap()
            .expect("OME-NGFF 0.4 direct arrays must be discovered");
        assert_eq!(pyr.levels.len(), 2);

        assert_eq!(pyr.levels[0].group_path, "");
        assert_eq!(pyr.levels[0].variable, "0");
        assert_eq!(pyr.levels[0].store_prefix, "0");
        assert_eq!((pyr.levels[0].width, pyr.levels[0].height), (4, 4));
        assert_eq!(pyr.levels[0].downsample_factor, 1.0);
        assert_eq!(
            pyr.levels[0].transform,
            Some(MultiscaleTransform {
                scale: Some(vec![1.0, 1.0]),
                translation: None,
            })
        );

        assert_eq!(pyr.levels[1].group_path, "");
        assert_eq!(pyr.levels[1].variable, "1");
        assert_eq!(pyr.levels[1].store_prefix, "1");
        assert_eq!((pyr.levels[1].width, pyr.levels[1].height), (2, 2));
        assert_eq!(pyr.levels[1].downsample_factor, 2.0);
        assert_eq!(
            pyr.levels[1].transform,
            Some(MultiscaleTransform {
                scale: Some(vec![2.0, 2.0]),
                translation: Some(vec![0.5, 0.5]),
            })
        );

        assert_eq!(pyr.select_for_downsample(1.0).store_prefix, "0");
        assert_eq!(pyr.select_for_downsample(2.0).store_prefix, "1");
        assert_eq!(pyr.max_downsample_factor(), 2.0);

        // Requesting one of the pyramid's arrays succeeds; requesting an unrelated variable returns None.
        assert!(MultiscalePyramid::discover(&h, &g, Some("0")).unwrap().is_some());
        assert!(MultiscalePyramid::discover(&h, &g, Some("other")).unwrap().is_none());
    }

    #[tokio::test]
    async fn discovers_ome_ngff_05_v3_direct_arrays_and_transforms() {
        // Exact reproducer from #1881: OME-NGFF 0.5 / Zarr v3 with `attributes.ome.multiscales`
        // and direct 0 (4x4) and 1 (2x2) arrays.
        let mut store = MemoryStore::new();
        let root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {
                "ome": {
                    "version": "0.5",
                    "multiscales": [{
                        "axes": [
                            {"name": "y", "type": "space"},
                            {"name": "x", "type": "space"}
                        ],
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [1, 1]}
                                ]
                            },
                            {
                                "path": "1",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [2, 2]}
                                ]
                            }
                        ]
                    }]
                }
            }
        });
        let v3_arr = |h: u64, w: u64| {
            serde_json::json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [h, w],
                "data_type": "uint16",
                "dimension_names": ["y", "x"],
                "chunk_grid": {
                    "name": "regular",
                    "configuration": {"chunk_shape": [h, w]}
                },
                "chunk_key_encoding": {
                    "name": "default",
                    "configuration": {"separator": "/"}
                },
                "codecs": [
                    {"name": "bytes", "configuration": {"endian": "little"}}
                ],
                "fill_value": 0
            })
        };
        store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        store.insert("0/zarr.json", serde_json::to_vec(&v3_arr(4, 4)).unwrap());
        store.insert("1/zarr.json", serde_json::to_vec(&v3_arr(2, 2)).unwrap());

        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();
        assert_eq!(g.data_variables(), vec!["0", "1"]);

        let pyr = MultiscalePyramid::discover(&h, &g, None)
            .unwrap()
            .expect("OME-NGFF 0.5 direct arrays must be discovered");
        assert_eq!(pyr.levels.len(), 2);

        assert_eq!(pyr.levels[0].group_path, "");
        assert_eq!(pyr.levels[0].variable, "0");
        assert_eq!(pyr.levels[0].store_prefix, "0");
        assert_eq!((pyr.levels[0].width, pyr.levels[0].height), (4, 4));
        assert_eq!(pyr.levels[0].downsample_factor, 1.0);
        assert_eq!(
            pyr.levels[0].transform,
            Some(MultiscaleTransform {
                scale: Some(vec![1.0, 1.0]),
                translation: None,
            })
        );

        assert_eq!(pyr.levels[1].group_path, "");
        assert_eq!(pyr.levels[1].variable, "1");
        assert_eq!(pyr.levels[1].store_prefix, "1");
        assert_eq!((pyr.levels[1].width, pyr.levels[1].height), (2, 2));
        assert_eq!(pyr.levels[1].downsample_factor, 2.0);
        assert_eq!(
            pyr.levels[1].transform,
            Some(MultiscaleTransform {
                scale: Some(vec![2.0, 2.0]),
                translation: None,
            })
        );

        assert_eq!(pyr.select_for_downsample(1.0).store_prefix, "0");
        assert_eq!(pyr.select_for_downsample(2.0).store_prefix, "1");
        assert_eq!(pyr.max_downsample_factor(), 2.0);
    }

    #[tokio::test]
    async fn rejects_wrong_rank_and_negative_scales_and_composes_multiscale_transforms() {
        let v3_arr = |h: u64, w: u64| {
            serde_json::json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [h, w],
                "data_type": "uint16",
                "dimension_names": ["y", "x"],
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [h, w]}},
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "fill_value": 0
            })
        };

        // 1. Wrong-rank ([8, 8, 99] on 2D) and negative ([-8, -8]) scales must be ignored so
        //    downsample_factor falls back cleanly to shape ratio (4/2 = 2.0, 4/1 = 4.0).
        let mut store = MemoryStore::new();
        let root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {
                "ome": {
                    "version": "0.5",
                    "multiscales": [{
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [{"type": "scale", "scale": [1, 1]}]
                            },
                            {
                                "path": "1",
                                "coordinateTransformations": [{"type": "scale", "scale": [8, 8, 99]}]
                            },
                            {
                                "path": "2",
                                "coordinateTransformations": [{"type": "scale", "scale": [-8, -8]}]
                            }
                        ]
                    }]
                }
            }
        });
        store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        store.insert("0/zarr.json", serde_json::to_vec(&v3_arr(4, 4)).unwrap());
        store.insert("1/zarr.json", serde_json::to_vec(&v3_arr(2, 2)).unwrap());
        store.insert("2/zarr.json", serde_json::to_vec(&v3_arr(1, 1)).unwrap());

        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();
        let pyr = MultiscalePyramid::discover(&h, &g, None).unwrap().unwrap();
        assert_eq!(pyr.levels.len(), 3);
        assert_eq!(pyr.levels[1].store_prefix, "1");
        assert!(pyr.levels[1].transform.is_none());
        assert_eq!(pyr.levels[1].downsample_factor, 2.0);
        assert_eq!(pyr.levels[2].store_prefix, "2");
        assert!(pyr.levels[2].transform.is_none());
        assert_eq!(pyr.levels[2].downsample_factor, 4.0);

        // 2. Top-level multiscale coordinateTransformations compose after dataset transforms.
        let mut comp_store = MemoryStore::new();
        let comp_root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {
                "ome": {
                    "version": "0.5",
                    "multiscales": [{
                        "coordinateTransformations": [
                            {"type": "scale", "scale": [10, 10]},
                            {"type": "translation", "translation": [5, 5]}
                        ],
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [{"type": "scale", "scale": [1, 1]}]
                            },
                            {
                                "path": "1",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [2, 2]},
                                    {"type": "translation", "translation": [1, 1]}
                                ]
                            }
                        ]
                    }]
                }
            }
        });
        comp_store.insert("zarr.json", serde_json::to_vec(&comp_root).unwrap());
        comp_store.insert("0/zarr.json", serde_json::to_vec(&v3_arr(4, 4)).unwrap());
        comp_store.insert("1/zarr.json", serde_json::to_vec(&v3_arr(2, 2)).unwrap());

        let ch = ZarrHierarchy::open(&comp_store).await.unwrap();
        let cg = ch.group(None).unwrap();
        let cpyr = MultiscalePyramid::discover(&ch, &cg, None).unwrap().unwrap();
        assert_eq!(
            cpyr.levels[0].transform,
            Some(MultiscaleTransform {
                scale: Some(vec![10.0, 10.0]),
                translation: Some(vec![5.0, 5.0]),
            })
        );
        assert_eq!(
            cpyr.levels[1].transform,
            Some(MultiscaleTransform {
                scale: Some(vec![20.0, 20.0]),
                translation: Some(vec![15.0, 15.0]),
            })
        );
        assert_eq!(cpyr.levels[1].downsample_factor, 2.0);
    }
}
