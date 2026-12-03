//! GeoZarr and OME-Zarr `multiscales` convention reader (#375).
//!
//! Kept in one isolated module so convention field names (`multiscales`, `datasets`, `layout`,
//! `path`, `asset`) do not leak into the rest of the reader as the GeoZarr proposal settles.

use serde_json::Value;

use crate::{ArrayMeta, GroupView, ZarrError, ZarrHierarchy};

/// One overview level inside a multiscale pyramid.
#[derive(Debug, Clone)]
pub struct MultiscaleLevel {
    /// Group path of this level relative to the hierarchy root (e.g. `"0"`, `"1"`).
    pub group_path: String,
    /// Variable name inside `group_path` (e.g. `"elevation"`).
    pub variable: String,
    /// Full store prefix for chunk keys (e.g. `"0/elevation"`).
    pub store_prefix: String,
    pub width: u32,
    pub height: u32,
    /// Relative downsampling factor compared to level 0 (`1.0` for finest level, `2.0` for 2x coarser).
    pub downsample_factor: f64,
}

/// Ordered multiscale pyramid (finest level first, coarsest level last).
#[derive(Debug, Clone)]
pub struct MultiscalePyramid {
    pub levels: Vec<MultiscaleLevel>,
}

impl MultiscalePyramid {
    /// Inspect `group`'s `multiscales` attribute (supporting both OME-Zarr/NGFF `datasets[].path`
    /// and GeoZarr Proposal `layout[].asset` / `datasets[].path`).
    ///
    /// Returns `Ok(None)` if the group does not declare `multiscales` or has `< 2` usable levels.
    pub fn discover(
        hierarchy: &ZarrHierarchy,
        group: &GroupView<'_>,
        requested_variable: Option<&str>,
    ) -> Result<Option<Self>, ZarrError> {
        let Some(ms_val) = group.attributes().get("multiscales") else {
            return Ok(None);
        };
        let paths = extract_dataset_paths(ms_val);
        if paths.len() < 2 {
            return Ok(None);
        }

        let mut raw_levels: Vec<(String, String, String, u32, u32)> = Vec::new();
        for rel_path in paths {
            let full_group = group.child_prefix(&rel_path);
            let Ok(level_group) = hierarchy.group(Some(&full_group)) else {
                continue;
            };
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
            if let Some((w, h)) = spatial_wh(meta) {
                let prefix = level_group.child_prefix(&var_name);
                raw_levels.push((full_group, var_name, prefix, w, h));
            }
        }

        if raw_levels.len() < 2 {
            return Ok(None);
        }

        // Sort finest (largest pixel count) first.
        raw_levels.sort_by(|a, b| {
            let area_a = (a.3 as u64) * (a.4 as u64);
            let area_b = (b.3 as u64) * (b.4 as u64);
            area_b.cmp(&area_a)
        });

        let base_w = raw_levels[0].3.max(1) as f64;
        let base_h = raw_levels[0].4.max(1) as f64;
        let levels = raw_levels
            .into_iter()
            .map(|(group_path, variable, store_prefix, width, height)| {
                let fx = base_w / (width.max(1) as f64);
                let fy = base_h / (height.max(1) as f64);
                MultiscaleLevel {
                    group_path,
                    variable,
                    store_prefix,
                    width,
                    height,
                    downsample_factor: fx.max(fy),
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

fn spatial_wh(meta: &ArrayMeta) -> Option<(u32, u32)> {
    let dims = crate::arrange_dims(meta).ok()?;
    Some((
        meta.shape[dims.x_axis] as u32,
        meta.shape[dims.y_axis] as u32,
    ))
}

fn extract_dataset_paths(ms_val: &Value) -> Vec<String> {
    // OME-Zarr / NGFF: multiscales is an array of objects, each with `datasets: [{path: ...}]`
    if let Some(arr) = ms_val.as_array()
        && let Some(first) = arr.first()
    {
        return extract_paths_from_obj(first);
    }
    // GeoZarr Proposal: multiscales is an object with `layout: [{asset: ...}]` or `datasets`
    extract_paths_from_obj(ms_val)
}

fn extract_paths_from_obj(obj: &Value) -> Vec<String> {
    if let Some(datasets) = obj.get("datasets").and_then(Value::as_array) {
        return datasets
            .iter()
            .filter_map(|d| d.get("path").or_else(|| d.get("asset")).and_then(Value::as_str))
            .map(|s| s.trim_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .collect();
    }
    if let Some(layout) = obj.get("layout").and_then(Value::as_array) {
        return layout
            .iter()
            .filter_map(|d| d.get("asset").or_else(|| d.get("path")).and_then(Value::as_str))
            .map(|s| s.trim_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .collect();
    }
    Vec::new()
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
}
