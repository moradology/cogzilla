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
    pub width: u64,
    pub height: u64,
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
    width: u64,
    height: u64,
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
        raw_levels.sort_by_key(|l| std::cmp::Reverse(u128::from(l.width) * u128::from(l.height)));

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
        self.levels
            .iter()
            .filter(|l| l.downsample_factor <= required_downsample * 1.05)
            .max_by(|a, b| a.downsample_factor.total_cmp(&b.downsample_factor))
            .unwrap_or(&self.levels[0])
    }

    /// Maximum downsampling factor across the pyramid (analogous to COG `ov_factor`).
    pub fn max_downsample_factor(&self) -> f64 {
        self.levels
            .iter().map(|l| l.downsample_factor).reduce(f64::max).unwrap_or(1.0)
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

fn spatial_dims(meta: &ArrayMeta) -> Option<(u64, u64, usize, usize)> {
    let dims = crate::arrange_dims(meta).ok()?;
    Some((
        meta.shape[dims.x_axis],
        meta.shape[dims.y_axis],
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
mod tests;
