//! Zarr algorithm specs, non-spatial slice resolution, temporal reduction planning, and window reads.

use std::collections::{BTreeMap, HashMap};

use cogzilla_tiff::geotiff::GeoTiffWriteOptions;
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormap, DemAlgorithm, ExprProgram, ResampleMode,
    SpeckleAlgorithm, SpectralExpr,
};
use cogzilla_raster::{ComplexMode, SampleType};
use cogzilla_zarr::{
    ArrangedDims, ArrayMeta, CfTimeUnits, CoordValues, GroupView, MAX_THEIL_SEN_SLICES,
    SelectedVariable, TemporalCubeGpu, TemporalOp, TemporalParams, TemporalSlice, TrendUnit,
    ZarrCaps, ZarrError, ZarrHierarchy, ZarrStore, ZarrWindowBlocks, harmonic_angular_freq,
    normalize_temporal_slices, parse_sel_params, parse_temporal_op,
    read_coord_1d_values, resolve_sel_indices, resolve_sel_indices_values,
    resolve_sel_range_indices, resolve_trend_unit,
};
use serde_json::{Value, json};

use crate::algorithms::{AlgorithmId, DemParams, lookup_algorithm, resolve_dem_spec};
use crate::zarr::cache::ZarrCaches;

#[inline]
pub fn effective_zarr_nodata(dtype: SampleType, nodata: Option<f64>) -> Option<f64> {
    nodata.map(|nd| {
        if dtype == SampleType::Float16 && !nd.is_nan() {
            f64::from(cogzilla_codec::quantize_f16_nodata(nd as f32))
        } else {
            nd
        }
    })
}

/// Resolved single-band Zarr algorithm.
#[derive(Clone, Debug)]
pub enum ZarrAlg {
    DemStencil {
        alg: DemAlgorithm,
        default_rescale: (f32, f32),
        default_cmap: Option<ColormapName>,
    },
    ShadedRelief {
        alg: DemAlgorithm,
        default_rescale: (f32, f32),
    },
    TerrainRgb(DemAlgorithm),
    Ceil,
    Floor,
    Bitonal {
        threshold: f32,
    },
    Speckle(SpeckleAlgorithm),
    Vector(&'static str),
}

impl ZarrAlg {
    /// Resolve a Zarr single-band algorithm by canonical name or alias using
    /// [`crate::algorithms::resolve_dem_spec`].
    pub fn from_name(
        name: &str,
        dem_params: &DemParams,
        threshold: f32,
        speckle_window: u8,
        speckle_looks: f32,
        speckle_to_db: bool,
    ) -> Result<Self, ZarrError> {
        let def = lookup_algorithm(name).ok_or_else(|| ZarrError::InvalidSelection {
            detail: format!("unknown algorithm '{name}'"),
        })?;
        Self::from_algorithm_id(
            def.id,
            name,
            dem_params,
            threshold,
            speckle_window,
            speckle_looks,
            speckle_to_db,
        )
    }

    /// Resolve a Zarr single-band algorithm from [`AlgorithmId`] using the single
    /// authoritative [`resolve_dem_spec`] table.
    pub fn from_algorithm_id(
        id: AlgorithmId,
        raw_name: &str,
        dem_params: &DemParams,
        threshold: f32,
        speckle_window: u8,
        speckle_looks: f32,
        speckle_to_db: bool,
    ) -> Result<Self, ZarrError> {
        if let Some((alg, defs)) = resolve_dem_spec(id, dem_params) {
            if defs.is_direct_terrain {
                return Ok(Self::TerrainRgb(alg));
            }
            if matches!(alg, DemAlgorithm::ShadedRelief { .. }) {
                return Ok(Self::ShadedRelief {
                    alg,
                    default_rescale: defs.rescale,
                });
            }
            return Ok(Self::DemStencil {
                alg,
                default_rescale: defs.rescale,
                default_cmap: defs.colormap,
            });
        }
        match id {
            AlgorithmId::Ceil => Ok(Self::Ceil),
            AlgorithmId::Floor => Ok(Self::Floor),
            AlgorithmId::Bitonal => Ok(Self::Bitonal { threshold }),
            AlgorithmId::Lee | AlgorithmId::GammaMap | AlgorithmId::RefinedLee => {
                let Some(alg) =
                    id.to_speckle_algorithm(speckle_window, speckle_looks, speckle_to_db)
                else {
                    return Err(ZarrError::InvalidSelection {
                        detail: format!("invalid speckle algorithm '{raw_name}'"),
                    });
                };
                Ok(Self::Speckle(alg))
            }
            AlgorithmId::Isobands => Ok(Self::Vector("isobands")),
            AlgorithmId::Polygonize => Ok(Self::Vector("polygonize")),
            _ => Err(ZarrError::InvalidSelection {
                detail: format!("algorithm '{raw_name}' is not supported on single-band Zarr variables"),
            }),
        }
    }
}

/// Compiled expression, algorithm, custom colormap, and color formula for a Zarr render.
#[derive(Debug, Clone, Default)]
pub struct ZarrRenderSpec {
    pub expr: Option<ExprProgram>,
    pub alg: Option<ZarrAlg>,
    pub custom_cmap: Option<CustomColormap>,
    pub color_formula: Option<ColorFormula>,
}

impl ZarrRenderSpec {
    /// Compile a single-band Zarr expression (`b1`) or preset spectral expression.
    pub fn compile_single_band_expr(s: &str) -> Result<ExprProgram, ZarrError> {
        let prog = if let Some(preset) = SpectralExpr::from_str_opt(s) {
            let req_bands = preset.required_bands();
            if req_bands != 1 {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "Zarr single-band expression '{s}' requires {req_bands} bands (only b1 supported)"
                    ),
                });
            }
            let ops = preset.to_ops().ok_or_else(|| ZarrError::InvalidSelection {
                detail: format!("expression '{s}' is not single-output"),
            })?;
            ExprProgram::from_pointwise_ops(ops.to_vec(), vec![1], 8)
        } else {
            ExprProgram::compile(s).map_err(|e| ZarrError::InvalidSelection {
                detail: format!("invalid expression '{s}': {e}"),
            })?
        };
        if prog.used_bands.iter().any(|&b| b > 1) {
            return Err(ZarrError::InvalidSelection {
                detail: format!("Zarr single-band expression '{s}' only supports band b1"),
            });
        }
        Ok(prog)
    }
}

/// Pure-library rendering parameters for Zarr tile/bbox/preview/feature renders.
#[derive(Clone, Debug)]
pub struct ZarrRenderOpts {
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub resample: ResampleMode,
    pub complex_mode: Option<ComplexMode>,
    pub rescale: Option<(f32, f32)>,
    pub colormap: ColormapName,
    pub colormap_explicit: bool,
    pub return_mask: bool,
    pub tiff_options: GeoTiffWriteOptions,
}

impl Default for ZarrRenderOpts {
    fn default() -> Self {
        Self {
            unscale: false,
            nodata: None,
            resample: ResampleMode::Bilinear,
            complex_mode: None,
            rescale: None,
            colormap: ColormapName::Grayscale,
            colormap_explicit: false,
            return_mask: true,
            tiff_options: GeoTiffWriteOptions::default(),
        }
    }
}

/// Resolved temporal reduction plan along a single non-spatial dimension.
#[derive(Clone, Debug)]
pub struct TemporalPlan {
    pub op: TemporalOp,
    pub params: TemporalParams,
    pub time_axis: usize,
    pub pinned: Vec<(usize, u64)>,
    pub slices: Vec<TemporalSlice>,
}

/// Resolved temporal axis + coordinate slices + display labels.
#[derive(Clone, Debug)]
pub struct ResolvedTemporalAxis {
    pub time_axis: usize,
    pub time_dim_name: String,
    pub pinned: Vec<(usize, u64)>,
    pub raw_slices: Vec<(usize, f64)>,
    pub time_labels: HashMap<usize, Value>,
    pub cf_time: Option<CfTimeUnits>,
}

/// Either a single pinned non-spatial slice or a streaming temporal reduction.
#[derive(Clone, Debug)]
pub enum ZarrBandSelection {
    Single(Vec<(usize, u64)>),
    Temporal(TemporalPlan),
}

impl ZarrBandSelection {
    pub fn is_temporal(&self) -> bool {
        matches!(self, Self::Temporal(_))
    }

    pub fn single_band_idx(&self) -> Option<u64> {
        match self {
            Self::Single(pinned) => pinned.first().map(|&(_, idx)| idx),
            Self::Temporal(_) => None,
        }
    }
}

pub async fn coord_range_hint<Z: ZarrStore>(
    store: &Z,
    group: &GroupView<'_>,
    dim: &str,
    len: u64,
    decode_times: bool,
) -> String {
    if let Some(meta) = group.array(dim)
        && meta.rank() == 1
        && len > 0
        && len <= 1_048_576
        && let Ok(vals) = read_coord_1d_values(store, &group.child_prefix(dim), meta).await
    {
        match vals {
            CoordValues::String(strs) => {
                if let (Some(first), Some(last)) = (strs.first(), strs.last()) {
                    return format!("[{first:?}..{last:?}] (len={len})");
                }
            }
            CoordValues::Numeric(nums) if !nums.is_empty() => {
                let min = nums.iter().copied().fold(f64::INFINITY, f64::min);
                let max = nums.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if decode_times
                    && !meta.is_string()
                    && let Ok(Some(cf)) = CfTimeUnits::from_meta(meta)
                {
                    return format!(
                        "[{}..{}] (len={len})",
                        cf.decode_to_iso(min),
                        cf.decode_to_iso(max)
                    );
                }
                return format!("[{min}..{max}] (len={len})");
            }
            CoordValues::Int64(nums) if !nums.is_empty() => {
                let min = nums.iter().copied().min().unwrap_or(0);
                let max = nums.iter().copied().max().unwrap_or(0);
                if decode_times
                    && !meta.is_string()
                    && let Ok(Some(cf)) = CfTimeUnits::from_meta(meta)
                {
                    return format!(
                        "[{}..{}] (len={len})",
                        cf.decode_to_iso(min as f64),
                        cf.decode_to_iso(max as f64)
                    );
                }
                return format!("[{min}..{max}] (len={len})");
            }
            CoordValues::Uint64(nums) if !nums.is_empty() => {
                let min = nums.iter().copied().min().unwrap_or(0);
                let max = nums.iter().copied().max().unwrap_or(0);
                if decode_times
                    && !meta.is_string()
                    && let Ok(Some(cf)) = CfTimeUnits::from_meta(meta)
                {
                    return format!(
                        "[{}..{}] (len={len})",
                        cf.decode_to_iso(min as f64),
                        cf.decode_to_iso(max as f64)
                    );
                }
                return format!("[{min}..{max}] (len={len})");
            }
            _ => {}
        }
    }
    format!("indices [0..{}] (len={len})", len.saturating_sub(1))
}

/// Parameters for [`resolve_non_spatial_slices_parts`].
pub struct ZarrNonSpatialSliceParams<'a, Z: ZarrStore> {
    pub store: &'a Z,
    pub hierarchy: &'a ZarrHierarchy,
    pub group: &'a GroupView<'a>,
    pub var_name: &'a str,
    pub rank: usize,
    pub dims: &'a ArrangedDims,
    pub sel_params: &'a [String],
    pub isel_params: &'a [(String, u64)],
    pub bidx_0based: Option<u64>,
    pub decode_times: bool,
}

impl<Z: ZarrStore> std::fmt::Debug for ZarrNonSpatialSliceParams<'_, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrNonSpatialSliceParams")
            .field("var_name", &self.var_name)
            .field("rank", &self.rank)
            .finish_non_exhaustive()
    }
}

pub async fn resolve_non_spatial_slices_parts<Z: ZarrStore>(
    params: &ZarrNonSpatialSliceParams<'_, Z>,
) -> Result<Vec<(usize, u64)>, ZarrError> {
    let ZarrNonSpatialSliceParams {
        store,
        hierarchy,
        group,
        var_name,
        rank,
        dims,
        sel_params,
        isel_params,
        bidx_0based,
        decode_times,
    } = *params;
    let specs = if sel_params.is_empty() {
        Vec::new()
    } else {
        parse_sel_params(sel_params)?
    };

    for spec in &specs {
        if spec.values.iter().any(|v| v.contains("..")) {
            return Err(ZarrError::InvalidSel {
                detail: "sel range syntax '..' requires 'temporal_op'".into(),
            });
        }
    }

    let selectable: Vec<&str> = dims
        .non_spatial
        .iter()
        .filter_map(|ns| ns.name.as_deref())
        .collect();

    for spec in &specs {
        if !selectable.contains(&spec.dim.as_str()) {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "unknown or spatial dimension {:?} in sel (selectable non-spatial dimensions: {:?})",
                    spec.dim, selectable
                ),
            });
        }
    }

    let mut isel_by_dim: BTreeMap<&str, u64> = BTreeMap::new();
    for (dim, idx) in isel_params {
        if !selectable.contains(&dim.as_str()) {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "unknown or spatial dimension {:?} in isel (selectable non-spatial dimensions: {:?})",
                    dim, selectable
                ),
            });
        }
        if specs.iter().any(|s| s.dim == *dim) {
            return Err(ZarrError::InvalidSelection {
                detail: format!("dimension {dim:?} specified in both 'sel' and 'isel'"),
            });
        }
        if isel_by_dim.insert(dim.as_str(), *idx).is_some() {
            return Err(ZarrError::InvalidSelection {
                detail: format!("duplicate dimension {dim:?} in 'isel'"),
            });
        }
    }

    if rank == 2 {
        return Ok(Vec::new());
    }

    let mut pinned = Vec::with_capacity(dims.non_spatial.len());
    let mut missing: Vec<(String, u64)> = Vec::new();

    for ns in &dims.non_spatial {
        let matched_isel = ns
            .name
            .as_deref()
            .and_then(|dname| isel_by_dim.get(dname).copied().map(|idx| (dname, idx)));
        let matched_spec = ns
            .name
            .as_deref()
            .and_then(|dname| specs.iter().find(|s| s.dim == dname));

        if let Some((dim, idx)) = matched_isel {
            if idx >= ns.len {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "isel index {idx} out of bounds for dimension {dim:?} of length {}",
                        ns.len
                    ),
                });
            }
            pinned.push((ns.axis, idx));
        } else if let Some(spec) = matched_spec {
            let dim = &spec.dim;
            let (coord_meta, coord_prefix) = find_coord_meta(hierarchy, group, dim);
            let coord_meta = coord_meta.ok_or_else(|| ZarrError::InvalidSelection {
                detail: format!(
                    "dimension {dim:?} has no 1D coordinate array; cannot resolve sel={:?}",
                    spec.values
                ),
            })?;
            let vals = read_coord_1d_values(store, &coord_prefix, coord_meta).await?;
            let cf = if decode_times && !coord_meta.is_string() {
                CfTimeUnits::from_meta(coord_meta)?
            } else {
                None
            };
            let idxs = resolve_sel_indices_values(spec, &vals, cf.as_ref())?;
            if idxs.len() > 1 {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "dimension {dim:?} matched {} slices via 'sel'; single-band raster operation requires a single pinned value",
                        idxs.len()
                    ),
                });
            }
            pinned.push((ns.axis, idxs[0] as u64));
        } else if rank == 3 {
            pinned.push((ns.axis, bidx_0based.unwrap_or(0)));
        } else if ns.len == 1 {
            pinned.push((ns.axis, 0));
        } else {
            let label = ns
                .name
                .clone()
                .unwrap_or_else(|| format!("axis_{}", ns.axis));
            missing.push((label, ns.len));
        }
    }

    if !missing.is_empty() {
        let mut parts = Vec::with_capacity(missing.len());
        for (dim, len) in &missing {
            let range = coord_range_hint(store, group, dim, *len, decode_times).await;
            parts.push(format!("{dim} {range}"));
        }
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "{}D variable {:?} requires 'sel' pinning for all non-spatial dimensions; missing: {}",
                rank,
                var_name,
                parts.join(", ")
            ),
        });
    }

    Ok(pinned)
}

pub fn find_coord_meta<'a>(
    hierarchy: &'a ZarrHierarchy,
    group: &'a GroupView<'a>,
    dim_name: &str,
) -> (Option<&'a ArrayMeta>, String) {
    if let Some(cm) = group.array(dim_name) {
        (Some(cm), group.child_prefix(dim_name))
    } else if let Ok(root_g) = hierarchy.group(None)
        && let Some(cm) = root_g.array(dim_name)
    {
        (Some(cm), root_g.child_prefix(dim_name))
    } else {
        (None, String::new())
    }
}

pub async fn resolve_temporal_axis_and_slices<Z: ZarrStore>(
    store: &Z,
    hierarchy: &ZarrHierarchy,
    group: &GroupView<'_>,
    sel_var: &SelectedVariable<'_>,
    sel_params: &[String],
    decode_times: bool,
    require_numeric_time: bool,
) -> Result<ResolvedTemporalAxis, ZarrError> {
    if sel_var.meta.rank() < 3 || sel_var.dims.non_spatial.is_empty() {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "temporal selection requires at least a 3-D array with a temporal/extra dimension, got {}D",
                sel_var.meta.rank()
            ),
        });
    }
    let specs = if sel_params.is_empty() {
        Vec::new()
    } else {
        parse_sel_params(sel_params)?
    };
    let selectable: Vec<&str> = sel_var
        .dims
        .non_spatial
        .iter()
        .filter_map(|ns| ns.name.as_deref())
        .collect();
    for spec in &specs {
        if !selectable.contains(&spec.dim.as_str()) {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "unknown or spatial dimension {:?} in sel (selectable non-spatial dimensions: {:?})",
                    spec.dim, selectable
                ),
            });
        }
    }

    let time_axis = if sel_var.dims.non_spatial.len() == 1 {
        sel_var.dims.non_spatial[0].axis
    } else {
        let mut range_or_multi_axes = Vec::new();
        for ns in &sel_var.dims.non_spatial {
            if let Some(name) = ns.name.as_deref()
                && let Some(spec) = specs.iter().find(|s| s.dim == name)
                && (spec.values.iter().any(|v| v.contains("..")) || spec.values.len() > 1)
            {
                range_or_multi_axes.push(ns.axis);
            }
        }
        if range_or_multi_axes.len() > 1 {
            return Err(ZarrError::InvalidSelection {
                detail: "temporal selection can only vary along a single non-spatial dimension"
                    .into(),
            });
        }
        if let Some(&ax) = range_or_multi_axes.first() {
            ax
        } else {
            let is_time_name = |n: Option<&str>| {
                n.is_some_and(|s| matches!(s.to_ascii_lowercase().as_str(), "time" | "t"))
            };
            let unpinned_time = sel_var.dims.non_spatial.iter().find(|ns| {
                is_time_name(ns.name.as_deref())
                    && ns
                        .name
                        .as_deref()
                        .is_none_or(|n| !specs.iter().any(|s| s.dim == n))
            });
            let unpinned_multi = sel_var.dims.non_spatial.iter().find(|ns| {
                ns.len > 1
                    && ns
                        .name
                        .as_deref()
                        .is_none_or(|n| !specs.iter().any(|s| s.dim == n))
            });
            let named_time = sel_var
                .dims
                .non_spatial
                .iter()
                .find(|ns| is_time_name(ns.name.as_deref()));
            unpinned_time
                .or(unpinned_multi)
                .or(named_time)
                .unwrap_or(&sel_var.dims.non_spatial[0])
                .axis
        }
    };

    let Some(time_ns) = sel_var
        .dims
        .non_spatial
        .iter()
        .find(|ns| ns.axis == time_axis)
    else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("resolved temporal axis {time_axis} not found in non-spatial dims"),
        });
    };
    let time_dim_name = time_ns
        .name
        .clone()
        .unwrap_or_else(|| format!("axis_{time_axis}"));
    let depth = sel_var.meta.shape[time_axis] as usize;
    if depth == 0 {
        return Err(ZarrError::InvalidSelection {
            detail: format!("temporal dimension {time_dim_name:?} has length 0"),
        });
    }

    let mut pinned = Vec::with_capacity(sel_var.dims.non_spatial.len().saturating_sub(1));
    let mut missing: Vec<(String, u64)> = Vec::new();
    for ns in &sel_var.dims.non_spatial {
        if ns.axis == time_axis {
            continue;
        }
        let matched_spec = ns
            .name
            .as_deref()
            .and_then(|dname| specs.iter().find(|s| s.dim == dname));
        if let Some(spec) = matched_spec {
            let dim = &spec.dim;
            let (coord_meta, coord_prefix) = find_coord_meta(hierarchy, group, dim);
            let coord_meta = coord_meta.ok_or_else(|| ZarrError::InvalidSelection {
                detail: format!(
                    "dimension {dim:?} has no 1D coordinate array; cannot resolve sel={:?}",
                    spec.values
                ),
            })?;
            let vals = read_coord_1d_values(store, &coord_prefix, coord_meta).await?;
            let cf = if decode_times && !coord_meta.is_string() {
                CfTimeUnits::from_meta(coord_meta)?
            } else {
                None
            };
            let idxs = resolve_sel_indices_values(spec, &vals, cf.as_ref())?;
            if idxs.len() > 1 {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "dimension {dim:?} matched {} slices via sel=; non-temporal dimensions require a single pinned value",
                        idxs.len()
                    ),
                });
            }
            pinned.push((ns.axis, idxs[0] as u64));
        } else if ns.len == 1 {
            pinned.push((ns.axis, 0));
        } else {
            let label = ns
                .name
                .clone()
                .unwrap_or_else(|| format!("axis_{}", ns.axis));
            missing.push((label, ns.len));
        }
    }
    if !missing.is_empty() {
        let mut parts = Vec::with_capacity(missing.len());
        for (dim, len) in &missing {
            let range = coord_range_hint(store, group, dim, *len, decode_times).await;
            parts.push(format!("{dim} {range}"));
        }
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "{}D variable {:?} requires 'sel' pinning for all non-temporal dimensions; missing: {}",
                sel_var.meta.rank(),
                sel_var.name,
                parts.join(", ")
            ),
        });
    }

    let matching_spec = specs.iter().find(|spec| {
        time_ns.name.as_deref() == Some(spec.dim.as_str())
            || (time_ns.name.is_none() && specs.len() == 1)
    });
    let (coord_meta, coord_prefix) = match time_ns.name.as_deref() {
        Some(name) => find_coord_meta(hierarchy, group, name),
        None => (None, String::new()),
    };

    let mut time_labels = HashMap::new();
    let (raw_slices, cf_time) = if let Some(cm) = coord_meta {
        let vals = read_coord_1d_values(store, &coord_prefix, cm).await?;
        match vals {
            CoordValues::Numeric(nums) => {
                let cf = if decode_times {
                    CfTimeUnits::from_meta(cm)?
                } else {
                    None
                };
                let pairs: Vec<(usize, f64)> = if let Some(spec) = matching_spec {
                    if spec.values.iter().any(|v| v.contains("..")) {
                        resolve_sel_range_indices(spec, &nums, cf.as_ref())?
                    } else {
                        let idxs = resolve_sel_indices(spec, &nums, cf.as_ref())?;
                        idxs.into_iter().map(|i| (i, nums[i])).collect()
                    }
                } else {
                    nums.iter().copied().enumerate().collect()
                };
                for &(idx, val) in &pairs {
                    let lbl = match &cf {
                        Some(cft) => json!(cft.decode_to_iso(val)),
                        None => json!(val),
                    };
                    time_labels.insert(idx, lbl);
                }
                (pairs, cf)
            }
            CoordValues::Int64(nums) => {
                let cf = if decode_times {
                    CfTimeUnits::from_meta(cm)?
                } else {
                    None
                };
                let fnums: Vec<f64> = nums.iter().map(|&v| v as f64).collect();
                let pairs: Vec<(usize, f64)> = if let Some(spec) = matching_spec {
                    if spec.values.iter().any(|v| v.contains("..")) {
                        resolve_sel_range_indices(spec, &fnums, cf.as_ref())?
                    } else {
                        let idxs = resolve_sel_indices_values(
                            spec,
                            &CoordValues::Int64(nums.clone()),
                            cf.as_ref(),
                        )?;
                        idxs.into_iter().map(|i| (i, fnums[i])).collect()
                    }
                } else {
                    fnums.iter().copied().enumerate().collect()
                };
                for &(idx, val) in &pairs {
                    let lbl = match &cf {
                        Some(cft) => json!(cft.decode_to_iso(val)),
                        None => json!(nums[idx]),
                    };
                    time_labels.insert(idx, lbl);
                }
                (pairs, cf)
            }
            CoordValues::Uint64(nums) => {
                let cf = if decode_times {
                    CfTimeUnits::from_meta(cm)?
                } else {
                    None
                };
                let fnums: Vec<f64> = nums.iter().map(|&v| v as f64).collect();
                let pairs: Vec<(usize, f64)> = if let Some(spec) = matching_spec {
                    if spec.values.iter().any(|v| v.contains("..")) {
                        resolve_sel_range_indices(spec, &fnums, cf.as_ref())?
                    } else {
                        let idxs = resolve_sel_indices_values(
                            spec,
                            &CoordValues::Uint64(nums.clone()),
                            cf.as_ref(),
                        )?;
                        idxs.into_iter().map(|i| (i, fnums[i])).collect()
                    }
                } else {
                    fnums.iter().copied().enumerate().collect()
                };
                for &(idx, val) in &pairs {
                    let lbl = match &cf {
                        Some(cft) => json!(cft.decode_to_iso(val)),
                        None => json!(nums[idx]),
                    };
                    time_labels.insert(idx, lbl);
                }
                (pairs, cf)
            }
            CoordValues::String(strs) => {
                if require_numeric_time {
                    return Err(ZarrError::InvalidSelection {
                        detail: format!(
                            "temporal_op requires a numeric or CF time axis, got string coordinate {:?}",
                            time_dim_name
                        ),
                    });
                }
                let idxs = if let Some(spec) = matching_spec {
                    if spec.values.iter().any(|v| v.contains("..")) {
                        return Err(ZarrError::InvalidSel {
                            detail: format!(
                                "range '..' is not supported on string coordinate {:?}",
                                time_dim_name
                            ),
                        });
                    }
                    resolve_sel_indices_values(spec, &CoordValues::String(strs.clone()), None)?
                } else {
                    (0..strs.len()).collect()
                };
                let pairs: Vec<(usize, f64)> = idxs
                    .into_iter()
                    .enumerate()
                    .map(|(rank, idx)| {
                        time_labels.insert(idx, json!(strs[idx]));
                        (idx, rank as f64)
                    })
                    .collect();
                (pairs, None)
            }
        }
    } else {
        if let Some(spec) = matching_spec {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "dimension {:?} has no 1D coordinate array; cannot resolve sel={:?}",
                    time_dim_name, spec.values
                ),
            });
        }
        // Reject oversized implicit coordinate-free time axes in `u64` (immune to wasm32 `usize`
        // truncation) BEFORE allocating `(0..depth)` vectors and label maps (#1687).
        const MAX_IMPLICIT_TEMPORAL_SLICES: u64 = 65_536;
        let depth_u64 = sel_var.meta.shape[time_axis];
        let caps = cogzilla_zarr::ZarrCaps::from_env();
        let sharding = cogzilla_zarr::ShardingConfig::from_meta(sel_var.meta)?;
        let time_chunk = sharding
            .as_ref()
            .and_then(|s| s.inner_chunk_shape.get(time_axis).copied())
            .or_else(|| sel_var.meta.chunk_shape.get(time_axis).copied())
            .unwrap_or(1)
            .max(1);
        let distinct_t_chunks = depth_u64.div_ceil(time_chunk);
        let max_t_chunks = caps
            .max_chunks_per_request
            .max(caps.max_timeseries_chunks) as u64;
        if distinct_t_chunks > max_t_chunks {
            return Err(ZarrError::CapExceeded {
                kind: "implicit temporal axis chunks",
                computed: usize::try_from(distinct_t_chunks).unwrap_or(usize::MAX),
                cap: max_t_chunks as usize,
            });
        }
        if depth_u64 > MAX_IMPLICIT_TEMPORAL_SLICES {
            return Err(ZarrError::CapExceeded {
                kind: "implicit temporal axis length",
                computed: usize::try_from(depth_u64).unwrap_or(usize::MAX),
                cap: MAX_IMPLICIT_TEMPORAL_SLICES as usize,
            });
        }
        let pairs: Vec<(usize, f64)> = (0..depth)
            .map(|i| {
                time_labels.insert(i, json!(i));
                (i, i as f64)
            })
            .collect();
        (pairs, None)
    };

    Ok(ResolvedTemporalAxis {
        time_axis,
        time_dim_name,
        pinned,
        raw_slices,
        time_labels,
        cf_time,
    })
}

/// Parameters for [`resolve_zarr_selection`].
pub struct ZarrSelectionParams<'a, Z: ZarrStore> {
    pub store: &'a Z,
    pub hierarchy: &'a ZarrHierarchy,
    pub group: &'a GroupView<'a>,
    pub sel_var: &'a SelectedVariable<'a>,
    pub sel_params: &'a [String],
    pub isel_params: &'a [(String, u64)],
    pub bidx_0based: Option<u64>,
    pub decode_times: bool,
    pub temporal_op: Option<&'a str>,
    pub trend_unit: Option<&'a str>,
    pub threshold_explicit: Option<f64>,
}

impl<Z: ZarrStore> std::fmt::Debug for ZarrSelectionParams<'_, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrSelectionParams")
            .field("temporal_op", &self.temporal_op)
            .finish_non_exhaustive()
    }
}

pub async fn resolve_zarr_selection<Z: ZarrStore>(
    params: &ZarrSelectionParams<'_, Z>,
) -> Result<ZarrBandSelection, ZarrError> {
    let ZarrSelectionParams {
        store,
        hierarchy,
        group,
        sel_var,
        sel_params,
        isel_params,
        bidx_0based,
        decode_times,
        temporal_op,
        trend_unit,
        threshold_explicit,
    } = *params;
    let parsed_op = temporal_op.map(parse_temporal_op).transpose()?;
    let parsed_unit = trend_unit.map(TrendUnit::parse).transpose()?;

    let Some(op) = parsed_op else {
        if parsed_unit.is_some() {
            return Err(ZarrError::InvalidSelection {
                detail: "parameter 'trend_unit' requires 'temporal_op'".into(),
            });
        }
        let pinned = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
            store,
            hierarchy,
            group,
            var_name: &sel_var.name,
            rank: sel_var.meta.rank(),
            dims: &sel_var.dims,
            sel_params,
            isel_params,
            bidx_0based,
            decode_times,
        })
        .await?;
        return Ok(ZarrBandSelection::Single(pinned));
    };

    if !isel_params.is_empty() {
        return Err(ZarrError::InvalidSelection {
            detail: "direct index pinning ('isel') is not supported with 'temporal_op'".into(),
        });
    }

    let resolved = resolve_temporal_axis_and_slices(
        store,
        hierarchy,
        group,
        sel_var,
        sel_params,
        decode_times,
        true,
    )
    .await?;
    let unit = resolve_trend_unit(parsed_unit, resolved.cf_time.as_ref())?;
    let harmonic_omega = if op.is_harmonic() {
        Some(harmonic_angular_freq(unit, resolved.cf_time.as_ref())?)
    } else {
        None
    };
    let params = TemporalParams {
        threshold: threshold_explicit,
        max_theil_sen_slices: MAX_THEIL_SEN_SLICES,
        harmonic_omega,
    };
    params.validate_for_op(op, resolved.raw_slices.len())?;

    let slices = normalize_temporal_slices(&resolved.raw_slices, unit, resolved.cf_time.as_ref())?;
    Ok(ZarrBandSelection::Temporal(TemporalPlan {
        op,
        params,
        time_axis: resolved.time_axis,
        pinned: resolved.pinned,
        slices,
    }))
}

/// Parameters for [`read_zarr_window`].
pub struct ZarrWindowReadParams<'a, Z: ZarrStore> {
    pub store: &'a Z,
    pub caches: &'a ZarrCaches,
    pub sel_var: &'a SelectedVariable<'a>,
    pub selection: &'a ZarrBandSelection,
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
    pub max_concurrency: usize,
    pub caps: &'a ZarrCaps,
    pub nodata: Option<f64>,
    pub unscale: bool,
    pub gpu: Option<&'a dyn TemporalCubeGpu>,
}

impl<Z: ZarrStore> std::fmt::Debug for ZarrWindowReadParams<'_, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrWindowReadParams")
            .field("x0", &self.x0)
            .field("y0", &self.y0)
            .field("x1", &self.x1)
            .field("y1", &self.y1)
            .finish_non_exhaustive()
    }
}

pub async fn read_zarr_window<Z: ZarrStore>(
    params: &ZarrWindowReadParams<'_, Z>,
) -> Result<ZarrWindowBlocks, ZarrError> {
    let ZarrWindowReadParams {
        store,
        caches,
        sel_var,
        selection,
        x0,
        y0,
        x1,
        y1,
        max_concurrency,
        caps,
        nodata,
        unscale,
        gpu,
    } = *params;
    let wb = match selection {
        ZarrBandSelection::Single(pinned) => {
            cogzilla_zarr::ChunkWindowRequest::new(
                &sel_var.store_prefix,
                sel_var.meta,
                x0,
                y0,
                x1,
                y1,
            )
            .with_slices(&sel_var.dims, pinned)
            .with_concurrency(max_concurrency)
            .with_caps(*caps)
            .with_nodata_override(effective_zarr_nodata(sel_var.meta.dtype, nodata))
            .read_chunk_window(store)
            .await?
        }
        ZarrBandSelection::Temporal(plan) => {
            cogzilla_zarr::TemporalWindowRequest::from_ranges(
                &sel_var.store_prefix,
                sel_var.meta,
                &sel_var.dims,
                plan.op,
                &plan.slices,
                x0..x1,
                y0..y1,
            )
            .with_time_axis(plan.time_axis)
            .with_pinned(&plan.pinned)
            .with_params(plan.params)
            .with_concurrency(max_concurrency)
            .with_caps(*caps)
            .with_nodata_override(effective_zarr_nodata(sel_var.meta.dtype, nodata))
            .with_unscale(unscale)
            .read_temporal_window_with_gpu(store, gpu)
            .await?
        }
    };
    caches.record_window_metrics(&wb);
    Ok(wb)
}

#[cfg(test)]
mod tests {
    use super::*;

    // -----------------------------------------------------------------------
    // effective_zarr_nodata
    // -----------------------------------------------------------------------

    #[test]
    fn effective_zarr_nodata_preserves_none_and_non_f16() {
        assert_eq!(effective_zarr_nodata(SampleType::Float16, None), None);
        assert_eq!(effective_zarr_nodata(SampleType::Float32, None), None);
        assert_eq!(
            effective_zarr_nodata(SampleType::Float32, Some(-9999.25)),
            Some(-9999.25)
        );
        assert_eq!(
            effective_zarr_nodata(SampleType::Float64, Some(0.123_456_789)),
            Some(0.123_456_789)
        );
        assert_eq!(
            effective_zarr_nodata(SampleType::Int16, Some(-32768.0)),
            Some(-32768.0)
        );
        let nan_f32 = effective_zarr_nodata(SampleType::Float32, Some(f64::NAN)).unwrap();
        assert!(nan_f32.is_nan());
    }

    #[test]
    fn effective_zarr_nodata_quantizes_finite_f16_and_preserves_nan() {
        // 1.0001 cannot be represented exactly in IEEE 754 binary16; quantizes to 1.0.
        let quantized = effective_zarr_nodata(SampleType::Float16, Some(1.0001)).unwrap();
        assert_eq!(
            quantized,
            f64::from(cogzilla_codec::quantize_f16_nodata(1.0001_f32))
        );
        assert_eq!(quantized, 1.0);

        // -9999.0 quantizes to nearest binary16 value (-10000.0).
        let q_neg = effective_zarr_nodata(SampleType::Float16, Some(-9999.0)).unwrap();
        assert_eq!(
            q_neg,
            f64::from(cogzilla_codec::quantize_f16_nodata(-9999.0_f32))
        );
        assert_ne!(q_neg, -9999.0);

        // NaN passes through unchanged without panicking or quantizing.
        let nan_f16 = effective_zarr_nodata(SampleType::Float16, Some(f64::NAN)).unwrap();
        assert!(nan_f16.is_nan());
    }

    // -----------------------------------------------------------------------
    // ZarrAlg resolution
    // -----------------------------------------------------------------------

    #[test]
    fn zarr_alg_from_name_resolves_all_supported_families() {
        let dem = DemParams::default();

        // DEM stencil (hillshade, slope, aspect, tri)
        let hs = ZarrAlg::from_name("hillshade", &dem, 0.5, 5, 1.0, false).unwrap();
        assert!(matches!(hs, ZarrAlg::DemStencil { .. }));

        let slope = ZarrAlg::from_name("slope", &dem, 0.5, 5, 1.0, false).unwrap();
        assert!(matches!(slope, ZarrAlg::DemStencil { .. }));

        // Shaded relief
        let sr = ZarrAlg::from_name("shaded_relief", &dem, 0.5, 5, 1.0, false).unwrap();
        assert!(matches!(
            sr,
            ZarrAlg::ShadedRelief {
                alg: DemAlgorithm::ShadedRelief { .. },
                ..
            }
        ));

        // Direct terrain encodings
        let trgb = ZarrAlg::from_name("terrainrgb", &dem, 0.5, 5, 1.0, false).unwrap();
        assert!(matches!(trgb, ZarrAlg::TerrainRgb(_)));

        let terr = ZarrAlg::from_name("terrarium", &dem, 0.5, 5, 1.0, false).unwrap();
        assert!(matches!(terr, ZarrAlg::TerrainRgb(_)));

        // Rounding & thresholding
        assert!(matches!(
            ZarrAlg::from_name("ceil", &dem, 0.5, 5, 1.0, false).unwrap(),
            ZarrAlg::Ceil
        ));
        assert!(matches!(
            ZarrAlg::from_name("floor", &dem, 0.5, 5, 1.0, false).unwrap(),
            ZarrAlg::Floor
        ));
        match ZarrAlg::from_name("bitonal", &dem, 42.5, 5, 1.0, false).unwrap() {
            ZarrAlg::Bitonal { threshold } => assert_eq!(threshold, 42.5),
            other => panic!("expected Bitonal, got {other:?}"),
        }

        // SAR speckle filters
        match ZarrAlg::from_name("lee", &dem, 0.0, 7, 2.5, true).unwrap() {
            ZarrAlg::Speckle(SpeckleAlgorithm::Lee {
                window: 7,
                looks,
                to_db: true,
            }) => assert_eq!(looks, 2.5),
            other => panic!("expected Lee speckle, got {other:?}"),
        }
        assert!(matches!(
            ZarrAlg::from_name("gammamap", &dem, 0.0, 5, 1.0, false).unwrap(),
            ZarrAlg::Speckle(SpeckleAlgorithm::GammaMap { .. })
        ));
        assert!(matches!(
            ZarrAlg::from_name("refinedlee", &dem, 0.0, 5, 1.0, false).unwrap(),
            ZarrAlg::Speckle(SpeckleAlgorithm::RefinedLee { .. })
        ));

        // Vector extraction
        assert!(matches!(
            ZarrAlg::from_name("isobands", &dem, 0.0, 5, 1.0, false).unwrap(),
            ZarrAlg::Vector("isobands")
        ));
        assert!(matches!(
            ZarrAlg::from_name("polygonize", &dem, 0.0, 5, 1.0, false).unwrap(),
            ZarrAlg::Vector("polygonize")
        ));
    }

    #[test]
    fn zarr_alg_rejects_unknown_and_unsupported_single_band_algorithms() {
        let dem = DemParams::default();

        let err = ZarrAlg::from_name("definitely_not_an_alg", &dem, 0.0, 5, 1.0, false)
            .unwrap_err();
        assert!(
            err.to_string().contains("unknown algorithm"),
            "unexpected error: {err}"
        );

        for unsupported in [
            AlgorithmId::NormalizedIndex,
            AlgorithmId::Mean,
            AlgorithmId::Min,
            AlgorithmId::LuptonRgb,
            AlgorithmId::Pansharpen,
            AlgorithmId::Cast,
        ] {
            let err = ZarrAlg::from_algorithm_id(
                unsupported,
                unsupported.as_str(),
                &dem,
                0.0,
                5,
                1.0,
                false,
            )
            .unwrap_err();
            assert!(
                err.to_string()
                    .contains("not supported on single-band Zarr variables"),
                "unexpected error for {unsupported:?}: {err}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // ZarrRenderSpec::compile_single_band_expr & ZarrRenderOpts::default
    // -----------------------------------------------------------------------

    #[test]
    fn compile_single_band_expr_accepts_b1_and_rejects_multiband_or_invalid() {
        let prog = ZarrRenderSpec::compile_single_band_expr("b1 * 2.0 + 1.0").unwrap();
        assert_eq!(prog.used_bands, vec![1]);

        let constant = ZarrRenderSpec::compile_single_band_expr("42.0").unwrap();
        assert!(constant.used_bands.is_empty());

        // Multi-band algebraic expression rejected.
        let err = ZarrRenderSpec::compile_single_band_expr("b1 + b2").unwrap_err();
        assert!(
            err.to_string().contains("only supports band b1"),
            "unexpected error: {err}"
        );

        // Multi-band preset spectral index rejected.
        let err = ZarrRenderSpec::compile_single_band_expr("ndvi").unwrap_err();
        assert!(
            err.to_string().contains("only b1 supported"),
            "unexpected error: {err}"
        );

        // Syntax error rejected.
        let err = ZarrRenderSpec::compile_single_band_expr("b1 + * (").unwrap_err();
        assert!(
            err.to_string().contains("invalid expression"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn render_opts_default_values() {
        let defaults = ZarrRenderOpts::default();
        assert!(!defaults.unscale);
        assert_eq!(defaults.nodata, None);
        assert_eq!(defaults.resample, ResampleMode::Bilinear);
        assert_eq!(defaults.complex_mode, None);
        assert_eq!(defaults.rescale, None);
        assert_eq!(defaults.colormap, ColormapName::Grayscale);
        assert!(!defaults.colormap_explicit);
        assert!(defaults.return_mask);
    }

    // -----------------------------------------------------------------------
    // ZarrBandSelection helpers
    // -----------------------------------------------------------------------

    #[test]
    fn band_selection_accessors() {
        let empty_single = ZarrBandSelection::Single(vec![]);
        assert!(!empty_single.is_temporal());
        assert_eq!(empty_single.single_band_idx(), None);

        let pinned_single = ZarrBandSelection::Single(vec![(0, 3), (1, 7)]);
        assert!(!pinned_single.is_temporal());
        assert_eq!(pinned_single.single_band_idx(), Some(3));

        let temporal = ZarrBandSelection::Temporal(TemporalPlan {
            op: TemporalOp::Mean,
            params: TemporalParams::default(),
            time_axis: 0,
            pinned: vec![],
            slices: vec![TemporalSlice {
                slice_idx: 0,
                t_val: 0.0,
                is_last: true,
            }],
        });
        assert!(temporal.is_temporal());
        assert_eq!(temporal.single_band_idx(), None);
    }

    // -----------------------------------------------------------------------
    // Async tests backed by in-memory Zarr stores (MemoryStore)
    // -----------------------------------------------------------------------

    #[cfg(not(target_arch = "wasm32"))]
    mod async_tests {
        use super::*;
        use cogzilla_zarr::{MemoryStore, select_variable};

        fn f32_le(vals: &[f32]) -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        fn f64_le(vals: &[f64]) -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        fn i64_le(vals: &[i64]) -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        fn u64_le(vals: &[u64]) -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        fn v2_array(shape: &[u64], chunks: &[u64], dtype: &str, fill: Value) -> Value {
            json!({
                "zarr_format": 2,
                "shape": shape,
                "chunks": chunks,
                "dtype": dtype,
                "compressor": null,
                "fill_value": fill,
                "order": "C",
                "filters": null
            })
        }

        fn insert_zmetadata(store: &mut MemoryStore, metadata: Value) {
            let doc = json!({
                "zarr_consolidated_format": 1,
                "metadata": metadata,
            });
            store.insert(".zmetadata", doc.to_string().into_bytes());
        }

        /// 2D `(y=2, x=2)` store.
        fn make_2d_store() -> MemoryStore {
            let mut store = MemoryStore::new();
            insert_zmetadata(
                &mut store,
                json!({
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": {},
                    "x/.zarray": v2_array(&[2], &[2], "<f8", Value::Null),
                    "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                    "y/.zarray": v2_array(&[2], &[2], "<f8", Value::Null),
                    "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                    "temp/.zarray": v2_array(&[2, 2], &[2, 2], "<f4", json!("NaN")),
                    "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
                }),
            );
            store.insert("x/0", f64_le(&[0.5, 1.5]));
            store.insert("y/0", f64_le(&[1.5, 0.5]));
            store.insert("temp/0.0", f32_le(&[1.0, 2.0, 3.0, 4.0]));
            store
        }

        /// 3D `(time=4, y=2, x=2)` store with CF time `"days since 2024-01-01"`.
        /// Pixel values at slice `t` are `[10*(t+1), 10*(t+1)+1, 10*(t+1)+2, 10*(t+1)+3]`.
        fn make_3d_cf_store() -> MemoryStore {
            let mut store = MemoryStore::new();
            insert_zmetadata(
                &mut store,
                json!({
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": {},
                    "time/.zarray": v2_array(&[4], &[4], "<f8", Value::Null),
                    "time/.zattrs": {
                        "_ARRAY_DIMENSIONS": ["time"],
                        "units": "days since 2024-01-01"
                    },
                    "x/.zarray": v2_array(&[2], &[2], "<f8", Value::Null),
                    "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                    "y/.zarray": v2_array(&[2], &[2], "<f8", Value::Null),
                    "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                    "temp/.zarray": v2_array(&[4, 2, 2], &[1, 2, 2], "<f4", json!("NaN")),
                    "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["time", "y", "x"] }
                }),
            );
            store.insert("time/0", f64_le(&[0.0, 1.0, 2.0, 3.0]));
            store.insert("x/0", f64_le(&[0.5, 1.5]));
            store.insert("y/0", f64_le(&[1.5, 0.5]));
            for t in 0..4usize {
                let base = ((t + 1) * 10) as f32;
                store.insert(
                    format!("temp/{t}.0.0"),
                    f32_le(&[base, base + 1.0, base + 2.0, base + 3.0]),
                );
            }
            store
        }

        /// 4D `(time=3, level=level_len, y=2, x=2)` store.
        fn make_4d_store(level_len: u64) -> MemoryStore {
            let mut store = MemoryStore::new();
            insert_zmetadata(
                &mut store,
                json!({
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": {},
                    "time/.zarray": v2_array(&[3], &[3], "<f8", Value::Null),
                    "time/.zattrs": {
                        "_ARRAY_DIMENSIONS": ["time"],
                        "units": "days since 2024-01-01"
                    },
                    "level/.zarray": v2_array(&[level_len], &[level_len], "<f8", Value::Null),
                    "level/.zattrs": { "_ARRAY_DIMENSIONS": ["level"] },
                    "x/.zarray": v2_array(&[2], &[2], "<f8", Value::Null),
                    "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                    "y/.zarray": v2_array(&[2], &[2], "<f8", Value::Null),
                    "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                    "temp/.zarray": v2_array(&[3, level_len, 2, 2], &[1, 1, 2, 2], "<f4", json!("NaN")),
                    "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["time", "level", "y", "x"] }
                }),
            );
            store.insert("time/0", f64_le(&[0.0, 10.0, 20.0]));
            let levels: Vec<f64> = (0..level_len).map(|i| 100.0 * ((i + 1) as f64)).collect();
            store.insert("level/0", f64_le(&levels));
            store.insert("x/0", f64_le(&[0.5, 1.5]));
            store.insert("y/0", f64_le(&[1.5, 0.5]));
            store
        }

        // -------------------------------------------------------------------
        // find_coord_meta
        // -------------------------------------------------------------------

        #[tokio::test]
        async fn find_coord_meta_prefers_group_then_falls_back_to_root() {
            let mut store = MemoryStore::new();
            insert_zmetadata(
                &mut store,
                json!({
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": {},
                    "root_only/.zarray": v2_array(&[2], &[2], "<f8", Value::Null),
                    "root_only/.zattrs": { "_ARRAY_DIMENSIONS": ["root_only"] },
                    "shared/.zarray": v2_array(&[2], &[2], "<f8", Value::Null),
                    "shared/.zattrs": { "_ARRAY_DIMENSIONS": ["shared"] },
                    "sub/.zgroup": { "zarr_format": 2 },
                    "sub/.zattrs": {},
                    "sub/shared/.zarray": v2_array(&[3], &[3], "<f8", Value::Null),
                    "sub/shared/.zattrs": { "_ARRAY_DIMENSIONS": ["shared"] }
                }),
            );
            let h = ZarrHierarchy::open(&store).await.unwrap();
            let sub = h.group(Some("sub")).unwrap();

            // Present in subgroup: picks subgroup array (shape [3]).
            let (meta, prefix) = find_coord_meta(&h, &sub, "shared");
            assert_eq!(meta.unwrap().shape, vec![3]);
            assert_eq!(prefix, "sub/shared");

            // Missing in subgroup, present in root: falls back to root (shape [2]).
            let (meta, prefix) = find_coord_meta(&h, &sub, "root_only");
            assert_eq!(meta.unwrap().shape, vec![2]);
            assert_eq!(prefix, "root_only");

            // Missing everywhere.
            let (meta, prefix) = find_coord_meta(&h, &sub, "missing");
            assert!(meta.is_none());
            assert!(prefix.is_empty());
        }

        // -------------------------------------------------------------------
        // coord_range_hint
        // -------------------------------------------------------------------

        #[tokio::test]
        async fn coord_range_hint_formats_numeric_int64_uint64_string_and_fallback() {
            let mut store = MemoryStore::new();
            insert_zmetadata(
                &mut store,
                json!({
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": {},
                    "num/.zarray": v2_array(&[3], &[3], "<f8", Value::Null),
                    "num/.zattrs": { "_ARRAY_DIMENSIONS": ["num"] },
                    "cf_num/.zarray": v2_array(&[3], &[3], "<f8", Value::Null),
                    "cf_num/.zattrs": { "_ARRAY_DIMENSIONS": ["cf_num"], "units": "days since 2024-01-01" },
                    "i64_coord/.zarray": v2_array(&[3], &[3], "<i8", Value::Null),
                    "i64_coord/.zattrs": { "_ARRAY_DIMENSIONS": ["i64_coord"], "units": "days since 2024-01-01" },
                    "u64_coord/.zarray": v2_array(&[3], &[3], "<u8", Value::Null),
                    "u64_coord/.zattrs": { "_ARRAY_DIMENSIONS": ["u64_coord"], "units": "days since 2024-01-01" },
                    "str_coord/.zarray": v2_array(&[3], &[3], "|S3", Value::Null),
                    "str_coord/.zattrs": { "_ARRAY_DIMENSIONS": ["str_coord"] }
                }),
            );
            // Unsorted numeric values to verify min/max computation.
            store.insert("num/0", f64_le(&[20.0, 5.0, 12.5]));
            store.insert("cf_num/0", f64_le(&[0.0, 1.0, 2.0]));
            store.insert("i64_coord/0", i64_le(&[10, 0, 5]));
            store.insert("u64_coord/0", u64_le(&[0, 3, 6]));
            store.insert("str_coord/0", b"redgrnblu".to_vec());

            let h = ZarrHierarchy::open(&store).await.unwrap();
            let g = h.group(None).unwrap();

            assert_eq!(
                coord_range_hint(&store, &g, "num", 3, false).await,
                "[5..20] (len=3)"
            );
            assert_eq!(
                coord_range_hint(&store, &g, "cf_num", 3, false).await,
                "[0..2] (len=3)"
            );
            let cf_iso = coord_range_hint(&store, &g, "cf_num", 3, true).await;
            assert!(
                cf_iso.contains("2024-01-01") && cf_iso.contains("2024-01-03") && cf_iso.ends_with("(len=3)"),
                "unexpected cf_iso hint: {cf_iso}"
            );

            assert_eq!(
                coord_range_hint(&store, &g, "i64_coord", 3, false).await,
                "[0..10] (len=3)"
            );
            let i64_iso = coord_range_hint(&store, &g, "i64_coord", 3, true).await;
            assert!(
                i64_iso.contains("2024-01-01") && i64_iso.contains("2024-01-11"),
                "unexpected i64_iso hint: {i64_iso}"
            );

            assert_eq!(
                coord_range_hint(&store, &g, "u64_coord", 3, false).await,
                "[0..6] (len=3)"
            );
            let u64_iso = coord_range_hint(&store, &g, "u64_coord", 3, true).await;
            assert!(
                u64_iso.contains("2024-01-01") && u64_iso.contains("2024-01-07"),
                "unexpected u64_iso hint: {u64_iso}"
            );

            assert_eq!(
                coord_range_hint(&store, &g, "str_coord", 3, true).await,
                "[\"red\"..\"blu\"] (len=3)"
            );

            // Missing coordinate array falls back to index range.
            assert_eq!(
                coord_range_hint(&store, &g, "absent", 5, true).await,
                "indices [0..4] (len=5)"
            );
            assert_eq!(
                coord_range_hint(&store, &g, "absent", 0, true).await,
                "indices [0..0] (len=0)"
            );
        }

        // -------------------------------------------------------------------
        // resolve_non_spatial_slices_parts
        // -------------------------------------------------------------------

        #[tokio::test]
        async fn resolve_non_spatial_slices_2d_and_errors() {
            let store = make_2d_store();
            let h = ZarrHierarchy::open(&store).await.unwrap();
            let g = h.group(None).unwrap();
            let sv = select_variable(&h, None, Some("temp")).unwrap();

            let pinned = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                var_name: &sv.name,
                rank: sv.meta.rank(),
                dims: &sv.dims,
                sel_params: &[],
                isel_params: &[],
                bidx_0based: None,
                decode_times: true,
            })
            .await
            .unwrap();
            assert!(pinned.is_empty());

            // Spatial dim in sel is rejected.
            let err = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                var_name: &sv.name,
                rank: sv.meta.rank(),
                dims: &sv.dims,
                sel_params: &["x=0.5".to_string()],
                isel_params: &[],
                bidx_0based: None,
                decode_times: true,
            })
            .await
            .unwrap_err();
            assert!(err.to_string().contains("unknown or spatial dimension"));

            // Range syntax without temporal_op is rejected.
            let err = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                var_name: &sv.name,
                rank: sv.meta.rank(),
                dims: &sv.dims,
                sel_params: &["time=0..2".to_string()],
                isel_params: &[],
                bidx_0based: None,
                decode_times: true,
            })
            .await
            .unwrap_err();
            assert!(err.to_string().contains("requires 'temporal_op'"));
        }

        #[tokio::test]
        async fn resolve_non_spatial_slices_3d_bidx_and_cf_sel() {
            let store = make_3d_cf_store();
            let h = ZarrHierarchy::open(&store).await.unwrap();
            let g = h.group(None).unwrap();
            let sv = select_variable(&h, None, Some("temp")).unwrap();

            // Default 3D slice without sel -> bidx_0based.unwrap_or(0).
            let pinned_default = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                var_name: &sv.name,
                rank: sv.meta.rank(),
                dims: &sv.dims,
                sel_params: &[],
                isel_params: &[],
                bidx_0based: None,
                decode_times: true,
            })
            .await
            .unwrap();
            assert_eq!(pinned_default, vec![(0, 0)]);

            let pinned_bidx = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                var_name: &sv.name,
                rank: sv.meta.rank(),
                dims: &sv.dims,
                sel_params: &[],
                isel_params: &[],
                bidx_0based: Some(2),
                decode_times: true,
            })
            .await
            .unwrap();
            assert_eq!(pinned_bidx, vec![(0, 2)]);

            // CF ISO date selection resolves to index 2 ("2024-01-03").
            let pinned_iso = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                var_name: &sv.name,
                rank: sv.meta.rank(),
                dims: &sv.dims,
                sel_params: &["time=2024-01-03".to_string()],
                isel_params: &[],
                bidx_0based: None,
                decode_times: true,
            })
            .await
            .unwrap();
            assert_eq!(pinned_iso, vec![(0, 2)]);

            // Multi-value sel (repeated dim params) rejected for single-band raster op.
            let err = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                var_name: &sv.name,
                rank: sv.meta.rank(),
                dims: &sv.dims,
                sel_params: &["time=0".to_string(), "time=2".to_string()],
                isel_params: &[],
                bidx_0based: None,
                decode_times: false,
            })
            .await
            .unwrap_err();
            assert!(err.to_string().contains("requires a single pinned value"));
        }

        #[tokio::test]
        async fn resolve_non_spatial_slices_4d_pinning_and_size1_auto_pin() {
            // 4D with level_len = 2: requires explicit sel for both time and level.
            let store = make_4d_store(2);
            let h = ZarrHierarchy::open(&store).await.unwrap();
            let g = h.group(None).unwrap();
            let sv = select_variable(&h, None, Some("temp")).unwrap();

            let pinned = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                var_name: &sv.name,
                rank: sv.meta.rank(),
                dims: &sv.dims,
                sel_params: &["time=10".to_string(), "level=200".to_string()],
                isel_params: &[],
                bidx_0based: None,
                decode_times: false,
            })
            .await
            .unwrap();
            assert_eq!(pinned, vec![(0, 1), (1, 1)]);

            // Missing level reports range hint in error.
            let err = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                var_name: &sv.name,
                rank: sv.meta.rank(),
                dims: &sv.dims,
                sel_params: &["time=10".to_string()],
                isel_params: &[],
                bidx_0based: None,
                decode_times: false,
            })
            .await
            .unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains("requires 'sel' pinning"), "got: {msg}");
            assert!(msg.contains("level [100..200] (len=2)"), "got: {msg}");

            // 4D with level_len = 1: size-1 dimension is auto-pinned to 0.
            let store1 = make_4d_store(1);
            let h1 = ZarrHierarchy::open(&store1).await.unwrap();
            let g1 = h1.group(None).unwrap();
            let sv1 = select_variable(&h1, None, Some("temp")).unwrap();
            let pinned1 = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
                store: &store1,
                hierarchy: &h1,
                group: &g1,
                var_name: &sv1.name,
                rank: sv1.meta.rank(),
                dims: &sv1.dims,
                sel_params: &["time=20".to_string()],
                isel_params: &[],
                bidx_0based: None,
                decode_times: false,
            })
            .await
            .unwrap();
            assert_eq!(pinned1, vec![(0, 2), (1, 0)]);

            // Direct `isel_params` pinning works alongside `sel_params` and validates bounds/conflicts.
            let pinned_mixed = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                var_name: &sv.name,
                rank: sv.meta.rank(),
                dims: &sv.dims,
                sel_params: &["level=200".to_string()],
                isel_params: &[("time".to_string(), 2)],
                bidx_0based: None,
                decode_times: false,
            })
            .await
            .unwrap();
            assert_eq!(pinned_mixed, vec![(0, 2), (1, 1)]);

            let err_oob = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                var_name: &sv.name,
                rank: sv.meta.rank(),
                dims: &sv.dims,
                sel_params: &["level=100".to_string()],
                isel_params: &[("time".to_string(), 99)],
                bidx_0based: None,
                decode_times: false,
            })
            .await
            .unwrap_err();
            assert!(err_oob.to_string().contains("out of bounds"));

            let err_conflict = resolve_non_spatial_slices_parts(&ZarrNonSpatialSliceParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                var_name: &sv.name,
                rank: sv.meta.rank(),
                dims: &sv.dims,
                sel_params: &["time=10".to_string(), "level=100".to_string()],
                isel_params: &[("time".to_string(), 1)],
                bidx_0based: None,
                decode_times: false,
            })
            .await
            .unwrap_err();
            assert!(err_conflict.to_string().contains("both 'sel' and 'isel'"));
        }

        // -------------------------------------------------------------------
        // resolve_temporal_axis_and_slices
        // -------------------------------------------------------------------

        #[tokio::test]
        async fn resolve_temporal_axis_rejects_2d_and_zero_length() {
            let store = make_2d_store();
            let h = ZarrHierarchy::open(&store).await.unwrap();
            let g = h.group(None).unwrap();
            let sv = select_variable(&h, None, Some("temp")).unwrap();

            let err = resolve_temporal_axis_and_slices(&store, &h, &g, &sv, &[], true, true)
                .await
                .unwrap_err();
            assert!(err.to_string().contains("requires at least a 3-D array"));

            // Zero-length temporal dimension.
            let mut zstore = MemoryStore::new();
            insert_zmetadata(
                &mut zstore,
                json!({
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": {},
                    "x/.zarray": v2_array(&[2], &[2], "<f8", Value::Null),
                    "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                    "y/.zarray": v2_array(&[2], &[2], "<f8", Value::Null),
                    "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                    "temp/.zarray": v2_array(&[0, 2, 2], &[1, 2, 2], "<f4", json!("NaN")),
                    "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["time", "y", "x"] }
                }),
            );
            let zh = ZarrHierarchy::open(&zstore).await.unwrap();
            let zg = zh.group(None).unwrap();
            let zsv = select_variable(&zh, None, Some("temp")).unwrap();
            let err = resolve_temporal_axis_and_slices(&zstore, &zh, &zg, &zsv, &[], true, true)
                .await
                .unwrap_err();
            assert!(err.to_string().contains("has length 0"));
        }

        #[tokio::test]
        async fn resolve_temporal_axis_3d_cf_range_and_discrete_sel() {
            let store = make_3d_cf_store();
            let h = ZarrHierarchy::open(&store).await.unwrap();
            let g = h.group(None).unwrap();
            let sv = select_variable(&h, None, Some("temp")).unwrap();

            // Full axis with decode_times=true.
            let full = resolve_temporal_axis_and_slices(&store, &h, &g, &sv, &[], true, true)
                .await
                .unwrap();
            assert_eq!(full.time_axis, 0);
            assert_eq!(full.time_dim_name, "time");
            assert!(full.pinned.is_empty());
            assert_eq!(full.raw_slices.len(), 4);
            assert!(full.cf_time.is_some());
            assert!(full.time_labels[&0].as_str().unwrap().starts_with("2024-01-01"));

            // ISO range selection.
            let ranged = resolve_temporal_axis_and_slices(
                &store,
                &h,
                &g,
                &sv,
                &["time=2024-01-02..2024-01-03".to_string()],
                true,
                true,
            )
            .await
            .unwrap();
            assert_eq!(ranged.raw_slices, vec![(1, 1.0), (2, 2.0)]);

            // Numeric discrete selection with decode_times=false.
            let discrete = resolve_temporal_axis_and_slices(
                &store,
                &h,
                &g,
                &sv,
                &["time=0".to_string(), "time=3".to_string()],
                false,
                true,
            )
            .await
            .unwrap();
            assert_eq!(discrete.raw_slices, vec![(0, 0.0), (3, 3.0)]);
            assert!(discrete.cf_time.is_none());
            assert_eq!(discrete.time_labels[&3], json!(3.0));
        }

        #[tokio::test]
        async fn resolve_temporal_axis_int64_uint64_string_and_unlabeled_coords() {
            // Int64 & Uint64 coordinate arrays.
            for (dtype, raw_bytes, expected_label_1) in [
                ("<i8", i64_le(&[10, 20, 30]), json!(20_i64)),
                ("<u8", u64_le(&[10, 20, 30]), json!(20_u64)),
            ] {
                let mut store = MemoryStore::new();
                insert_zmetadata(
                    &mut store,
                    json!({
                        ".zgroup": { "zarr_format": 2 },
                        ".zattrs": {},
                        "time/.zarray": v2_array(&[3], &[3], dtype, Value::Null),
                        "time/.zattrs": { "_ARRAY_DIMENSIONS": ["time"] },
                        "x/.zarray": v2_array(&[2], &[2], "<f8", Value::Null),
                        "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                        "y/.zarray": v2_array(&[2], &[2], "<f8", Value::Null),
                        "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                        "temp/.zarray": v2_array(&[3, 2, 2], &[1, 2, 2], "<f4", json!("NaN")),
                        "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["time", "y", "x"] }
                    }),
                );
                store.insert("time/0", raw_bytes);
                let h = ZarrHierarchy::open(&store).await.unwrap();
                let g = h.group(None).unwrap();
                let sv = select_variable(&h, None, Some("temp")).unwrap();

                let res = resolve_temporal_axis_and_slices(
                    &store,
                    &h,
                    &g,
                    &sv,
                    &["time=10..20".to_string()],
                    false,
                    true,
                )
                .await
                .unwrap();
                assert_eq!(res.raw_slices, vec![(0, 10.0), (1, 20.0)]);
                assert_eq!(res.time_labels[&1], expected_label_1);
            }

            // String coordinate array.
            let mut sstore = MemoryStore::new();
            insert_zmetadata(
                &mut sstore,
                json!({
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": {},
                    "band/.zarray": v2_array(&[3], &[3], "|S3", Value::Null),
                    "band/.zattrs": { "_ARRAY_DIMENSIONS": ["band"] },
                    "x/.zarray": v2_array(&[2], &[2], "<f8", Value::Null),
                    "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                    "y/.zarray": v2_array(&[2], &[2], "<f8", Value::Null),
                    "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                    "temp/.zarray": v2_array(&[3, 2, 2], &[1, 2, 2], "<f4", json!("NaN")),
                    "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["band", "y", "x"] }
                }),
            );
            sstore.insert("band/0", b"redgrnblu".to_vec());
            let sh = ZarrHierarchy::open(&sstore).await.unwrap();
            let sg = sh.group(None).unwrap();
            let ssv = select_variable(&sh, None, Some("temp")).unwrap();

            // require_numeric_time=true rejects string coord.
            let err = resolve_temporal_axis_and_slices(&sstore, &sh, &sg, &ssv, &[], false, true)
                .await
                .unwrap_err();
            assert!(err.to_string().contains("requires a numeric or CF time axis"));

            // require_numeric_time=false accepts string coord and discrete sel.
            let res = resolve_temporal_axis_and_slices(
                &sstore,
                &sh,
                &sg,
                &ssv,
                &["band=red".to_string(), "band=blu".to_string()],
                false,
                false,
            )
            .await
            .unwrap();
            assert_eq!(res.raw_slices, vec![(0, 0.0), (2, 1.0)]);
            assert_eq!(res.time_labels[&0], json!("red"));
            assert_eq!(res.time_labels[&2], json!("blu"));

            // Range syntax on string coord rejected.
            let err = resolve_temporal_axis_and_slices(
                &sstore,
                &sh,
                &sg,
                &ssv,
                &["band=red..blu".to_string()],
                false,
                false,
            )
            .await
            .unwrap_err();
            assert!(err.to_string().contains("not supported on string coordinate"));

            // Missing 1D coordinate array: no sel falls back to 0..depth; sel returns error.
            let mut ustore = MemoryStore::new();
            insert_zmetadata(
                &mut ustore,
                json!({
                    ".zgroup": { "zarr_format": 2 },
                    ".zattrs": {},
                    "x/.zarray": v2_array(&[2], &[2], "<f8", Value::Null),
                    "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                    "y/.zarray": v2_array(&[2], &[2], "<f8", Value::Null),
                    "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                    "temp/.zarray": v2_array(&[3, 2, 2], &[1, 2, 2], "<f4", json!("NaN")),
                    "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["step", "y", "x"] }
                }),
            );
            let uh = ZarrHierarchy::open(&ustore).await.unwrap();
            let ug = uh.group(None).unwrap();
            let usv = select_variable(&uh, None, Some("temp")).unwrap();

            let fallback =
                resolve_temporal_axis_and_slices(&ustore, &uh, &ug, &usv, &[], false, true)
                    .await
                    .unwrap();
            assert_eq!(fallback.raw_slices, vec![(0, 0.0), (1, 1.0), (2, 2.0)]);
            assert_eq!(fallback.time_labels[&2], json!(2));

            let err = resolve_temporal_axis_and_slices(
                &ustore,
                &uh,
                &ug,
                &usv,
                &["step=1".to_string()],
                false,
                true,
            )
            .await
            .unwrap_err();
            assert!(err.to_string().contains("has no 1D coordinate array"));
        }

        #[tokio::test]
        async fn resolve_temporal_axis_4d_disambiguation_and_errors() {
            let store = make_4d_store(2);
            let h = ZarrHierarchy::open(&store).await.unwrap();
            let g = h.group(None).unwrap();
            let sv = select_variable(&h, None, Some("temp")).unwrap();

            // Varying two non-spatial dims is rejected.
            let err = resolve_temporal_axis_and_slices(
                &store,
                &h,
                &g,
                &sv,
                &["time=0..20".to_string(), "level=100..200".to_string()],
                false,
                true,
            )
            .await
            .unwrap_err();
            assert!(err
                .to_string()
                .contains("can only vary along a single non-spatial dimension"));

            // Varying `level` while pinning `time` selects `level` (axis 1) as temporal axis.
            let on_level = resolve_temporal_axis_and_slices(
                &store,
                &h,
                &g,
                &sv,
                &["level=100..200".to_string(), "time=10".to_string()],
                false,
                true,
            )
            .await
            .unwrap();
            assert_eq!(on_level.time_axis, 1);
            assert_eq!(on_level.time_dim_name, "level");
            assert_eq!(on_level.pinned, vec![(0, 1)]);
            assert_eq!(on_level.raw_slices, vec![(0, 100.0), (1, 200.0)]);

            // Pinning `level` without range sel defaults to unpinned `time` (axis 0).
            let on_time = resolve_temporal_axis_and_slices(
                &store,
                &h,
                &g,
                &sv,
                &["level=200".to_string()],
                false,
                true,
            )
            .await
            .unwrap();
            assert_eq!(on_time.time_axis, 0);
            assert_eq!(on_time.pinned, vec![(1, 1)]);
            assert_eq!(on_time.raw_slices.len(), 3);

            // Leaving non-temporal dim unpinned with len > 1 is rejected.
            let err = resolve_temporal_axis_and_slices(&store, &h, &g, &sv, &[], false, true)
                .await
                .unwrap_err();
            assert!(err
                .to_string()
                .contains("requires 'sel' pinning for all non-temporal dimensions"));
        }

        // -------------------------------------------------------------------
        // resolve_zarr_selection & read_zarr_window
        // -------------------------------------------------------------------

        #[tokio::test]
        async fn resolve_zarr_selection_single_temporal_harmonic_and_validation() {
            let store = make_3d_cf_store();
            let h = ZarrHierarchy::open(&store).await.unwrap();
            let g = h.group(None).unwrap();
            let sv = select_variable(&h, None, Some("temp")).unwrap();

            // trend_unit without temporal_op -> error.
            let err = resolve_zarr_selection(&ZarrSelectionParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                sel_var: &sv,
                sel_params: &[],
                isel_params: &[],
                bidx_0based: None,
                decode_times: true,
                temporal_op: None,
                trend_unit: Some("days"),
                threshold_explicit: None,
            })
            .await
            .unwrap_err();
            assert!(err.to_string().contains("requires 'temporal_op'"));

            // Single selection.
            let single = resolve_zarr_selection(&ZarrSelectionParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                sel_var: &sv,
                sel_params: &[],
                isel_params: &[],
                bidx_0based: Some(1),
                decode_times: true,
                temporal_op: None,
                trend_unit: None,
                threshold_explicit: None,
            })
            .await
            .unwrap();
            assert!(!single.is_temporal());
            assert_eq!(single.single_band_idx(), Some(1));

            // Temporal mean.
            let mean = resolve_zarr_selection(&ZarrSelectionParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                sel_var: &sv,
                sel_params: &[],
                isel_params: &[],
                bidx_0based: None,
                decode_times: true,
                temporal_op: Some("mean"),
                trend_unit: None,
                threshold_explicit: None,
            })
            .await
            .unwrap();
            match mean {
                ZarrBandSelection::Temporal(plan) => {
                    assert_eq!(plan.op, TemporalOp::Mean);
                    assert_eq!(plan.time_axis, 0);
                    assert_eq!(plan.slices.len(), 4);
                    assert!(plan.params.harmonic_omega.is_none());
                }
                other => panic!("expected Temporal, got {other:?}"),
            }

            // Harmonic op populates finite positive harmonic_omega when CF time is decoded.
            let harm = resolve_zarr_selection(&ZarrSelectionParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                sel_var: &sv,
                sel_params: &[],
                isel_params: &[],
                bidx_0based: None,
                decode_times: true,
                temporal_op: Some("harmonic_amp"),
                trend_unit: Some("days"),
                threshold_explicit: None,
            })
            .await
            .unwrap();
            match harm {
                ZarrBandSelection::Temporal(plan) => {
                    assert_eq!(plan.op, TemporalOp::HarmonicAmp);
                    let omega = plan.params.harmonic_omega.expect("harmonic_omega");
                    assert!(omega.is_finite() && omega > 0.0);
                }
                other => panic!("expected Temporal, got {other:?}"),
            }

            // count_above without explicit threshold fails validation; with threshold succeeds.
            let err = resolve_zarr_selection(&ZarrSelectionParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                sel_var: &sv,
                sel_params: &[],
                isel_params: &[],
                bidx_0based: None,
                decode_times: true,
                temporal_op: Some("count_above"),
                trend_unit: None,
                threshold_explicit: None,
            })
            .await
            .unwrap_err();
            assert!(err.to_string().contains("threshold"));

            let count_ok = resolve_zarr_selection(&ZarrSelectionParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                sel_var: &sv,
                sel_params: &[],
                isel_params: &[],
                bidx_0based: None,
                decode_times: true,
                temporal_op: Some("count_above"),
                trend_unit: None,
                threshold_explicit: Some(25.0),
            })
            .await
            .unwrap();
            match count_ok {
                ZarrBandSelection::Temporal(plan) => {
                    assert_eq!(plan.op, TemporalOp::CountAbove);
                    assert_eq!(plan.params.threshold, Some(25.0));
                }
                other => panic!("expected Temporal, got {other:?}"),
            }
        }

        #[tokio::test]
        async fn read_zarr_window_reads_single_and_temporal_and_records_metrics() {
            let store = make_3d_cf_store();
            let h = ZarrHierarchy::open(&store).await.unwrap();
            let g = h.group(None).unwrap();
            let sv = select_variable(&h, None, Some("temp")).unwrap();
            let caches = ZarrCaches::new();
            let caps = ZarrCaps::default();

            // Single slice t=2 -> [30, 31, 32, 33].
            let single = ZarrBandSelection::Single(vec![(0, 2)]);
            let wb_single = read_zarr_window(&ZarrWindowReadParams {
                store: &store,
                caches: &caches,
                sel_var: &sv,
                selection: &single,
                x0: 0,
                y0: 0,
                x1: 2,
                y1: 2,
                max_concurrency: 4,
                caps: &caps,
                nodata: None,
                unscale: false,
                gpu: None,
            })
            .await
            .unwrap();
            assert_eq!(wb_single.blocks.len(), 1);
            match &wb_single.blocks[0].as_ref().expect("decoded block").data {
                cogzilla_raster::BandData::F32(slab) => {
                    assert_eq!(slab.as_slice(), &[30.0, 31.0, 32.0, 33.0]);
                }
                other => panic!("expected BandData::F32, got {other:?}"),
            }

            // Temporal mean across all 4 slices: mean(10, 20, 30, 40) = 25 -> [25, 26, 27, 28].
            let temporal = resolve_zarr_selection(&ZarrSelectionParams {
                store: &store,
                hierarchy: &h,
                group: &g,
                sel_var: &sv,
                sel_params: &[],
                isel_params: &[],
                bidx_0based: None,
                decode_times: true,
                temporal_op: Some("mean"),
                trend_unit: None,
                threshold_explicit: None,
            })
            .await
            .unwrap();
            let wb_temp = read_zarr_window(&ZarrWindowReadParams {
                store: &store,
                caches: &caches,
                sel_var: &sv,
                selection: &temporal,
                x0: 0,
                y0: 0,
                x1: 2,
                y1: 2,
                max_concurrency: 4,
                caps: &caps,
                nodata: None,
                unscale: false,
                gpu: None,
            })
            .await
            .unwrap();
            assert_eq!(wb_temp.blocks.len(), 1);
            match &wb_temp.blocks[0].as_ref().expect("decoded temporal block").data {
                cogzilla_raster::BandData::F64(vals) => {
                    assert_eq!(vals.as_ref(), &[25.0, 26.0, 27.0, 28.0]);
                }
                other => panic!("expected BandData::F64, got {other:?}"),
            }

            let mut empty_read = ZarrWindowReadParams {
                store: &store,
                caches: &caches,
                sel_var: &sv,
                selection: &temporal,
                x0: 1,
                y0: 0,
                x1: 1,
                y1: 2,
                max_concurrency: 4,
                caps: &caps,
                nodata: None,
                unscale: false,
                gpu: None,
            };
            assert!(read_zarr_window(&empty_read).await.unwrap().blocks.is_empty());

            let ZarrBandSelection::Temporal(plan) = &temporal else {
                panic!("expected temporal selection");
            };
            let mut invalid = plan.clone();
            invalid.pinned.push((invalid.time_axis, 0));
            let invalid = ZarrBandSelection::Temporal(invalid);
            empty_read.selection = &invalid;
            assert!(matches!(
                read_zarr_window(&empty_read).await,
                Err(ZarrError::InvalidSelection { .. })
            ));

            // The two non-empty reads each record one present block.
            let snap = caches.metrics.snapshot();
            assert_eq!(snap.chunks_fetched, 2);
            assert!(snap.bytes_decoded > 0);
        }
    }
}
