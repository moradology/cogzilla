//! Zarr algorithm specs, non-spatial slice resolution, temporal reduction planning, and window reads.

use std::collections::HashMap;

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
    /// [`crate::algorithms::resolve_dem_spec`] (#848 dedup).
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
    /// authoritative [`resolve_dem_spec`] table (#848).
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
    pub has_expression: bool,
    pub has_algorithm: bool,
    pub has_colormap_override: bool,
    pub has_color_formula: bool,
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
            has_expression: false,
            has_algorithm: false,
            has_colormap_override: false,
            has_color_formula: false,
        }
    }
}

/// Normalize [`ZarrRenderOpts`] presence booleans from the authoritative [`ZarrRenderSpec`] so
/// fast-path and wide-f64 shortcuts can never silently drop a requested expression, algorithm,
/// custom colormap, or color formula when a caller leaves the redundant flags at their defaults.
pub(crate) fn normalize_render_opts(
    opts: &ZarrRenderOpts,
    spec: &ZarrRenderSpec,
) -> ZarrRenderOpts {
    let mut normalized = opts.clone();
    normalized.has_expression |= spec.expr.is_some();
    normalized.has_algorithm |= spec.alg.is_some();
    normalized.has_colormap_override |= spec.custom_cmap.is_some();
    normalized.has_color_formula |= spec.color_formula.is_some();
    normalized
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

    if rank == 2 {
        return Ok(Vec::new());
    }

    let mut pinned = Vec::with_capacity(dims.non_spatial.len());
    let mut missing: Vec<(String, u64)> = Vec::new();

    for ns in &dims.non_spatial {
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
            bidx_0based,
            decode_times,
        })
        .await?;
        return Ok(ZarrBandSelection::Single(pinned));
    };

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
            cogzilla_zarr::TemporalWindowRequest::new(
                &sel_var.store_prefix,
                sel_var.meta,
                &sel_var.dims,
                plan.op,
                &plan.slices,
                cogzilla_zarr::PixelWindow::new(x0, y0, x1, y1),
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
