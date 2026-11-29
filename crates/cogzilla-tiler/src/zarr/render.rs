//! Zarr selection, temporal reduction, GPU dispatch, and raster encoding pipeline.
//!
//! Pure library module decoupled from HTTP query parsing (`ZarrQuery` / `hyper`) and
//! generic over [`cogzilla_zarr::ZarrStore`]. Uses [`crate::algorithms::resolve_dem_spec`]
//! as the single authoritative DEM algorithm resolver (#848).

use std::collections::HashMap;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_kernel::geotiff::{
    GeoTiffWriteOptions, encode_geotiff_f32_with_options, encode_geotiff_rgba_with_options,
    write_geotiff_typed_f32_chw_with_options, write_geotiff_typed_f64_with_options,
};
use cogzilla_kernel::{
    BandSource, ColorFormula, ColormapName, CustomColormap, DemAlgorithm, DemStencil3x3,
    ExprProgram, OutputFormat, ResampleMode, SingleBandStyle, SpeckleAlgorithm, SpectralExpr,
    encode_npy_typed, encode_npy_typed_f64, encode_terrain_pixel, eval_dem_stencil,
    eval_tpi_windowed,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::{ComplexMode, SampleType};
use cogzilla_zarr::{
    ArrangedDims, ArrayMeta, CfTimeUnits, CoordValues, GroupView, MAX_THEIL_SEN_SLICES,
    SelectedVariable, TemporalCubeGpu, TemporalOp, TemporalParams, TemporalSlice, TrendUnit,
    ZarrCaps, ZarrError, ZarrGeo, ZarrHierarchy, ZarrStore, ZarrWindowBlocks,
    harmonic_angular_freq, normalize_temporal_slices, parse_sel_params, parse_temporal_op,
    read_chunk_window_with_slices_and_caps, read_coord_1d_values,
    read_temporal_window_nd_with_caps_and_gpu, resolve_sel_indices, resolve_sel_indices_values,
    resolve_sel_range_indices, resolve_trend_unit,
};
use cogzilla_zonal::PolygonMask;
use serde_json::{Value, json};

use crate::algorithms::{AlgorithmId, DemParams, lookup_algorithm, resolve_dem_spec};
use crate::cog::EngineStats;
use crate::encode::encode_rgba_output;
use crate::gpu::{
    GpuBackend, GpuBboxBands, GpuBboxOutput, GpuBboxResult, MultiBandSlabKey, SlabKey,
    ZarrGpuSourceKey,
};
use crate::zarr::cache::ZarrCaches;
use crate::zarr::grid::{BuiltZarrRectCoords, build_zarr_rect_coords};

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
                Ok(Self::Speckle(
                    id.to_speckle_algorithm(speckle_window, speckle_looks, speckle_to_db)
                        .expect("speckle AlgorithmId"),
                ))
            }
            AlgorithmId::Isobands => Ok(Self::Vector("isobands")),
            AlgorithmId::Polygonize => Ok(Self::Vector("polygonize")),
            _ => Err(ZarrError::InvalidSelection {
                detail: format!("algorithm '{raw_name}' is not supported on single-band /zarr/*"),
            }),
        }
    }
}

/// Compiled expression, algorithm, custom colormap, and color formula for a Zarr render.
#[derive(Clone, Default)]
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
    pub nodata: Option<f32>,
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
            CoordValues::String(strs) if !strs.is_empty() => {
                return format!(
                    "[{:?}..{:?}] (len={len})",
                    strs.first().unwrap(),
                    strs.last().unwrap()
                );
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
            _ => {}
        }
    }
    format!("indices [0..{}] (len={len})", len.saturating_sub(1))
}

#[allow(clippy::too_many_arguments)]
pub async fn resolve_non_spatial_slices_parts<Z: ZarrStore>(
    store: &Z,
    hierarchy: &ZarrHierarchy,
    group: &GroupView<'_>,
    var_name: &str,
    rank: usize,
    dims: &ArrangedDims,
    sel_params: &[String],
    bidx_0based: Option<u64>,
    decode_times: bool,
) -> Result<Vec<(usize, u64)>, ZarrError> {
    let specs = if sel_params.is_empty() {
        Vec::new()
    } else {
        parse_sel_params(sel_params)?
    };

    for spec in &specs {
        if spec.values.iter().any(|v| v.contains("..")) {
            return Err(ZarrError::InvalidSel {
                detail: "sel range syntax '..' requires ?temporal_op=...".into(),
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
                        "dimension {dim:?} matched {} slices via sel=; single-band raster route requires a single pinned value",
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
                "{}D variable {:?} requires ?sel= pinning for all non-spatial dimensions; missing: {}",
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

#[allow(clippy::too_many_arguments)]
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

    let time_ns = sel_var
        .dims
        .non_spatial
        .iter()
        .find(|ns| ns.axis == time_axis)
        .expect("resolved time_axis in non_spatial");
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
                "{}D variable {:?} requires ?sel= pinning for all non-temporal dimensions; missing: {}",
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

#[allow(clippy::too_many_arguments)]
pub async fn resolve_zarr_selection<Z: ZarrStore>(
    store: &Z,
    hierarchy: &ZarrHierarchy,
    group: &GroupView<'_>,
    sel_var: &SelectedVariable<'_>,
    sel_params: &[String],
    bidx_0based: Option<u64>,
    decode_times: bool,
    temporal_op: Option<&str>,
    trend_unit: Option<&str>,
    threshold_explicit: Option<f64>,
) -> Result<ZarrBandSelection, ZarrError> {
    let parsed_op = temporal_op.map(parse_temporal_op).transpose()?;
    let parsed_unit = trend_unit.map(TrendUnit::parse).transpose()?;

    let Some(op) = parsed_op else {
        if parsed_unit.is_some() {
            return Err(ZarrError::InvalidSelection {
                detail: "parameter 'trend_unit' requires ?temporal_op=...".into(),
            });
        }
        let pinned = resolve_non_spatial_slices_parts(
            store,
            hierarchy,
            group,
            &sel_var.name,
            sel_var.meta.rank(),
            &sel_var.dims,
            sel_params,
            bidx_0based,
            decode_times,
        )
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

#[allow(clippy::too_many_arguments)]
pub async fn read_zarr_window<Z: ZarrStore>(
    store: &Z,
    caches: &ZarrCaches,
    sel_var: &SelectedVariable<'_>,
    selection: &ZarrBandSelection,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    max_concurrency: usize,
    caps: &ZarrCaps,
    nodata: Option<f32>,
    unscale: bool,
    gpu: Option<&dyn TemporalCubeGpu>,
) -> Result<ZarrWindowBlocks, ZarrError> {
    let wb = match selection {
        ZarrBandSelection::Single(pinned) => {
            read_chunk_window_with_slices_and_caps(
                store,
                &sel_var.store_prefix,
                sel_var.meta,
                &sel_var.dims,
                pinned,
                x0,
                y0,
                x1,
                y1,
                max_concurrency,
                caps,
            )
            .await?
        }
        ZarrBandSelection::Temporal(plan) => {
            read_temporal_window_nd_with_caps_and_gpu(
                store,
                &sel_var.store_prefix,
                sel_var.meta,
                &sel_var.dims,
                plan.time_axis,
                &plan.pinned,
                plan.op,
                &plan.params,
                &plan.slices,
                x0,
                y0,
                x1,
                y1,
                max_concurrency,
                caps,
                effective_zarr_nodata(sel_var.meta.dtype, nodata).map(f64::from),
                unscale,
                gpu,
            )
            .await?
        }
    };
    caches.record_window_metrics(&wb);
    Ok(wb)
}

#[inline]
pub fn effective_zarr_nodata(dtype: SampleType, nodata: Option<f32>) -> Option<f32> {
    nodata.map(|nd| {
        if dtype == SampleType::Float16 && !nd.is_nan() {
            cogzilla_codec::quantize_f16_nodata(nd)
        } else {
            nd
        }
    })
}

pub fn zarr_wide_f64_dtype(
    meta: &ArrayMeta,
    opts: &ZarrRenderOpts,
    selection: &ZarrBandSelection,
) -> Option<SampleType> {
    if !meta.dtype.needs_f64()
        || selection.is_temporal()
        || opts.has_expression
        || opts.has_algorithm
        || opts.rescale.is_some()
        || opts.colormap_explicit
        || opts.has_colormap_override
        || opts.has_color_formula
    {
        return None;
    }
    if opts.unscale && meta.scale_offset().is_some() {
        Some(SampleType::Float64)
    } else {
        Some(meta.dtype)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_zarr_f64_plane(
    vals: &[f64],
    out_w: u32,
    out_h: u32,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    out_dtype: SampleType,
    return_mask: bool,
    tiff_options: GeoTiffWriteOptions,
    fmt: OutputFormat,
) -> Bytes {
    match fmt {
        OutputFormat::Npy => encode_npy_typed_f64(
            vals,
            1,
            out_h as usize,
            out_w as usize,
            out_dtype,
            None,
            return_mask,
        ),
        OutputFormat::RawF32 => write_geotiff_typed_f64_with_options(
            vals,
            1,
            out_w,
            out_h,
            out_dtype,
            dst_bounds,
            dst_epsg,
            return_mask,
            tiff_options,
        ),
        _ => Bytes::new(),
    }
}

pub fn configure_band_source<'a>(
    wb: &'a ZarrWindowBlocks,
    refs: &'a [Option<&'a cogzilla_codec::DecodedBand>],
    dtype: SampleType,
    unscale: bool,
    nodata: Option<f32>,
    selection: &ZarrBandSelection,
) -> BandSource<'a> {
    let mut src = wb.as_band_source(refs);
    if !selection.is_temporal() {
        if !unscale {
            src.scale_offset = None;
        }
        if let Some(nd) = effective_zarr_nodata(dtype, nodata) {
            src = src.with_nodata_override(Some(nd));
        }
    }
    src
}

pub fn make_zarr_slab_key(
    store_url: &str,
    validator: &str,
    array_path: &str,
    selection: &ZarrBandSelection,
    lon_wrap_shift: bool,
    src: &BandSource<'_>,
) -> Option<SlabKey> {
    let (pinned_slices, temporal_op, temporal_slices) = match selection {
        ZarrBandSelection::Single(p) => (p.as_slice(), None, &[][..]),
        ZarrBandSelection::Temporal(plan) => (&[][..], Some(plan.op), plan.slices.as_slice()),
    };
    let zkey = ZarrGpuSourceKey {
        store_url,
        store_validator: validator,
        array_path,
        pinned_slices,
        temporal_op,
        temporal_slices,
        lon_wrap_shift: u32::from(lon_wrap_shift),
    };
    GpuBackend::zarr_slab_key(&zkey, 0, src)
}

pub fn make_zarr_multiband_key(
    store_url: &str,
    validator: &str,
    array_path: &str,
    selection: &ZarrBandSelection,
    lon_wrap_shift: bool,
    src: &BandSource<'_>,
) -> Option<MultiBandSlabKey> {
    let (pinned_slices, temporal_op, temporal_slices) = match selection {
        ZarrBandSelection::Single(p) => (p.as_slice(), None, &[][..]),
        ZarrBandSelection::Temporal(plan) => (&[][..], Some(plan.op), plan.slices.as_slice()),
    };
    let zkey = ZarrGpuSourceKey {
        store_url,
        store_validator: validator,
        array_path,
        pinned_slices,
        temporal_op,
        temporal_slices,
        lon_wrap_shift: u32::from(lon_wrap_shift),
    };
    GpuBackend::zarr_multiband_key(&zkey, &[1], std::slice::from_ref(src))
}

#[allow(clippy::too_many_arguments)]
pub fn try_render_zarr_gpu(
    gpu: Option<&GpuBackend>,
    store_url: &str,
    validator: &str,
    array_path: &str,
    selection: &ZarrBandSelection,
    built: &BuiltZarrRectCoords,
    src: &BandSource<'_>,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    opts: &ZarrRenderOpts,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
) -> Option<Bytes> {
    let gpu = gpu?;
    let coords = built
        .coords
        .as_bbox_coord_source(out_w as usize, out_h as usize);
    let cache_key = make_zarr_slab_key(
        store_url,
        validator,
        array_path,
        selection,
        built.lon_wrap_shift,
        src,
    );
    let dem_params = |alg: DemAlgorithm| -> (DemAlgorithm, f32, f32) {
        let mut dx = ((dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64))
            .abs()
            .max(1e-12);
        let mut dy = ((dst_bounds[3] - dst_bounds[1]) / (out_h.max(1) as f64))
            .abs()
            .max(1e-12);
        let eff_alg = alg.resolve_for_pixel_size(0.5 * (dx + dy));
        if matches!(eff_alg, DemAlgorithm::Curvature { .. })
            && CrsModel::from_epsg(dst_epsg).is_ok_and(|c| c.is_geographic())
        {
            let (mx, my) = cogzilla_proj::Ellipsoid::WGS84
                .meters_per_degree(0.5 * (dst_bounds[1] + dst_bounds[3]));
            dx = (dx * mx).max(1e-9);
            dy = (dy * my).max(1e-9);
        }
        (eff_alg, dx as f32, dy as f32)
    };

    if matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32) {
        let f32_out = GpuBboxOutput::F32 {
            resample: opts.resample,
        };
        let raw_opt = match (spec.expr.as_ref(), &spec.alg) {
            (None, None) => gpu
                .try_render_bbox(coords, &GpuBboxBands::Single { cache_key, src }, &f32_out)
                .and_then(GpuBboxResult::into_bytes),
            (Some(prog), None) => {
                let mb_key = make_zarr_multiband_key(
                    store_url,
                    validator,
                    array_path,
                    selection,
                    built.lon_wrap_shift,
                    src,
                );
                gpu.try_render_bbox(
                    coords,
                    &GpuBboxBands::Expr {
                        cache_key: mb_key,
                        srcs: std::slice::from_ref(src),
                        prog,
                    },
                    &f32_out,
                )
                .and_then(GpuBboxResult::into_bytes)
            }
            (None, Some(ZarrAlg::DemStencil { alg, .. })) => {
                if matches!(alg, DemAlgorithm::Tpi { radius, .. } if *radius > 1) {
                    None
                } else {
                    let (eff_alg, dx_m, dy_m) = dem_params(*alg);
                    gpu.try_render_bbox(
                        coords,
                        &GpuBboxBands::Dem {
                            cache_key,
                            src,
                            algorithm: eff_alg,
                            dx_m,
                            dy_m,
                        },
                        &f32_out,
                    )
                    .and_then(GpuBboxResult::into_bytes)
                }
            }
            _ => None,
        }?;
        return Some(match fmt {
            OutputFormat::RawF32 => encode_geotiff_f32_with_options(
                out_w,
                out_h,
                &raw_opt,
                dst_bounds,
                dst_epsg,
                opts.return_mask,
                opts.tiff_options,
            ),
            OutputFormat::Npy => {
                let plane: Vec<f32> = raw_opt
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                encode_zarr_npy(&plane, out_w, out_h, opts.return_mask)
            }
            _ => unreachable!(),
        });
    }

    if !matches!(
        fmt,
        OutputFormat::Png | OutputFormat::Webp { .. } | OutputFormat::Jpeg { .. } | OutputFormat::RawRgba
    ) {
        return None;
    }

    match (spec.expr.as_ref(), &spec.alg) {
        (None, None) => {
            let (rmin, rmax) = opts.rescale.unwrap_or((0.0, 255.0));
            let cmap = opts.colormap;
            let rgb_lut = GpuBackend::resolve_styled_rgb_lut(
                cmap,
                spec.custom_cmap.as_ref(),
                spec.color_formula.as_ref(),
            )?;
            let style = SingleBandStyle {
                rescale_min: rmin,
                rescale_max: rmax,
                colormap: cmap,
                resample: opts.resample,
                format: fmt,
            };
            gpu.try_render_bbox(
                coords,
                &GpuBboxBands::Single { cache_key, src },
                &GpuBboxOutput::StyledLut {
                    style: &style,
                    rgb_lut: &rgb_lut,
                    return_mask: opts.return_mask,
                },
            )
            .and_then(GpuBboxResult::into_bytes)
        }
        (Some(prog), None) => {
            let (rmin, rmax) = opts.rescale.unwrap_or((0.0, 255.0));
            let cmap = opts.colormap;
            let rgb_lut = GpuBackend::resolve_styled_rgb_lut(
                cmap,
                spec.custom_cmap.as_ref(),
                spec.color_formula.as_ref(),
            )?;
            let mb_key = make_zarr_multiband_key(
                store_url,
                validator,
                array_path,
                selection,
                built.lon_wrap_shift,
                src,
            );
            let style = SingleBandStyle {
                rescale_min: rmin,
                rescale_max: rmax,
                colormap: cmap,
                resample: opts.resample,
                format: fmt,
            };
            gpu.try_render_bbox(
                coords,
                &GpuBboxBands::Expr {
                    cache_key: mb_key,
                    srcs: std::slice::from_ref(src),
                    prog,
                },
                &GpuBboxOutput::StyledLut {
                    style: &style,
                    rgb_lut: &rgb_lut,
                    return_mask: opts.return_mask,
                },
            )
            .and_then(GpuBboxResult::into_bytes)
        }
        (
            None,
            Some(ZarrAlg::DemStencil {
                alg,
                default_rescale,
                default_cmap,
            }),
        ) => {
            if matches!(alg, DemAlgorithm::Tpi { radius, .. } if *radius > 1) {
                return None;
            }
            let (eff_alg, dx_m, dy_m) = dem_params(*alg);
            let (rmin, rmax) = opts.rescale.unwrap_or(*default_rescale);
            let cmap = if !opts.colormap_explicit {
                default_cmap.unwrap_or(opts.colormap)
            } else {
                opts.colormap
            };
            let rgb_lut = GpuBackend::resolve_styled_rgb_lut(
                cmap,
                spec.custom_cmap.as_ref(),
                spec.color_formula.as_ref(),
            )?;
            let style = SingleBandStyle {
                rescale_min: rmin,
                rescale_max: rmax,
                colormap: cmap,
                resample: opts.resample,
                format: fmt,
            };
            gpu.try_render_bbox(
                coords,
                &GpuBboxBands::Dem {
                    cache_key,
                    src,
                    algorithm: eff_alg,
                    dx_m,
                    dy_m,
                },
                &GpuBboxOutput::StyledLut {
                    style: &style,
                    rgb_lut: &rgb_lut,
                    return_mask: opts.return_mask,
                },
            )
            .and_then(GpuBboxResult::into_bytes)
        }
        (
            None,
            Some(ZarrAlg::ShadedRelief {
                alg,
                default_rescale,
            }),
        ) if spec.custom_cmap.is_none() && spec.color_formula.is_none() => {
            let (rmin, rmax) = opts.rescale.unwrap_or(*default_rescale);
            let cmap = if opts.colormap_explicit {
                opts.colormap
            } else {
                ColormapName::from_str_opt("terrain").unwrap_or(ColormapName::Viridis)
            };
            let rgb_lut = GpuBackend::resolve_styled_rgb_lut(cmap, None, None)?;
            let (eff_alg, dx_m, dy_m) = dem_params(*alg);
            let style = SingleBandStyle {
                rescale_min: rmin,
                rescale_max: rmax,
                colormap: cmap,
                resample: opts.resample,
                format: fmt,
            };
            gpu.try_render_bbox(
                coords,
                &GpuBboxBands::Dem {
                    cache_key,
                    src,
                    algorithm: eff_alg,
                    dx_m,
                    dy_m,
                },
                &GpuBboxOutput::StyledLut {
                    style: &style,
                    rgb_lut: &rgb_lut,
                    return_mask: opts.return_mask,
                },
            )
            .and_then(GpuBboxResult::into_bytes)
        }
        (None, Some(ZarrAlg::TerrainRgb(alg))) if spec.color_formula.is_none() => {
            gpu.try_render_bbox(
                coords,
                &GpuBboxBands::Terrain {
                    cache_key,
                    src,
                    algorithm: *alg,
                },
                &GpuBboxOutput::StyledTerrain {
                    resample: opts.resample,
                    format: fmt,
                    return_mask: opts.return_mask,
                },
            )
            .and_then(GpuBboxResult::into_bytes)
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn render_zarr_rect_scalar_plane<Z: ZarrStore>(
    store: &Z,
    caches: &ZarrCaches,
    sel_var: &SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    out_w: u32,
    out_h: u32,
    opts: &ZarrRenderOpts,
    mut spec: ZarrRenderSpec,
    mode_override: Option<ResampleMode>,
    gpu: Option<&dyn TemporalCubeGpu>,
) -> Result<(Vec<f32>, ZarrRenderSpec, usize), ZarrError> {
    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
    let step_x = (dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64);

    let expr_halo = spec.expr.as_ref().map_or(0, ExprProgram::halo_pixels);
    let alg_halo = match spec.alg {
        Some(ZarrAlg::DemStencil { alg, .. }) | Some(ZarrAlg::ShadedRelief { alg, .. }) => {
            alg.halo_pixels_for_pixel_size(step_x.abs().max(1e-9)).max(1) as usize
        }
        _ => 0,
    };
    let halo = expr_halo + alg_halo;
    let Some(built) = build_zarr_rect_coords(
        dst_crs,
        None,
        dst_bounds,
        geo,
        ifd_w,
        ifd_h,
        out_w,
        out_h,
        halo,
        None,
        false,
    )?
    else {
        return Err(ZarrError::NotFound {
            key: "requested bbox/tile lies outside Zarr dataset bounds".into(),
        });
    };

    let caps = ZarrCaps::from_env();
    let wb = read_zarr_window(
        store,
        caches,
        sel_var,
        selection,
        built.wx0,
        built.wy0,
        built.wx1,
        built.wy1,
        16,
        &caps,
        opts.nodata,
        opts.unscale,
        gpu,
    )
    .await?;
    let refs = wb.block_refs();
    let src = configure_band_source(
        &wb,
        &refs,
        sel_var.meta.dtype,
        opts.unscale,
        opts.nodata,
        selection,
    );

    let mode = mode_override.unwrap_or(opts.resample);
    let effective_cm = if matches!(spec.alg, Some(ZarrAlg::Speckle(_))) {
        Some(ComplexMode::Intensity)
    } else {
        opts.complex_mode
    };
    let plane = built
        .coords
        .sample_plane_cpu(&src, built.grid_w, built.grid_h, mode, effective_cm);

    if expr_halo > 0
        && let Some(prog) = spec.expr.take()
    {
        let eval_w = (out_w as usize) + 2 * alg_halo;
        let eval_h = (out_h as usize) + 2 * alg_halo;
        let mut eval_out = vec![f32::NAN; eval_w * eval_h];
        prog.eval_plane_with_halo(&[&plane], built.grid_w, built.grid_h, &mut eval_out);
        return Ok((eval_out, spec, alg_halo));
    }

    Ok((plane, spec, alg_halo))
}

#[allow(clippy::too_many_arguments)]
pub async fn render_zarr_coords_to_bytes<Z: ZarrStore>(
    gpu: Option<&GpuBackend>,
    stats: Option<&EngineStats>,
    caches: &ZarrCaches,
    store_url: &str,
    validator: &str,
    store: &Z,
    sel_var: &SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    opts: &ZarrRenderOpts,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
) -> Result<Bytes, ZarrError> {
    if let Some(ZarrAlg::Vector(name)) = spec.alg {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "algorithm '{name}' is only supported on vector outputs (.mvt, .pbf, .geojson, or /contours)"
            ),
        });
    }
    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
    let Some(built) = build_zarr_rect_coords(
        dst_crs,
        Some(dst_epsg),
        dst_bounds,
        geo,
        ifd_w,
        ifd_h,
        out_w,
        out_h,
        0,
        poly_mask,
        true,
    )?
    else {
        return Err(ZarrError::NotFound {
            key: if poly_mask.is_some() {
                "GeoJSON feature does not intersect Zarr dataset bounds".into()
            } else {
                "requested bbox/tile lies outside Zarr dataset bounds".into()
            },
        });
    };

    let caps = ZarrCaps::from_env();
    let temporal_gpu = gpu.and_then(|g| g.temporal_cube_gpu());
    let wb = read_zarr_window(
        store,
        caches,
        sel_var,
        selection,
        built.wx0,
        built.wy0,
        built.wx1,
        built.wy1,
        16,
        &caps,
        opts.nodata,
        opts.unscale,
        temporal_gpu,
    )
    .await?;
    let refs = wb.block_refs();
    let src = configure_band_source(
        &wb,
        &refs,
        sel_var.meta.dtype,
        opts.unscale,
        opts.nodata,
        selection,
    );

    if matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32)
        && let Some(out_dtype) = zarr_wide_f64_dtype(sel_var.meta, opts, selection)
    {
        let vals =
            built
                .coords
                .sample_plane_cpu_f64(&src, built.grid_w, built.grid_h, opts.resample);
        return Ok(encode_zarr_f64_plane(
            &vals,
            out_w,
            out_h,
            dst_bounds,
            dst_epsg,
            out_dtype,
            opts.return_mask,
            opts.tiff_options,
            fmt,
        ));
    }

    if !src.is_complex()
        && let Some(gpu_bytes) = try_render_zarr_gpu(
            gpu,
            store_url,
            validator,
            &sel_var.store_prefix,
            selection,
            &built,
            &src,
            dst_bounds,
            dst_epsg,
            out_w,
            out_h,
            opts,
            spec,
            fmt,
        )
    {
        if let Some(st) = stats {
            st.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
        }
        return Ok(gpu_bytes);
    }

    let step_x = (dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64);
    let halo = if poly_mask.is_none() {
        match spec.alg {
            Some(ZarrAlg::DemStencil { alg, .. }) | Some(ZarrAlg::ShadedRelief { alg, .. }) => {
                alg.halo_pixels_for_pixel_size(step_x.abs().max(1e-9)).max(1) as usize
            }
            _ => 0,
        }
    } else {
        0
    };
    let mode = opts.resample;
    let effective_cm = if matches!(spec.alg, Some(ZarrAlg::Speckle(_))) {
        Some(ComplexMode::Intensity)
    } else {
        opts.complex_mode
    };
    if halo > 0
        && let Some(halo_built) = build_zarr_rect_coords(
            dst_crs,
            Some(dst_epsg),
            dst_bounds,
            geo,
            ifd_w,
            ifd_h,
            out_w,
            out_h,
            halo,
            None,
            false,
        )?
    {
        if halo_built.wx0 >= built.wx0
            && halo_built.wy0 >= built.wy0
            && halo_built.wx1 <= built.wx1
            && halo_built.wy1 <= built.wy1
        {
            let plane = halo_built.coords.sample_plane_cpu(
                &src,
                halo_built.grid_w,
                halo_built.grid_h,
                mode,
                effective_cm,
            );
            return Ok(encode_zarr_plane_with_halo_typed(
                &plane,
                out_w,
                out_h,
                halo,
                dst_bounds,
                dst_epsg,
                opts,
                spec,
                fmt,
                sel_var.meta.dtype,
                selection.is_temporal(),
            ));
        }
        let wb_h = read_zarr_window(
            store,
            caches,
            sel_var,
            selection,
            halo_built.wx0,
            halo_built.wy0,
            halo_built.wx1,
            halo_built.wy1,
            16,
            &caps,
            opts.nodata,
            opts.unscale,
            temporal_gpu,
        )
        .await?;
        let refs_h = wb_h.block_refs();
        let src_h = configure_band_source(
            &wb_h,
            &refs_h,
            sel_var.meta.dtype,
            opts.unscale,
            opts.nodata,
            selection,
        );
        let plane = halo_built.coords.sample_plane_cpu(
            &src_h,
            halo_built.grid_w,
            halo_built.grid_h,
            mode,
            effective_cm,
        );
        return Ok(encode_zarr_plane_with_halo_typed(
            &plane,
            out_w,
            out_h,
            halo,
            dst_bounds,
            dst_epsg,
            opts,
            spec,
            fmt,
            sel_var.meta.dtype,
            selection.is_temporal(),
        ));
    }

    let plane = built
        .coords
        .sample_plane_cpu(&src, built.grid_w, built.grid_h, mode, effective_cm);
    Ok(encode_zarr_plane_typed(
        &plane,
        out_w,
        out_h,
        dst_bounds,
        dst_epsg,
        opts,
        spec,
        fmt,
        sel_var.meta.dtype,
        selection.is_temporal(),
    ))
}

pub fn f32_plane_to_le_bytes(plane: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(plane.len() * 4);
    for &v in plane {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn encode_zarr_npy(plane: &[f32], out_w: u32, out_h: u32, return_mask: bool) -> Bytes {
    encode_npy_typed(
        plane,
        1,
        out_h as usize,
        out_w as usize,
        SampleType::Float32,
        None,
        return_mask,
    )
}

pub fn resolve_zarr_tif_dtype(
    src_dtype: SampleType,
    opts: &ZarrRenderOpts,
    spec: Option<&ZarrRenderSpec>,
    is_temporal: bool,
) -> SampleType {
    if is_temporal
        || opts.unscale
        || opts.complex_mode.is_some()
        || spec.is_some_and(|s| s.expr.is_some() || s.alg.is_some())
    {
        return SampleType::Float32;
    }
    match src_dtype {
        SampleType::Bool | SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint8 => {
            SampleType::Uint8
        }
        SampleType::Int8 => SampleType::Int8,
        SampleType::Uint12 | SampleType::Uint16 => SampleType::Uint16,
        SampleType::Int16 => SampleType::Int16,
        SampleType::Uint32 => SampleType::Uint32,
        SampleType::Int32 => SampleType::Int32,
        SampleType::Float16 | SampleType::Float32 | SampleType::Float64 => SampleType::Float32,
        _ => SampleType::Float32,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_zarr_raw_tif(
    raw_f32_le: &[u8],
    out_w: u32,
    out_h: u32,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    opts: &ZarrRenderOpts,
    kind: SampleType,
) -> Bytes {
    if kind == SampleType::Float32 {
        return encode_geotiff_f32_with_options(
            out_w,
            out_h,
            raw_f32_le,
            dst_bounds,
            dst_epsg,
            opts.return_mask,
            opts.tiff_options,
        );
    }
    let npix = (out_w as usize) * (out_h as usize);
    let mut alpha = vec![0.0f32; npix];
    for (i, chunk) in raw_f32_le.chunks_exact(4).enumerate().take(npix) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if v.is_finite() {
            alpha[i] = 255.0;
        }
    }
    write_geotiff_typed_f32_chw_with_options(
        raw_f32_le,
        out_w,
        out_h,
        kind,
        opts.return_mask.then_some(alpha.as_slice()),
        dst_bounds,
        dst_epsg,
        opts.return_mask,
        None,
        |v| v,
        opts.tiff_options,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn encode_zarr_plane_typed(
    plane: &[f32],
    out_w: u32,
    out_h: u32,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    opts: &ZarrRenderOpts,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
    src_dtype: SampleType,
    is_temporal: bool,
) -> Bytes {
    encode_zarr_plane_with_halo_typed(
        plane,
        out_w,
        out_h,
        0,
        dst_bounds,
        dst_epsg,
        opts,
        spec,
        fmt,
        src_dtype,
        is_temporal,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn encode_zarr_plane_with_halo_typed(
    plane: &[f32],
    out_w: u32,
    out_h: u32,
    halo: usize,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    opts: &ZarrRenderOpts,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
    src_dtype: SampleType,
    is_temporal: bool,
) -> Bytes {
    let w = out_w as usize;
    let h = out_h as usize;
    let rw = w + 2 * halo;
    let rh = h + 2 * halo;

    let (speckle_pre, speckle_rescale): (Option<Vec<f32>>, Option<(f32, f32)>) =
        if let Some(ZarrAlg::Speckle(alg)) = spec.alg {
            let filter_alg = if spec.expr.is_some() && alg.to_db() {
                alg.with_to_db(false)
            } else {
                alg
            };
            let def_r = if alg.to_db() || spec.expr.is_some() {
                (-25.0, 0.0)
            } else {
                (0.0, 0.5)
            };
            (
                Some(cogzilla_kernel::speckle_filter_unpadded(
                    plane, w, h, filter_alg,
                )),
                Some(def_r),
            )
        } else {
            (None, None)
        };
    let linear_plane: &[f32] = speckle_pre.as_deref().unwrap_or(plane);

    let expr_plane: Option<Vec<f32>> = spec.expr.as_ref().map(|prog| {
        linear_plane
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    prog.eval(&[v])
                } else {
                    f32::NAN
                }
            })
            .collect()
    });
    let base_plane: &[f32] = expr_plane.as_deref().unwrap_or(linear_plane);

    if let Some(ZarrAlg::ShadedRelief {
        alg,
        default_rescale,
    }) = spec.alg
    {
        let (rmin, rmax) = opts.rescale.unwrap_or(default_rescale);
        let inv_range = 255.0 / cogzilla_kernel::safe_rescale_denom(rmin, rmax);
        let cmap = if opts.colormap_explicit {
            opts.colormap
        } else {
            ColormapName::from_str_opt("terrain").unwrap_or(ColormapName::Viridis)
        };
        let lut_rgb = &cmap.lut().rgb;
        let mut rgba = vec![0u8; w * h * 4];
        if alg.uses_horizon_lighting() {
            let mut dx = ((dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64))
                .abs()
                .max(1e-12);
            let mut dy = ((dst_bounds[3] - dst_bounds[1]) / (out_h.max(1) as f64))
                .abs()
                .max(1e-12);
            if let Ok(dst_model) = CrsModel::from_epsg(dst_epsg) {
                if dst_model.is_geographic() {
                    let (mx, my) = cogzilla_proj::Ellipsoid::WGS84
                        .meters_per_degree(0.5 * (dst_bounds[1] + dst_bounds[3]));
                    dx = (dx * mx).max(1e-6);
                    dy = (dy * my).max(1e-6);
                } else if matches!(dst_model, CrsModel::Epsg3857) {
                    let c =
                        cogzilla_proj::mercator_cos_lat(0.5 * (dst_bounds[1] + dst_bounds[3]));
                    dx = (dx * c).max(1e-6);
                    dy = (dy * c).max(1e-6);
                }
            }
            let all_fin = base_plane.iter().all(|v| v.is_finite());
            let h_rgba = cogzilla_kernel::eval_shaded_relief_horizon_plane(
                base_plane,
                w,
                h,
                halo,
                dx as f32,
                dy as f32,
                rmin,
                inv_range,
                lut_rgb,
                spec.custom_cmap.as_ref(),
                alg,
                all_fin,
            );
            for (idx, px) in h_rgba.into_iter().enumerate() {
                rgba[idx * 4..idx * 4 + 4].copy_from_slice(&px);
            }
        } else {
            for row in 0..h {
                let rg = row + halo;
                let rm = rg.saturating_sub(1);
                let rp = (rg + 1).min(rh.saturating_sub(1));
                for col in 0..w {
                    let cg = col + halo;
                    let cm = cg.saturating_sub(1);
                    let cp = (cg + 1).min(rw.saturating_sub(1));
                    let idx = row * w + col;
                    let zc = base_plane[rg * rw + cg];
                    let n = if rg > 0 {
                        base_plane[rm * rw + cg]
                    } else {
                        f32::NAN
                    };
                    let s = if rg + 1 < rh {
                        base_plane[rp * rw + cg]
                    } else {
                        f32::NAN
                    };
                    let west = if cg > 0 {
                        base_plane[rg * rw + cm]
                    } else {
                        f32::NAN
                    };
                    let east = if cg + 1 < rw {
                        base_plane[rg * rw + cp]
                    } else {
                        f32::NAN
                    };
                    let px = cogzilla_kernel::eval_shaded_relief_pixel(
                        n,
                        west,
                        zc,
                        east,
                        s,
                        rmin,
                        inv_range,
                        lut_rgb,
                        spec.custom_cmap.as_ref(),
                        alg,
                    );
                    rgba[idx * 4..idx * 4 + 4].copy_from_slice(&px);
                }
            }
        }
        if let Some(ref cf) = spec.color_formula {
            cf.apply_buffer_in_place(&mut rgba, 4);
        }
        return match fmt {
            OutputFormat::Npy => {
                let npix = w * h;
                let mut planes = vec![f32::NAN; npix * 3];
                for i in 0..npix {
                    if rgba[i * 4 + 3] > 0 {
                        planes[i] = f32::from(rgba[i * 4]);
                        planes[npix + i] = f32::from(rgba[i * 4 + 1]);
                        planes[2 * npix + i] = f32::from(rgba[i * 4 + 2]);
                    }
                }
                encode_npy_typed(&planes, 3, h, w, SampleType::Uint8, None, opts.return_mask)
            }
            OutputFormat::RawF32 => encode_geotiff_rgba_with_options(
                out_w,
                out_h,
                &rgba,
                dst_bounds,
                dst_epsg,
                opts.return_mask,
                opts.tiff_options,
            ),
            _ => encode_rgba_output(w, h, &rgba, fmt, opts.return_mask),
        };
    }

    let (derived_plane, default_rescale, default_cmap): (
        Option<Vec<f32>>,
        (f32, f32),
        Option<ColormapName>,
    ) = match spec.alg {
        Some(ZarrAlg::Speckle(_)) => (None, speckle_rescale.unwrap_or((0.0, 0.5)), None),
        Some(ZarrAlg::DemStencil {
            alg,
            default_rescale,
            default_cmap,
        }) => {
            let mut dx = ((dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64))
                .abs()
                .max(1e-12);
            let mut dy = ((dst_bounds[3] - dst_bounds[1]) / (out_h.max(1) as f64))
                .abs()
                .max(1e-12);
            let alg = alg.resolve_for_pixel_size(0.5 * (dx + dy));
            if let DemAlgorithm::Tpi {
                radius, normalize, ..
            } = alg
                && radius > 1
            {
                let r = usize::from(radius);
                let mut out = if halo == r {
                    eval_tpi_windowed(base_plane, w, h, r)
                } else {
                    let pad_w = w + 2 * r;
                    let pad_h = h + 2 * r;
                    let mut padded = vec![f32::NAN; pad_w * pad_h];
                    for row in 0..h {
                        for col in 0..w {
                            padded[(row + r) * pad_w + (col + r)] =
                                base_plane[(row + halo) * rw + (col + halo)];
                        }
                    }
                    eval_tpi_windowed(&padded, w, h, r)
                };
                if normalize {
                    let inv_r = (1.0 / ((radius as f64) * (0.5 * (dx + dy)).max(1e-9))) as f32;
                    for v in &mut out {
                        *v *= inv_r;
                    }
                }
                (Some(out), default_rescale, default_cmap)
            } else {
                if alg.uses_ground_meters()
                    && let Ok(dst_model) = CrsModel::from_epsg(dst_epsg)
                {
                    if dst_model.is_geographic() {
                        let (mx, my) = cogzilla_proj::Ellipsoid::WGS84
                            .meters_per_degree(0.5 * (dst_bounds[1] + dst_bounds[3]));
                        dx = (dx * mx).max(1e-9);
                        dy = (dy * my).max(1e-9);
                    } else if matches!(dst_model, CrsModel::Epsg3857) {
                        let c =
                            cogzilla_proj::mercator_cos_lat(0.5 * (dst_bounds[1] + dst_bounds[3]));
                        dx = (dx * c).max(1e-9);
                        dy = (dy * c).max(1e-9);
                    }
                }
                if alg.is_horizon() {
                    let out = cogzilla_kernel::eval_horizon_plane(
                        base_plane,
                        w,
                        h,
                        halo,
                        dx as f32,
                        dy as f32,
                        alg,
                    );
                    (Some(out), default_rescale, default_cmap)
                } else {
                    let inv_dx = (1.0 / dx) as f32;
                    let inv_dy = (1.0 / dy) as f32;
                    let mut out = vec![f32::NAN; w * h];
                    let at = |r: usize, c: usize, ok: bool| -> f32 {
                        if ok { base_plane[r * rw + c] } else { f32::NAN }
                    };
                    for row in 0..h {
                        let rg = row + halo;
                        let rm = rg.saturating_sub(1);
                        let rp = (rg + 1).min(rh.saturating_sub(1));
                        for col in 0..w {
                            let cg = col + halo;
                            let cm = cg.saturating_sub(1);
                            let cp = (cg + 1).min(rw.saturating_sub(1));
                            let stencil = DemStencil3x3::new(
                                at(rm, cm, rg > 0 && cg > 0),
                                at(rm, cg, rg > 0),
                                at(rm, cp, rg > 0 && cg + 1 < rw),
                                at(rg, cm, cg > 0),
                                base_plane[rg * rw + cg],
                                at(rg, cp, cg + 1 < rw),
                                at(rp, cm, rg + 1 < rh && cg > 0),
                                at(rp, cg, rg + 1 < rh),
                                at(rp, cp, rg + 1 < rh && cg + 1 < rw),
                            );
                            out[row * w + col] = eval_dem_stencil(stencil, inv_dx, inv_dy, alg);
                        }
                    }
                    (Some(out), default_rescale, default_cmap)
                }
            }
        }
        Some(ZarrAlg::Ceil) => (
            Some(
                base_plane
                    .iter()
                    .map(|&v| if v.is_finite() { v.ceil() } else { f32::NAN })
                    .collect(),
            ),
            (0.0, 255.0),
            None,
        ),
        Some(ZarrAlg::Floor) => (
            Some(
                base_plane
                    .iter()
                    .map(|&v| if v.is_finite() { v.floor() } else { f32::NAN })
                    .collect(),
            ),
            (0.0, 255.0),
            None,
        ),
        Some(ZarrAlg::Bitonal { threshold }) => (
            Some(
                base_plane
                    .iter()
                    .map(|&v| {
                        if v.is_finite() {
                            if v >= threshold { 255.0 } else { 0.0 }
                        } else {
                            f32::NAN
                        }
                    })
                    .collect(),
            ),
            (0.0, 255.0),
            None,
        ),
        _ => {
            if let Some(cm) = opts.complex_mode {
                (
                    None,
                    cm.default_rescale(),
                    (cm == ComplexMode::Phase).then(|| {
                        ColormapName::from_str_opt("twilight").unwrap_or(ColormapName::Viridis)
                    }),
                )
            } else {
                (None, (0.0, 255.0), None)
            }
        }
    };
    let final_plane: &[f32] = derived_plane.as_deref().unwrap_or(base_plane);

    if let Some(ZarrAlg::TerrainRgb(alg)) = spec.alg {
        let mut rgba = vec![0u8; final_plane.len() * 4];
        for (i, &val) in final_plane.iter().enumerate() {
            if val.is_finite() {
                let [r, g, b] = encode_terrain_pixel(alg, val);
                rgba[i * 4] = r;
                rgba[i * 4 + 1] = g;
                rgba[i * 4 + 2] = b;
                rgba[i * 4 + 3] = 255;
            }
        }
        if let Some(ref cf) = spec.color_formula {
            cf.apply_buffer_in_place(&mut rgba, 4);
        }
        return match fmt {
            OutputFormat::Npy => {
                let n = final_plane.len();
                let mut planar = vec![f32::NAN; n * 3];
                for i in 0..n {
                    if rgba[i * 4 + 3] > 0 {
                        planar[i] = f32::from(rgba[i * 4]);
                        planar[n + i] = f32::from(rgba[i * 4 + 1]);
                        planar[2 * n + i] = f32::from(rgba[i * 4 + 2]);
                    }
                }
                encode_npy_typed(
                    &planar,
                    3,
                    out_h as usize,
                    out_w as usize,
                    SampleType::Uint8,
                    None,
                    opts.return_mask,
                )
            }
            OutputFormat::RawF32 => encode_geotiff_rgba_with_options(
                out_w,
                out_h,
                &rgba,
                dst_bounds,
                dst_epsg,
                opts.return_mask,
                opts.tiff_options,
            ),
            _ => encode_rgba_output(out_w as usize, out_h as usize, &rgba, fmt, opts.return_mask),
        };
    }

    let styled_tif = fmt == OutputFormat::RawF32
        && (opts.rescale.is_some()
            || opts.colormap_explicit
            || spec.custom_cmap.is_some()
            || spec.color_formula.is_some());
    match fmt {
        OutputFormat::Npy => encode_zarr_npy(final_plane, out_w, out_h, opts.return_mask),
        OutputFormat::RawF32 if !styled_tif => {
            let raw = f32_plane_to_le_bytes(final_plane);
            let kind = resolve_zarr_tif_dtype(src_dtype, opts, Some(spec), is_temporal);
            encode_zarr_raw_tif(&raw, out_w, out_h, dst_bounds, dst_epsg, opts, kind)
        }
        _ => {
            let mut rgba = vec![0u8; final_plane.len() * 4];
            let (rmin, rmax) = opts.rescale.unwrap_or(default_rescale);
            let denom = if (rmax - rmin).abs() < 1e-12 {
                1.0
            } else {
                rmax - rmin
            };
            if let Some(ref custom) = spec.custom_cmap {
                let inv_range = 255.0 / denom;
                for (i, &val) in final_plane.iter().enumerate() {
                    if val.is_finite() {
                        let c = custom.lookup(val, rmin, inv_range);
                        rgba[i * 4] = c[0];
                        rgba[i * 4 + 1] = c[1];
                        rgba[i * 4 + 2] = c[2];
                        rgba[i * 4 + 3] = c[3];
                    }
                }
                if let Some(ref cf) = spec.color_formula {
                    cf.apply_buffer_in_place(&mut rgba, 4);
                }
            } else {
                let cmap = if !opts.colormap_explicit {
                    default_cmap.unwrap_or(opts.colormap)
                } else {
                    opts.colormap
                };
                let lut = cmap.lut();
                let cf_lut: Option<[u8; 256]> = spec.color_formula.as_ref().map(|cf| {
                    let mut t = [0u8; 256];
                    for (idx, slot) in t.iter_mut().enumerate() {
                        let (r, _, _) = cf.apply_rgb(idx as u8, idx as u8, idx as u8);
                        *slot = r;
                    }
                    t
                });
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rmin, rmax);
                for (i, &val) in final_plane.iter().enumerate() {
                    if val.is_finite() {
                        let mut idx = ((val - rmin) * inv).clamp(0.0, 255.0) as usize;
                        if let Some(ref t) = cf_lut {
                            idx = t[idx] as usize;
                        }
                        let c = lut.rgb[idx];
                        rgba[i * 4] = c[0];
                        rgba[i * 4 + 1] = c[1];
                        rgba[i * 4 + 2] = c[2];
                        rgba[i * 4 + 3] = 255;
                    }
                }
            }
            if fmt == OutputFormat::RawF32 {
                encode_geotiff_rgba_with_options(
                    out_w,
                    out_h,
                    &rgba,
                    dst_bounds,
                    dst_epsg,
                    opts.return_mask,
                    opts.tiff_options,
                )
            } else {
                encode_rgba_output(out_w as usize, out_h as usize, &rgba, fmt, opts.return_mask)
            }
        }
    }
}
