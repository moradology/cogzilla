//! Zarr algorithm specs, non-spatial slice resolution, temporal reduction planning, and window reads.

use std::collections::HashMap;

use crate::ExprProgram;
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormapLookup, DemAlgorithm, ResampleMode, SpeckleAlgorithm,
};
use cogzilla_raster::{ComplexMode, SampleType};
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;
use cogzilla_zarr::{
    ArrangedDims, ArrayMeta, CfTimeUnits, CoordValues, GroupView, MAX_THEIL_SEN_SLICES,
    SelectedVariable, TemporalOp, TemporalParams, TemporalSlice, TrendUnit, ZarrError,
    ZarrHierarchy, ZarrStore, harmonic_angular_freq, normalize_temporal_slices, parse_sel_params,
    parse_temporal_op, read_coord_1d_values, resolve_sel_indices_values,
    resolve_sel_range_indices_for_array, resolve_trend_unit,
};
use serde_json::{Value, json};

use crate::algorithms::{AlgorithmId, DemParams, lookup_algorithm, resolve_dem_spec};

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

/// Scalar-precision variant of [`effective_zarr_nodata`] preserving exact 64-bit integer
/// overrides above `2^53` (#3321).
pub(crate) fn effective_zarr_nodata_scalar(
    dtype: SampleType,
    nodata: Option<cogzilla_raster::ScalarValue>,
) -> Option<cogzilla_raster::ScalarValue> {
    nodata.map(|nd| {
        if dtype == SampleType::Float16 && !nd.as_f64().is_nan() {
            cogzilla_raster::ScalarValue::F64(f64::from(cogzilla_codec::quantize_f16_nodata(
                nd.as_f64() as f32,
            )))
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
    Cast {
        target: SampleType,
    },
    Identity {
        out_dtype: Option<cogzilla_raster::SampleType>,
    },
    Bitonal {
        threshold: f32,
    },
    Speckle(SpeckleAlgorithm),
    Vector(&'static str),
}

impl ZarrAlg {
    /// Authoritative output dtype declared by this Zarr algorithm, shared by `.npy` and `.tif` (#3316).
    pub fn output_dtype(&self) -> Option<SampleType> {
        match self {
            Self::Ceil | Self::Floor | Self::Bitonal { .. } => Some(SampleType::Uint8),
            Self::Cast { target } => Some(*target),
            Self::DemStencil { alg, .. } if alg.is_uint8_scalar_output() => Some(SampleType::Uint8),
            Self::Identity { out_dtype } => *out_dtype,
            _ => None,
        }
    }

    /// True when this algorithm emits visual/quantized `uint8` or vector output rather than
    /// continuous floating-point data (keeping it off the scientific JXL path; #3316).
    pub fn is_non_scientific_jxl(&self) -> bool {
        match self {
            Self::ShadedRelief { .. }
            | Self::TerrainRgb(_)
            | Self::Bitonal { .. }
            | Self::Vector(_) => true,
            Self::DemStencil { alg, .. } => alg.is_uint8_output(),
            _ => false,
        }
    }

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
            None,
        )
    }

    /// Resolve a Zarr single-band algorithm from [`AlgorithmId`] using the single
    /// authoritative [`resolve_dem_spec`] table.
    #[allow(clippy::too_many_arguments)]
    pub fn from_algorithm_id(
        id: AlgorithmId,
        raw_name: &str,
        dem_params: &DemParams,
        threshold: f32,
        speckle_window: u8,
        speckle_looks: f32,
        speckle_to_db: bool,
        cast_dtype: Option<&str>,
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
            AlgorithmId::Cast => {
                let target = crate::array_type::cast_type(cast_dtype).ok_or_else(|| {
                    ZarrError::InvalidSelection {
                        detail: format!(
                            "unsupported cast output_dtype '{}'",
                            cast_dtype.unwrap_or("uint8")
                        ),
                    }
                })?;
                Ok(Self::Cast { target })
            }
            AlgorithmId::Min | AlgorithmId::Max | AlgorithmId::Sum => {
                Ok(Self::Identity { out_dtype: None })
            }
            AlgorithmId::Mean => Ok(Self::Identity {
                out_dtype: Some(cogzilla_raster::SampleType::Float64),
            }),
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
                detail: format!(
                    "algorithm '{raw_name}' is not supported on single-band Zarr variables"
                ),
            }),
        }
    }
}

/// Compiled expression, algorithm, custom colormap, and color formula for a Zarr render.
#[derive(Debug, Clone, Default)]
pub struct ZarrRenderSpec {
    pub expr: Option<ExprProgram>,
    pub alg: Option<ZarrAlg>,
    pub custom_cmap: Option<CustomColormapLookup>,
    pub color_formula: Option<ColorFormula>,
}

pub(super) fn validate_single_band_expr(prog: &ExprProgram) -> Result<(), ZarrError> {
    match prog.used_bands.as_slice() {
        [] | [1] => Ok(()),
        bands => Err(ZarrError::InvalidSelection {
            detail: format!("Zarr single-band expression only supports band b1, got {bands:?}"),
        }),
    }
}

impl ZarrRenderSpec {
    pub(super) fn validate_expr(&self) -> Result<(), ZarrError> {
        if let Some(prog) = &self.expr {
            validate_single_band_expr(prog)?;
        }
        Ok(())
    }

    /// Expressions consume filtered linear power, even when the filter requests dB.
    pub(crate) fn speckle_filter(&self) -> Option<SpeckleAlgorithm> {
        let Some(ZarrAlg::Speckle(alg)) = self.alg else {
            return None;
        };
        Some(if self.expr.is_some() {
            alg.with_to_db(false)
        } else {
            alg
        })
    }

    /// Compile a single-band Zarr expression (`b1`) or preset spectral expression.
    pub fn compile_single_band_expr(s: &str) -> Result<ExprProgram, ZarrError> {
        let prog = if let Some(preset) = crate::style::resolve::resolve_expression_preset(s) {
            let req_bands = preset.required_bands();
            if req_bands != 1 {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "Zarr single-band expression '{s}' requires {req_bands} bands (only b1 supported)"
                    ),
                });
            }
            crate::style::resolve::preset_program(preset).ok_or_else(|| {
                ZarrError::InvalidSelection {
                    detail: format!("expression '{s}' is not single-output"),
                }
            })?
        } else {
            crate::style::resolve::compile_expr_cached(s, ExprProgram::MAX_OPS).map_err(|e| {
                ZarrError::InvalidSelection {
                    detail: format!("invalid expression '{s}': {e}"),
                }
            })?
        };
        validate_single_band_expr(&prog)?;
        Ok(prog)
    }
}

/// Pure-library rendering parameters for Zarr tile/bbox/preview/feature renders.
#[derive(Clone, Debug)]
pub struct ZarrRenderOpts {
    pub unscale: bool,
    pub nodata: Option<f64>,
    /// Exact scalar nodata override preserving 64-bit integer precision above `2^53` (#3321).
    /// Takes precedence over `nodata` when set.
    pub nodata_scalar: Option<cogzilla_raster::ScalarValue>,
    pub resample: ResampleMode,
    pub complex_mode: Option<ComplexMode>,
    pub rescale: Option<(f32, f32)>,
    pub colormap: ColormapName,
    pub colormap_explicit: bool,
    pub return_mask: bool,
    pub tiff_options: GeoTiffWriteOptions,
}

impl ZarrRenderOpts {
    /// Return the exact scalar nodata override if set, falling back to `nodata` as `ScalarValue::F64`.
    #[inline]
    pub fn effective_nodata_scalar(&self) -> Option<cogzilla_raster::ScalarValue> {
        self.nodata_scalar
            .or_else(|| self.nodata.map(cogzilla_raster::ScalarValue::F64))
    }
}

impl Default for ZarrRenderOpts {
    fn default() -> Self {
        Self {
            unscale: false,
            nodata: None,
            nodata_scalar: None,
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
        let cf = if decode_times && !meta.is_string() {
            CfTimeUnits::from_meta(meta).ok().flatten()
        } else {
            None
        };
        match &vals {
            CoordValues::String(strs) => {
                if let (Some(first), Some(last)) = (strs.first(), strs.last()) {
                    return format!("[{first:?}..{last:?}] (len={len})");
                }
            }
            CoordValues::Numeric(nums) if !nums.is_empty() => {
                let min = nums.iter().copied().fold(f64::INFINITY, f64::min);
                let max = nums.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if let Some(ref cf) = cf
                    && let (Some(lo), Some(hi)) = (cf.decode_to_iso(min), cf.decode_to_iso(max))
                {
                    return format!("[{lo}..{hi}] (len={len})");
                }
                return format!("[{min}..{max}] (len={len})");
            }
            CoordValues::Int64(nums) if !nums.is_empty() => {
                let min = nums.iter().copied().min().unwrap_or(0);
                let max = nums.iter().copied().max().unwrap_or(0);
                if let Some(ref cf) = cf
                    && let (Some(lo), Some(hi)) = (
                        cf.decode_i128_to_iso(i128::from(min)),
                        cf.decode_i128_to_iso(i128::from(max)),
                    )
                {
                    return format!("[{lo}..{hi}] (len={len})");
                }
                return format!("[{min}..{max}] (len={len})");
            }
            CoordValues::Uint64(nums) if !nums.is_empty() => {
                let min = nums.iter().copied().min().unwrap_or(0);
                let max = nums.iter().copied().max().unwrap_or(0);
                if let Some(ref cf) = cf
                    && let (Some(lo), Some(hi)) = (
                        cf.decode_i128_to_iso(i128::from(min)),
                        cf.decode_i128_to_iso(i128::from(max)),
                    )
                {
                    return format!("[{lo}..{hi}] (len={len})");
                }
                return format!("[{min}..{max}] (len={len})");
            }
            CoordValues::MaskedInteger(nums) => {
                if let (Some(min), Some(max)) = (
                    nums.iter().copied().flatten().min(),
                    nums.iter().copied().flatten().max(),
                ) {
                    if let Some(ref cf) = cf
                        && let (Some(lo), Some(hi)) =
                            (cf.decode_i128_to_iso(min), cf.decode_i128_to_iso(max))
                    {
                        return format!("[{lo}..{hi}] (len={len})");
                    }
                    return format!("[{min}..{max}] (len={len})");
                }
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

fn parse_and_validate_sel(
    sel_params: &[String],
    dims: &ArrangedDims,
    allow_ranges: bool,
) -> Result<Vec<cogzilla_zarr::SelDimSpec>, ZarrError> {
    let specs = if sel_params.is_empty() {
        Vec::new()
    } else {
        parse_sel_params(sel_params)?
    };
    if !allow_ranges
        && specs
            .iter()
            .any(|s| s.values.iter().any(|v| v.contains("..")))
    {
        return Err(ZarrError::InvalidSel {
            detail: "sel range syntax '..' requires 'temporal_op'".into(),
        });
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
    Ok(specs)
}

#[derive(Clone, Copy)]
pub(crate) struct ZarrCoordCacheCtx<'a> {
    pub(crate) caches: &'a crate::zarr::cache::ZarrCaches,
    pub(crate) url: Option<&'a str>,
    pub(crate) revision: &'a crate::zarr::cache::ZarrSourceRevision,
}

fn validate_coord_shape(meta: &ArrayMeta, dim: &str, len: u64) -> Result<(), ZarrError> {
    if meta.shape != [len] {
        return Err(ZarrError::BadField {
            field: "shape",
            detail: format!(
                "coordinate {dim:?} has shape {:?}, expected [{len}] to match the variable axis",
                meta.shape
            ),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn resolve_pinned_dim_index<Z: ZarrStore>(
    store: &Z,
    hierarchy: &ZarrHierarchy,
    group: &GroupView<'_>,
    spec: &cogzilla_zarr::SelDimSpec,
    decode_times: bool,
    axis_len: u64,
    multi_err_suffix: &str,
    cache_ctx: Option<ZarrCoordCacheCtx<'_>>,
) -> Result<u64, ZarrError> {
    let dim = &spec.dim;
    let (coord_meta, coord_prefix) = find_coord_meta(hierarchy, group, dim);
    let coord_meta = coord_meta.ok_or_else(|| ZarrError::InvalidSelection {
        detail: format!(
            "dimension {dim:?} has no 1D coordinate array; cannot resolve sel={:?}",
            spec.values
        ),
    })?;
    validate_coord_shape(coord_meta, dim, axis_len)?;
    let vals = match cache_ctx {
        Some(ctx) => {
            ctx.caches
                .read_coord_1d_cached(ctx.url, ctx.revision, store, &coord_prefix, coord_meta)
                .await?
        }
        None => std::sync::Arc::new(read_coord_1d_values(store, &coord_prefix, coord_meta).await?),
    };
    let cf = if decode_times && !coord_meta.is_string() {
        CfTimeUnits::from_meta(coord_meta)?
    } else {
        None
    };
    let idxs = resolve_sel_indices_values(spec, &vals, cf.as_ref())?;
    if idxs.len() > 1 {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "dimension {dim:?} matched {} slices {multi_err_suffix}",
                idxs.len()
            ),
        });
    }
    Ok(idxs[0] as u64)
}

async fn format_missing_pins_err<Z: ZarrStore>(
    store: &Z,
    group: &GroupView<'_>,
    rank: usize,
    var_name: &str,
    missing: &[(String, u64)],
    decode_times: bool,
    dim_kind: &str,
) -> ZarrError {
    let mut parts = Vec::with_capacity(missing.len());
    for (dim, len) in missing {
        let range = coord_range_hint(store, group, dim, *len, decode_times).await;
        parts.push(format!("{dim} {range}"));
    }
    ZarrError::InvalidSelection {
        detail: format!(
            "{rank}D variable {var_name:?} requires 'sel' pinning for all {dim_kind} dimensions; missing: {}",
            parts.join(", ")
        ),
    }
}

pub async fn resolve_non_spatial_slices_parts<Z: ZarrStore>(
    params: &ZarrNonSpatialSliceParams<'_, Z>,
) -> Result<Vec<(usize, u64)>, ZarrError> {
    resolve_non_spatial_slices_with_pins(params, &[]).await
}

pub(crate) async fn resolve_non_spatial_slices_with_pins<Z: ZarrStore>(
    params: &ZarrNonSpatialSliceParams<'_, Z>,
    pinned_indices: &[(String, u64)],
) -> Result<Vec<(usize, u64)>, ZarrError> {
    resolve_non_spatial_slices_with_pins_cached(params, pinned_indices, None).await
}

pub(crate) async fn resolve_non_spatial_slices_with_pins_cached<Z: ZarrStore>(
    params: &ZarrNonSpatialSliceParams<'_, Z>,
    pinned_indices: &[(String, u64)],
    cache_ctx: Option<ZarrCoordCacheCtx<'_>>,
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
    let specs = parse_and_validate_sel(sel_params, dims, false)?;
    if !pinned_indices.is_empty() {
        let selectable: Vec<&str> = dims
            .non_spatial
            .iter()
            .filter_map(|ns| ns.name.as_deref())
            .collect();
        for (i, (dim, idx)) in pinned_indices.iter().enumerate() {
            if !selectable.contains(&dim.as_str()) {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "unknown or spatial dimension {dim:?} in sel (selectable non-spatial dimensions: {selectable:?})"
                    ),
                });
            }
            if specs.iter().any(|s| s.dim == *dim) {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "dimension {dim:?} specified with both pinned index and explicit selector"
                    ),
                });
            }
            if pinned_indices[..i]
                .iter()
                .any(|(d, p)| d == dim && p != idx)
            {
                return Err(ZarrError::InvalidSelection {
                    detail: format!("conflicting pinned indices for dimension {dim:?}"),
                });
            }
        }
    }
    if rank == 2 {
        return Ok(Vec::new());
    }

    enum DimPlan<'a> {
        Fixed(usize, u64),
        Resolve(
            &'a cogzilla_zarr::NonSpatialAxis,
            &'a cogzilla_zarr::SelDimSpec,
        ),
    }
    let mut plans = Vec::with_capacity(dims.non_spatial.len());
    let mut missing: Vec<(String, u64)> = Vec::new();
    for ns in &dims.non_spatial {
        if let Some(&(_, idx)) = ns
            .name
            .as_deref()
            .and_then(|d| pinned_indices.iter().find(|(pd, _)| pd == d))
        {
            if idx >= ns.len {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "resolved index {idx} out of bounds for dimension {:?} (len {})",
                        ns.name.as_deref().unwrap_or(""),
                        ns.len
                    ),
                });
            }
            plans.push(DimPlan::Fixed(ns.axis, idx));
        } else if let Some(spec) = ns
            .name
            .as_deref()
            .and_then(|d| specs.iter().find(|s| s.dim == d))
        {
            plans.push(DimPlan::Resolve(ns, spec));
        } else if rank == 3 {
            plans.push(DimPlan::Fixed(ns.axis, bidx_0based.unwrap_or(0)));
        } else if ns.len == 1 {
            plans.push(DimPlan::Fixed(ns.axis, 0));
        } else {
            missing.push((
                ns.name
                    .clone()
                    .unwrap_or_else(|| format!("axis_{}", ns.axis)),
                ns.len,
            ));
        }
    }
    if !missing.is_empty() {
        return Err(format_missing_pins_err(
            store,
            group,
            rank,
            var_name,
            &missing,
            decode_times,
            "non-spatial",
        )
        .await);
    }
    let resolved = futures_util::future::try_join_all(plans.into_iter().map(|plan| async move {
        match plan {
            DimPlan::Fixed(axis, idx) => Ok::<_, ZarrError>((axis, idx)),
            DimPlan::Resolve(ns, spec) => {
                let idx = resolve_pinned_dim_index(
                    store,
                    hierarchy,
                    group,
                    spec,
                    decode_times,
                    ns.len,
                    "via 'sel'; single-band raster operation requires a single pinned value",
                    cache_ctx,
                )
                .await?;
                Ok((ns.axis, idx))
            }
        }
    }))
    .await?;
    Ok(resolved)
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
    let specs = parse_and_validate_sel(sel_params, &sel_var.dims, true)?;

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
        if let Some(spec) = ns
            .name
            .as_deref()
            .and_then(|d| specs.iter().find(|s| s.dim == d))
        {
            let idx = resolve_pinned_dim_index(
                store,
                hierarchy,
                group,
                spec,
                decode_times,
                ns.len,
                "via sel=; non-temporal dimensions require a single pinned value",
                None,
            )
            .await?;
            pinned.push((ns.axis, idx));
        } else if ns.len == 1 {
            pinned.push((ns.axis, 0));
        } else {
            missing.push((
                ns.name
                    .clone()
                    .unwrap_or_else(|| format!("axis_{}", ns.axis)),
                ns.len,
            ));
        }
    }
    if !missing.is_empty() {
        return Err(format_missing_pins_err(
            store,
            group,
            sel_var.meta.rank(),
            &sel_var.name,
            &missing,
            decode_times,
            "non-temporal",
        )
        .await);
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
        validate_coord_shape(cm, &time_dim_name, time_ns.len)?;
        let vals = read_coord_1d_values(store, &coord_prefix, cm).await?;
        match &vals {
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
                    resolve_sel_indices_values(spec, &vals, None)?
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
            _ => {
                let cf = if decode_times {
                    CfTimeUnits::from_meta(cm)?
                } else {
                    None
                };
                let pairs = if let Some(spec) =
                    matching_spec.filter(|spec| spec.values.iter().any(|v| v.contains("..")))
                {
                    resolve_sel_range_indices_for_array(spec, &vals, cm, cf.as_ref())?
                } else {
                    let fnums: std::borrow::Cow<'_, [f64]> = match &vals {
                        CoordValues::Numeric(nums) => std::borrow::Cow::Borrowed(nums),
                        _ => std::borrow::Cow::Owned(vals.to_f64_vec().unwrap_or_default()),
                    };
                    if let Some(spec) = matching_spec {
                        resolve_sel_indices_values(spec, &vals, cf.as_ref())?
                            .into_iter()
                            .map(|i| (i, fnums[i]))
                            .collect()
                    } else if let CoordValues::MaskedInteger(nums) = &vals {
                        nums.iter()
                            .enumerate()
                            .filter_map(|(i, n)| n.map(|n| (i, n as f64)))
                            .collect()
                    } else {
                        fnums.iter().copied().enumerate().collect()
                    }
                };
                for &(idx, val) in &pairs {
                    let lbl = match (&cf, &vals) {
                        (Some(cft), CoordValues::Int64(nums)) => {
                            json!(cft.decode_i128_to_iso(i128::from(nums[idx])))
                        }
                        (Some(cft), CoordValues::Uint64(nums)) => {
                            json!(cft.decode_i128_to_iso(i128::from(nums[idx])))
                        }
                        (Some(cft), CoordValues::MaskedInteger(nums)) => {
                            json!(nums[idx].and_then(|n| cft.decode_i128_to_iso(n)))
                        }
                        (Some(cft), _) => json!(cft.decode_to_iso(val)),
                        (None, CoordValues::MaskedInteger(nums)) => json!(nums[idx]),
                        (None, CoordValues::Int64(nums)) => json!(nums[idx]),
                        (None, CoordValues::Uint64(nums)) => json!(nums[idx]),
                        (None, _) => json!(val),
                    };
                    time_labels.insert(idx, lbl);
                }
                (pairs, cf)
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
        let max_t_chunks = caps.max_chunks_per_request.max(caps.max_timeseries_chunks) as u64;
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
    resolve_zarr_selection_with_pins(params, &[]).await
}

pub(crate) async fn resolve_zarr_selection_with_pins<Z: ZarrStore>(
    params: &ZarrSelectionParams<'_, Z>,
    pinned_indices: &[(String, u64)],
) -> Result<ZarrBandSelection, ZarrError> {
    resolve_zarr_selection_with_pins_cached(params, pinned_indices, None).await
}

pub(crate) async fn resolve_zarr_selection_with_pins_cached<Z: ZarrStore>(
    params: &ZarrSelectionParams<'_, Z>,
    pinned_indices: &[(String, u64)],
    cache_ctx: Option<ZarrCoordCacheCtx<'_>>,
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
        let pinned = resolve_non_spatial_slices_with_pins_cached(
            &ZarrNonSpatialSliceParams {
                store,
                hierarchy,
                group,
                var_name: &sel_var.name,
                rank: sel_var.meta.rank(),
                dims: &sel_var.dims,
                sel_params,
                bidx_0based,
                decode_times,
            },
            pinned_indices,
            cache_ctx,
        )
        .await?;
        return Ok(ZarrBandSelection::Single(pinned));
    };

    if !pinned_indices.is_empty() {
        return Err(ZarrError::InvalidSelection {
            detail: "pre-resolved pinned_indices are not supported with 'temporal_op'".into(),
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

#[cfg(test)]
mod tests;
