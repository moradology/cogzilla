//! Thin HTTP query adapter and [`ZarrReader`] openers for `/zarr/*`.

use std::sync::Arc;

use cogzilla_tiler::ComplexMode;
use cogzilla_tiler::CrsModel;
use cogzilla_tiler::OutputFormat;
use cogzilla_tiler::ResampleMode;
use cogzilla_tiler::plan::dims::is_same_resample_crs;
use cogzilla_tiler::zarr::{
    ResolvedTemporalAxis, ZarrBandSelection, ZarrOpenOpts, ZarrRenderOpts, ZarrRenderSpec,
    ZarrRenderSpecParams, build_zarr_render_spec, zarr_expression_max_band,
};
use cogzilla_tiler::{IcechunkRef, SelectedVariable, TilerError, ZarrError, ZarrHierarchy};

use crate::engine::TileEngine;

use super::super::query::{RequestParams, RescaleSpec, ZarrParams};
use super::vector_field::invalid;
use super::{ServerZarrReader, ServerZarrStore};

/// Reject an unparsable `complex_mode`, and `coherence`, which needs two bands, where a route
/// samples one band at a time.
pub(super) fn check_complex_mode(q: &ZarrQuery, route: &str) -> Result<(), TilerError> {
    if let Some(msg) = &q.common.complex_mode_error {
        return Err(ZarrError::InvalidSelection {
            detail: msg.clone(),
        }
        .into());
    }
    if q.common.complex_mode == Some(ComplexMode::Coherence) {
        return Err(TilerError::BadRequest(format!(
            "complex_mode=coherence is not supported on {route}"
        )));
    }
    Ok(())
}

#[derive(Clone)]
pub(super) struct ZarrQuery {
    pub(super) common: RequestParams,
    pub(super) zp: ZarrParams,
    pub(super) rescale: Option<RescaleSpec>,
    pub(super) coord_crs: Option<u16>,
    pub(super) dst_crs: Option<u16>,
    pub(super) shape_mask: bool,
    pub(super) area_weighted: bool,
}

impl ZarrQuery {
    pub(super) fn from_parts(common: RequestParams, zp: ZarrParams) -> Self {
        let rescale = common.rescale.last().copied();
        let coord_crs = zp.coord_crs_raw_epsg;
        let dst_crs = zp
            .dst_crs_raw_epsg
            .or_else(|| common.dst_crs.as_ref().map(|(_, epsg)| *epsg));
        let (shape_mask, area_weighted) = (common.shape_mask, common.area_weighted);
        Self {
            common,
            zp,
            rescale,
            coord_crs,
            dst_crs,
            shape_mask,
            area_weighted,
        }
    }

    pub(super) fn validate_resample(&self) -> Result<(), ZarrError> {
        if let Some(err) = self
            .common
            .errors
            .iter()
            .find(|e| e.is_invalid_param_in(&["resample", "resampling", "reproject"]))
        {
            return Err(ZarrError::InvalidSelection {
                detail: err.message.clone(),
            });
        }
        Ok(())
    }

    pub(super) fn url(&self) -> Option<&str> {
        self.common.urls.last().map(String::as_str)
    }

    pub(super) fn has_key(&self, names: &[&str]) -> bool {
        self.common.keys.iter().any(|k| names.contains(&k.as_str()))
    }

    /// Whether `resample=` / `resampling=` was passed.
    pub(super) fn resample_explicit(&self) -> bool {
        self.has_key(&["resample", "resampling"])
    }

    /// The mode for rendering a `source` CRS onto a `target` grid, and whether the request named
    /// it: `resampling` in the source's own CRS, `reproject` for a warp.
    pub(super) fn resample_for(
        &self,
        source: &CrsModel,
        target: &CrsModel,
        target_is_crs84: bool,
    ) -> (ResampleMode, bool) {
        if is_same_resample_crs(source, target, target_is_crs84) {
            (self.zp.resample, self.resample_explicit())
        } else {
            (self.zp.reproject, self.has_key(&["reproject"]))
        }
    }

    pub(super) fn buffer_explicit(&self) -> bool {
        self.common.tile_buffer != cogzilla_tiler::TileBuffer::Default
    }

    pub(super) fn max_size(&self) -> Option<u32> {
        self.has_key(&["max_size"])
            .then_some(self.common.max_size.to_raw())
    }

    pub(super) fn to_render_opts(&self) -> ZarrRenderOpts {
        let c = &self.common;
        ZarrRenderOpts {
            unscale: c.unscale,
            nodata: c.nodata,
            nodata_scalar: c.nodata_scalar(),
            resample: self.zp.resample,
            complex_mode: c.complex_mode,
            rescale: self.rescale.and_then(|r| r.as_numeric()),
            colormap: c.colormap,
            colormap_explicit: c.colormap_explicit,
            return_mask: c.return_mask,
            tiff_options: c.geotiff_write_options(),
        }
    }
    pub(super) fn validate_single_band_bidx(&self) -> Result<(), ZarrError> {
        if self.zp.bidx.len() > 1 {
            return Err(ZarrError::InvalidSelection {
                detail:
                    "multiple bidx values are not supported on single-band Zarr rendering routes"
                        .into(),
            });
        }
        Ok(())
    }

    pub(super) fn to_open_opts(
        &self,
        require_pinned: bool,
        default_multiscale: bool,
    ) -> Result<ZarrOpenOpts, ZarrError> {
        let icechunk_ref = IcechunkRef::from_parts(
            self.zp.snapshot.as_deref(),
            self.zp.branch.as_deref(),
            self.zp.tag.as_deref(),
        )?;
        let first_bidx = self.zp.bidx.first().map(|&b| b - 1);
        Ok(ZarrOpenOpts {
            icechunk_ref,
            sel: if require_pinned {
                self.common.zarr_sel.clone()
            } else {
                Vec::new()
            },
            bidx_0based: if require_pinned { first_bidx } else { None },
            decode_times: self.zp.decode_times,
            temporal_op: if require_pinned {
                self.zp.temporal_op.clone()
            } else {
                None
            },
            trend_unit: if require_pinned {
                self.zp.trend_unit.clone()
            } else {
                None
            },
            threshold_explicit: if require_pinned {
                self.zp.threshold_explicit
            } else {
                None
            },
            require_pinned,
            default_multiscale,
            ..ZarrOpenOpts::default()
        })
    }
}

/// Resolve all requested `(band_label, ZarrBandSelection)` pairs for multi-band-capable Zarr
/// routes (`/zarr/point`, `/zarr/points`, `/zarr/profile`, `/zarr/statistics`).
pub(super) fn resolve_zarr_band_selections(
    reader: &ServerZarrReader,
    q: &ZarrQuery,
) -> Result<Vec<(String, ZarrBandSelection)>, ZarrError> {
    let sel_var = reader.asset.selected_variable();
    if !q.zp.bidx.is_empty() {
        if reader.selection.is_temporal() {
            if q.zp.bidx.len() > 1 || q.zp.bidx[0] != 1 {
                return Err(ZarrError::InvalidSelection {
                    detail: "bidx > 1 or multiple bidx values are not supported with temporal_op"
                        .into(),
                });
            }
            return Ok(vec![("b1".to_string(), reader.selection.clone())]);
        }
        if sel_var.dims.non_spatial.len() == 1 {
            if !q.common.zarr_sel.is_empty() {
                if q.zp.bidx.len() > 1 || q.zp.bidx[0] != 1 {
                    return Err(ZarrError::InvalidSelection {
                        detail: "cannot combine sel= with multiple or >1 bidx on a single non-spatial dimension"
                            .into(),
                    });
                }
                return Ok(vec![("b1".to_string(), reader.selection.clone())]);
            }
            let axis = sel_var.dims.non_spatial[0].axis;
            return Ok(q
                .zp
                .bidx
                .iter()
                .map(|&b| {
                    (
                        format!("b{b}"),
                        ZarrBandSelection::Single(vec![(axis, b - 1)]),
                    )
                })
                .collect());
        }
        return Ok(q
            .zp
            .bidx
            .iter()
            .map(|&b| (format!("b{b}"), reader.selection.clone()))
            .collect());
    }

    if let Some(expr_raw) = q.common.expr_raw.as_deref()
        && !reader.selection.is_temporal()
        && sel_var.dims.non_spatial.len() == 1
        && q.common.zarr_sel.is_empty()
    {
        let max_band = zarr_expression_max_band(expr_raw);
        if max_band > 1 {
            let band_count = sel_var.dims.non_spatial[0].len.max(1);
            if u64::from(max_band) > band_count {
                let noun = if band_count == 1 { "band" } else { "bands" };
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "expression references b{max_band} but variable {:?} only has {band_count} {noun}",
                        sel_var.name
                    ),
                });
            }
            let axis = sel_var.dims.non_spatial[0].axis;
            return Ok((1..=max_band)
                .map(|b| {
                    (
                        format!("b{b}"),
                        ZarrBandSelection::Single(vec![(axis, u64::from(b - 1))]),
                    )
                })
                .collect());
        }
    }

    Ok(vec![("b1".to_string(), reader.selection.clone())])
}

#[cfg(test)]
thread_local! {
    pub(super) static RENDER_SPEC_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn zarr_render_spec_from_query(q: &ZarrQuery) -> Result<ZarrRenderSpec, ZarrError> {
    #[cfg(test)]
    RENDER_SPEC_BUILDS.set(RENDER_SPEC_BUILDS.get() + 1);
    q.validate_resample()?;
    let c = &q.common;
    // The effective buffer can be zero after omission, vector clipping or algorithm cropping.
    cogzilla_tiler::HalfPixels::from_f64(c.buffer.into()).map_err(|msg| {
        ZarrError::InvalidSelection {
            detail: format!("effective buffer {} out of range: {msg}", c.buffer),
        }
    })?;
    if let Some(bad) = c.algorithm_params_unread.as_deref() {
        return Err(ZarrError::InvalidSelection {
            detail: format!("algorithm_params is not valid JSON: {bad}"),
        });
    }
    if let Some(msg) = c.algorithm_error.as_deref() {
        return Err(ZarrError::InvalidSelection {
            detail: msg.to_string(),
        });
    }
    if let Some(msg) = c.complex_mode_error.as_deref() {
        return Err(ZarrError::InvalidSelection {
            detail: msg.to_string(),
        });
    }
    if let Some(err) = c.errors.iter().find(|e| {
        e.is_invalid_param_in(&[
            "tiff_compression",
            "tiff_predictor",
            "tiff_tile_size",
            "tiff_tiled",
            "tiff_overviews",
        ])
    }) {
        return Err(ZarrError::InvalidSelection {
            detail: err.message.clone(),
        });
    }
    let mut spec = build_zarr_render_spec(ZarrRenderSpecParams {
        buffer: c.buffer,
        algorithm: if c.registered_algorithm.is_some() {
            None
        } else {
            c.algorithm.as_deref()
        },
        complex_mode: c.complex_mode,
        expression: c.expr_raw.as_deref(),
        custom_colormap_json: c.custom_colormap_json.as_deref(),
        color_formula: c.color_formula.as_deref(),
        has_rescale: q.rescale.is_some(),
        is_percentile_rescale: q.rescale.is_some_and(|r| r.is_percentile()),
        colormap_type_linear: c.colormap_type_linear,
        colormap_space: c.colormap_space,
        cast_dtype: c.cast_dtype.as_deref(),
        dem: crate::http::band_request::dem_params(c),
        threshold: c.threshold,
        speckle_window: c.speckle_window,
        speckle_looks: c.speckle_looks,
        speckle_to_db: c.speckle_to_db,
    })?;
    if let Some(ref registered) = c.registered_colormap {
        spec.custom_cmap = Some(registered.clone().with_space(c.colormap_space));
    }
    Ok(spec)
}

pub(super) fn zarr_contour_spec(
    q: &ZarrQuery,
) -> Result<cogzilla_tiler::vector::ContourExtractSpec, ZarrError> {
    if let Some(msg) = q.common.algorithm_error.as_deref() {
        return Err(ZarrError::InvalidSelection {
            detail: msg.to_string(),
        });
    }
    cogzilla_tiler::vector::ContourExtractSpec::from_opts(
        q.common.contour_increment_f64,
        q.common.contour_minz_f64,
        q.common.contour_maxz_f64,
    )
    .map_err(|e| invalid(e.to_string()))
}

pub(super) fn parse_output_format(
    ext: Option<&str>,
    q: &ZarrQuery,
) -> Result<(OutputFormat, &'static str), ZarrError> {
    if let Some(err) = q
        .common
        .errors
        .iter()
        .find(|e| e.is_invalid_param("quality"))
    {
        return Err(ZarrError::InvalidSelection {
            detail: err.message.clone(),
        });
    }
    let raw_ext = ext
        .or(q.common.format_param.as_deref())
        .unwrap_or("png")
        .trim()
        .to_ascii_lowercase();
    match raw_ext.as_str() {
        "tif" | "tiff" => Ok((
            OutputFormat::RawF32,
            crate::api::representation::TIFF.media_type,
        )),
        other => crate::http::parsing::parse_pq_ext_format(other, &q.common)
            .map_err(|e| invalid(e.to_string())),
    }
}

pub(super) async fn open_store_and_hierarchy(
    engine: &TileEngine,
    q: &ZarrQuery,
) -> Result<
    (
        ServerZarrStore,
        Arc<ZarrHierarchy>,
        cogzilla_tiler::zarr::ZarrSourceRevision,
    ),
    ZarrError,
> {
    let ice_ref = IcechunkRef::from_parts(
        q.zp.snapshot.as_deref(),
        q.zp.branch.as_deref(),
        q.zp.tag.as_deref(),
    )?;
    cogzilla_tiler::zarr::open_store_and_hierarchy_with_ref(
        &engine.store,
        &engine.tiler.zarr_caches,
        q.url().unwrap_or(""),
        &ice_ref,
    )
    .await
}

fn validate_bidx_for_reader(reader: &ServerZarrReader, q: &ZarrQuery) -> Result<(), ZarrError> {
    if q.zp.bidx.is_empty() {
        return Ok(());
    }
    let sel_var = reader.asset.selected_variable();
    let band_count: u64 = if sel_var.dims.non_spatial.len() == 1 {
        sel_var.dims.non_spatial[0].len.max(1)
    } else {
        1
    };
    let noun = if band_count == 1 { "band" } else { "bands" };
    for &b in &q.zp.bidx {
        if b > band_count {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "band index {b} out of range (variable {:?} has {band_count} {noun})",
                    sel_var.name
                ),
            });
        }
    }
    Ok(())
}

pub(super) async fn open_zarr_reader(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    require_pinned: bool,
    default_multiscale: bool,
) -> Result<Arc<ServerZarrReader>, ZarrError> {
    let opts = q.to_open_opts(require_pinned, default_multiscale)?;
    let reader = ServerZarrReader::open_zarr(
        &engine.store,
        &engine.tiler.zarr_caches,
        engine.gpu.clone(),
        Some(Arc::clone(&engine.stats)),
        q.url().unwrap_or(""),
        q.zp.variable.as_deref(),
        q.zp.group.as_deref(),
        &opts,
    )
    .await?;
    validate_bidx_for_reader(&reader, q)?;
    Ok(reader)
}

pub(super) async fn open_zarr_reader_for_tile(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    dst_crs: &CrsModel,
    tile_bounds: [f64; 4],
    out_dim: u32,
) -> Result<Arc<ServerZarrReader>, ZarrError> {
    let opts = q.to_open_opts(true, false)?;
    let reader = ServerZarrReader::open_zarr_for_tile(
        &engine.store,
        &engine.tiler.zarr_caches,
        engine.gpu.clone(),
        Some(Arc::clone(&engine.stats)),
        q.url().unwrap_or(""),
        q.zp.variable.as_deref(),
        q.zp.group.as_deref(),
        dst_crs,
        tile_bounds,
        out_dim,
        &opts,
    )
    .await?;
    validate_bidx_for_reader(&reader, q)?;
    Ok(reader)
}

pub(super) async fn resolve_temporal_axis_and_slices(
    store: &ServerZarrStore,
    hierarchy: &ZarrHierarchy,
    group: &cogzilla_tiler::GroupView<'_>,
    sel_var: &SelectedVariable<'_>,
    q: &ZarrQuery,
    require_numeric_time: bool,
) -> Result<ResolvedTemporalAxis, ZarrError> {
    cogzilla_tiler::zarr::resolve_temporal_axis_and_slices(
        store,
        hierarchy,
        group,
        sel_var,
        &q.common.zarr_sel,
        q.zp.decode_times,
        require_numeric_time,
    )
    .await
}

#[cfg(test)]
mod tests;
