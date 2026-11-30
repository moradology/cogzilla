//! HTTP query projection, path segment parsers, and store/selection openers for `/zarr/*`.

use std::sync::Arc;

use cogzilla_kernel::geotiff::GeoTiffWriteOptions;
use cogzilla_kernel::{ColorFormula, ColormapName, CustomColormap, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_tiler::zarr::{
    ResolvedTemporalAxis, ZarrAlg, ZarrBandSelection, ZarrRenderOpts, ZarrRenderSpec,
};
use cogzilla_zarr::{IcechunkRef, ZarrError, ZarrHierarchy};

use super::{ServerZarrStore, server_zarr_caches};

/// Parsed `/zarr/*` query parameters, projected from the shared [`super::super::query::parse_zarr_request`]
/// parser so all 12 common parameters follow the exact same rules as `/cog`, `/stac`,
/// `/mosaicjson`, and `/searches`.
#[derive(Clone, Debug)]
pub(super) struct ZarrQuery {
    pub(super) url: Option<String>,
    pub(super) variable: Option<String>,
    pub(super) group: Option<String>,
    pub(super) sel: Vec<String>,
    pub(super) snapshot: Option<String>,
    pub(super) branch: Option<String>,
    pub(super) tag: Option<String>,
    pub(super) bidx: Option<u64>,
    pub(super) decode_times: bool,
    pub(super) show_times: bool,
    pub(super) temporal_op: Option<String>,
    pub(super) trend_unit: Option<String>,
    pub(super) threshold_explicit: Option<f64>,
    pub(super) rescale: Option<super::super::query::RescaleSpec>,
    pub(super) colormap: ColormapName,
    pub(super) resample: ResampleMode,
    pub(super) resample_explicit: bool,
    pub(super) nodata: Option<f32>,
    pub(super) unscale: bool,
    pub(super) return_mask: bool,
    pub(super) max_size: Option<u32>,
    pub(super) width: Option<u32>,
    pub(super) height: Option<u32>,
    pub(super) bbox_param: Option<[f64; 4]>,
    pub(super) bbox_crs: Option<(CrsModel, u16)>,
    pub(super) tilesize: Option<u32>,
    pub(super) format: Option<String>,
    pub(super) coord_crs: Option<u16>,
    pub(super) dst_crs: Option<u16>,
    pub(super) shape_mask: bool,
    pub(super) area_weighted: bool,
    pub(super) stats_opts: Result<crate::stats::StatsOptions, String>,
    pub(super) algorithm: Option<String>,
    pub(super) algorithm_error: Option<String>,
    pub(super) algorithm_params_unread: Option<String>,
    pub(super) azimuth: f32,
    pub(super) azimuth_param: Option<f32>,
    pub(super) altitude: Option<f32>,
    pub(super) z_factor: f32,
    pub(super) blend_intensity: f32,
    pub(super) multidirectional: bool,
    pub(super) minz_opt: Option<f32>,
    pub(super) maxz_opt: Option<f32>,
    pub(super) curvature_kind: cogzilla_raster::CurvatureKind,
    pub(super) openness_kind: cogzilla_raster::OpennessKind,
    pub(super) radius: Option<u8>,
    pub(super) tpi_radius_m: Option<f32>,
    pub(super) dem_normalize: bool,
    pub(super) directions: u8,
    pub(super) penumbra_deg: f32,
    pub(super) cast_shadows: bool,
    pub(super) ambient_svf: f32,
    pub(super) shadow_radius: u8,
    pub(super) threshold: f32,
    pub(super) contour_increment: f32,
    pub(super) contour_thickness: u32,
    pub(super) contour_minz: f32,
    pub(super) contour_maxz: f32,
    pub(super) speckle_window: u8,
    pub(super) speckle_looks: f32,
    pub(super) speckle_to_db: bool,
    pub(super) complex_mode: Option<cogzilla_raster::ComplexMode>,
    pub(super) complex_mode_error: Option<String>,
    pub(super) contour_increment_f64: Option<f64>,
    pub(super) contour_minz_f64: Option<f64>,
    pub(super) contour_maxz_f64: Option<f64>,
    pub(super) expression: Option<String>,
    pub(super) color_formula: Option<String>,
    pub(super) custom_colormap_json: Option<String>,
    pub(super) colormap_explicit: bool,
    pub(super) colormap_type_linear: bool,
    pub(super) buffer: f32,
    pub(super) buffer_explicit: bool,
    pub(super) zones_url: Option<String>,
    pub(super) id_field: Option<String>,
    pub(super) columns: Option<Vec<String>>,
    pub(super) return_geometry: bool,
    pub(super) tiff_options: GeoTiffWriteOptions,
    pub(super) tiff_error: Option<String>,
}

impl ZarrQuery {
    pub(super) fn from_parts(
        common: super::super::query::RequestParams,
        zp: super::super::query::ZarrParams,
    ) -> Self {
        let has_key = |names: &[&str]| common.keys.iter().any(|k| names.contains(&k.as_str()));
        let stats_opts =
            super::super::build_stats_options(&common, false).map_err(|e| e.to_string());
        let area_weighted = common.area_weighted;
        let tiff_options = common.geotiff_write_options();
        let tiff_error = common
            .errors
            .iter()
            .find(|e| e.starts_with("invalid tiff_"))
            .cloned();
        Self {
            url: common.urls.last().cloned(),
            variable: zp.variable,
            group: zp.group,
            sel: zp.sel,
            snapshot: zp.snapshot,
            branch: zp.branch,
            tag: zp.tag,
            bidx: zp.bidx,
            decode_times: zp.decode_times,
            show_times: zp.show_times,
            temporal_op: zp.temporal_op,
            trend_unit: zp.trend_unit,
            threshold_explicit: zp.threshold_explicit,
            rescale: common.rescale.last().copied(),
            colormap: common.colormap,
            resample: zp.resample,
            resample_explicit: has_key(&["resample", "resampling", "reproject"]),
            nodata: common.nodata,
            unscale: common.unscale,
            return_mask: common.return_mask,
            max_size: has_key(&["max_size"])
                .then_some(if common.max_size_zero { 0 } else { common.max_size }),
            width: common.width,
            height: common.height,
            bbox_param: common.bbox_param,
            bbox_crs: common.bbox_crs,
            tilesize: zp.tilesize,
            format: common.format_param,
            coord_crs: zp.coord_crs_raw_epsg,
            dst_crs: zp
                .dst_crs_raw_epsg
                .or_else(|| common.dst_crs.map(|(_, epsg)| epsg)),
            shape_mask: common.shape_mask,
            area_weighted,
            stats_opts,
            algorithm: common.algorithm,
            algorithm_error: common.algorithm_error,
            algorithm_params_unread: common.algorithm_params_unread,
            azimuth: common.azimuth,
            azimuth_param: common.azimuth_param,
            altitude: common.altitude,
            z_factor: common.z_factor,
            blend_intensity: common.blend_intensity,
            multidirectional: common.multidirectional,
            minz_opt: common.minz_opt,
            maxz_opt: common.maxz_opt,
            curvature_kind: common.curvature_kind,
            openness_kind: common.openness_kind,
            radius: common.radius,
            tpi_radius_m: common.tpi_radius_m,
            dem_normalize: common.dem_normalize,
            directions: common.directions,
            penumbra_deg: common.penumbra_deg,
            cast_shadows: common.cast_shadows,
            ambient_svf: common.ambient_svf,
            shadow_radius: common.shadow_radius,
            threshold: common.threshold,
            contour_increment: common.contour_increment,
            contour_thickness: common.contour_thickness,
            contour_minz: common.contour_minz,
            contour_maxz: common.contour_maxz,
            speckle_window: common.speckle_window,
            speckle_looks: common.speckle_looks,
            speckle_to_db: common.speckle_to_db,
            complex_mode: common.complex_mode,
            complex_mode_error: common.complex_mode_error,
            contour_increment_f64: common.contour_increment_f64,
            contour_minz_f64: common.contour_minz_f64,
            contour_maxz_f64: common.contour_maxz_f64,
            expression: common.expr_raw,
            color_formula: common.color_formula,
            custom_colormap_json: common.custom_colormap_json,
            colormap_explicit: common.colormap_explicit,
            colormap_type_linear: common.colormap_type_linear,
            buffer: common.buffer,
            buffer_explicit: has_key(&["buffer"]),
            zones_url: common.zones_url,
            id_field: common.id_field,
            columns: common.columns,
            return_geometry: common.return_geometry,
            tiff_options,
            tiff_error,
        }
    }

    pub(super) fn needs_general_render(&self) -> bool {
        self.algorithm.is_some()
            || self.expression.is_some()
            || self.color_formula.is_some()
            || self.custom_colormap_json.is_some()
            || self.buffer > 0.0
            || !self.return_mask
    }

    pub(super) fn resample_mode(&self) -> ResampleMode {
        self.resample
    }

    pub(super) fn colormap(&self) -> ColormapName {
        self.colormap
    }

    pub(super) fn numeric_rescale(&self) -> Option<(f32, f32)> {
        self.rescale.and_then(|r| r.as_numeric())
    }

    pub(super) fn to_dem_params(&self) -> cogzilla_tiler::algorithms::DemParams {
        cogzilla_tiler::algorithms::DemParams {
            azimuth: self.azimuth,
            azimuth_param: self.azimuth_param,
            altitude: self.altitude,
            z_factor: self.z_factor,
            blend_intensity: self.blend_intensity,
            multidirectional: self.multidirectional,
            cast_shadows: self.cast_shadows,
            ambient_svf: self.ambient_svf,
            shadow_radius: self.shadow_radius,
            penumbra_deg: self.penumbra_deg,
            curvature_kind: self.curvature_kind,
            dem_normalize: self.dem_normalize,
            radius: self.radius,
            tpi_radius_m: self.tpi_radius_m,
            directions: self.directions,
            openness_kind: self.openness_kind,
            minz_opt: self.minz_opt,
            maxz_opt: self.maxz_opt,
            contour_increment: self.contour_increment,
            contour_thickness: self.contour_thickness,
            contour_minz: self.contour_minz,
            contour_maxz: self.contour_maxz,
        }
    }

    pub(super) fn to_render_opts(&self) -> ZarrRenderOpts {
        ZarrRenderOpts {
            unscale: self.unscale,
            nodata: self.nodata,
            resample: self.resample_mode(),
            complex_mode: self.complex_mode,
            rescale: self.numeric_rescale(),
            colormap: self.colormap(),
            colormap_explicit: self.colormap_explicit,
            return_mask: self.return_mask,
            tiff_options: self.tiff_options,
            has_expression: self.expression.is_some(),
            has_algorithm: self.algorithm.is_some(),
            has_colormap_override: self.custom_colormap_json.is_some(),
            has_color_formula: self.color_formula.is_some(),
        }
    }
}

pub(super) fn zarr_render_spec_from_query(q: &ZarrQuery) -> Result<ZarrRenderSpec, ZarrError> {
    if !q.buffer.is_finite() || q.buffer < 0.0 || q.buffer > 256.0 {
        return Err(ZarrError::InvalidSelection {
            detail: format!("buffer {} out of range [0, 256]", q.buffer),
        });
    }
    if let Some(ref bad) = q.algorithm_params_unread {
        return Err(ZarrError::InvalidSelection {
            detail: format!("algorithm_params is not valid JSON: {bad}"),
        });
    }
    if let Some(ref msg) = q.algorithm_error {
        return Err(ZarrError::InvalidSelection {
            detail: msg.clone(),
        });
    }
    if let Some(ref msg) = q.complex_mode_error {
        return Err(ZarrError::InvalidSelection {
            detail: msg.clone(),
        });
    }
    if q.complex_mode == Some(cogzilla_raster::ComplexMode::Coherence) {
        return Err(ZarrError::InvalidSelection {
            detail: "complex_mode=coherence requires 2 bands (use a 2-band complex COG with ?bidx=1,2)".into(),
        });
    }
    if let Some(ref msg) = q.tiff_error {
        return Err(ZarrError::InvalidSelection {
            detail: msg.clone(),
        });
    }
    let expr = match q.expression.as_deref() {
        Some(s) => Some(ZarrRenderSpec::compile_single_band_expr(s)?),
        None => None,
    };
    let alg = match q.algorithm.as_deref() {
        Some(name) => {
            // Single authoritative DEM/algorithm resolver via cogzilla_tiler::algorithms::resolve_dem_spec (#848).
            let parsed = ZarrAlg::from_name(
                name,
                &q.to_dem_params(),
                q.threshold,
                q.speckle_window,
                q.speckle_looks,
                q.speckle_to_db,
            )?;
            if matches!(parsed, ZarrAlg::DemStencil { .. } | ZarrAlg::TerrainRgb(_))
                && q.rescale.is_some_and(|r| r.is_percentile())
            {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "rescale=auto / percentile rescale is not supported with DEM algorithm '{name}'"
                    ),
                });
            }
            Some(parsed)
        }
        None => None,
    };
    if let Some(ref prog) = expr
        && prog.halo_pixels() > 0
        && matches!(alg, Some(ZarrAlg::Speckle(_)))
    {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "spatial operator '{}' cannot be combined with speckle filtering on Zarr",
                prog.first_spatial_op_name().unwrap_or("focal")
            ),
        });
    }
    let custom_cmap = match q.custom_colormap_json.as_deref() {
        Some(j) => Some(
            CustomColormap::from_json_str_with_type(
                j,
                q.rescale.is_some(),
                q.colormap_type_linear,
            )
            .map_err(|e| ZarrError::InvalidSelection {
                detail: format!("invalid colormap JSON: {e}"),
            })?,
        ),
        None => None,
    };
    let color_formula = match q.color_formula.as_deref() {
        Some(s) => Some(
            ColorFormula::parse(s).map_err(|e| ZarrError::InvalidSelection {
                detail: format!("invalid color_formula '{s}': {e}"),
            })?,
        ),
        None => None,
    };
    Ok(ZarrRenderSpec {
        expr,
        alg,
        custom_cmap,
        color_formula,
    })
}

pub(super) fn zarr_contour_spec(
    q: &ZarrQuery,
) -> Result<crate::stats::contours::ContourExtractSpec, ZarrError> {
    if let Some(msg) = q.algorithm_error.as_deref() {
        return Err(ZarrError::InvalidSelection {
            detail: msg.to_string(),
        });
    }
    crate::stats::contours::ContourExtractSpec::from_opts(
        q.contour_increment_f64,
        q.contour_minz_f64,
        q.contour_maxz_f64,
    )
    .map_err(|e| ZarrError::InvalidSelection {
        detail: e.to_string(),
    })
}

pub(super) fn parse_output_format(
    ext: Option<&str>,
    q_fmt: Option<&str>,
) -> (OutputFormat, &'static str) {
    let raw = ext.or(q_fmt).unwrap_or("png").to_ascii_lowercase();
    match raw.as_str() {
        "tif" | "tiff" => (OutputFormat::RawF32, "image/tiff; application=geotiff"),
        // Zarr encoders treat `OutputFormat::RawF32` as GeoTIFF, so do not route raw binary
        // extensions through `parse_ext_format`'s `RawF32` sentinel.
        "f32" | "bin" | "raw" => (OutputFormat::Png, "image/png"),
        other => super::super::parse_ext_format(other, Some(80.0), 85)
            .unwrap_or((OutputFormat::Png, "image/png")),
    }
}

pub(super) fn parse_dims_ext(seg: &str) -> Result<((u32, u32), Option<&str>), ZarrError> {
    let (dims_part, ext) = match seg.rfind('.') {
        Some(pos) => (&seg[..pos], Some(&seg[pos + 1..])),
        None => (seg, None),
    };
    let Some((ws, hs)) = dims_part
        .split_once('x')
        .or_else(|| dims_part.split_once('X'))
    else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid dimensions segment {seg:?} (expected WxH)"),
        });
    };
    let (Ok(w), Ok(h)) = (ws.parse::<u32>(), hs.parse::<u32>()) else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid width/height in {seg:?}"),
        });
    };
    if w == 0 || h == 0 || w > 2048 || h > 2048 {
        return Err(ZarrError::InvalidSelection {
            detail: format!("dimensions {w}x{h} out of allowed range 1..=2048"),
        });
    }
    Ok(((w, h), ext))
}

pub(super) fn split_bbox_ext(seg: &str) -> (String, Option<String>) {
    // e.g. "-123,37,-121.5,38.5.png" -> ("-123,37,-121.5,38.5", Some("png"))
    if let Some(pos) = seg.rfind('.') {
        let after = &seg[pos + 1..];
        if !after.is_empty() && after.bytes().all(|b| b.is_ascii_alphabetic()) {
            return (seg[..pos].to_string(), Some(after.to_string()));
        }
    }
    (seg.to_string(), None)
}

pub(super) async fn open_store_and_hierarchy(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
) -> Result<(ServerZarrStore, Arc<ZarrHierarchy>, String), ZarrError> {
    let url = q.url.as_deref().unwrap_or("");
    let ice_ref = IcechunkRef::from_parts(
        q.snapshot.as_deref(),
        q.branch.as_deref(),
        q.tag.as_deref(),
    )?;
    open_store_and_hierarchy_with_ref(io, url, &ice_ref).await
}

pub(super) async fn open_store_and_hierarchy_with_ref(
    io: &Arc<cogzilla_io::CogStore>,
    url: &str,
    ice_ref: &IcechunkRef,
) -> Result<(ServerZarrStore, Arc<ZarrHierarchy>, String), ZarrError> {
    cogzilla_tiler::zarr::open_store_and_hierarchy_with_ref(
        io,
        server_zarr_caches(),
        url,
        ice_ref,
    )
    .await
}

pub(super) async fn resolve_temporal_axis_and_slices(
    store: &ServerZarrStore,
    hierarchy: &ZarrHierarchy,
    group: &cogzilla_zarr::GroupView<'_>,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    q: &ZarrQuery,
    require_numeric_time: bool,
) -> Result<ResolvedTemporalAxis, ZarrError> {
    cogzilla_tiler::zarr::resolve_temporal_axis_and_slices(
        store,
        hierarchy,
        group,
        sel_var,
        &q.sel,
        q.decode_times,
        require_numeric_time,
    )
    .await
}

pub(super) async fn resolve_zarr_selection(
    store: &ServerZarrStore,
    hierarchy: &ZarrHierarchy,
    group: &cogzilla_zarr::GroupView<'_>,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    q: &ZarrQuery,
) -> Result<ZarrBandSelection, ZarrError> {
    cogzilla_tiler::zarr::resolve_zarr_selection(
        store,
        hierarchy,
        group,
        sel_var,
        &q.sel,
        q.bidx,
        q.decode_times,
        q.temporal_op.as_deref(),
        q.trend_unit.as_deref(),
        q.threshold_explicit,
    )
    .await
}
