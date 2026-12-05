//! Thin HTTP query adapter and [`ZarrReader`] openers for `/zarr/*`.

use std::sync::Arc;

use cogzilla_tiler::deps::kernel::OutputFormat;
use cogzilla_tiler::deps::proj::CrsModel;
use cogzilla_tiler::algorithms::DemParams;
use cogzilla_tiler::zarr::{
    ResolvedTemporalAxis, ZarrBandSelection, ZarrOpenOpts, ZarrRenderOpts, ZarrRenderSpec,
    ZarrRenderSpecParams, build_zarr_render_spec, zarr_expression_max_band,
};
use cogzilla_tiler::deps::zarr::{IcechunkRef, SelectedVariable, ZarrError, ZarrHierarchy};

use crate::engine::TileEngine;

use super::super::query::{RequestParams, RescaleSpec, ZarrParams};
use super::{ServerZarrReader, ServerZarrStore};

#[derive(Clone)]
pub(super) struct ZarrQuery {
    pub(super) common: RequestParams,
    pub(super) zp: ZarrParams,
    pub(super) rescale: Option<RescaleSpec>,
    pub(super) coord_crs: Option<u16>,
    pub(super) dst_crs: Option<u16>,
    pub(super) shape_mask: bool,
    pub(super) area_weighted: bool,
    pub(super) stats_opts: Result<crate::stats::StatsOptions, Arc<crate::engine::EngineError>>,
}

impl ZarrQuery {
    pub(super) fn from_parts(common: RequestParams, zp: ZarrParams) -> Self {
        let stats_opts = crate::http::ogc::build_stats_options(&common, false).map_err(Arc::new);
        let rescale = common.rescale.last().copied();
        let coord_crs = zp.coord_crs_raw_epsg;
        let dst_crs = zp.dst_crs_raw_epsg.or_else(|| common.dst_crs.as_ref().map(|(_, epsg)| *epsg));
        let (shape_mask, area_weighted) = (common.shape_mask, common.area_weighted);
        Self { common, zp, rescale, coord_crs, dst_crs, shape_mask, area_weighted, stats_opts }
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

    pub(super) fn resample_explicit(&self) -> bool {
        self.has_key(&["resample", "resampling", "reproject"])
    }

    pub(super) fn buffer_explicit(&self) -> bool {
        self.has_key(&["buffer"])
    }

    pub(super) fn max_size(&self) -> Option<u32> {
        self.has_key(&["max_size"])
            .then_some(if self.common.max_size_zero { 0 } else { self.common.max_size })
    }

    pub(super) fn to_render_opts(&self) -> ZarrRenderOpts {
        let c = &self.common;
        ZarrRenderOpts {
            unscale: c.unscale,
            nodata: c.nodata,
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
                detail: "multiple bidx values are not supported on single-band Zarr rendering routes"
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
            sel: if require_pinned { self.common.zarr_sel.clone() } else { Vec::new() },
            bidx_0based: if require_pinned { first_bidx } else { None },
            decode_times: self.zp.decode_times,
            temporal_op: if require_pinned { self.zp.temporal_op.clone() } else { None },
            trend_unit: if require_pinned { self.zp.trend_unit.clone() } else { None },
            threshold_explicit: if require_pinned { self.zp.threshold_explicit } else { None },
            cube_vars_hint: None,
            require_pinned,
            default_multiscale,
            caps: None,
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
                .map(|&b| (format!("b{b}"), ZarrBandSelection::Single(vec![(axis, b - 1)])))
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
                .map(|b| (format!("b{b}"), ZarrBandSelection::Single(vec![(axis, u64::from(b - 1))])))
                .collect());
        }
    }

    Ok(vec![("b1".to_string(), reader.selection.clone())])
}

pub(super) fn zarr_render_spec_from_query(q: &ZarrQuery) -> Result<ZarrRenderSpec, ZarrError> {
    q.validate_resample()?;
    let c = &q.common;
    if !c.buffer.is_finite() || c.buffer < 0.0 || c.buffer > 256.0 {
        return Err(ZarrError::InvalidSelection {
            detail: format!("buffer {} out of range [0, 256]", c.buffer),
        });
    }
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
    build_zarr_render_spec(ZarrRenderSpecParams {
        buffer: c.buffer,
        algorithm: c.algorithm.as_deref(),
        complex_mode: c.complex_mode,
        expression: c.expr_raw.as_deref(),
        custom_colormap_json: c.custom_colormap_json.as_deref(),
        color_formula: c.color_formula.as_deref(),
        has_rescale: q.rescale.is_some(),
        is_percentile_rescale: q.rescale.is_some_and(|r| r.is_percentile()),
        colormap_type_linear: c.colormap_type_linear,
        dem: DemParams {
            azimuth: c.azimuth, azimuth_param: c.azimuth_param, altitude: c.altitude,
            z_factor: c.z_factor, blend_intensity: c.blend_intensity,
            multidirectional: c.multidirectional, cast_shadows: c.cast_shadows,
            ambient_svf: c.ambient_svf, shadow_radius: c.shadow_radius,
            penumbra_deg: c.penumbra_deg, curvature_kind: c.curvature_kind,
            dem_normalize: c.dem_normalize, radius: c.radius, tpi_radius_m: c.tpi_radius_m,
            directions: c.directions, openness_kind: c.openness_kind, minz_opt: c.minz_opt,
            maxz_opt: c.maxz_opt, contour_increment: c.contour_increment,
            contour_thickness: c.contour_thickness, contour_minz: c.contour_minz,
            contour_maxz: c.contour_maxz, nodata_height: c.nodata_height,
        },
        threshold: c.threshold,
        speckle_window: c.speckle_window,
        speckle_looks: c.speckle_looks,
        speckle_to_db: c.speckle_to_db,
    })
}

pub(super) fn zarr_contour_spec(
    q: &ZarrQuery,
) -> Result<cogzilla_tiler::vector::ContourExtractSpec, ZarrError> {
    if let Some(msg) = q.common.algorithm_error.as_deref() {
        return Err(ZarrError::InvalidSelection { detail: msg.to_string() });
    }
    cogzilla_tiler::vector::ContourExtractSpec::from_opts(
        q.common.contour_increment_f64, q.common.contour_minz_f64, q.common.contour_maxz_f64,
    )
    .map_err(|e| ZarrError::InvalidSelection { detail: e.to_string() })
}

pub(super) fn parse_output_format(
    ext: Option<&str>,
    q: &ZarrQuery,
) -> Result<(OutputFormat, &'static str), ZarrError> {
    if let Some(err) = q.common.errors.iter().find(|e| e.is_invalid_param("quality")) {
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
        "tif" | "tiff" => Ok((OutputFormat::RawF32, "image/tiff; application=geotiff")),
        "f32" | "bin" | "raw" => Ok((OutputFormat::RawF32, "application/octet-stream")),
        other => crate::http::parsing::parse_ext_format(
            other,
            q.common.webp_quality,
            q.common.jpeg_quality,
        )
        .map_err(|e| ZarrError::InvalidSelection {
            detail: e.to_string(),
        }),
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
        q.zp.snapshot.as_deref(), q.zp.branch.as_deref(), q.zp.tag.as_deref(),
    )?;
    cogzilla_tiler::zarr::open_store_and_hierarchy_with_ref(
        &engine.store, &engine.tiler.zarr_caches, q.url().unwrap_or(""), &ice_ref,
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
    group: &cogzilla_tiler::deps::zarr::GroupView<'_>,
    sel_var: &SelectedVariable<'_>,
    q: &ZarrQuery,
    require_numeric_time: bool,
) -> Result<ResolvedTemporalAxis, ZarrError> {
    cogzilla_tiler::zarr::resolve_temporal_axis_and_slices(
        store, hierarchy, group, sel_var, &q.common.zarr_sel, q.zp.decode_times, require_numeric_time,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::query::{QueryParseError, parse_query};

    fn zarr_query_with_error(err: QueryParseError) -> ZarrQuery {
        let mut common = parse_query(None);
        common.errors.push(err);
        ZarrQuery::from_parts(common, ZarrParams::default())
    }

    #[test]
    fn zarr_query_error_routing_is_message_invariant() {
        let q_resample = zarr_query_with_error(QueryParseError::invalid_value(
            "resampling",
            "reworded resample diagnostic",
        ));
        assert!(matches!(
            q_resample.validate_resample(),
            Err(ZarrError::InvalidSelection { detail }) if detail == "reworded resample diagnostic"
        ));

        let q_quality = zarr_query_with_error(QueryParseError::invalid_value(
            "quality",
            "reworded quality diagnostic",
        ));
        assert!(matches!(
            parse_output_format(Some("webp"), &q_quality),
            Err(ZarrError::InvalidSelection { detail }) if detail == "reworded quality diagnostic"
        ));

        let q_tiff = zarr_query_with_error(QueryParseError::invalid_value(
            "tiff_compression",
            "reworded tiff diagnostic",
        ));
        assert!(matches!(
            zarr_render_spec_from_query(&q_tiff),
            Err(ZarrError::InvalidSelection { detail }) if detail == "reworded tiff diagnostic"
        ));

        // Unrelated error mentioning "invalid quality=" in prose must not trip quality check.
        let q_red_herring = zarr_query_with_error(QueryParseError::invalid_value(
            "nodata",
            "invalid quality=999 invalid resample=bogus invalid tiff_tiled=nope",
        ));
        assert!(q_red_herring.validate_resample().is_ok());
        assert!(parse_output_format(Some("png"), &q_red_herring).is_ok());
    }

    #[test]
    fn zarr_render_spec_from_query_rejects_query_parse_errors() {
        let mut q = ZarrQuery::from_parts(parse_query(None), ZarrParams::default());
        q.common.algorithm_params_unread = Some("{bad".to_string());
        assert!(matches!(
            zarr_render_spec_from_query(&q),
            Err(ZarrError::InvalidSelection { detail })
                if detail == "algorithm_params is not valid JSON: {bad"
        ));

        // Buffer range check still takes precedence over algorithm_params_unread.
        let mut q_buf = q.clone();
        q_buf.common.buffer = 257.0;
        assert!(matches!(
            zarr_render_spec_from_query(&q_buf),
            Err(ZarrError::InvalidSelection { detail }) if detail.contains("out of range")
        ));

        let mut q_alg = ZarrQuery::from_parts(parse_query(None), ZarrParams::default());
        q_alg.common.algorithm_error = Some("bad alg param".to_string());
        assert!(matches!(
            zarr_render_spec_from_query(&q_alg),
            Err(ZarrError::InvalidSelection { detail }) if detail == "bad alg param"
        ));

        let mut q_cx = ZarrQuery::from_parts(parse_query(None), ZarrParams::default());
        q_cx.common.complex_mode_error = Some("unknown complex mode".to_string());
        assert!(matches!(
            zarr_render_spec_from_query(&q_cx),
            Err(ZarrError::InvalidSelection { detail }) if detail == "unknown complex mode"
        ));

        let q_tiff = zarr_query_with_error(QueryParseError::invalid_value(
            "tiff_tile_size",
            "bad tiff tile size",
        ));
        assert!(matches!(
            zarr_render_spec_from_query(&q_tiff),
            Err(ZarrError::InvalidSelection { detail }) if detail == "bad tiff tile size"
        ));
    }

    #[test]
    fn zarr_query_distinguishes_omitted_vs_explicit_nearest_resample_and_wide_bidx() {
        use crate::http::query::{FamilyParams, parse_zarr_request};
        use cogzilla_tiler::deps::kernel::ResampleMode;

        let to_zq = |qs: &str| {
            let req = parse_zarr_request(qs);
            let FamilyParams::Zarr(zp) = req.family else { unreachable!() };
            ZarrQuery::from_parts(req.common, *zp)
        };

        let omitted = to_zq("url=/tmp/a.zarr");
        assert_eq!(omitted.zp.resample, ResampleMode::Nearest);
        assert!(!omitted.resample_explicit());

        let explicit_nearest = to_zq("url=/tmp/a.zarr&resample=nearest");
        assert_eq!(explicit_nearest.zp.resample, ResampleMode::Nearest);
        assert!(explicit_nearest.resample_explicit());

        let last_wins = to_zq("url=/tmp/a.zarr&resample=bilinear&reproject=cubic");
        assert_eq!(last_wins.zp.resample, ResampleMode::Cubic);
        assert!(last_wins.resample_explicit());

        let wide_bidx = to_zq("url=/tmp/a.zarr&bidx=70001");
        assert!(wide_bidx.common.errors.is_empty(), "unexpected errors: {:?}", wide_bidx.common.errors);
        assert!(wide_bidx.common.bidx.is_empty());
        assert_eq!(wide_bidx.zp.bidx, vec![70_001]);
        assert!(wide_bidx.validate_single_band_bidx().is_ok());
        let open_opts = wide_bidx.to_open_opts(true, false).unwrap();
        assert_eq!(open_opts.bidx_0based, Some(70_000));

        let wide_bidx_float = to_zq("url=/tmp/a.zarr&bidx=70001.0");
        assert!(
            wide_bidx_float.common.errors.is_empty(),
            "unexpected errors: {:?}",
            wide_bidx_float.common.errors
        );
        assert!(wide_bidx_float.common.bidx.is_empty());
        assert_eq!(wide_bidx_float.zp.bidx, vec![70_001]);

        let mixed_bidx = to_zq("url=/tmp/a.zarr&bidx=70001,1");
        assert!(mixed_bidx.common.errors.is_empty(), "unexpected errors: {:?}", mixed_bidx.common.errors);
        assert_eq!(mixed_bidx.zp.bidx, vec![70_001, 1]);
        assert!(mixed_bidx.validate_single_band_bidx().is_err());
        assert_eq!(mixed_bidx.to_open_opts(true, false).unwrap().bidx_0based, Some(70_000));

        let wide_multi = to_zq("url=/tmp/a.zarr&bidx=70001,70002");
        assert!(wide_multi.common.errors.is_empty(), "unexpected errors: {:?}", wide_multi.common.errors);
        assert_eq!(wide_multi.zp.bidx, vec![70_001, 70_002]);
        assert!(wide_multi.validate_single_band_bidx().is_err());

        let normal_bidx = to_zq("url=/tmp/a.zarr&bidx=2&sel=time=2024-01-01,level=500");
        let open_opts2 = normal_bidx.to_open_opts(true, false).unwrap();
        assert_eq!(open_opts2.bidx_0based, Some(1));
        assert_eq!(open_opts2.sel, vec!["time=2024-01-01", "level=500"]);
    }

    #[tokio::test]
    async fn resolve_zarr_band_selections_labels_wide_bidx_accurately() {
        use crate::http::query::{FamilyParams, parse_zarr_request};
        use std::sync::atomic::{AtomicU64, Ordering};

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "cogzilla_wide_bidx_test_{}_{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(dir.join("data")).unwrap();
        std::fs::create_dir_all(dir.join("y/c")).unwrap();
        std::fs::create_dir_all(dir.join("x/c")).unwrap();
        std::fs::write(
            dir.join("zarr.json"),
            br#"{"zarr_format":3,"node_type":"group","attributes":{}}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("data/zarr.json"),
            br#"{
                "zarr_format": 3,
                "node_type": "array",
                "shape": [70005, 2, 2],
                "data_type": "float32",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 2]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": "NaN",
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "dimension_names": ["band", "y", "x"],
                "attributes": {}
            }"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("y/zarr.json"),
            br#"{
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2],
                "data_type": "float64",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": "NaN",
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "dimension_names": ["y"],
                "attributes": {"standard_name": "latitude", "units": "degrees_north"}
            }"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("y/c/0"),
            [1.5f64, 0.5f64].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
        std::fs::write(
            dir.join("x/zarr.json"),
            br#"{
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2],
                "data_type": "float64",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": "NaN",
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "dimension_names": ["x"],
                "attributes": {"standard_name": "longitude", "units": "degrees_east"}
            }"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("x/c/0"),
            [0.5f64, 1.5f64].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();

        let qs = format!("url={}&variable=data&bidx=70001", dir.display());
        let req = parse_zarr_request(&qs);
        let FamilyParams::Zarr(zp) = req.family else { unreachable!() };
        let q = ZarrQuery::from_parts(req.common, *zp);
        assert!(q.common.errors.is_empty(), "unexpected errors: {:?}", q.common.errors);

        let engine = Arc::new(TileEngine::new(1024 * 1024));
        let reader = open_zarr_reader(&engine, &q, true, false).await.unwrap();
        let bands = resolve_zarr_band_selections(&reader, &q).unwrap();
        assert_eq!(bands.len(), 1);
        assert_eq!(bands[0].0, "b70001");
        assert!(matches!(bands[0].1, ZarrBandSelection::Single(ref s) if s == &vec![(0, 70_000)]));

        // Mixed wide + narrow multi-band preserves wire order and rejects single-band routes.
        let qs_mixed = format!("url={}&variable=data&bidx=70001,1", dir.display());
        let req_mixed = parse_zarr_request(&qs_mixed);
        let FamilyParams::Zarr(zp_mixed) = req_mixed.family else { unreachable!() };
        let q_mixed = ZarrQuery::from_parts(req_mixed.common, *zp_mixed);
        assert!(q_mixed.common.errors.is_empty());
        assert!(q_mixed.validate_single_band_bidx().is_err());
        let bands_mixed = resolve_zarr_band_selections(&reader, &q_mixed).unwrap();
        assert_eq!(bands_mixed.len(), 2);
        assert_eq!(bands_mixed[0].0, "b70001");
        assert!(matches!(bands_mixed[0].1, ZarrBandSelection::Single(ref s) if s == &vec![(0, 70_000)]));
        assert_eq!(bands_mixed[1].0, "b1");
        assert!(matches!(bands_mixed[1].1, ZarrBandSelection::Single(ref s) if s == &vec![(0, 0)]));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
