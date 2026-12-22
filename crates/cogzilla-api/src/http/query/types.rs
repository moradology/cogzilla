pub(crate) use crate::api::parsing::{QueryErrorKind, QueryParseError};
use crate::http::parsing::percent_decode;
use cogzilla_tiler::Selection;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::{ColorFormula, ColormapName, ResampleMode};
#[derive(Clone, Debug, PartialEq)]
pub(in crate::http) enum HistogramBinsSpec {
    Count(cogzilla_tiler::HistogramBins),
    Edges(Vec<f64>),
}

pub(crate) use cogzilla_tiler::style::resolve::RescaleSpec;

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct AssetEntry {
    pub(crate) name: String,
    pub(crate) expression: Option<String>,
    pub(crate) bands: Option<Vec<u16>>,
    pub band_names: Option<String>,
    pub(crate) variable: Option<String>,
    pub(crate) group: Option<String>,
    pub(crate) sel: Vec<String>,
    pub(crate) listed: bool,
}

#[derive(Clone)]
pub(crate) struct ParsedQuery {
    pub(in crate::http) urls: Vec<String>,
    pub(in crate::http) assets: Vec<String>,
    pub(in crate::http) asset_bidx: Vec<(String, Vec<u16>)>,
    pub(in crate::http) asset_exprs: Vec<(String, String)>,
    pub(in crate::http) asset_entries: Vec<AssetEntry>,
    pub(in crate::http) asset_bidx_by_name: Vec<(String, Vec<u16>)>,
    pub(in crate::http) asset_math_stages: Option<(Vec<Option<String>>, String)>,
    pub(in crate::http) band_math_type: Option<cogzilla_tiler::SampleType>,
    pub(crate) expr_op_budget: usize,
    pub(in crate::http) asset_as_band: bool,
    pub(crate) bidx: Vec<u16>,
    pub(crate) rescale: Vec<RescaleSpec>,
    pub(in crate::http) colormap: ColormapName,
    pub(in crate::http) custom_colormap_json: Option<String>,
    pub(in crate::http) color_formula: Option<String>,
    pub(in crate::http) resample: ResampleMode,
    pub(in crate::http) reproject: ResampleMode,
    pub(in crate::http) tile_size: u32,
    pub(in crate::http) max_size: cogzilla_tiler::MaxSize,
    pub(in crate::http) width: Option<u32>,
    pub(in crate::http) height: Option<u32>,
    pub(in crate::http) orientation_vertical: bool,
    pub(in crate::http) pixel_selection: Selection,
    pub(in crate::http) quality_expr: Option<String>,
    pub(in crate::http) use_epsg: bool,
    pub(in crate::http) percentiles: Vec<f64>,
    pub(in crate::http) histogram_bins: Option<HistogramBinsSpec>,
    pub(in crate::http) histogram_range: Option<(f64, f64)>,
    pub(in crate::http) categorical: bool,
    pub(in crate::http) categories: Vec<f64>,
    pub(in crate::http) area_weighted: bool,
    pub(in crate::http) webp_quality: Option<f32>,
    pub(in crate::http) jpeg_quality: u8,
    pub(in crate::http) jxl_quality: Option<f32>,
    pub(in crate::http) quality_lossless: bool,
    pub(in crate::http) negotiation: crate::http::accept::Negotiation,
    pub(crate) expr_raw: Option<String>,
    pub(crate) nodata: Option<f64>,
    pub(crate) nodata_i64: Option<i64>,
    pub(crate) nodata_u64: Option<u64>,
    pub(crate) unscale: bool,
    /// `?vertical_datum=`: heights of DEM outputs referred to this datum (#789).
    pub(crate) vertical_datum: Option<cogzilla_tiler::VerticalDatum>,
    pub(in crate::http) strict: bool,
    pub(in crate::http) return_mask: bool,
    pub(in crate::http) return_geometry: bool,
    pub(in crate::http) zones_url: Option<String>,
    pub(in crate::http) id_field: Option<String>,
    pub(in crate::http) columns: Option<Vec<String>>,
    pub(in crate::http) shape_mask: bool,
    pub(in crate::http) tile_buffer: cogzilla_tiler::TileBuffer,
    /// Effective pixels after the DEM algorithm's margin has been cropped.
    pub(in crate::http) buffer: f32,
    pub(in crate::http) alg_buffer: Option<f32>,
    pub(in crate::http) coord_crs_3857: bool,
    pub(in crate::http) coord_crs: Option<cogzilla_tiler::CrsModel>,
    pub(in crate::http) coord_crs_epsg: Option<u16>,
    pub(in crate::http) dst_crs: Option<(cogzilla_tiler::CrsModel, u16)>,
    pub(in crate::http) bounds_crs: Option<(cogzilla_tiler::CrsModel, u16)>,
    pub(in crate::http) bbox_crs: Option<(cogzilla_tiler::CrsModel, u16)>,
    pub(in crate::http) bbox_param: Option<[f64; 4]>,
    pub(in crate::http) format_param: Option<String>,
    pub(in crate::http) output_dtype: Option<String>,
    pub(in crate::http) minzoom: Option<u8>,
    pub(in crate::http) maxzoom: Option<u8>,
    pub(in crate::http) tile_format: Option<String>,
    pub(in crate::http) tile_scale: Option<u32>,
    pub(crate) algorithm: Option<String>,
    pub(in crate::http) azimuth: f32,
    pub(in crate::http) azimuth_param: Option<f32>,
    pub(in crate::http) altitude: Option<f32>,
    pub(in crate::http) z_factor: f32,
    pub(in crate::http) blend_intensity: f32,
    pub(in crate::http) multidirectional: bool,
    pub(in crate::http) curvature_kind: cogzilla_tiler::CurvatureKind,
    pub(in crate::http) openness_kind: cogzilla_tiler::OpennessKind,
    pub(in crate::http) radius: Option<u8>,
    pub(in crate::http) tpi_radius_m: Option<f32>,
    pub(in crate::http) dem_normalize: bool,
    pub(in crate::http) directions: u8,
    pub(in crate::http) penumbra_deg: f32,
    pub(in crate::http) cast_shadows: bool,
    pub(in crate::http) ambient_svf: f32,
    pub(in crate::http) shadow_radius: u8,
    pub(crate) threshold: f32,
    pub(in crate::http) contour_increment: f32,
    pub(in crate::http) contour_thickness: u32,
    pub(in crate::http) contour_minz: f32,
    pub(in crate::http) contour_maxz: f32,
    /// `nodata_height` of `algorithm_params`: the elevation `terrarium` / `terrainrgb` write
    /// where the DEM has no sample.
    pub(in crate::http) nodata_height: Option<f32>,
    pub(in crate::http) terrain_rgb: cogzilla_tiler::TerrainRgbSpec,
    pub(in crate::http) minz_opt: Option<f32>,
    pub(in crate::http) maxz_opt: Option<f32>,
    pub(in crate::http) speckle_window: u8,
    pub(in crate::http) speckle_looks: f32,
    pub(in crate::http) speckle_to_db: bool,
    pub(in crate::http) complex_mode: Option<cogzilla_tiler::ComplexMode>,
    pub(in crate::http) complex_mode_error: Option<String>,
    pub(in crate::http) contour_increment_f64: Option<f64>,
    pub(in crate::http) contour_minz_f64: Option<f64>,
    pub(in crate::http) contour_maxz_f64: Option<f64>,
    pub(crate) cast_dtype: Option<String>,
    pub(in crate::http) algorithm_params: Option<serde_json::Map<String, serde_json::Value>>,
    pub(in crate::http) algorithm_error: Option<String>,
    pub(in crate::http) algorithm_params_unread: Option<String>,
    pub(in crate::http) colormap_explicit: bool,
    pub(in crate::http) colormap_name_set: bool,
    pub(in crate::http) custom_colormap_name: Option<String>,
    pub(in crate::http) registered_colormap: Option<cogzilla_tiler::CustomColormapLookup>,
    pub(in crate::http) registered_algorithm:
        Option<std::sync::Arc<dyn cogzilla_tiler::CustomAlgorithm>>,
    /// Atomic `(colormap_rev, algorithm_rev)` captured from the map entries when
    /// `registered_colormap` or `registered_algorithm` was bound, salted into tile/metatile cache
    /// keys across all route families so a swap A->B before claim cannot coalesce B onto A (#3401).
    pub(in crate::http) registry_epoch: Option<(u64, u64)>,
    pub(in crate::http) colormap_type_linear: bool,
    /// `colormap_2d=`: built-in 2D colormap for two-channel visual output.
    pub(in crate::http) colormap_2d: Option<cogzilla_tiler::Colormap2dName>,
    /// `colormap_space=`: colour space for `colormap_type=linear` ramps.
    pub(in crate::http) colormap_space: cogzilla_tiler::ColormapSpace,
    /// `uv_frame=`: frame of a vector-field algorithm's `(U, V)` components.
    pub(in crate::http) uv_frame: cogzilla_tiler::UvFrame,
    /// Set by `/cog/tiles`, the only route that renders vector-field algorithms.
    pub(in crate::http) vector_field_route: bool,
    pub(in crate::http) zarr_variable: Option<String>,
    pub(in crate::http) zarr_group: Option<String>,
    pub(in crate::http) zarr_sel: Vec<String>,
    pub(in crate::http) zarr_decode_times: bool,
    pub(crate) rpc_override: Option<bool>,
    pub(crate) rpc_height: Option<f64>,
    pub(crate) dem_url: Option<String>,
    pub(crate) rpc_height_offset: f64,
    pub(in crate::http) datetime: Option<String>,
    pub(in crate::http) collections: Vec<String>,
    pub(in crate::http) filter: Option<String>,
    pub(in crate::http) filter_lang: Option<String>,
    pub(in crate::http) scan_limit: Option<usize>,
    pub(in crate::http) sort_by_datetime: Option<bool>,
    pub(in crate::http) datetime_a: Option<String>,
    pub(in crate::http) datetime_b: Option<String>,
    pub(in crate::http) datetime_c: Option<String>,
    pub(in crate::http) datetime_d: Option<String>,
    pub(in crate::http) pixel_selection_a: Option<Selection>,
    pub(in crate::http) pixel_selection_b: Option<Selection>,
    pub(in crate::http) pixel_selection_c: Option<Selection>,
    pub(in crate::http) pixel_selection_d: Option<Selection>,
    pub(in crate::http) datetimes: Vec<String>,
    pub(crate) tiff_compression: cogzilla_tiler::Compression,
    pub(crate) tiff_predictor: Option<cogzilla_tiler::Predictor>,
    pub(crate) tiff_tiled: bool,
    pub(crate) tiff_tile_size: Option<u32>,
    pub(crate) tiff_overviews: bool,
    pub(in crate::http) keys: Vec<String>,
    pub(in crate::http) errors: Vec<QueryParseError>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EpochWindow {
    pub(crate) datetime: String,
    pub(crate) pixel_selection: Option<Selection>,
}

impl ParsedQuery {
    /// Exact nodata override preserving 64-bit integer precision above `2^53`.
    #[inline]
    pub(crate) fn nodata_scalar(&self) -> Option<cogzilla_tiler::ScalarValue> {
        if let Some(v) = self.nodata_i64 {
            Some(cogzilla_tiler::ScalarValue::I64(v))
        } else if let Some(v) = self.nodata_u64 {
            Some(cogzilla_tiler::ScalarValue::U64(v))
        } else {
            self.nodata.map(cogzilla_tiler::ScalarValue::F64)
        }
    }

    /// Image grids retain their output ceiling even when native size is requested.
    pub(in crate::http) fn image_max_size(&self) -> u32 {
        self.max_size.capped(4096)
    }

    /// Build a [`cogzilla_tiler::CustomAlgorithmInvocation`] when a custom algorithm was
    /// resolved from [`crate::TileEngine`].
    pub(in crate::http) fn custom_algorithm_invocation(
        &self,
    ) -> Option<cogzilla_tiler::CustomAlgorithmInvocation> {
        self.registered_algorithm.as_ref().map(|alg| {
            cogzilla_tiler::CustomAlgorithmInvocation::with_params(
                std::sync::Arc::clone(alg),
                self.algorithm_params.clone().map(std::sync::Arc::new),
            )
        })
    }

    #[inline]
    pub(in crate::http) fn has_explicit_tile_size(&self) -> bool {
        self.keys
            .iter()
            .any(|k| matches!(k.as_str(), "tile_size" | "tilesize" | "size" | "scale"))
    }

    #[cfg(feature = "pgstac")]
    pub(in crate::http) fn forget_asset_entries(&mut self) {
        self.asset_entries.clear();
        self.asset_bidx_by_name.clear();
    }

    #[inline]
    pub(crate) fn has_temporal_windows(&self) -> bool {
        self.datetime_a.is_some()
            || self.datetime_b.is_some()
            || self.datetime_c.is_some()
            || self.datetime_d.is_some()
            || self.datetimes.len() > 1
    }

    pub(crate) fn temporal_windows(&self) -> Result<Vec<EpochWindow>, TilerError> {
        let slots = [
            (self.datetime_a.as_deref(), self.pixel_selection_a),
            (self.datetime_b.as_deref(), self.pixel_selection_b),
            (self.datetime_c.as_deref(), self.pixel_selection_c),
            (self.datetime_d.as_deref(), self.pixel_selection_d),
        ];
        let has_named = slots.iter().any(|(d, _)| d.is_some());
        if has_named && self.datetimes.len() > 1 {
            return Err(TilerError::BadRequest(
                "cannot mix datetime_a/datetime_b with repeatable datetime= parameters".into(),
            ));
        }
        if has_named {
            let mut windows = Vec::new();
            let mut saw_none = false;
            for (dt_opt, pixel_selection) in slots {
                match dt_opt {
                    Some(_) if saw_none => {
                        return Err(TilerError::BadRequest(
                            "temporal windows datetime_a..datetime_d must be contiguous without gaps".into(),
                        ));
                    }
                    Some(dt) => windows.push(EpochWindow {
                        datetime: dt.to_string(),
                        pixel_selection,
                    }),
                    None => saw_none = true,
                }
            }
            if windows.len() < 2 {
                return Err(TilerError::BadRequest(
                    "dual-window mosaic differencing requires both datetime_a and datetime_b"
                        .into(),
                ));
            }
            return Ok(windows);
        }
        if self.datetimes.len() > 1 {
            if self.datetimes.len() > 4 {
                return Err(TilerError::BadRequest(format!(
                    "too many temporal windows ({}; max 4)",
                    self.datetimes.len()
                )));
            }
            return self
                .datetimes
                .iter()
                .enumerate()
                .map(|(idx, dt)| {
                    if !validate_stac_datetime_range(dt) {
                        return Err(TilerError::BadRequest(format!(
                            "invalid datetime='{dt}' for temporal window t{}",
                            idx + 1
                        )));
                    }
                    Ok(EpochWindow {
                        datetime: dt.clone(),
                        pixel_selection: slots[idx].1,
                    })
                })
                .collect();
        }
        Ok(Vec::new())
    }

    #[inline]
    pub(crate) fn geotiff_write_options(&self) -> cogzilla_tiler::geotiff::GeoTiffWriteOptions {
        cogzilla_tiler::geotiff::GeoTiffWriteOptions {
            compression: self.tiff_compression,
            predictor: self.tiff_predictor,
            tile_size: self
                .tiff_tile_size
                .or_else(|| self.tiff_tiled.then_some(256)),
            overviews: self.tiff_overviews,
            ..cogzilla_tiler::geotiff::GeoTiffWriteOptions::default()
        }
    }

    #[inline]
    pub(crate) fn ortho_options(&self) -> cogzilla_tiler::ortho::OrthoOptions {
        cogzilla_tiler::ortho::OrthoOptions {
            rpc_override: self.rpc_override,
            rpc_height: self.rpc_height,
            dem_url: self.dem_url.clone(),
            rpc_height_offset: self.rpc_height_offset,
        }
    }

    pub(in crate::http) fn parse_color_formula(&self) -> Result<Option<ColorFormula>, TilerError> {
        self.color_formula
            .as_deref()
            .map(str::parse::<ColorFormula>)
            .transpose()
            .map_err(|e| TilerError::BadRequest(e.to_string()))
    }

    pub(in crate::http) fn parse_custom_lut(
        &self,
    ) -> Result<Option<cogzilla_tiler::CustomColormapLookup>, TilerError> {
        self.custom_colormap_json
            .as_deref()
            .map(|j| {
                cogzilla_tiler::plan::dims::parse_custom_colormap(
                    j,
                    !self.rescale.is_empty(),
                    cogzilla_tiler::plan::dims::colormap_json_kind(
                        self.colormap_type_linear,
                        self.colormap_space,
                    ),
                )
            })
            .transpose()
            .map_err(|e| TilerError::BadRequest(e.to_string()))
            .map(Option::flatten)
    }

    #[cfg(feature = "pgstac")]
    pub(in crate::http) fn parse_mosaic_colormap(
        &self,
    ) -> Result<Option<cogzilla_tiler::pgstac_ops::MosaicColormap>, TilerError> {
        self.custom_colormap_json
            .as_deref()
            .map(|j| {
                cogzilla_tiler::pgstac_ops::MosaicColormap::parse_with_options(
                    j,
                    !self.rescale.is_empty(),
                    self.colormap_type_linear,
                )
            })
            .transpose()
            .map(Option::flatten)
    }

    #[inline]
    pub(crate) fn has_percentile_rescale(&self) -> bool {
        self.rescale.iter().any(RescaleSpec::is_percentile)
    }

    pub(in crate::http) fn numeric_rescales(&self) -> Result<Vec<(f32, f32)>, TilerError> {
        cogzilla_tiler::style::resolve::numeric_rescales(&self.rescale)
    }

    pub(in crate::http) fn numeric_rescale_pairs(
        &self,
    ) -> Result<cogzilla_tiler::style::resolve::RescalePairs, &'static str> {
        cogzilla_tiler::style::resolve::RescalePairs::try_from_iter(self.rescale.iter().map(|&r| {
            r.as_numeric()
                .ok_or(cogzilla_tiler::style::resolve::PERCENTILE_RESCALE_ERR)
        }))
    }

    pub(in crate::http) fn stac_zarr_open_opts(
        &self,
        nodata: Option<f64>,
        require_pinned: bool,
    ) -> crate::stac::StacZarrOpenOpts<'_> {
        crate::stac::StacZarrOpenOpts {
            top_variable: self.zarr_variable.as_deref(),
            top_group: self.zarr_group.as_deref(),
            top_sel: &self.zarr_sel,
            decode_times: self.zarr_decode_times,
            nodata,
            require_pinned,
        }
    }
}

pub(in crate::http) fn parse_bool(v: &str) -> Option<bool> {
    crate::api::parsing::parse_bool_token(v)
}

pub(in crate::http) use crate::api::representation::decode_format_alias;

pub(in crate::http) fn parse_bool_encoded(v: &str) -> Option<bool> {
    parse_bool(percent_decode(v).trim())
}

#[cfg(test)]
pub(in crate::http) fn parse_nodata_value(raw: &str) -> Option<f64> {
    cogzilla_tiler::parse_nodata_value(raw).ok()
}

pub(in crate::http) fn parse_histogram_bins_spec(
    raw: &str,
    max_count: usize,
    max_edges: usize,
    strict_monotonic: bool,
) -> Result<HistogramBinsSpec, &'static str> {
    if raw.contains(',') {
        let edges: Vec<f64> = raw
            .trim_matches(|c| c == '[' || c == ']')
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|tok| {
                tok.parse::<f64>()
                    .ok()
                    .filter(|e| e.is_finite())
                    .ok_or("expected numeric histogram_bins edge list")
            })
            .collect::<Result<_, _>>()?;
        let monotonic = edges.windows(2).all(|w| {
            if strict_monotonic {
                w[0] < w[1]
            } else {
                w[0] <= w[1]
            }
        });
        if edges.len() >= 2 && edges.len() <= max_edges && monotonic {
            Ok(HistogramBinsSpec::Edges(edges))
        } else {
            Err("expected strictly increasing histogram_bins edge list (2..=1001 edges)")
        }
    } else {
        match raw
            .trim()
            .parse()
            .ok()
            .and_then(cogzilla_tiler::HistogramBins::new)
        {
            Some(n) if n.get() as usize <= max_count => Ok(HistogramBinsSpec::Count(n)),
            _ => Err("expected histogram_bins in 1..=1000 or comma-separated edge list"),
        }
    }
}

fn parse_range_pair(
    a: &str,
    b: &str,
    allow_equal: bool,
    err: &'static str,
) -> Result<(f64, f64), &'static str> {
    match (a.parse::<f64>(), b.parse::<f64>()) {
        (Ok(lo), Ok(hi))
            if lo.is_finite() && hi.is_finite() && if allow_equal { lo <= hi } else { lo < hi } =>
        {
            Ok((lo, hi))
        }
        _ => Err(err),
    }
}

pub(in crate::http) fn parse_histogram_range_spec(
    raw: &str,
    allow_equal: bool,
) -> Result<(f64, f64), &'static str> {
    let mut it = raw
        .trim_matches(|c| c == '[' || c == ']')
        .split(',')
        .map(str::trim);
    match (it.next(), it.next(), it.next()) {
        (Some(a), Some(b), None) => parse_range_pair(
            a,
            b,
            allow_equal,
            "expected histogram_range=min,max with min < max",
        ),
        _ => Err("expected histogram_range=min,max with min < max"),
    }
}

#[cfg(any(feature = "pgstac", test))]
pub(in crate::http) fn parse_histogram_range_strict(
    raw: &str,
    allow_equal: bool,
) -> Result<(f64, f64), &'static str> {
    let Some((a, b)) = raw.split_once(',') else {
        return Err("expected histogram_range=min,max");
    };
    parse_range_pair(a, b, allow_equal, "expected histogram_range=min,max")
}

pub(in crate::http) fn validate_stac_datetime_range(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    let parts: Vec<&str> = trimmed.split('/').collect();
    let is_open = |p: &str| matches!(p, "" | "..");
    parts.len() <= 2
        && !parts.iter().all(|p| is_open(p))
        && parts
            .iter()
            .all(|p| is_open(p) || looks_like_rfc3339_datetime(p))
}

pub(crate) use cogzilla_tiler::cql2::looks_like_rfc3339_datetime;

pub(in crate::http) fn parse_resample_mode(raw: &str) -> Option<ResampleMode> {
    super::spec::parse_standard(raw)
}

#[cfg(test)]
mod tests;
