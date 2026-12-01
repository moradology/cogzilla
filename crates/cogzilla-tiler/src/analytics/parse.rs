//! Body parsing, expression evaluation, band selection, and response assembly for batch
//! point and profile endpoints.

use cogzilla_kernel::point_expr::Program as PointProgram;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ResampleMode, SpectralExpr};
use cogzilla_proj::CrsModel;
#[cfg(feature = "zarr")]
use cogzilla_zarr::ZarrGeo;
use cogzilla_zonal::extract_geojson_crs;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::point_batch::SampledPointMatrix;
#[cfg(feature = "zarr")]
use crate::profile::discretize_native_profile_zarr;
use crate::profile::{
    DiscretizedProfile, MAX_PROFILE_OUTPUT_SAMPLES, ProfileSampling, discretize_geodesic_profile,
    discretize_native_profile, normalize_profile_parts, parse_profile_body, parse_profile_params,
};

pub(crate) fn expression_parts(expr: &str) -> impl Iterator<Item = &str> {
    expr.split(';').map(str::trim).filter(|p| !p.is_empty())
}

#[cfg(feature = "stac")]
pub(crate) fn names_in_expression(expr: &str, names: &[String]) -> bool {
    let found = std::cell::Cell::new(false);
    let _ = crate::stac::item::rewrite_stac_expr_to(expr, names, |asset, _, _| {
        found.set(true);
        Ok(asset)
    });
    found.get()
}

/// Parse coordinate array from `POST /*/points` body:
/// - `{"coordinates": [[x, y], ...]}`
/// - GeoJSON `MultiPoint`, `Point`, `Feature`, or `FeatureCollection`
///
/// Also honors legacy GeoJSON `"crs"` member when `?coord_crs=` is omitted.
pub fn parse_points_body(
    body_bytes: &[u8],
    max_batch_points: usize,
) -> Result<(Vec<[f64; 2]>, Option<CrsModel>), TilerError> {
    if body_bytes.is_empty() {
        return Err(TilerError::BadRequest(
            "expected JSON body with 'coordinates' array or GeoJSON Point/MultiPoint/FeatureCollection"
                .into(),
        ));
    }
    let val: serde_json::Value = serde_json::from_slice(body_bytes)
        .map_err(|e| TilerError::BadRequest(format!("invalid JSON body: {e}")))?;
    let body_crs = extract_geojson_crs(&val)?;

    let parse_xy = |pair: &serde_json::Value, idx: usize| -> Result<[f64; 2], TilerError> {
        let arr = pair.as_array().ok_or_else(|| {
            TilerError::BadRequest(format!("coordinates[{idx}] must be an [x, y] array"))
        })?;
        if arr.len() < 2 {
            return Err(TilerError::BadRequest(format!(
                "coordinates[{idx}] must have at least 2 numeric elements"
            )));
        }
        let (Some(x), Some(y)) = (arr[0].as_f64(), arr[1].as_f64()) else {
            return Err(TilerError::BadRequest(format!(
                "coordinates[{idx}] elements must be numeric"
            )));
        };
        Ok([x, y])
    };

    let parse_coord_list =
        |arr: &[serde_json::Value], out: &mut Vec<[f64; 2]>| -> Result<(), TilerError> {
            if max_batch_points > 0 && out.len().saturating_add(arr.len()) > max_batch_points {
                return Err(TilerError::BadRequest(format!(
                    "batch point count exceeds COGZILLA_MAX_BATCH_POINTS ({max_batch_points})"
                )));
            }
            for (i, item) in arr.iter().enumerate() {
                out.push(parse_xy(item, out.len() + i)?);
            }
            Ok(())
        };

    let mut coords = Vec::new();
    match val.get("type").and_then(|v| v.as_str()) {
        Some("Point") => {
            let c = val.get("coordinates").ok_or_else(|| {
                TilerError::BadRequest("GeoJSON Point missing 'coordinates'".into())
            })?;
            coords.push(parse_xy(c, 0)?);
        }
        Some("MultiPoint") => {
            let list = val.get("coordinates").and_then(|v| v.as_array()).ok_or_else(|| {
                TilerError::BadRequest("GeoJSON MultiPoint missing 'coordinates' array".into())
            })?;
            parse_coord_list(list, &mut coords)?;
        }
        Some("Feature") => {
            let geom = val.get("geometry").ok_or_else(|| {
                TilerError::BadRequest("GeoJSON Feature missing 'geometry'".into())
            })?;
            extract_geom_coords(geom, &parse_xy, &parse_coord_list, &mut coords)?;
        }
        Some("FeatureCollection") => {
            let feats = val.get("features").and_then(|v| v.as_array()).ok_or_else(|| {
                TilerError::BadRequest("GeoJSON FeatureCollection missing 'features' array".into())
            })?;
            for feat in feats {
                let geom = feat.get("geometry").unwrap_or(feat);
                extract_geom_coords(geom, &parse_xy, &parse_coord_list, &mut coords)?;
            }
        }
        Some(other) => {
            return Err(TilerError::BadRequest(format!(
                "unsupported geometry type '{other}' for /points (expected Point, MultiPoint, FeatureCollection, or {{\"coordinates\": [...]}})"
            )));
        }
        None => {
            let list = val.get("coordinates").and_then(|v| v.as_array()).ok_or_else(|| {
                TilerError::BadRequest(
                    "body must contain 'coordinates': [[x, y], ...] or GeoJSON Point/MultiPoint/FeatureCollection"
                        .into(),
                )
            })?;
            parse_coord_list(list, &mut coords)?;
        }
    }

    Ok((coords, body_crs))
}

fn extract_geom_coords(
    geom: &serde_json::Value,
    parse_xy: &impl Fn(&serde_json::Value, usize) -> Result<[f64; 2], TilerError>,
    parse_coord_list: &impl Fn(&[serde_json::Value], &mut Vec<[f64; 2]>) -> Result<(), TilerError>,
    out: &mut Vec<[f64; 2]>,
) -> Result<(), TilerError> {
    if geom.is_null() {
        return Err(TilerError::BadRequest(
            "null geometry not allowed in /points input".into(),
        ));
    }
    match geom.get("type").and_then(|v| v.as_str()) {
        Some("Point") => {
            let c = geom.get("coordinates").ok_or_else(|| {
                TilerError::BadRequest("GeoJSON Point missing 'coordinates'".into())
            })?;
            out.push(parse_xy(c, out.len())?);
            Ok(())
        }
        Some("MultiPoint") => {
            let list = geom.get("coordinates").and_then(|v| v.as_array()).ok_or_else(|| {
                TilerError::BadRequest("GeoJSON MultiPoint missing 'coordinates' array".into())
            })?;
            parse_coord_list(list, out)
        }
        Some(other) => Err(TilerError::BadRequest(format!(
            "unsupported Feature geometry '{other}' in /points (expected Point or MultiPoint)"
        ))),
        None => Err(TilerError::BadRequest("GeoJSON geometry missing 'type'".into())),
    }
}

fn expand_batch_spectral_presets(expr: &str, n_bands: usize) -> Result<String, TilerError> {
    let mut out = Vec::new();
    for part in expression_parts(expr) {
        if let Some(preset) = SpectralExpr::from_str_opt(part) {
            let need = preset.required_bands();
            if n_bands < need {
                return Err(TilerError::BadRequest(format!(
                    "spectral expression '{part}' requires {need} bands, got {n_bands}"
                )));
            }
            let expanded = match preset {
                SpectralExpr::Db => "10.0*log10(b1)",
                SpectralExpr::SarRgb => {
                    "10.0*log10(b1);10.0*log10(b2);10.0*log10(b1)-10.0*log10(b2)"
                }
                SpectralExpr::NormalizedDiff => "(b1-b2)/(b1+b2)",
                SpectralExpr::Savi => "1.5*(b1-b2)/(b1+b2+0.5)",
                SpectralExpr::Ratio => "b1/b2",
                SpectralExpr::Diff => "b1-b2",
                SpectralExpr::Evi => "2.5*(b1-b2)/(b1+6.0*b2-7.5*b3+1.0)",
                SpectralExpr::Evi2 => "2.5*(b1-b2)/(b1+2.4*b2+1.0)",
                SpectralExpr::Msavi => "0.5*(2.0*b1+1.0-sqrt((2.0*b1+1.0)**2-8.0*(b1-b2)))",
                SpectralExpr::Rvi => "4.0*b2/(b1+b2)",
                SpectralExpr::Bsi => "((b1+b2)-(b3+b4))/((b1+b2)+(b3+b4))",
            };
            out.push(expanded.to_string());
        } else {
            out.push(part.to_string());
        }
    }
    if out.is_empty() {
        return Err(TilerError::BadRequest("empty expression".into()));
    }
    Ok(out.join(";"))
}

/// Apply `;`-separated `expression=` (including [`SpectralExpr`] presets) over every row in a
/// sampled point matrix in full `f64`.
pub fn apply_batch_expression(
    matrix: SampledPointMatrix,
    expr_raw: Option<&str>,
) -> Result<SampledPointMatrix, TilerError> {
    let Some(expr) = expr_raw else {
        return Ok(matrix);
    };
    let n_bands = matrix.band_names.len();
    let expanded = expand_batch_spectral_presets(expr, n_bands)?;
    let prog = PointProgram::parse(&expanded, n_bands).map_err(TilerError::BadRequest)?;
    let out_len = prog.len();
    let descs = prog.describe(&matrix.band_descriptions);
    let names: Vec<String> = (1..=out_len).map(|i| format!("b{i}")).collect();
    let mut rows = Vec::with_capacity(matrix.rows.len());
    for row in &matrix.rows {
        let mut out_row = Vec::with_capacity(out_len);
        for part in 0..out_len {
            out_row.push(prog.eval(part, row));
        }
        rows.push(out_row);
    }
    Ok(SampledPointMatrix {
        band_names: names,
        band_descriptions: descs,
        rows,
        blocks_fetched: matrix.blocks_fetched,
        in_bounds_points: matrix.in_bounds_points,
    })
}

pub fn select_matrix_bands(
    matrix: SampledPointMatrix,
    bidx: &[u16],
) -> Result<SampledPointMatrix, TilerError> {
    let nb = matrix.band_names.len();
    for &b in bidx {
        if b == 0 || (b as usize) > nb {
            return Err(TilerError::BadRequest(format!(
                "band {b} out of range (dataset has {nb} bands)"
            )));
        }
    }
    let band_names: Vec<String> =
        bidx.iter().map(|&b| matrix.band_names[(b - 1) as usize].clone()).collect();
    let band_descriptions: Vec<String> =
        bidx.iter().map(|&b| matrix.band_descriptions[(b - 1) as usize].clone()).collect();
    let rows: Vec<Vec<f64>> =
        matrix.rows.iter().map(|r| bidx.iter().map(|&b| r[(b - 1) as usize]).collect()).collect();
    Ok(SampledPointMatrix {
        band_names,
        band_descriptions,
        rows,
        blocks_fetched: matrix.blocks_fetched,
        in_bounds_points: matrix.in_bounds_points,
    })
}

pub fn build_points_response_json(
    raw_coords: &[[f64; 2]],
    matrix: &SampledPointMatrix,
) -> serde_json::Value {
    serde_json::json!({
        "coordinates": raw_coords,
        "values": matrix.values_as_json_rows(),
        "band_names": matrix.band_names,
        "band_descriptions": matrix.band_descriptions,
    })
}

pub fn build_profile_response_json(
    prof: &DiscretizedProfile,
    matrix: &SampledPointMatrix,
) -> Result<serde_json::Value, TilerError> {
    if prof.lonlat_pts.is_empty() || matrix.in_bounds_points == 0 {
        return Err(TilerError::NotFound(
            "profile transect is completely outside dataset bounds".into(),
        ));
    }
    let coords: Vec<[f64; 2]> = prof.lonlat_pts.iter().map(|&(lon, lat)| [lon, lat]).collect();
    let mut obj = serde_json::json!({
        "length_m": prof.length_m,
        "distances_m": prof.distances_m,
        "coordinates": coords,
        "values": matrix.values_as_json_rows(),
        "band_names": matrix.band_names,
        "band_descriptions": matrix.band_descriptions,
    });
    if let Some(ref breaks) = prof.part_breaks {
        obj["part_breaks"] = serde_json::json!(breaks);
    }
    Ok(obj)
}

/// Discretize a profile transect against a reference COG (for `NativeGrid`) or geodesically.
pub fn discretize_cog_profile<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    ref_cog: &OpenedCog,
    norm_parts: &[Vec<(f64, f64)>],
    is_multi: bool,
    sampling: &ProfileSampling,
) -> Result<(DiscretizedProfile, Option<f64>), TilerError> {
    match sampling {
        ProfileSampling::NativeGrid => {
            let crs = tiler.get_or_build_crs(ref_cog)?;
            let ifd0 = ref_cog.index.full_res();
            let p = discretize_native_profile(
                norm_parts,
                is_multi,
                &crs,
                &ifd0.pixel_to_crs,
                ifd0.width,
                ifd0.height,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            Ok((p, None))
        }
        other => {
            let p = discretize_geodesic_profile(
                norm_parts,
                is_multi,
                other,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            let step = p.avg_step_m();
            Ok((p, Some(step)))
        }
    }
}

/// Discretize Zarr profile query + body and optionally pick multiscale resolution via `avg_step_m`.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "zarr")]
pub fn prepare_zarr_profile(
    raw_query: &str,
    parsed_resample: ResampleMode,
    resample_explicit: bool,
    coord_crs: Option<&CrsModel>,
    base_geo: &ZarrGeo,
    base_w: u32,
    base_h: u32,
    body_bytes: &[u8],
) -> Result<(DiscretizedProfile, ResampleMode, Option<f64>), TilerError> {
    let params = parse_profile_params(raw_query, parsed_resample, resample_explicit)?;
    let (raw_parts, is_multi, body_crs) = parse_profile_body(body_bytes)?;
    let eff_crs = coord_crs.or(body_crs.as_ref());
    let norm_parts = normalize_profile_parts(&raw_parts, eff_crs)?;

    match params.sampling {
        ProfileSampling::NativeGrid => {
            let prof = discretize_native_profile_zarr(
                &norm_parts,
                is_multi,
                base_geo,
                base_w,
                base_h,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            Ok((prof, params.resample, None))
        }
        sampling => {
            let prof = discretize_geodesic_profile(
                &norm_parts,
                is_multi,
                &sampling,
                MAX_PROFILE_OUTPUT_SAMPLES,
            )?;
            let ds_m = prof.avg_step_m();
            Ok((prof, params.resample, Some(ds_m)))
        }
    }
}
