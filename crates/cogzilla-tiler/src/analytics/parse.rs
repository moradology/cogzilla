//! Body parsing, expression evaluation, band selection, and response assembly for batch
//! point and profile endpoints.

use cogzilla_kernel::point_expr::Program as PointProgram;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::SpectralExpr;
#[cfg(feature = "zarr")]
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::CrsModel;
#[cfg(feature = "zarr")]
use cogzilla_zarr::ZarrGeo;
use cogzilla_zonal::extract_geojson_crs;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::point_batch::SampledPointMatrix;
#[cfg(feature = "zarr")]
use crate::profile::{discretize_native_profile_zarr, normalize_profile_parts, parse_profile_body};
use crate::profile::{
    DiscretizedProfile, MAX_PROFILE_OUTPUT_SAMPLES, ProfileSampling, discretize_geodesic_profile,
    discretize_native_profile,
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

/// Discretize Zarr profile params + body and optionally pick multiscale resolution via `avg_step_m`.
#[cfg(feature = "zarr")]
pub fn prepare_zarr_profile(
    params: crate::profile::ProfileParams,
    coord_crs: Option<&CrsModel>,
    base_geo: &ZarrGeo,
    base_w: u32,
    base_h: u32,
    body_bytes: &[u8],
) -> Result<(DiscretizedProfile, ResampleMode, Option<f64>), TilerError> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::geotiff::{GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};

    fn make_matrix(rows: Vec<Vec<f64>>, n_bands: usize, in_bounds: usize) -> SampledPointMatrix {
        let names: Vec<String> = (1..=n_bands).map(|i| format!("b{i}")).collect();
        SampledPointMatrix {
            band_names: names.clone(),
            band_descriptions: names,
            rows,
            blocks_fetched: 1,
            in_bounds_points: in_bounds,
        }
    }

    #[test]
    fn parse_points_body_accepts_coordinates_point_multipoint_feature_and_collection() {
        let (c1, crs1) = parse_points_body(br#"{"coordinates":[[-10.0,40.0],[-9.5,40.5]]}"#, 10).unwrap();
        assert_eq!(c1, vec![[-10.0, 40.0], [-9.5, 40.5]]);
        assert!(crs1.is_none());

        let (c2, _) = parse_points_body(br#"{"type":"Point","coordinates":[1.25,2.5]}"#, 10).unwrap();
        assert_eq!(c2, vec![[1.25, 2.5]]);

        let (c3, _) = parse_points_body(br#"{"type":"MultiPoint","coordinates":[[0,1],[2,3]]}"#, 10).unwrap();
        assert_eq!(c3, vec![[0.0, 1.0], [2.0, 3.0]]);

        let (c4, _) = parse_points_body(
            br#"{"type":"Feature","geometry":{"type":"Point","coordinates":[5.0,6.0]}}"#,
            10,
        )
        .unwrap();
        assert_eq!(c4, vec![[5.0, 6.0]]);

        let fc = br#"{
            "type":"FeatureCollection",
            "features":[
                {"type":"Feature","geometry":{"type":"Point","coordinates":[1.0,2.0]}},
                {"type":"Feature","geometry":{"type":"MultiPoint","coordinates":[[3.0,4.0],[5.0,6.0]]}}
            ]
        }"#;
        let (c5, _) = parse_points_body(fc, 10).unwrap();
        assert_eq!(c5, vec![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);
    }

    #[test]
    fn parse_points_body_rejects_empty_invalid_unsupported_and_over_limit() {
        assert!(matches!(parse_points_body(b"", 10), Err(TilerError::BadRequest(_))));
        assert!(matches!(parse_points_body(b"{bad", 10), Err(TilerError::BadRequest(_))));
        assert!(matches!(
            parse_points_body(br#"{"type":"Polygon","coordinates":[]}"#, 10),
            Err(TilerError::BadRequest(_))
        ));
        assert!(matches!(
            parse_points_body(br#"{"type":"Feature","geometry":null}"#, 10),
            Err(TilerError::BadRequest(_))
        ));
        assert!(matches!(
            parse_points_body(br#"{"coordinates":[[1.0]]}"#, 10),
            Err(TilerError::BadRequest(_))
        ));
        assert!(matches!(
            parse_points_body(br#"{"coordinates":[["a","b"]]}"#, 10),
            Err(TilerError::BadRequest(_))
        ));
        assert!(matches!(
            parse_points_body(br#"{"coordinates":[[0,0],[1,1],[2,2]]}"#, 2),
            Err(TilerError::BadRequest(msg)) if msg.contains("COGZILLA_MAX_BATCH_POINTS")
        ));
    }

    #[test]
    fn apply_batch_expression_evaluates_arithmetic_spectral_presets_and_nodata() {
        let mat = make_matrix(vec![vec![0.8, 0.2], vec![f64::NAN, 0.5]], 2, 2);

        // None expression is a passthrough
        let same = apply_batch_expression(mat.clone(), None).unwrap();
        assert_eq!(same.rows[0], vec![0.8, 0.2]);

        // Spectral preset: ndvi -> NormalizedDiff = (b1-b2)/(b1+b2) = 0.6/1.0 = 0.6
        let ndvi = apply_batch_expression(mat.clone(), Some("ndvi")).unwrap();
        assert_eq!(ndvi.band_names, vec!["b1"]);
        assert!((ndvi.rows[0][0] - 0.6).abs() < 1e-12);
        assert!(ndvi.rows[1][0].is_nan());

        // Multi-part semicolon expression combining preset + custom math
        let multi = apply_batch_expression(mat, Some("diff;b1+b2;ratio")).unwrap();
        assert_eq!(multi.band_names, vec!["b1", "b2", "b3"]);
        assert!((multi.rows[0][0] - 0.6).abs() < 1e-12);
        assert!((multi.rows[0][1] - 1.0).abs() < 1e-12);
        assert!((multi.rows[0][2] - 4.0).abs() < 1e-12);
    }

    #[test]
    fn apply_batch_expression_rejects_insufficient_bands_and_empty_expr() {
        let one_band = make_matrix(vec![vec![10.0]], 1, 1);
        let err = apply_batch_expression(one_band.clone(), Some("evi")).unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(msg) if msg.contains("requires 3 bands")));

        let err_empty = apply_batch_expression(one_band, Some(" ; ; ")).unwrap_err();
        assert!(matches!(err_empty, TilerError::BadRequest(msg) if msg.contains("empty expression")));
    }

    #[test]
    fn select_matrix_bands_reorders_and_rejects_out_of_range() {
        let mat = make_matrix(vec![vec![10.0, 20.0, 30.0]], 3, 1);
        let sel = select_matrix_bands(mat.clone(), &[3, 1]).unwrap();
        assert_eq!(sel.band_names, vec!["b3", "b1"]);
        assert_eq!(sel.rows[0], vec![30.0, 10.0]);

        assert!(matches!(select_matrix_bands(mat.clone(), &[0]), Err(TilerError::BadRequest(_))));
        assert!(matches!(select_matrix_bands(mat, &[4]), Err(TilerError::BadRequest(_))));
    }

    #[test]
    fn build_points_and_profile_response_json_format_and_reject_empty_profile() {
        let mat = make_matrix(vec![vec![1.5, f64::NAN], vec![2.5, 3.5]], 2, 2);
        let pts_json = build_points_response_json(&[[-10.0, 40.0], [-9.5, 40.5]], &mat);
        assert_eq!(pts_json["band_names"], serde_json::json!(["b1", "b2"]));
        assert_eq!(pts_json["values"][0][0], serde_json::json!(1.5));
        assert!(pts_json["values"][0][1].is_null());

        let prof = DiscretizedProfile {
            lonlat_pts: vec![(-10.0, 40.0), (-9.5, 40.5)],
            distances_m: vec![0.0, 100.0],
            length_m: 100.0,
            part_breaks: Some(vec![1]),
        };
        let prof_json = build_profile_response_json(&prof, &mat).unwrap();
        assert_eq!(prof_json["length_m"], serde_json::json!(100.0));
        assert_eq!(prof_json["part_breaks"], serde_json::json!([1]));

        let oob_mat = make_matrix(vec![vec![f64::NAN]], 1, 0);
        assert!(matches!(
            build_profile_response_json(&prof, &oob_mat),
            Err(TilerError::NotFound(_))
        ));
    }

    #[tokio::test]
    async fn discretize_cog_profile_supports_geodesic_and_native_grid() {
        let (w, h) = (16u32, 16u32);
        let raw: Vec<u8> = (0..(w * h)).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let tif = write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            GeoTiffGridSpec {
                width: w,
                height: h,
                bbox: [-10.0, 40.0, -9.0, 41.0],
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec();
        let store = MemoryByteStore::new();
        store.insert("mem://prof.tif", tif);
        let tiler = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let cog = tiler.open_cog("mem://prof.tif").await.unwrap();

        let parts = vec![vec![(-9.9, 40.1), (-9.1, 40.9)]];
        let (geo_p, step_m) =
            discretize_cog_profile(&tiler, &cog, &parts, false, &ProfileSampling::FixedSamples(8)).unwrap();
        assert_eq!(geo_p.lonlat_pts.len(), 8);
        assert!(step_m.is_some_and(|s| s > 0.0));

        let (nat_p, nat_step) =
            discretize_cog_profile(&tiler, &cog, &parts, false, &ProfileSampling::NativeGrid).unwrap();
        assert!(nat_p.lonlat_pts.len() >= 2);
        assert!(nat_step.is_none());
    }
}
