//! Point expression evaluation, per-asset point math, and concurrent mosaic point sampling.

#[cfg(feature = "native-io")]
use std::sync::Arc;

use serde_json::{Value, json};

use crate::error::TilerError;

use super::warp_math::{AssetSpec, asset_bands};

/// Result of evaluating a point expression: `(values, band_names, band_descriptions)`.
pub type PointExpressionResult = (Vec<Value>, Vec<String>, Vec<String>);

/// Turn the stacked band values of a point into the results of `expression`, with the
/// names and descriptions TiTiler gives them.
pub fn point_expression(
    expression: &str,
    values: &[Value],
    descriptions: &[String],
) -> Result<PointExpressionResult, TilerError> {
    let numbers: Vec<Option<f64>> = values.iter().map(Value::as_f64).collect();
    let (results, described) =
        cogzilla_kernel::point_expr::apply(expression, &numbers, descriptions)
            .map_err(TilerError::BadRequest)?;
    let names = (1..=results.len()).map(|i| format!("b{i}")).collect();
    let values = results.into_iter().map(|v| v.map_or(Value::Null, |v| json!(v))).collect();
    Ok((values, names, described))
}

/// Apply each asset's own band math (`assets=red|expression=b1*2`) over an item's point response.
pub fn apply_point_asset_math(
    doc: &mut Value,
    specs: &[AssetSpec],
    chosen: Vec<Option<Vec<u16>>>,
    as_band: bool,
) -> Result<(), TilerError> {
    if specs.iter().all(|s| s.expression.is_none()) {
        return Ok(());
    }
    let values: Vec<f64> =
        doc["values"].as_array().into_iter().flatten().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect();
    let descriptions: Vec<String> =
        doc["band_descriptions"].as_array().into_iter().flatten().map(|d| d.as_str().unwrap_or_default().to_string()).collect();
    if values.len() != descriptions.len() || chosen.len() != specs.len() {
        return Ok(());
    }
    let band_of = |name: &str, d: &str| -> Option<usize> {
        let k = d.strip_prefix(name)?.strip_prefix("_b")?;
        (!k.is_empty() && k.bytes().all(|b| b.is_ascii_digit())).then(|| k.parse().ok()).flatten()
    };
    let (mut out, mut described) = (Vec::new(), Vec::new());
    let mut at = 0;
    for (spec, chosen) in specs.iter().zip(chosen) {
        if spec.name == ":all:" {
            return Err(TilerError::BadRequest(
                "':all:' cannot be used with per-asset expressions".into(),
            ));
        }
        let n = descriptions[at..].iter().enumerate().take_while(|(i, d)| band_of(&spec.name, d) == Some(i + 1)).count();
        if n == 0 {
            return Err(TilerError::BadRequest(format!(
                "could not match bands for asset '{}' in point response",
                spec.name
            )));
        }
        let bands = &values[at..at + n];
        at += n;
        let spec = AssetSpec { indexes: if spec.expression.is_some() { None } else { chosen }, ..spec.clone() };
        let (plan, names) = asset_bands(&spec, n, as_band)?;
        let mut results = Vec::new();
        plan.pixel(bands, &mut results);
        out.extend(results);
        described.extend(names);
    }
    if at != values.len() {
        return Err(TilerError::BadRequest(
            "point response bands did not match requested assets".into(),
        ));
    }
    doc["values"] = json!(out.iter().map(|v| if v.is_finite() { json!(v) } else { Value::Null }).collect::<Vec<_>>());
    doc["band_names"] = json!((1..=out.len()).map(|i| format!("b{i}")).collect::<Vec<_>>());
    doc["band_descriptions"] = json!(described);
    Ok(())
}

/// Sample every item under `(lon, lat)` concurrently (preserving search order), applying
/// per-asset band math and optional request-level expression.
#[cfg(feature = "native-io")]
#[allow(clippy::too_many_arguments)]
pub async fn sample_mosaic_points<S: crate::block_store::CogBlockStore>(
    tiler: Arc<crate::cog::TilerContext<S>>,
    jobs: Vec<(String, Vec<(AssetSpec, String)>)>,
    lon: f64,
    lat: f64,
    as_band: bool,
    expression: Option<String>,
    unscale: bool,
    nodata: Option<f64>,
    concurrency: usize,
) -> Result<Vec<Value>, crate::error::TilerError> {
    use cogzilla_kernel::ResampleMode;
    use crate::error::TilerError;
    use crate::ortho::OrthoOptions;
    use crate::point_batch::{CogPointSampleOptions, sample_cog_points_at_ifd_with_ortho};

    let Some(norm_lon) = cogzilla_proj::normalize_geographic_lon(lon) else {
        return Ok(Vec::new());
    };
    let total = jobs.len();
    let gate = Arc::new(tokio::sync::Semaphore::new(concurrency.max(1)));
    let mut set = tokio::task::JoinSet::new();
    for (idx, (name, hrefs)) in jobs.into_iter().enumerate() {
        let tiler = Arc::clone(&tiler);
        let gate = Arc::clone(&gate);
        let expression = expression.clone();
        set.spawn(async move {
            let _permit = gate.acquire_owned().await;
            let ortho = OrthoOptions::default();
            let mut values = Vec::new();
            let mut descriptions = Vec::new();
            for (spec, href) in &hrefs {
                let cog = tiler.open_cog(href).await.map(|c| tiler.store.with_nodata(&c, nodata))?;
                let sampled = match sample_cog_points_at_ifd_with_ortho(
                    &tiler,
                    &cog,
                    &[(norm_lon, lat)],
                    &CogPointSampleOptions {
                        ifd_idx: 0,
                        selected_bands_1based: None,
                        resample: ResampleMode::Nearest,
                        unscale,
                        nodata_override: None,
                        max_blocks: 0,
                        ortho: &ortho,
                    },
                )
                .await
                {
                    Ok(s) if s.blocks_fetched > 0 => s,
                    Ok(_) | Err(TilerError::NotFound(_)) => return Ok((idx, None)),
                    Err(e) => return Err(e),
                };
                let bands: Vec<f64> = sampled
                    .values_as_json_rows()
                    .into_iter()
                    .next()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|v| v.as_f64().unwrap_or(f64::NAN))
                    .collect();
                let (plan, described) = asset_bands(spec, bands.len(), as_band)?;
                let mut out = Vec::new();
                plan.pixel(&bands, &mut out);
                values.extend(out.into_iter().map(|v| if v.is_nan() { Value::Null } else { json!(v) }));
                descriptions.extend(described);
            }
            let mut band_names: Vec<String> = (1..=values.len()).map(|i| format!("b{i}")).collect();
            if let Some(expression) = &expression {
                (values, band_names, descriptions) =
                    point_expression(expression, &values, &descriptions)?;
            }
            let entry = json!({
                "name": name,
                "values": values,
                "band_names": band_names,
                "band_descriptions": descriptions,
            });
            Ok::<_, TilerError>((idx, Some(entry)))
        });
    }
    let mut ordered: Vec<Option<Value>> = vec![None; total];
    while let Some(joined) = set.join_next().await {
        match joined {
            Ok(Ok((idx, entry))) => ordered[idx] = entry,
            Ok(Err(e)) => return Err(e),
            Err(e) => return Err(TilerError::BadGateway(format!("pgSTAC point task failed: {e}"))),
        }
    }
    Ok(ordered.into_iter().flatten().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(name: &str, indexes: Option<Vec<u16>>, expression: Option<&str>) -> AssetSpec {
        AssetSpec {
            name: name.into(),
            indexes,
            expression: expression.map(str::to_string),
        }
    }

    #[test]
    fn point_expression_evaluates_arithmetic_multi_output_nulls_and_errors() {
        let descs = vec!["red_b1".to_string(), "nir_b1".to_string()];

        // Single expression (NDVI)
        let (vals, names, out_descs) =
            point_expression("(b2-b1)/(b2+b1)", &[json!(10.0), json!(30.0)], &descs).unwrap();
        assert_eq!(names, vec!["b1"]);
        assert_eq!(out_descs.len(), 1);
        assert!((vals[0].as_f64().unwrap() - 0.5).abs() < 1e-9);

        // Multi-output expression
        let (vals, names, out_descs) =
            point_expression("b1*2;b2+5", &[json!(10.0), json!(30.0)], &descs).unwrap();
        assert_eq!(names, vec!["b1", "b2"]);
        assert_eq!(out_descs.len(), 2);
        assert!((vals[0].as_f64().unwrap() - 20.0).abs() < 1e-9);
        assert!((vals[1].as_f64().unwrap() - 35.0).abs() < 1e-9);

        // Null input propagates to Value::Null
        let (vals, _, _) =
            point_expression("b1+b2", &[Value::Null, json!(30.0)], &descs).unwrap();
        assert_eq!(vals, vec![Value::Null]);

        // Invalid expression returns BadRequest
        let err = point_expression("b1 +* b2", &[json!(1.0), json!(2.0)], &descs).unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));
    }

    #[test]
    fn apply_point_asset_math_handles_noop_errors_and_per_asset_expressions() {
        // No expressions -> leaves doc completely untouched.
        let mut doc = json!({
            "values": [1.0, 2.0],
            "band_names": ["b1", "b2"],
            "band_descriptions": ["red_b1", "nir_b1"],
        });
        let before = doc.clone();
        apply_point_asset_math(
            &mut doc,
            &[spec("red", None, None), spec("nir", None, None)],
            vec![None, None],
            false,
        )
        .unwrap();
        assert_eq!(doc, before);

        // Mismatched lengths -> early Ok(()) no-op.
        let mut mismatch_doc = json!({
            "values": [1.0],
            "band_descriptions": ["red_b1", "red_b2"],
        });
        let mismatch_before = mismatch_doc.clone();
        apply_point_asset_math(
            &mut mismatch_doc,
            &[spec("red", None, Some("b1*2"))],
            vec![None],
            false,
        )
        .unwrap();
        assert_eq!(mismatch_doc, mismatch_before);

        // ":all:" with per-asset expression is rejected.
        let mut all_doc = json!({
            "values": [1.0],
            "band_descriptions": ["red_b1"],
        });
        let err = apply_point_asset_math(
            &mut all_doc,
            &[spec(":all:", None, Some("b1*2"))],
            vec![None],
            false,
        )
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));

        // Unmatched asset name -> BadRequest.
        let mut missing_doc = json!({
            "values": [1.0],
            "band_descriptions": ["other_b1"],
        });
        let err = apply_point_asset_math(
            &mut missing_doc,
            &[spec("red", None, Some("b1*2"))],
            vec![None],
            false,
        )
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));

        // Trailing unmatched bands -> BadRequest.
        let mut extra_doc = json!({
            "values": [1.0, 2.0],
            "band_descriptions": ["red_b1", "extra_b1"],
        });
        let err = apply_point_asset_math(
            &mut extra_doc,
            &[spec("red", None, Some("b1*2"))],
            vec![None],
            false,
        )
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));

        // Happy path: asset 1 has expression (also test NaN/null -> null), asset 2 uses chosen index.
        let mut ok_doc = json!({
            "values": [4.0, Value::Null, 10.0, 20.0],
            "band_names": ["b1", "b2", "b3", "b4"],
            "band_descriptions": ["a_b1", "a_b2", "b_b1", "b_b2"],
        });
        apply_point_asset_math(
            &mut ok_doc,
            &[spec("a", None, Some("b1*3;b1+b2")), spec("b", None, None)],
            vec![None, Some(vec![2])],
            false,
        )
        .unwrap();
        assert_eq!(ok_doc["values"], json!([12.0, Value::Null, 20.0]));
        assert_eq!(ok_doc["band_names"], json!(["b1", "b2", "b3"]));
        assert_eq!(ok_doc["band_descriptions"].as_array().unwrap().len(), 3);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn sample_mosaic_points_preserves_order_filters_misses_and_applies_math() {
        use cogzilla_io::MemoryByteStore;
        use cogzilla_raster::SampleType;
        use cogzilla_tiff::geotiff::{
            GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
        };

        let make_cog = |bbox: [f64; 4], fill: f32| -> Vec<u8> {
            let raw: Vec<u8> = (0..16).flat_map(|_| fill.to_le_bytes()).collect();
            write_geotiff_typed_f32_chw_with_options(
                &raw,
                SampleType::Float32,
                None,
                None,
                |v| v,
                GeoTiffGridSpec {
                    width: 4,
                    height: 4,
                    bbox,
                    epsg: 4326,
                    return_mask: false,
                    options: GeoTiffWriteOptions::default(),
                },
            )
            .to_vec()
        };

        let store = MemoryByteStore::new();
        let u_red = "mem://point_ops_item0_red.tif";
        let u_nir = "mem://point_ops_item0_nir.tif";
        let u_miss = "mem://point_ops_item1_miss.tif";
        let u_nd = "mem://point_ops_item2_nd.tif";
        store.insert(u_red, make_cog([0.0, 0.0, 4.0, 4.0], 5.0));
        store.insert(u_nir, make_cog([0.0, 0.0, 4.0, 4.0], 30.0));
        store.insert(u_miss, make_cog([20.0, 20.0, 24.0, 24.0], 99.0));
        store.insert(u_nd, make_cog([0.0, 0.0, 4.0, 4.0], 7.0));

        let tiler = Arc::new(crate::cog::TilerContext::new(store, 4 * 1024 * 1024));

        // Non-finite longitude short-circuits to empty vec.
        let empty = sample_mosaic_points(
            Arc::clone(&tiler),
            vec![("item0".into(), vec![(spec("red", None, None), u_red.into())])],
            f64::NAN,
            2.0,
            false,
            None,
            false,
            None,
            2,
        )
        .await
        .unwrap();
        assert!(empty.is_empty());

        // Multi-item concurrent sampling with per-asset expression + request expression.
        // Item 0: red=5 -> red|b1*2 = 10, nir=30 -> (30-10)/(30+10) = 0.5
        // Item 1: outside bbox -> filtered out
        // Item 2: red=7, nir=7 -> with nodata=Some(7.0), both become Null -> Null
        let jobs = vec![
            (
                "item0".into(),
                vec![
                    (spec("red", None, Some("b1*2")), u_red.into()),
                    (spec("nir", None, None), u_nir.into()),
                ],
            ),
            (
                "item1_outside".into(),
                vec![(spec("red", None, None), u_miss.into())],
            ),
            (
                "item2_nodata".into(),
                vec![
                    (spec("red", None, None), u_nd.into()),
                    (spec("nir", None, None), u_nd.into()),
                ],
            ),
        ];
        let results = sample_mosaic_points(
            Arc::clone(&tiler),
            jobs,
            2.0,
            2.0,
            false,
            Some("(b2-b1)/(b2+b1)".into()),
            false,
            Some(7.0),
            2,
        )
        .await
        .unwrap();

        assert_eq!(results.len(), 2);
        assert_eq!(results[0]["name"], json!("item0"));
        assert_eq!(results[0]["band_names"], json!(["b1"]));
        assert!((results[0]["values"][0].as_f64().unwrap() - 0.5).abs() < 1e-6);

        assert_eq!(results[1]["name"], json!("item2_nodata"));
        assert_eq!(results[1]["values"], json!([Value::Null]));
    }
}
