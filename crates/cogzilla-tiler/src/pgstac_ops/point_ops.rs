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
    let program = cogzilla_kernel::point_expr::NumexprProgram::compile(expression, values.len())
        .map_err(|e| TilerError::BadRequest(e.to_string()))?;
    let described = crate::shims::point_describe(&program, descriptions);
    let numbers: Vec<_> = values
        .iter()
        .map(|v| v.as_f64().unwrap_or(f64::NAN))
        .collect();
    let valid = crate::shims::shared_point_inputs(&program)
        .iter()
        .all(|&i| numbers[i].is_finite());
    let results: Vec<_> = program
        .outputs()
        .map(|o| valid.then(|| o.eval(&numbers)).filter(|v| v.is_finite()))
        .collect();
    let names = (1..=results.len()).map(|i| format!("b{i}")).collect();
    let values = results
        .into_iter()
        .map(|v| v.map_or(Value::Null, |v| json!(v)))
        .collect();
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
    let values: Vec<f64> = doc["values"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|v| v.as_f64().unwrap_or(f64::NAN))
        .collect();
    let descriptions: Vec<String> = doc["band_descriptions"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|d| d.as_str().unwrap_or_default().to_string())
        .collect();
    if values.len() != descriptions.len() || chosen.len() != specs.len() {
        return Err(TilerError::BadRequest(format!(
            "point response has {} values for {} descriptions and {} selections for {} asset specs",
            values.len(),
            descriptions.len(),
            chosen.len(),
            specs.len()
        )));
    }
    let band_of = |name: &str, d: &str| -> Option<usize> {
        let k = d.strip_prefix(name)?.strip_prefix("_b")?;
        (!k.is_empty() && k.bytes().all(|b| b.is_ascii_digit()))
            .then(|| k.parse().ok())
            .flatten()
    };
    let (mut out, mut described) = (Vec::new(), Vec::new());
    let mut at = 0;
    for (spec, chosen) in specs.iter().zip(chosen) {
        if spec.name == ":all:" {
            return Err(TilerError::BadRequest(
                "':all:' cannot be used with per-asset expressions".into(),
            ));
        }
        let n = descriptions[at..]
            .iter()
            .enumerate()
            .take_while(|(i, d)| band_of(&spec.name, d) == Some(i + 1))
            .count();
        if n == 0 {
            return Err(TilerError::BadRequest(format!(
                "could not match bands for asset '{}' in point response",
                spec.name
            )));
        }
        let bands = &values[at..at + n];
        at += n;
        let spec = AssetSpec {
            indexes: if spec.expression.is_some() {
                None
            } else {
                chosen
            },
            ..spec.clone()
        };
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
    doc["values"] = json!(
        out.iter()
            .map(|v| if v.is_finite() { json!(v) } else { Value::Null })
            .collect::<Vec<_>>()
    );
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
    use crate::error::TilerError;
    use crate::ortho::OrthoOptions;
    use crate::point_batch::{CogPointSampleOptions, sample_cog_points_at_ifd_with_ortho};
    use cogzilla_kernel::ResampleMode;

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
                let cog = tiler
                    .open_cog(href)
                    .await
                    .map(|c| tiler.with_nodata(&c, nodata))?;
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
                    Ok(_) | Err(TilerError::NotFound(_) | TilerError::OutOfBounds(_)) => {
                        return Ok((idx, None));
                    }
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
                values.extend(
                    out.into_iter()
                        .map(|v| if v.is_nan() { Value::Null } else { json!(v) }),
                );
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
            Err(e) => {
                return Err(TilerError::Upstream(format!(
                    "pgSTAC point task failed: {e}"
                )));
            }
        }
    }
    Ok(ordered.into_iter().flatten().collect())
}

#[cfg(test)]
mod tests;
