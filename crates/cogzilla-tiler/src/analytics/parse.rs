//! Body parsing, expression evaluation, band selection, and response assembly for batch
//! point and profile endpoints.

use crate::shims::PointProgram;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::SpectralExpr;

use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::point_batch::SampledPointMatrix;
use crate::profile::{
    DiscretizedProfile, MAX_PROFILE_OUTPUT_SAMPLES, ProfileSampling, discretize_geodesic_profile,
    discretize_native_profile,
};

pub(crate) use crate::algorithm_math::expression_parts;

pub(super) fn expand_batch_spectral_presets(
    expr: &str,
    n_bands: usize,
) -> Result<String, TilerError> {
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
    let prog = PointProgram::compile(&expanded, n_bands)
        .map_err(|e| TilerError::BadRequest(e.to_string()))?;
    let out_len = prog.outputs().len();
    let descs = crate::shims::point_describe(&prog, &matrix.band_descriptions);
    let names: Vec<String> = (1..=out_len).map(|i| format!("b{i}")).collect();
    let mut rows = Vec::with_capacity(matrix.rows.len());
    let inputs = crate::shims::shared_point_inputs(&prog);
    for row in &matrix.rows {
        if inputs
            .iter()
            .any(|&i| row.get(i).is_none_or(|v| !v.is_finite()))
        {
            rows.push(vec![f64::NAN; out_len]);
            continue;
        }
        let mut out_row = Vec::with_capacity(out_len);
        for part in 0..out_len {
            out_row.push(crate::shims::point_eval(&prog, part, row));
        }
        rows.push(out_row);
    }
    Ok(SampledPointMatrix {
        exact_values: Vec::new(),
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
            return Err(TilerError::band_out_of_range(usize::from(b), nb));
        }
    }
    let band_names: Vec<String> = bidx
        .iter()
        .map(|&b| matrix.band_names[(b - 1) as usize].clone())
        .collect();
    let band_descriptions: Vec<String> = bidx
        .iter()
        .map(|&b| matrix.band_descriptions[(b - 1) as usize].clone())
        .collect();
    let rows: Vec<Vec<f64>> = matrix
        .rows
        .iter()
        .map(|r| bidx.iter().map(|&b| r[(b - 1) as usize]).collect())
        .collect();
    Ok(SampledPointMatrix {
        exact_values: matrix
            .exact_values
            .chunks(nb.max(1))
            .flat_map(|row| bidx.iter().map(move |&b| row[usize::from(b) - 1].clone()))
            .collect(),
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
        return Err(TilerError::OutOfBounds(
            "profile transect is completely outside dataset bounds".into(),
        ));
    }
    let coords: Vec<[f64; 2]> = prof
        .lonlat_pts
        .iter()
        .map(|&(lon, lat)| [lon, lat])
        .collect();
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

#[cfg(test)]
mod tests;
