//! Body parsing, expression evaluation, band selection, and response assembly for batch
//! point and profile endpoints.

use crate::shims::PointProgram;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::SpectralExpr;

use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::output::select::DefaultBands;
use crate::point_batch::SampledPointMatrix;
use crate::profile::{
    DiscretizedProfile, MAX_PROFILE_OUTPUT_SAMPLES, ProfileSampling, discretize_geodesic_profile,
    discretize_native_profile,
};

pub(crate) use crate::algorithm_math::expression_parts;
use crate::algorithm_math::{preset_bands, substitute_band_tokens};

/// Replace each [`SpectralExpr`] preset with band math over its [`preset_bands`].
fn expand_batch_spectral_presets(
    expr: &str,
    bidx: &[u16],
    data_bands: DefaultBands,
) -> Result<String, TilerError> {
    let mut out = Vec::new();
    for part in expression_parts(expr) {
        if let Some(preset) = SpectralExpr::from_str_opt(part) {
            let bands = preset_bands(part, preset, bidx, data_bands)?;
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
            out.push(substitute_band_tokens(expanded, |k| {
                bands.get(k.wrapping_sub(1)).map(|b| format!("b{b}"))
            }));
        } else {
            out.push(part.to_string());
        }
    }
    if out.is_empty() {
        return Err(TilerError::BadRequest("empty expression".into()));
    }
    Ok(out.join(";"))
}

/// A `;`-separated point expression, compiled before anything is read so that only the bands it
/// names need to be.
pub(super) struct PointExpr {
    prog: PointProgram,
    /// 1-based bands it names, ascending.
    named: Vec<u16>,
    /// 0-based bands that must all be finite for any output to be.
    shared_inputs: Vec<usize>,
}

impl PointExpr {
    /// Compile `expr`, whose `bN` are source bands and whose presets read [`preset_bands`].
    pub(super) fn compile(
        expr: &str,
        bidx: &[u16],
        data_bands: DefaultBands,
    ) -> Result<Self, TilerError> {
        let expanded = expand_batch_spectral_presets(expr, bidx, data_bands)?;
        Self::compile_band_math(&expanded, data_bands.source_count())
    }

    /// [`Self::compile`] for band math without presets, over `n_bands` bands.
    pub(super) fn compile_band_math(expr: &str, n_bands: u16) -> Result<Self, TilerError> {
        let prog = PointProgram::compile(expr, usize::from(n_bands))
            .map_err(|e| TilerError::BadRequest(e.to_string()))?;
        let mut named = Vec::new();
        substitute_band_tokens(expr, |b| {
            named.extend(u16::try_from(b));
            None
        });
        named.sort_unstable();
        named.dedup();
        Ok(Self {
            shared_inputs: crate::shims::shared_point_inputs(&prog),
            prog,
            named,
        })
    }

    pub(super) fn named(&self) -> &[u16] {
        &self.named
    }

    pub(super) fn output_count(&self) -> usize {
        self.prog.outputs().len()
    }

    pub(super) fn describe(&self, band_descriptions: &[String]) -> Vec<String> {
        crate::shims::point_describe(&self.prog, band_descriptions)
    }

    /// Whether some output has a value even where every band is missing, as a constant does.
    #[cfg(feature = "mosaic")]
    pub(super) fn fills_missing(&self) -> bool {
        let missing = vec![f64::NAN; self.named.last().map_or(0, |&b| usize::from(b))];
        self.eval(&missing)
            .is_some_and(|mut out| out.any(|v| !v.is_nan()))
    }

    /// Outputs over `row`, `None` when a missing input leaves them all without a value.
    pub(super) fn eval<'a>(&'a self, row: &'a [f64]) -> Option<impl Iterator<Item = f64> + 'a> {
        self.shared_inputs
            .iter()
            .all(|&i| row.get(i).is_some_and(|v| v.is_finite()))
            .then(|| {
                (0..self.output_count())
                    .map(move |part| crate::shims::point_eval(&self.prog, part, row))
            })
    }

    /// Evaluate over every row of `matrix`.
    pub(super) fn apply(&self, matrix: SampledPointMatrix) -> SampledPointMatrix {
        let n_out = self.output_count();
        SampledPointMatrix {
            exact_values: Vec::new(),
            band_names: (1..=n_out).map(|i| format!("b{i}")).collect(),
            band_descriptions: self.describe(&matrix.band_descriptions),
            rows: matrix
                .rows
                .iter()
                .map(|row| {
                    self.eval(row)
                        .map_or_else(|| vec![f64::NAN; n_out], Iterator::collect)
                })
                .collect(),
            blocks_fetched: matrix.blocks_fetched,
            in_bounds_points: matrix.in_bounds_points,
        }
    }
}

/// Lay the columns of `matrix`, sampled from bands `sampled`, out as `columns`. A column that was
/// not sampled has no values.
pub(super) fn place_sampled_bands(
    matrix: SampledPointMatrix,
    sampled: &[u16],
    columns: &[u16],
) -> SampledPointMatrix {
    let from: Vec<Option<usize>> = columns
        .iter()
        .map(|c| sampled.iter().position(|s| s == c))
        .collect();
    let names: Vec<String> = columns.iter().map(|b| format!("b{b}")).collect();
    let descriptions = from
        .iter()
        .zip(&names)
        .map(|(i, name)| i.map_or_else(|| name.clone(), |i| matrix.band_descriptions[i].clone()))
        .collect();
    SampledPointMatrix {
        exact_values: Vec::new(),
        band_names: names,
        band_descriptions: descriptions,
        rows: matrix
            .rows
            .iter()
            .map(|row| {
                from.iter()
                    .map(|i| i.map_or(f64::NAN, |i| row[i]))
                    .collect()
            })
            .collect(),
        blocks_fetched: matrix.blocks_fetched,
        in_bounds_points: matrix.in_bounds_points,
    }
}

/// Apply `;`-separated `expression=` (including [`SpectralExpr`] presets) over every row in a
/// sampled point matrix of data bands in full `f64`.
pub fn apply_batch_expression(
    matrix: SampledPointMatrix,
    expr_raw: Option<&str>,
) -> Result<SampledPointMatrix, TilerError> {
    let Some(expr) = expr_raw else {
        return Ok(matrix);
    };
    let n_bands = matrix.band_names.len() as u16;
    Ok(PointExpr::compile(expr, &[], n_bands.into())?.apply(matrix))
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
