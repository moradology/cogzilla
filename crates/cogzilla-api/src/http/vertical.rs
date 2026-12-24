//! `?vertical_datum=` on DEM outputs (#789): heights of terrain-encoded tiles, raw elevation
//! `.tif` / `.npy` tiles, and `/point` values move from the dataset's vertical datum to the
//! requested one. Requests without the parameter never reach this module.
//!
//! The correction applies to one identified elevation band of one dataset, in that band's own
//! units: feet and scaled (`unscale=false`) integer counts get the delta converted, never a
//! raw metre value added.

use crate::engine::TileEngine;
use crate::http::query::ParsedQuery;
use bytes::Bytes;
use cogzilla_tiler::output::select::DefaultBands;
use cogzilla_tiler::vertical::{
    ElevationOutput, ShiftOptions, SourceHeights, dataset_heights, shift_elevation_output,
};
use cogzilla_tiler::{CrsModel, OpenedCog, OutputFormat, TilerError, VerticalDatum};
use std::sync::Arc;

fn refuse(msg: &str) -> TilerError {
    TilerError::BadRequest(format!("vertical_datum: {msg}"))
}

/// Which elevation output a tile request renders, or `400` when it renders something else.
pub(super) fn tile_elevation_output(
    pq: &ParsedQuery,
    rf: &crate::http::format::RenderFormat,
) -> Result<ElevationOutput, TilerError> {
    use crate::http::format::RenderFormat;
    use cogzilla_tiler::algorithms::AlgorithmId;
    let unsupported = || {
        refuse(
            "applies to elevation outputs only: algorithm=terrarium|terrainrgb as .png, raw .tif / .npy tiles, and /point",
        )
    };
    let (fmt, ct) = match *rf {
        RenderFormat::Auto => return Err(unsupported()),
        RenderFormat::Scientific { render_fmt, ct, .. }
        | RenderFormat::Image { render_fmt, ct } => (render_fmt, ct),
    };
    let alg = pq
        .algorithm
        .as_deref()
        .map(|a| cogzilla_tiler::lookup_algorithm(a).map(|d| d.id));
    match alg {
        Some(Some(AlgorithmId::Terrarium)) if ct == "image/png" => Ok(ElevationOutput::Terrarium),
        Some(Some(AlgorithmId::TerrainRgb)) if ct == "image/png" => Ok(
            if pq.terrain_rgb == cogzilla_tiler::TerrainRgbSpec::DEFAULT {
                ElevationOutput::TerrainRgb
            } else {
                ElevationOutput::TerrainRgbCustom(pq.terrain_rgb)
            },
        ),
        Some(_) => Err(unsupported()),
        None => match fmt {
            OutputFormat::RawF32 => Ok(ElevationOutput::RawF32),
            OutputFormat::RawF64 => Ok(ElevationOutput::RawF64),
            OutputFormat::Npy | OutputFormat::NpyF64 => Ok(ElevationOutput::Npy),
            _ => Err(unsupported()),
        },
    }
}

/// The one elevation band a `vertical_datum` request corrects, with the conversion from metres
/// to that band's output units.
#[derive(Clone, Copy, Debug)]
pub(super) struct Elevation {
    /// 0-based band of the dataset.
    pub(super) band: usize,
    heights: SourceHeights,
    /// Output units per metre: `1 / (unit_m · scale)` (scale only when not unscaled).
    per_metre: f64,
}

/// Identify the elevation band: one dataset, no band math, and one band (the only band, or
/// the single `bidx`). Mixed or derived values would otherwise get the wrong correction.
pub(super) fn elevation_band(
    pq: &ParsedQuery,
    cogs: &[Arc<OpenedCog>],
) -> Result<Elevation, TilerError> {
    let [cog] = cogs else {
        return Err(refuse("needs exactly one dataset (one url)"));
    };
    if pq.expr_raw.is_some() {
        return Err(refuse(
            "cannot be combined with expression (the correction applies to a source band before band math)",
        ));
    }
    let data_bands = DefaultBands::of(cog.index.full_res());
    let band = match pq.bidx[..] {
        [] if data_bands.count() == 1 => 0,
        [b] if data_bands.iter().any(|d| d == b) => usize::from(b) - 1,
        _ => {
            return Err(refuse(
                "needs a single elevation band: a one-band dataset, or bidx=<band>",
            ));
        }
    };
    let heights = dataset_heights(&cog.index.geo_keys)?;
    let scale = if pq.unscale {
        1.0
    } else {
        cog.index.scales_f64.get(band).copied().unwrap_or(1.0)
    };
    if !scale.is_finite() || scale == 0.0 {
        return Err(refuse("the band's scale is zero or not finite"));
    }
    Ok(Elevation {
        band,
        heights,
        per_metre: 1.0 / (heights.unit_m * scale),
    })
}

/// Lon/lat of the centres of a `w`×`h` grid over `bbox` in `crs`, row-major.
fn pixel_lonlats(crs: &CrsModel, bbox: [f64; 4], w: usize, h: usize) -> Vec<(f64, f64)> {
    let (sx, sy) = (
        (bbox[2] - bbox[0]) / w as f64,
        (bbox[3] - bbox[1]) / h as f64,
    );
    (0..h)
        .flat_map(|r| (0..w).map(move |c| (c, r)))
        .map(|(c, r)| {
            crs.to_lonlat_deg_raw(
                bbox[0] + (c as f64 + 0.5) * sx,
                bbox[3] - (r as f64 + 0.5) * sy,
            )
        })
        .collect()
}

/// Shift the elevations of a rendered `w`×`h` tile covering `bbox` (in `epsg`) from the
/// dataset's vertical datum to `to`.
#[allow(clippy::too_many_arguments)]
pub(super) async fn shift_tile(
    engine: &TileEngine,
    elevation: Elevation,
    to: VerticalDatum,
    kind: ElevationOutput,
    data: Bytes,
    (w, h): (u32, u32),
    bbox: [f64; 4],
    epsg: u16,
    opts: ShiftOptions,
) -> Result<Bytes, TilerError> {
    let crs = CrsModel::from_epsg(u32::from(epsg))?;
    let (w, h) = (w as usize, h as usize);
    let points = pixel_lonlats(&crs, bbox, w, h);
    let Some(deltas) = engine
        .tiler
        .shift_grids()
        .vertical_shift(elevation.heights, to, &points)
        .await?
    else {
        return Ok(data);
    };
    let k = elevation.per_metre;
    let delta = |c: usize, r: usize| deltas.get(r * w + c).copied().flatten().map(|d| d * k);
    shift_elevation_output(data, kind, w, h, opts, &delta)
}

/// Shift the elevation band's `/point` value at `(lon, lat)` from the dataset's vertical datum
/// to `to`; `None` where the geoid grid has no value.
pub(super) async fn shift_point(
    engine: &TileEngine,
    elevation: Elevation,
    to: VerticalDatum,
    (lon, lat): (f64, f64),
    values: &mut [Option<f64>],
) -> Result<(), TilerError> {
    let Some(deltas) = engine
        .tiler
        .shift_grids()
        .vertical_shift(elevation.heights, to, &[(lon, lat)])
        .await?
    else {
        return Ok(());
    };
    if let Some(v) = values.get_mut(elevation.band) {
        *v = v.and_then(|x| deltas[0].map(|d| x + d * elevation.per_metre));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
