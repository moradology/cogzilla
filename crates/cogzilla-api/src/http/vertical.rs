//! `?vertical_datum=` on DEM outputs (#789): heights of terrain-encoded tiles, raw elevation
//! `.tif` / `.npy` tiles, and `/point` values move from the dataset's vertical datum to the
//! requested one. Requests without the parameter never reach this module.

use crate::engine::TileEngine;
use crate::http::query::ParsedQuery;
use bytes::Bytes;
use cogzilla_tiler::vertical::{ElevationOutput, dataset_vertical_datum, shift_elevation_output};
use cogzilla_tiler::{CrsModel, OpenedCog, OutputFormat, TilerError, VerticalDatum};

/// Which elevation output a tile request renders, or `400` when it renders something else.
pub(super) fn tile_elevation_output(pq: &ParsedQuery, fmt: OutputFormat, ct: &str, auto_fmt: bool) -> Result<ElevationOutput, TilerError> {
    use cogzilla_tiler::algorithms::AlgorithmId;
    let unsupported = || {
        TilerError::BadRequest(
            "vertical_datum applies to elevation outputs only: algorithm=terrarium|terrainrgb as .png, raw .tif / .npy tiles, and /point".into(),
        )
    };
    if auto_fmt {
        return Err(unsupported());
    }
    let alg = pq.algorithm.as_deref().map(|a| cogzilla_tiler::lookup_algorithm(a).map(|d| d.id));
    match alg {
        Some(Some(AlgorithmId::Terrarium)) if ct == "image/png" => Ok(ElevationOutput::Terrarium),
        Some(Some(AlgorithmId::TerrainRgb)) if ct == "image/png" => Ok(ElevationOutput::TerrainRgb),
        Some(_) => Err(unsupported()),
        None => match fmt {
            OutputFormat::RawF32 => Ok(ElevationOutput::RawF32),
            OutputFormat::RawF64 => Ok(ElevationOutput::RawF64),
            OutputFormat::Npy | OutputFormat::NpyF64 => Ok(ElevationOutput::Npy),
            _ => Err(unsupported()),
        },
    }
}

/// Lon/lat box of `bbox` in `crs`, sampled on a 9×9 lattice with a small margin.
fn lonlat_box(crs: &CrsModel, bbox: [f64; 4]) -> Option<[f64; 4]> {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for i in 0..=8 {
        for j in 0..=8 {
            let x = bbox[0] + (bbox[2] - bbox[0]) * f64::from(i) / 8.0;
            let y = bbox[1] + (bbox[3] - bbox[1]) * f64::from(j) / 8.0;
            let (lon, lat) = crs.to_lonlat_deg(x, y);
            if lon.is_finite() && lat.is_finite() {
                b = [b[0].min(lon), b[1].min(lat), b[2].max(lon), b[3].max(lat)];
            }
        }
    }
    let m = 0.01;
    b[0].is_finite().then_some([b[0] - m, b[1] - m, b[2] + m, b[3] + m])
}

/// Shift the elevations of a rendered `w`×`h` tile covering `bbox` (in `epsg`) from the
/// dataset's vertical datum to `to`.
#[allow(clippy::too_many_arguments)]
pub(super) async fn shift_tile(
    engine: &TileEngine,
    cog: &OpenedCog,
    to: VerticalDatum,
    kind: ElevationOutput,
    data: Bytes,
    (w, h): (u32, u32),
    bbox: [f64; 4],
    epsg: u16,
    nodata: Option<f64>,
) -> Result<Bytes, TilerError> {
    let from = dataset_vertical_datum(&cog.index.geo_keys);
    let crs = CrsModel::from_epsg(epsg)?;
    let area = lonlat_box(&crs, bbox).ok_or_else(|| TilerError::BadRequest("vertical_datum: tile has no lon/lat extent".into()))?;
    let Some(shift) = engine.tiler.shift_grids().vertical_shift(from, to, area).await? else {
        return Ok(data);
    };
    let (sx, sy) = ((bbox[2] - bbox[0]) / f64::from(w), (bbox[3] - bbox[1]) / f64::from(h));
    let delta = |c: usize, r: usize| {
        let x = bbox[0] + (c as f64 + 0.5) * sx;
        let y = bbox[3] - (r as f64 + 0.5) * sy;
        let (lon, lat) = crs.to_lonlat_deg(x, y);
        shift.delta(lon, lat)
    };
    shift_elevation_output(data, kind, w as usize, h as usize, nodata, &delta)
}

/// Shift `/point` values at `(lon, lat)` from the dataset's vertical datum to `to`.
pub(super) async fn shift_point(
    engine: &TileEngine,
    cog: &OpenedCog,
    to: VerticalDatum,
    (lon, lat): (f64, f64),
    values: &mut [Option<f64>],
) -> Result<(), TilerError> {
    let from = dataset_vertical_datum(&cog.index.geo_keys);
    let area = [lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01];
    let Some(shift) = engine.tiler.shift_grids().vertical_shift(from, to, area).await? else {
        return Ok(());
    };
    let d = shift.delta(lon, lat);
    for v in values.iter_mut() {
        *v = v.and_then(|x| d.map(|d| x + d));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
