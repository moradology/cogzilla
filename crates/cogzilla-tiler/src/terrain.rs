//! Cesium Quantized-Mesh 1.0 terrain tiles (`.terrain`) and `layer.json` metadata.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
pub use cogzilla_kernel::vector::quantized_mesh::DEFAULT_MESH_MAX_ERROR;
use cogzilla_kernel::vector::quantized_mesh::encode_quantized_mesh;
use cogzilla_proj::TileCoord;
use serde_json::{Value, json};

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::geo::tile_intersects_cog_with_ortho;
use crate::ortho::OrthoOptions;
use crate::plan::RenderStyle;
use crate::vector::{
    CogScalarGridRequest, expanded_corner_bbox, sample_cog_scalar_grid_with_ortho,
};

/// `.terrain` response media type.
pub const QUANTIZED_MESH_CONTENT_TYPE: &str = "application/vnd.quantized-mesh;extensions=none";
/// The only TileMatrixSet served as quantized-mesh terrain (Cesium `GeographicTilingScheme`).
pub const TERRAIN_TMS: &str = "WorldCRS84Quad";

/// Terrain tile request parameters.
#[derive(Debug, Clone, Copy)]
pub struct TerrainTileRequest<'a> {
    /// Tile in XYZ (north-origin) addressing.
    pub tile: TileCoord,
    /// Lattice size per side (`2^k + 1`, e.g. 65 or 257).
    pub grid_size: u32,
    /// Martini refinement tolerance in metres (`0` = full lattice).
    pub max_error: f32,
    /// Elevation band / expression.
    pub bands: &'a RenderStyle,
    /// Nodata override.
    pub nodata: Option<f64>,
    /// Apply band scale/offset.
    pub unscale: bool,
    /// Orthorectification options.
    pub ortho: &'a OrthoOptions,
}

/// Validate a `grid_size` query value.
pub fn parse_terrain_grid_size(v: Option<u32>) -> Result<u32, TilerError> {
    match v.unwrap_or(65) {
        g @ (17 | 33 | 65 | 129 | 257) => Ok(g),
        g => Err(TilerError::BadRequest(format!(
            "grid_size must be one of 17, 33, 65, 129, 257 (got {g})"
        ))),
    }
}

/// Flip a TMS (south-origin) row to XYZ addressing for `WorldCRS84Quad` zoom `z`.
pub fn terrain_flip_y(z: u8, y: u32) -> Result<u32, TilerError> {
    let rows = 1u64 << z;
    (u64::from(y) < rows)
        .then(|| (rows - 1 - u64::from(y)) as u32)
        .ok_or_else(|| TilerError::BadRequest(format!("tile row {y} out of range at zoom {z}")))
}

/// Sample the corner-aligned elevation lattice for a `WorldCRS84Quad` tile and encode it.
/// `Ok(None)` means the tile is outside the data or entirely nodata.
pub async fn render_cog_terrain_tile<S: CogBlockStore>(
    tiler: &Arc<TilerContext<S>>,
    cogs: &[Arc<OpenedCog>],
    req: &TerrainTileRequest<'_>,
) -> Result<Option<Bytes>, TilerError> {
    let tms_def = terrain_tms()?;
    let TileCoord { z, x, y } = req.tile;
    let tb = tms_def.tile_bounds(z, x, y, 0.0, 256).ok_or_else(|| {
        TilerError::OutOfBounds(format!("tile {z}/{x}/{y} is outside {TERRAIN_TMS}"))
    })?;
    let mut any = false;
    for c in cogs {
        any |=
            tile_intersects_cog_with_ortho(tiler, c, TERRAIN_TMS, req.tile, 0.0, 256, req.ortho)?;
    }
    if !any {
        return Ok(None);
    }
    let (render_bbox, n) = expanded_corner_bbox(tb, req.grid_size - 1);
    let values = sample_cog_scalar_grid_with_ortho(
        tiler,
        cogs,
        &CogScalarGridRequest {
            render_bbox,
            grid_crs: &tms_def.crs_model()?,
            width: n,
            height: n,
            bands: req.bands,
            resample: ResampleMode::Bilinear,
            nodata_override: req.nodata,
            unscale: req.unscale,
            ortho: req.ortho,
        },
    )
    .await?;
    let heights: Vec<f32> = values.iter().map(|&v| v as f32).collect();
    Ok(encode_quantized_mesh(&heights, n as usize, tb, req.max_error).map(Bytes::from))
}

fn terrain_tms() -> Result<&'static cogzilla_tms::TmsDef, TilerError> {
    crate::lookup_tms(TERRAIN_TMS)
        .ok_or_else(|| TilerError::NotFound(format!("unknown TileMatrixSet '{TERRAIN_TMS}'")))
}

/// Cesium terrain `layer.json` for a dataset with WGS84 `bounds` served at zooms `0..=maxzoom`.
pub fn terrain_layer_json(bounds: [f64; 4], maxzoom: u8, tiles_url: String) -> Value {
    let [w, s, e, n] = bounds;
    let available: Vec<Value> = (0..=maxzoom)
        .map(|z| {
            let (cols, rows) = (2f64 * f64::from(1u32 << z), f64::from(1u32 << z));
            let col =
                |lon: f64| (((lon + 180.0) / 360.0 * cols).floor()).clamp(0.0, cols - 1.0) as u64;
            let row =
                |lat: f64| (((lat + 90.0) / 180.0 * rows).floor()).clamp(0.0, rows - 1.0) as u64;
            // Exclusive end: an east/north edge exactly on a tile boundary does not spill over.
            let end = |v: f64, n: f64, start: u64| {
                ((v.ceil() as i64 - 1).max(start as i64) as u64).min(n as u64 - 1)
            };
            let (sx, sy) = (col(w), row(s));
            let ex = end((e + 180.0) / 360.0 * cols, cols, sx);
            let ey = end((n + 90.0) / 180.0 * rows, rows, sy);
            json!([{ "startX": sx, "startY": sy, "endX": ex, "endY": ey }])
        })
        .collect();
    json!({
        "tilejson": "2.1.0",
        "name": "cogzilla",
        "version": "1.0.0",
        "format": "quantized-mesh-1.0",
        "scheme": "tms",
        "projection": "EPSG:4326",
        "extensions": [],
        "minzoom": 0,
        "maxzoom": maxzoom,
        "bounds": bounds,
        "tiles": [tiles_url],
        "available": available,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_json_availability_and_flip() {
        let j = terrain_layer_json([-10.0, -5.0, 10.0, 5.0], 1, "t".into());
        assert_eq!(
            j["available"][0][0],
            json!({ "startX": 0, "startY": 0, "endX": 1, "endY": 0 })
        );
        assert_eq!(
            j["available"][1][0],
            json!({ "startX": 1, "startY": 0, "endX": 2, "endY": 1 })
        );
        let j = terrain_layer_json([-180.0, -90.0, 0.0, 0.0], 1, "t".into());
        assert_eq!(
            j["available"][1][0],
            json!({ "startX": 0, "startY": 0, "endX": 1, "endY": 0 })
        );
        assert_eq!(terrain_flip_y(1, 0).unwrap(), 1);
        assert!(terrain_flip_y(0, 1).is_err());
    }
}
