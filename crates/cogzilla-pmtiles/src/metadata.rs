//! PMTiles v3 JSON metadata parsing and terrain elevation encoding detection.

use cogzilla_codec::TerrainEncoding;
use serde_json::Value;

use crate::PmTilesError;
use crate::directory::decompress_pmtiles_bytes;
use crate::header::{Compression, TileType};

/// Hard cap on decompressed PMTiles JSON metadata blob (4 MiB).
pub const MAX_METADATA_BYTES: usize = 4 * 1024 * 1024;

/// Validate PMTiles v3 JSON metadata before writing it into an archive.
///
/// Enforces that metadata is a JSON object and, for [`TileType::Mvt`] archives,
/// that it includes a `vector_layers` JSON array per the PMTiles v3 specification.
pub(crate) fn validate_archive_metadata(
    metadata: &Value,
    tile_type: TileType,
) -> Result<(), PmTilesError> {
    let obj = metadata.as_object().ok_or_else(|| {
        PmTilesError::InvalidMetadata("PMTiles JSON metadata must be a JSON object".into())
    })?;
    if tile_type.to_u8() == TileType::Mvt.to_u8()
        && !obj.get("vector_layers").is_some_and(Value::is_array)
    {
        return Err(PmTilesError::InvalidMetadata(
            "MVT PMTiles archives require a 'vector_layers' array in JSON metadata".into(),
        ));
    }
    Ok(())
}

/// Parsed PMTiles v3 JSON metadata payload.
#[derive(Clone, Debug, Default)]
pub struct PmTilesMetadata {
    pub name: Option<String>,
    pub description: Option<String>,
    pub attribution: Option<String>,
    pub format: Option<String>,
    pub encoding: Option<String>,
    pub terrain_encoding: Option<TerrainEncoding>,
    pub bounds: Option<[f64; 4]>,
    pub minzoom: Option<u8>,
    pub maxzoom: Option<u8>,
    pub center: Option<[f64; 3]>,
    pub vector_layers: Option<Value>,
    pub raw: Value,
}

impl PmTilesMetadata {
    /// Decompress and parse the PMTiles v3 JSON metadata blob.
    pub fn from_compressed(bytes: &[u8], compression: Compression) -> Result<Self, PmTilesError> {
        if bytes.is_empty() {
            return Ok(Self {
                raw: Value::Object(serde_json::Map::new()),
                ..Default::default()
            });
        }
        let raw_bytes = decompress_pmtiles_bytes(bytes, compression, MAX_METADATA_BYTES)?;
        Self::from_json_bytes(&raw_bytes)
    }

    /// Parse uncompressed JSON metadata bytes.
    pub fn from_json_bytes(raw_bytes: &[u8]) -> Result<Self, PmTilesError> {
        let trimmed = raw_bytes.trim_ascii_start();
        if trimmed.is_empty() {
            return Ok(Self {
                raw: Value::Object(serde_json::Map::new()),
                ..Default::default()
            });
        }
        let val: Value = serde_json::from_slice(trimmed)
            .map_err(|e| PmTilesError::InvalidMetadata(format!("invalid JSON metadata: {e}")))?;
        let obj = val.as_object().ok_or_else(|| {
            PmTilesError::InvalidMetadata("PMTiles JSON metadata must be a JSON object".into())
        })?;

        let get_str = |k: &str| {
            obj.get(k)
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        };
        let primary = get_str("encoding");
        let alternate = get_str("terrain_encoding");
        let terrain_encoding = primary
            .as_deref()
            .and_then(TerrainEncoding::parse)
            .or_else(|| alternate.as_deref().and_then(TerrainEncoding::parse));
        let encoding = primary.or(alternate);

        let parse_csv_f64s = |s: &str| -> Option<Vec<f64>> {
            let nums = s
                .split(',')
                .map(|p| p.trim().parse::<f64>().ok())
                .collect::<Option<Vec<f64>>>()?;
            nums.iter().all(|x| x.is_finite()).then_some(nums)
        };

        let bounds = obj.get("bounds").and_then(|v| {
            if let Some(arr) = v.as_array()
                && arr.len() == 4
            {
                let b = [
                    arr[0].as_f64()?,
                    arr[1].as_f64()?,
                    arr[2].as_f64()?,
                    arr[3].as_f64()?,
                ];
                b.iter().all(|x| x.is_finite()).then_some(b)
            } else if let Some(s) = v.as_str() {
                let nums = parse_csv_f64s(s)?;
                (nums.len() == 4).then(|| [nums[0], nums[1], nums[2], nums[3]])
            } else {
                None
            }
        });

        let center = obj.get("center").and_then(|v| {
            if let Some(arr) = v.as_array()
                && (2..=3).contains(&arr.len())
            {
                let lon = arr[0].as_f64()?;
                let lat = arr[1].as_f64()?;
                let z = match arr.get(2) {
                    Some(v) => v.as_f64()?,
                    None => 0.0,
                };
                (lon.is_finite() && lat.is_finite() && z.is_finite()).then_some([lon, lat, z])
            } else if let Some(s) = v.as_str() {
                let nums = parse_csv_f64s(s)?;
                (2..=3)
                    .contains(&nums.len())
                    .then(|| [nums[0], nums[1], nums.get(2).copied().unwrap_or(0.0)])
            } else {
                None
            }
        });

        let parse_u8 = |k: &str| {
            obj.get(k).and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
                    .and_then(|n| u8::try_from(n).ok())
            })
        };

        let vector_layers = obj.get("vector_layers").filter(|v| !v.is_null()).cloned();

        Ok(Self {
            name: get_str("name"),
            description: get_str("description"),
            attribution: get_str("attribution"),
            format: get_str("format"),
            encoding,
            terrain_encoding,
            bounds,
            minzoom: parse_u8("minzoom"),
            maxzoom: parse_u8("maxzoom"),
            center,
            vector_layers,
            raw: val,
        })
    }
}

#[cfg(test)]
mod tests;
