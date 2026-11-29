//! PMTiles v3 JSON metadata parsing and terrain elevation encoding detection.

use cogzilla_codec::TerrainEncoding;
use serde_json::Value;

use crate::PmTilesError;
use crate::directory::decompress_pmtiles_bytes;
use crate::header::Compression;

/// Hard cap on decompressed PMTiles JSON metadata blob (4 MiB).
pub const MAX_METADATA_BYTES: usize = 4 * 1024 * 1024;

/// Parse a terrain encoding identifier (`"terrarium"`, `"terrainrgb"`, `"terrain-rgb"`, `"mapbox"`).
pub fn parse_terrain_encoding_str(raw: &str) -> Option<TerrainEncoding> {
    let norm = raw.trim().to_ascii_lowercase();
    match norm.as_str() {
        "terrarium" => Some(TerrainEncoding::Terrarium),
        "mapbox" | "terrainrgb" | "terrain-rgb" => Some(TerrainEncoding::TerrainRgb),
        _ => None,
    }
}

/// Canonical string label for a [`TerrainEncoding`].
pub const fn terrain_encoding_name(enc: TerrainEncoding) -> &'static str {
    match enc {
        TerrainEncoding::Terrarium => "terrarium",
        TerrainEncoding::TerrainRgb => "terrainrgb",
    }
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
        let trimmed = raw_bytes
            .iter()
            .copied()
            .skip_while(u8::is_ascii_whitespace)
            .collect::<Vec<u8>>();
        if trimmed.is_empty() {
            return Ok(Self {
                raw: Value::Object(serde_json::Map::new()),
                ..Default::default()
            });
        }
        let val: Value = serde_json::from_slice(&trimmed)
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
        let encoding = get_str("encoding").or_else(|| get_str("terrain_encoding"));
        let terrain_encoding = encoding.as_deref().and_then(parse_terrain_encoding_str);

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
                let nums: Vec<f64> = s
                    .split(',')
                    .filter_map(|p| p.trim().parse::<f64>().ok())
                    .collect();
                (nums.len() == 4 && nums.iter().all(|x| x.is_finite()))
                    .then(|| [nums[0], nums[1], nums[2], nums[3]])
            } else {
                None
            }
        });

        let center = obj.get("center").and_then(|v| {
            if let Some(arr) = v.as_array()
                && arr.len() >= 2
            {
                let lon = arr[0].as_f64()?;
                let lat = arr[1].as_f64()?;
                let z = arr.get(2).and_then(|x| x.as_f64()).unwrap_or(0.0);
                (lon.is_finite() && lat.is_finite() && z.is_finite()).then_some([lon, lat, z])
            } else if let Some(s) = v.as_str() {
                let nums: Vec<f64> = s
                    .split(',')
                    .filter_map(|p| p.trim().parse::<f64>().ok())
                    .collect();
                (nums.len() >= 2 && nums.iter().all(|x| x.is_finite()))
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
