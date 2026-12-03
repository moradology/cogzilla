//! Declarative multi-modal GeoAI dataset recipe (`dataset.json` or simple `dataset.toml`).

use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::str::FromStr;

use cogzilla_tiler::ResampleMode;
use serde::{Deserialize, Deserializer, Serialize};

use crate::MlError;

/// Currently supported dataset recipe schema version.
pub const SUPPORTED_RECIPE_VERSION: u32 = 1;

/// Supported raster/dataset source kinds for a [`ModalitySpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ModalityKind {
    #[default]
    Cog,
    Zarr,
    Stac,
    Mosaic,
}

impl ModalityKind {
    /// Canonical lowercase string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cog => "cog",
            Self::Zarr => "zarr",
            Self::Stac => "stac",
            Self::Mosaic => "mosaic",
        }
    }
}

impl fmt::Display for ModalityKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ModalityKind {
    type Err = MlError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cog" => Ok(Self::Cog),
            "zarr" => Ok(Self::Zarr),
            "stac" => Ok(Self::Stac),
            "mosaic" => Ok(Self::Mosaic),
            other => Err(MlError::InvalidArgument(format!(
                "unsupported modality kind {other:?} (expected one of: cog, zarr, stac, mosaic)"
            ))),
        }
    }
}

impl<'de> Deserialize<'de> for ModalityKind {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        ModalityKind::from_str(&raw).map_err(serde::de::Error::custom)
    }
}

/// Multi-modal dataset recipe driving `cogzilla-ml chip`, `pipe`, and `stats`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetRecipe {
    /// Optional recipe schema version (currently only `1` is supported).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<u32>,
    /// Named raster/covariate modalities evaluated onto every manifest `GeoBox`.
    #[serde(default)]
    pub modalities: Vec<ModalitySpec>,
    /// Optional vector label source burned on-the-fly via `cogzilla_zonal::burn_zones_to_grid`.
    #[serde(default)]
    pub labels: Option<LabelSpec>,
}

/// A single input raster/derived modality.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModalitySpec {
    /// Logical modality name (e.g. `"image"`, `"dem"`, `"sar"`, `"era5"`).
    pub name: String,
    /// Source kind: `"cog"`, `"zarr"`, `"stac"`, or `"mosaic"` (defaults to `"cog"`).
    #[serde(default)]
    pub kind: ModalityKind,
    /// Primary URI (COG path/URL, Zarr store, STAC item, or GeoParquet catalog).
    pub uri: String,
    /// Optional 1-based band indices (empty => all bands).
    #[serde(default)]
    pub bands: Vec<u16>,
    /// Optional asset names for STAC/mosaic modalities.
    #[serde(default)]
    pub assets: Vec<String>,
    /// Optional Zarr variable name.
    #[serde(default)]
    pub variable: Option<String>,
    /// Optional band-math / focal expression (`cogzilla_kernel::ExprProgram`).
    #[serde(default)]
    pub expression: Option<String>,
    /// Optional SAR speckle filter (`"lee"`, `"refined_lee"`, `"frost"`, `"gamma_map"`).
    #[serde(default)]
    pub sar_filter: Option<String>,
    /// Resampling mode (any canonical [`ResampleMode`] name such as `"nearest"`, `"bilinear"`,
    /// `"cubic"`, `"cubic_spline"`, `"lanczos"`, `"average"`, `"mode"`, `"gauss"`, `"rms"`,
    /// `"min"`, `"max"`, `"med"`, `"q1"`, `"q3"`, `"sum"`, or backwards-compatible aliases
    /// `"near"`, `"linear"`, `"cubicspline"`, `"avg"`, `"median"`).
    #[serde(default = "default_resample")]
    pub resample: String,
    /// Optional nodata override.
    #[serde(default)]
    pub nodata: Option<f64>,
    /// Apply scale/offset unscaling when reading.
    #[serde(default)]
    pub unscale: bool,
}

fn default_resample() -> String {
    ResampleMode::Bilinear.as_str().to_string()
}

/// Vector supervision label specification burned onto each patch `GeoBox`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LabelSpec {
    /// Path or URI to GeoParquet, FlatGeobuf, or GeoJSON vector labels.
    pub uri: String,
    /// Burn mode: `"constant"`, `"class_id"`, `"instance_id"`, `"fractional"`.
    #[serde(default = "default_burn_mode")]
    pub mode: String,
    /// Feature attribute holding class ID or name (for `"class_id"` / `"fractional"`).
    #[serde(default)]
    pub attribute: Option<String>,
    /// Optional string class-name -> integer ID mapping.
    #[serde(default)]
    pub class_map: Option<HashMap<String, i32>>,
    /// Number of classes for `"fractional"` mode.
    #[serde(default = "default_num_classes")]
    pub num_classes: usize,
    /// Background class ID (default `0`).
    #[serde(default)]
    pub background: i32,
    /// Foreground constant fill value for `"constant"` mode (default `1`).
    #[serde(default = "default_fill_value")]
    pub fill_value: i32,
    /// Whether to burn all touched pixels (default `false`).
    #[serde(default)]
    pub all_touched: bool,
}

fn default_burn_mode() -> String {
    "constant".to_string()
}

fn default_num_classes() -> usize {
    1
}

fn default_fill_value() -> i32 {
    1
}

/// Validate semantic invariants of a parsed [`DatasetRecipe`].
pub fn validate_recipe(recipe: &DatasetRecipe) -> Result<(), MlError> {
    if let Some(v) = recipe.version
        && v != SUPPORTED_RECIPE_VERSION
    {
        return Err(MlError::InvalidArgument(format!(
            "unsupported recipe version {v} (supported: {SUPPORTED_RECIPE_VERSION})"
        )));
    }
    for m in &recipe.modalities {
        parse_resample_mode(&m.resample)?;
        if m.kind == ModalityKind::Stac
            && m.sar_filter
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
        {
            return Err(MlError::InvalidArgument(format!(
                "modality '{}': sar_filter is not supported on STAC modalities (use cog or mosaic instead)",
                m.name
            )));
        }
    }
    Ok(())
}

/// Parse a resampling mode string into [`ResampleMode`] using the canonical
/// [`ResampleMode::from_str`] parser.
///
/// Accepts all canonical [`ResampleMode`] names (`nearest`, `bilinear`, `cubic`,
/// `cubic_spline`, `lanczos`, `average`, `mode`, `gauss`, `rms`, `min`, `max`,
/// `med`, `q1`, `q3`, `sum`) and backwards-compatible aliases (`near`, `linear`,
/// `cubicspline`, `avg`, `median`), case-insensitively with surrounding whitespace
/// trimmed.
pub fn parse_resample_mode(s: &str) -> Result<ResampleMode, MlError> {
    ResampleMode::from_str(s).map_err(|e| MlError::InvalidArgument(e.to_string()))
}

/// Load a [`DatasetRecipe`] from a `.json` or `.toml` file.
pub fn load_recipe(path: &Path) -> Result<DatasetRecipe, MlError> {
    let raw = std::fs::read_to_string(path)?;
    let trimmed = raw.trim_start();
    let recipe = if trimmed.starts_with('{') {
        serde_json::from_str(trimmed).map_err(MlError::Json)?
    } else {
        parse_simple_toml_recipe(&raw)?
    };
    validate_recipe(&recipe)?;
    Ok(recipe)
}

const ROOT_KEYS: &[&str] = &["version"];
const MODALITY_KEYS: &[&str] = &[
    "name",
    "kind",
    "uri",
    "bands",
    "assets",
    "variable",
    "expression",
    "sar_filter",
    "resample",
    "nodata",
    "unscale",
];
const LABEL_KEYS: &[&str] = &[
    "uri",
    "mode",
    "attribute",
    "class_map",
    "num_classes",
    "background",
    "fill_value",
    "all_touched",
];

/// Lightweight, zero-dependency parser for declarative `dataset.toml` recipes supporting
/// optional `version = 1`, `[[modalities]]` array-of-tables, and `[labels]` table with
/// string, int, float, bool, and inline array/table values.
///
/// Rejects unknown sections, unknown keys, unsupported versions, unknown modality kinds,
/// and unknown resample modes with line numbers.
pub fn parse_simple_toml_recipe(src: &str) -> Result<DatasetRecipe, MlError> {
    enum Section {
        Root,
        Modality(serde_json::Map<String, serde_json::Value>),
        Labels(serde_json::Map<String, serde_json::Value>),
    }

    let mut root_version: Option<serde_json::Value> = None;
    let mut modalities = Vec::new();
    let mut labels: Option<serde_json::Map<String, serde_json::Value>> = None;
    let mut current = Section::Root;

    let flush = |sec: Section,
                 mods: &mut Vec<serde_json::Value>,
                 lbl: &mut Option<serde_json::Map<String, serde_json::Value>>| {
        match sec {
            Section::Root => {}
            Section::Modality(m) => mods.push(serde_json::Value::Object(m)),
            Section::Labels(m) => *lbl = Some(m),
        }
    };

    for (idx, raw_line) in src.lines().enumerate() {
        let lineno = idx + 1;
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line == "[[modalities]]" {
            flush(current, &mut modalities, &mut labels);
            current = Section::Modality(serde_json::Map::new());
            continue;
        }
        if line == "[labels]" {
            flush(current, &mut modalities, &mut labels);
            current = Section::Labels(serde_json::Map::new());
            continue;
        }
        if line.starts_with('[') {
            return Err(MlError::InvalidArgument(format!(
                "unknown recipe section {line:?} at line {lineno} (expected [[modalities]] or [labels])"
            )));
        }
        let Some((k_raw, v_raw)) = line.split_once('=') else {
            return Err(MlError::InvalidArgument(format!(
                "invalid TOML recipe syntax at line {lineno}: {line:?}"
            )));
        };
        let key = k_raw.trim();
        let val = parse_toml_value(v_raw.trim(), lineno)?;
        match &mut current {
            Section::Root => {
                if !ROOT_KEYS.contains(&key) {
                    return Err(MlError::InvalidArgument(format!(
                        "unknown root key {key:?} at line {lineno}"
                    )));
                }
                if key == "version" {
                    let Some(v) = val.as_u64() else {
                        return Err(MlError::InvalidArgument(format!(
                            "invalid recipe version at line {lineno}: expected positive integer"
                        )));
                    };
                    if v != u64::from(SUPPORTED_RECIPE_VERSION) {
                        return Err(MlError::InvalidArgument(format!(
                            "unsupported recipe version {v} at line {lineno} (supported: {SUPPORTED_RECIPE_VERSION})"
                        )));
                    }
                    root_version = Some(val);
                }
            }
            Section::Modality(m) => {
                if !MODALITY_KEYS.contains(&key) {
                    return Err(MlError::InvalidArgument(format!(
                        "unknown key {key:?} in [[modalities]] at line {lineno}"
                    )));
                }
                if key == "kind" {
                    let Some(s) = val.as_str() else {
                        return Err(MlError::InvalidArgument(format!(
                            "invalid modality kind at line {lineno}: expected string"
                        )));
                    };
                    if let Err(e) = ModalityKind::from_str(s) {
                        return Err(MlError::InvalidArgument(format!(
                            "{e} at line {lineno}"
                        )));
                    }
                }
                if key == "resample" {
                    let Some(s) = val.as_str() else {
                        return Err(MlError::InvalidArgument(format!(
                            "invalid resample mode at line {lineno}: expected string"
                        )));
                    };
                    if let Err(e) = parse_resample_mode(s) {
                        return Err(MlError::InvalidArgument(format!(
                            "{e} at line {lineno}"
                        )));
                    }
                }
                m.insert(key.to_string(), val);
            }
            Section::Labels(m) => {
                if !LABEL_KEYS.contains(&key) {
                    return Err(MlError::InvalidArgument(format!(
                        "unknown key {key:?} in [labels] at line {lineno}"
                    )));
                }
                m.insert(key.to_string(), val);
            }
        }
    }
    flush(current, &mut modalities, &mut labels);

    let mut root = serde_json::Map::new();
    if let Some(v) = root_version {
        root.insert("version".into(), v);
    }
    root.insert("modalities".into(), serde_json::Value::Array(modalities));
    if let Some(l) = labels {
        root.insert("labels".into(), serde_json::Value::Object(l));
    }
    let recipe: DatasetRecipe =
        serde_json::from_value(serde_json::Value::Object(root)).map_err(MlError::Json)?;
    validate_recipe(&recipe)?;
    Ok(recipe)
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_str = false;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
        } else if ch == '#' {
            return &line[..i];
        }
    }
    line
}

fn parse_toml_value(s: &str, lineno: usize) -> Result<serde_json::Value, MlError> {
    if s.starts_with('"') || s.starts_with('[') || s.starts_with('{') || s == "true" || s == "false" {
        return serde_json::from_str(s).map_err(|e| {
            MlError::InvalidArgument(format!("invalid TOML value at line {lineno}: {e}"))
        });
    }
    if let Ok(i) = s.parse::<i64>() {
        return Ok(serde_json::Value::from(i));
    }
    if let Ok(f) = s.parse::<f64>() {
        return Ok(serde_json::Value::from(f));
    }
    Err(MlError::InvalidArgument(format!(
        "unsupported TOML value at line {lineno}: {s:?}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_valid_version_and_all_modality_kinds() {
        let toml = r#"
            version = 1

            [[modalities]]
            name = "rgb"
            kind = "cog"
            uri = "mem://rgb.tif"

            [[modalities]]
            name = "era5"
            kind = "zarr"
            uri = "mem://era5.zarr"
            variable = "t2m"

            [[modalities]]
            name = "s2"
            kind = "stac"
            uri = "mem://item.json"
            assets = ["B04", "B08"]

            [[modalities]]
            name = "composite"
            kind = "mosaic"
            uri = "mem://catalog.json"

            [[modalities]]
            name = "default_kind"
            uri = "mem://default.tif"
        "#;
        let rec = parse_simple_toml_recipe(toml).unwrap();
        assert_eq!(rec.version, Some(1));
        assert_eq!(rec.modalities.len(), 5);
        assert_eq!(rec.modalities[0].kind, ModalityKind::Cog);
        assert_eq!(rec.modalities[1].kind, ModalityKind::Zarr);
        assert_eq!(rec.modalities[2].kind, ModalityKind::Stac);
        assert_eq!(rec.modalities[3].kind, ModalityKind::Mosaic);
        assert_eq!(rec.modalities[4].kind, ModalityKind::Cog);
    }

    #[test]
    fn rejects_unknown_root_key_with_line_number() {
        let toml = "version = 1\nunknown_root = \"oops\"\n\n[[modalities]]\nname = \"rgb\"\nuri = \"mem://rgb.tif\"\n";
        let err = parse_simple_toml_recipe(toml).unwrap_err().to_string();
        assert!(err.contains("unknown_root"), "error should mention key: {err}");
        assert!(err.contains("line 2"), "error should mention line number: {err}");
    }

    #[test]
    fn rejects_unknown_section_with_line_number() {
        let toml = "[output]\nformat = \"tar\"\n";
        let err = parse_simple_toml_recipe(toml).unwrap_err().to_string();
        assert!(err.contains("[output]"), "error should mention section: {err}");
        assert!(err.contains("line 1"), "error should mention line number: {err}");
    }

    #[test]
    fn rejects_unknown_modality_key_typo_with_line_number() {
        let toml = "[[modalities]]\nname = \"rgb\"\nuri = \"mem://rgb.tif\"\nband = [1]\n";
        let err = parse_simple_toml_recipe(toml).unwrap_err().to_string();
        assert!(err.contains("band"), "error should mention typo key: {err}");
        assert!(err.contains("line 4"), "error should mention line number: {err}");
    }

    #[test]
    fn rejects_unknown_label_key_with_line_number() {
        let toml = "[labels]\nuri = \"mem://l.parquet\"\nburn_mode = \"constant\"\n";
        let err = parse_simple_toml_recipe(toml).unwrap_err().to_string();
        assert!(err.contains("burn_mode"), "error should mention key: {err}");
        assert!(err.contains("line 3"), "error should mention line number: {err}");
    }

    #[test]
    fn rejects_unsupported_version() {
        let toml = "version = 99\n\n[[modalities]]\nname = \"rgb\"\nuri = \"mem://rgb.tif\"\n";
        let err = parse_simple_toml_recipe(toml).unwrap_err().to_string();
        assert!(err.contains("99"), "error should mention unsupported version: {err}");
        assert!(err.contains("line 1"), "error should mention line number: {err}");

        // Also rejected when loaded via JSON.
        let tmp = std::env::temp_dir().join(format!(
            "cogzilla_ml_bad_ver_{}.json",
            std::process::id()
        ));
        std::fs::write(&tmp, r#"{"version": 99, "modalities": []}"#).unwrap();
        let json_err = load_recipe(&tmp).unwrap_err().to_string();
        let _ = std::fs::remove_file(&tmp);
        assert!(json_err.contains("99"), "JSON error should mention version: {json_err}");
    }

    #[test]
    fn rejects_unknown_modality_kind() {
        let toml = "[[modalities]]\nname = \"rgb\"\nkind = \"coog\"\nuri = \"mem://rgb.tif\"\n";
        let err = parse_simple_toml_recipe(toml).unwrap_err().to_string();
        assert!(err.contains("coog"), "error should mention bad kind: {err}");
        assert!(err.contains("line 3"), "error should mention line number: {err}");

        // Also rejected when loaded via JSON.
        let json = r#"{"modalities": [{"name": "rgb", "kind": "coog", "uri": "mem://rgb.tif"}]}"#;
        let json_err = serde_json::from_str::<DatasetRecipe>(json).unwrap_err().to_string();
        assert!(json_err.contains("coog"), "JSON error should mention bad kind: {json_err}");
    }

    #[test]
    fn rejects_unknown_keys_in_json_recipe() {
        let json = r#"{"modalities": [{"name": "rgb", "uri": "mem://rgb.tif", "band": [1]}]}"#;
        let err = serde_json::from_str::<DatasetRecipe>(json).unwrap_err().to_string();
        assert!(err.contains("band"), "JSON error should mention unknown key: {err}");
    }

    #[test]
    fn parse_resample_mode_covers_all_canonical_names() {
        let canonical = [
            ("nearest", ResampleMode::Nearest),
            ("bilinear", ResampleMode::Bilinear),
            ("cubic", ResampleMode::Cubic),
            ("cubic_spline", ResampleMode::CubicSpline),
            ("lanczos", ResampleMode::Lanczos),
            ("average", ResampleMode::Average),
            ("mode", ResampleMode::Mode),
            ("gauss", ResampleMode::Gauss),
            ("rms", ResampleMode::Rms),
            ("min", ResampleMode::Min),
            ("max", ResampleMode::Max),
            ("med", ResampleMode::Med),
            ("q1", ResampleMode::Q1),
            ("q3", ResampleMode::Q3),
            ("sum", ResampleMode::Sum),
        ];
        for (name, expected) in canonical {
            assert_eq!(expected.as_str(), name);
            assert_eq!(parse_resample_mode(name).unwrap(), expected, "name={name}");
        }
    }

    #[test]
    fn parse_resample_mode_covers_backwards_compatible_aliases_and_case_insensitivity() {
        let cases = [
            ("near", ResampleMode::Nearest),
            ("NEAR", ResampleMode::Nearest),
            ("  Nearest  ", ResampleMode::Nearest),
            ("linear", ResampleMode::Bilinear),
            (" linear ", ResampleMode::Bilinear),
            ("BiLinear", ResampleMode::Bilinear),
            ("CUBIC", ResampleMode::Cubic),
            ("cubicspline", ResampleMode::CubicSpline),
            ("CubicSpline", ResampleMode::CubicSpline),
            ("  CUBIC_SPLINE ", ResampleMode::CubicSpline),
            ("LaNcZoS", ResampleMode::Lanczos),
            ("avg", ResampleMode::Average),
            (" AVG ", ResampleMode::Average),
            ("Average", ResampleMode::Average),
            ("MODE", ResampleMode::Mode),
            ("GAUSS", ResampleMode::Gauss),
            ("  RMS  ", ResampleMode::Rms),
            ("MIN", ResampleMode::Min),
            ("MAX", ResampleMode::Max),
            ("median", ResampleMode::Med),
            ("Median", ResampleMode::Med),
            ("Q1", ResampleMode::Q1),
            ("q3", ResampleMode::Q3),
            ("  SuM ", ResampleMode::Sum),
        ];
        for (input, expected) in cases {
            assert_eq!(parse_resample_mode(input).unwrap(), expected, "input={input}");
        }
    }

    #[test]
    fn parse_resample_mode_rejects_invalid_names_with_descriptive_error() {
        for invalid in ["bicubic_typo", "", "   ", "q2", "average2"] {
            let err = parse_resample_mode(invalid).unwrap_err();
            assert!(
                matches!(err, MlError::InvalidArgument(_)),
                "expected InvalidArgument for {invalid:?}, got {err:?}"
            );
            let msg = err.to_string();
            assert!(
                msg.contains(invalid),
                "error for {invalid:?} should echo input: {msg}"
            );
            assert!(
                msg.contains("nearest") && msg.contains("rms") && msg.contains("q1") && msg.contains("sum"),
                "error for {invalid:?} should list canonical modes: {msg}"
            );
        }
    }

    #[test]
    fn recipe_validation_accepts_canonical_resample_and_rejects_unknown() {
        let toml_ok = r#"
            [[modalities]]
            name = "dem"
            uri = "mem://dem.tif"
            resample = "rms"

            [[modalities]]
            name = "precip"
            uri = "mem://precip.tif"
            resample = "sum"

            [[modalities]]
            name = "q1_band"
            uri = "mem://q1.tif"
            resample = "q1"
        "#;
        let rec = parse_simple_toml_recipe(toml_ok).unwrap();
        assert_eq!(rec.modalities[0].resample, "rms");
        assert_eq!(rec.modalities[1].resample, "sum");
        assert_eq!(rec.modalities[2].resample, "q1");

        let toml_bad = "[[modalities]]\nname = \"rgb\"\nuri = \"mem://rgb.tif\"\nresample = \"bicubic_typo\"\n";
        let err = parse_simple_toml_recipe(toml_bad).unwrap_err().to_string();
        assert!(err.contains("bicubic_typo"), "error should mention bad resample: {err}");
        assert!(err.contains("line 4"), "error should mention line number: {err}");

        let json_bad = r#"{"modalities": [{"name": "rgb", "uri": "mem://rgb.tif", "resample": "bicubic_typo"}]}"#;
        let rec_bad: DatasetRecipe = serde_json::from_str(json_bad).unwrap();
        let json_err = validate_recipe(&rec_bad).unwrap_err().to_string();
        assert!(json_err.contains("bicubic_typo"), "validate_recipe error should mention bad resample: {json_err}");
    }

    #[test]
    fn modality_kind_display_and_from_str_roundtrip() {
        for kind in [
            ModalityKind::Cog,
            ModalityKind::Zarr,
            ModalityKind::Stac,
            ModalityKind::Mosaic,
        ] {
            let s = kind.to_string();
            assert_eq!(s, kind.as_str());
            assert_eq!(ModalityKind::from_str(&s.to_ascii_uppercase()).unwrap(), kind);
            assert_eq!(ModalityKind::from_str(&format!("  {s}  ")).unwrap(), kind);
        }
        assert!(ModalityKind::from_str("netcdf").is_err());
    }

    #[test]
    fn parse_simple_toml_recipe_handles_comments_quotes_and_labels_and_file_load() {
        let toml = r#"
            # Leading comment
            version = 1 # inline comment

            [[modalities]]
            name = "rgb"
            uri = "s3://bucket/path#not_a_comment.tif" # trailing comment
            bands = [1, 2, 3]
            resample = "cubic"
            nodata = -9999.5
            unscale = true

            [labels]
            uri = "mem://labels.geojson"
            mode = "class_id"
            attribute = "landcover"
            class_map = {"forest": 1, "water": 2}
            num_classes = 3
            background = -1
            fill_value = 7
            all_touched = true
        "#;
        let rec = parse_simple_toml_recipe(toml).unwrap();
        assert_eq!(rec.version, Some(1));
        assert_eq!(rec.modalities.len(), 1);
        let m = &rec.modalities[0];
        assert_eq!(m.uri, "s3://bucket/path#not_a_comment.tif");
        assert_eq!(m.bands, vec![1, 2, 3]);
        assert_eq!(m.resample, "cubic");
        assert_eq!(m.nodata, Some(-9999.5));
        assert!(m.unscale);

        let lbl = rec.labels.as_ref().expect("labels parsed");
        assert_eq!(lbl.mode, "class_id");
        assert_eq!(lbl.attribute.as_deref(), Some("landcover"));
        assert_eq!(lbl.class_map.as_ref().unwrap().get("water"), Some(&2));
        assert_eq!(lbl.num_classes, 3);
        assert_eq!(lbl.background, -1);
        assert_eq!(lbl.fill_value, 7);
        assert!(lbl.all_touched);

        // Round-trip through load_recipe on both .toml and .json files.
        let pid = std::process::id();
        let toml_path = std::env::temp_dir().join(format!("cogzilla_ml_rec_test_{pid}.toml"));
        let json_path = std::env::temp_dir().join(format!("cogzilla_ml_rec_test_{pid}.json"));
        std::fs::write(&toml_path, toml).unwrap();
        std::fs::write(&json_path, serde_json::to_string_pretty(&rec).unwrap()).unwrap();
        let loaded_toml = load_recipe(&toml_path).unwrap();
        let loaded_json = load_recipe(&json_path).unwrap();
        let _ = std::fs::remove_file(&toml_path);
        let _ = std::fs::remove_file(&json_path);
        assert_eq!(loaded_toml.modalities[0].uri, loaded_json.modalities[0].uri);
        assert_eq!(
            loaded_toml.labels.as_ref().unwrap().background,
            loaded_json.labels.as_ref().unwrap().background
        );
    }

    #[test]
    fn parse_simple_toml_recipe_rejects_malformed_syntax_and_values() {
        // Missing '='
        let err = parse_simple_toml_recipe("[[modalities]]\njust_a_token\n")
            .unwrap_err()
            .to_string();
        assert!(err.contains("line 2"), "got: {err}");

        // Non-integer version
        let err = parse_simple_toml_recipe("version = \"1\"\n")
            .unwrap_err()
            .to_string();
        assert!(err.contains("line 1"), "got: {err}");

        // Non-string modality kind
        let err = parse_simple_toml_recipe("[[modalities]]\nname = \"a\"\nkind = 123\nuri = \"x\"\n")
            .unwrap_err()
            .to_string();
        assert!(err.contains("line 3"), "got: {err}");

        // Bare unquoted string value
        let err = parse_simple_toml_recipe("[[modalities]]\nname = bare_word\n")
            .unwrap_err()
            .to_string();
        assert!(err.contains("line 2"), "got: {err}");
    }

    #[test]
    fn validate_recipe_rejects_stac_sar_filter() {
        let toml = r#"
version = 1
[[modalities]]
name = "s1"
kind = "stac"
uri = "https://example.com/item.json"
assets = ["vv"]
sar_filter = "lee"
"#;
        let err = parse_simple_toml_recipe(toml).unwrap_err();
        assert!(
            matches!(err, MlError::InvalidArgument(ref msg) if msg.contains("sar_filter")),
            "expected InvalidArgument mentioning sar_filter, got {err:?}"
        );
    }
}
