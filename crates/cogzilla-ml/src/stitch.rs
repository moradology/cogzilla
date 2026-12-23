//! `cogzilla-ml stitch` — halo-blended inference mosaic & vectorizer.
//!
//! Supports:
//! - Strictly-positive raised-cosine Hann blending (`--blend hann`) with nodata-aware `num/den`
//!   normalization (zero border vignetting, zero NaN dilution)
//! - Exact discrete class selection (`--blend center-crop`, $L_\infty$ distance to patch center)
//! - Bounded-RAM tile-strip streaming into compressed tiled COG (`cogzilla_tiff::geotiff`)
//! - Discrete polygonization (`ContourGrid::polygonize`) & isobands (`ContourGrid::isobands`) to GeoParquet v1.1
//!   (`.parquet`), GeoJSONSeq (`.geojsonl`), or GeoJSON (`.geojson`).

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;
use std::path::{Path, PathBuf};

use crate::geoparquet_writer::{
    Column, ColumnData, GeoParquetSpec, Values, WriterOptions, write_geoparquet,
};
use cogzilla_tiff::geotiff::{
    BigTiffMode, GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec,
    GeoTiffWriteOptions, try_write_geotiff_tiled_with_options,
};
use cogzilla_tiler::vector_grid::polygon_rings;
use cogzilla_tiler::wkb::{encode_wkb_multipolygon, encode_wkb_polygon};
use cogzilla_tiler::{ContourGrid, CrsModel};
use serde_json::{Value, json};

use crate::MlError;
use crate::manifest::write_atomic;
use crate::tensor::{SafeTensorDtype, decode_safetensors, parse_tar_entries};

/// Blending strategy for overlapping inference patches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlendMode {
    /// Strictly-positive raised-cosine Hann window `0.5*(1 - cos(2π*(i+0.5)/N))` with
    /// nodata-aware `num/den` normalization (for probabilities / regression).
    #[default]
    Hann,
    /// Select the valid pixel from the patch whose center is closest under $L_\infty$ distance
    /// (preserves exact discrete integer class IDs without fractional artifacts).
    CenterCrop,
}

/// Output format for `cogzilla-ml stitch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StitchOutputFormat {
    #[default]
    Cog,
    GeoParquet,
    GeoJsonSeq,
    GeoJson,
}

/// Configuration for `cogzilla-ml stitch`.
#[derive(Debug, Clone)]
pub struct StitchConfig {
    pub blend: BlendMode,
    pub format: StitchOutputFormat,
    pub tile_size: u32,
    /// COG fill token. Integer center-crop requires an unused decimal i64.
    pub nodata: Option<String>,
    /// Optional isoband increment (when set on vector output, uses `ContourGrid::isobands` instead of
    /// discrete `ContourGrid::polygonize`).
    pub isoband_increment: Option<f32>,
    /// Optional discrete class ID to exclude during polygonization (e.g. `Some(0)` background).
    pub ignore_class: Option<i64>,
    pub out: PathBuf,
}

impl Default for StitchConfig {
    fn default() -> Self {
        Self {
            blend: BlendMode::Hann,
            format: StitchOutputFormat::Cog,
            tile_size: 256,
            nodata: None,
            isoband_increment: None,
            ignore_class: None,
            out: PathBuf::from("stitched.tif"),
        }
    }
}

/// Maximum allowed subpixel origin residual (in pixels) between stitch patches.
/// Matches `cogzilla_raster::DEFAULT_SUBPIXEL_TOLERANCE`.
const GRID_SUBPIXEL_TOLERANCE: f64 = 1e-6;

/// Largest integer magnitude (`2^53`) representable without rounding in `f64`
/// (used by `ContourGrid::polygonize`).
const MAX_EXACT_F64_INT: i64 = 1i64 << 53;

/// In-memory prediction patch with georeferencing metadata.
#[derive(Debug, Clone)]
pub struct StitchPatch {
    pub patch_id: String,
    pub epsg: u16,
    pub affine: [f64; 6],
    pub width: u32,
    pub height: u32,
    pub channels: usize,
    /// Planar `(C, H, W)` `f32` values.
    pub data: Vec<f32>,
    /// Optional planar `(C, H, W)` exact `i64` values preserved when decoded from integer
    /// SafeTensors dtypes so `center-crop` exports avoid `f32` rounding of large
    /// discrete class IDs.
    pub exact_i64: Option<Vec<i64>>,
    /// Optional `(H, W)` validity mask (`0` = nodata, non-zero = valid).
    pub valid_mask: Option<Vec<u8>>,
}

/// Summary returned by [`stitch_patches`].
#[derive(Debug, Clone)]
pub struct StitchSummary {
    pub width: u32,
    pub height: u32,
    pub channels: usize,
    pub epsg: u16,
    pub bbox: [f64; 4],
    pub patches_stitched: usize,
    pub features_emitted: usize,
}

/// Strictly-positive 1D raised-cosine Hann weight:
/// `1.0` when `n == 1`, else `0.5 * (1 - cos(2π * (i + 0.5) / n))`.
#[inline]
pub fn hann_weight_1d(i: usize, n: usize) -> f64 {
    if n <= 1 {
        1.0
    } else {
        0.5 * (1.0 - (TAU * ((i as f64) + 0.5) / (n as f64)).cos())
    }
}

/// Load prediction patches from a directory of `.safetensors` (+ `.json`), a single `.tar`
/// archive, or a directory of WebDataset `.tar` shards.
///
/// When `modality_filter` is `Some(name)` (e.g. `"image"` or `"pred"`), only entries matching
/// `*.<name>.safetensors` are loaded (useful for multi-modal WebDataset archives).
///
/// # Patch ID resolution
///
/// Patch IDs may contain periods, so a file stem (the name without `.safetensors`) is never
/// split blindly. Directory and TAR inputs resolve every stem against the `<patch_id>.json`
/// sidecars found next to it, in this order:
///
/// 1. `<stem>.json` exists: the file is the unsuffixed tensor of patch `<stem>`
///    (`field.2025.safetensors` pairs with `field.2025.json`, never with `field.json`).
///    It is an error if another sidecar also lists the rest of the stem as one of its
///    `modalities` (or as its label `mask`), because the file then has two owners.
/// 2. Otherwise, a sidecar `<patch_id>.json` whose `modalities` list (or `has_label`, for
///    `mask`) names the rest of the stem owns the file. Two such sidecars are an error.
/// 3. Otherwise the stem is split at its last period into `<patch_id>.<modality>`, and
///    `<patch_id>.json` is used unless its `modalities` list excludes that modality.
/// 4. Otherwise the file has no sidecar: georeferencing comes from the SafeTensors
///    `__metadata__`, and with a `modality_filter` the patch ID is the stem without the
///    trailing `.<filter>`, without one it is the whole stem.
///
/// A sidecar without a `modalities` list cannot tell the modality `2025` of patch `field`
/// apart from an unsuffixed patch `field.2025` that lost its sidecar; rule 3 then reads
/// `field.2025.safetensors` as the former.
///
/// The filter is applied after resolution: `Some(name)` keeps files whose resolved modality
/// is `name` (in a directory, the unsuffixed primary tensor counts as the modality its sidecar
/// lists first), `None` keeps everything, and label `mask` files are always skipped. Without
/// a filter, inputs holding more than one modality are rejected rather than blended together.
///
/// A single `.safetensors` file resolves its sidecar like a directory entry does, so
/// `a.pred.safetensors` pairs with `a.pred.json` or, failing that, `a.json`.
pub fn load_stitch_patches(
    input: &Path,
    tensor_name: Option<&str>,
    modality_filter: Option<&str>,
) -> Result<Vec<StitchPatch>, MlError> {
    let mut patches = Vec::new();
    if input.is_file() {
        let raw = std::fs::read(input)?;
        if input
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("tar"))
        {
            load_patches_from_tar_bytes(&raw, tensor_name, modality_filter, &mut patches)?;
        } else if input
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        {
            let stem = input
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("patch");
            let dir = input.parent().unwrap_or(Path::new(""));
            let (pid, _, sidecar) = resolve_patch_stem(stem, false, |id| {
                load_optional_sidecar(&dir.join(format!("{id}.json")))
            })?;
            patches.push(decode_patch_safetensors(
                pid,
                &raw,
                sidecar.as_ref(),
                tensor_name,
            )?);
        } else {
            return Err(MlError::InvalidArgument(format!(
                "unsupported stitch input file {}",
                input.display()
            )));
        }
        return Ok(patches);
    }

    let mut entries: Vec<PathBuf> = std::fs::read_dir(input)?
        .filter_map(|e| e.ok().map(|de| de.path()))
        .collect();
    entries.sort();

    let mut modalities = BTreeSet::new();
    let mut primaries = BTreeSet::new();
    for path in entries {
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        if ext.eq_ignore_ascii_case("tar") {
            let raw = std::fs::read(&path)?;
            load_tar_shard(
                &raw,
                tensor_name,
                modality_filter,
                &mut patches,
                &mut modalities,
            )?;
        } else if ext.eq_ignore_ascii_case("safetensors") {
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("patch");
            let Some((patch_id, modality, sidecar, is_primary)) =
                select_patch_stem(stem, modality_filter, false, |id| {
                    load_optional_sidecar(&input.join(format!("{id}.json")))
                })?
            else {
                continue;
            };
            if is_primary && let Some(ref name) = modality {
                primaries.insert(name.clone());
            }
            modalities.insert(modality);
            let raw = std::fs::read(&path)?;
            patches.push(decode_patch_safetensors(
                patch_id,
                &raw,
                sidecar.as_ref(),
                tensor_name,
            )?);
        }
    }

    reject_mixed_modalities(&modalities, &primaries)?;
    Ok(patches)
}

/// Without `--modality`, every kept tensor must belong to one modality: blending `s1` and
/// `s2` patches into one mosaic is never what the caller meant. Unsuffixed tensors whose
/// modality no sidecar names (`None`) count as the primary when every named modality is one
/// some directory sidecar declares as its primary (`primaries`).
fn reject_mixed_modalities(
    found: &BTreeSet<Option<String>>,
    primaries: &BTreeSet<String>,
) -> Result<(), MlError> {
    let named = || found.iter().filter_map(|m| m.as_deref());
    let unnamed_is_primary = named().next().is_some() && named().all(|m| primaries.contains(m));
    let kept_count = found
        .iter()
        .filter(|m| m.is_some() || !unnamed_is_primary)
        .count();
    if kept_count > 1 {
        let names: Vec<&str> = found
            .iter()
            .map(|m| m.as_deref().unwrap_or(UNSUFFIXED_MODALITY))
            .collect();
        return Err(MlError::InvalidArgument(format!(
            "stitch input holds several modalities ({}); pass --modality <name> to pick one",
            names.join(", ")
        )));
    }
    Ok(())
}

/// Name a stitch error uses for tensors that carry no modality suffix (in a `chip`
/// directory, the primary modality).
const UNSUFFIXED_MODALITY: &str = "<unsuffixed>";

/// Name of the primary modality (`modalities[0]`) a `chip` sidecar lists, if any.
fn sidecar_primary(sidecar: &Value) -> Option<&str> {
    sidecar.get("modalities")?.get(0)?.get("name")?.as_str()
}

/// Modality suffix of label tensors, which are never prediction patches.
const LABEL_MODALITY: &str = "mask";

/// Whether `sidecar` lists `modality` as a suffixed tensor of its patch: `None` when the
/// sidecar carries no `modalities` list to consult (except `has_label: true` for `"mask"`).
///
/// In directory outputs (`primary_is_suffixed = false`), the primary modality (`modalities[0]`)
/// is written unsuffixed (`<id>.safetensors`), so only secondary modalities (`modalities[1..]`)
/// and `"mask"` claim `<id>.<modality>.safetensors`. In TAR outputs (`primary_is_suffixed = true`),
/// every modality is written suffixed.
fn sidecar_declares(sidecar: &Value, modality: &str, primary_is_suffixed: bool) -> Option<bool> {
    if modality == LABEL_MODALITY && sidecar.get("has_label").and_then(Value::as_bool) == Some(true)
    {
        return Some(true);
    }
    let listed = sidecar.get("modalities")?.as_array()?;
    let start = if primary_is_suffixed { 0 } else { 1 };
    Some(
        listed
            .get(start..)
            .unwrap_or_default()
            .iter()
            .any(|m| m.get("name").and_then(Value::as_str) == Some(modality)),
    )
}

/// Resolve a `.safetensors` stem to `(patch_id, modality, sidecar)` by the rules on
/// [`load_stitch_patches`]. `sidecar_for(id)` returns the parsed `<id>.json`, if any, or an
/// error if a matching candidate sidecar exists but is malformed JSON.
/// A stem no sidecar accounts for comes back whole, with no modality and no sidecar.
fn resolve_patch_stem<V: Borrow<Value>>(
    stem: &str,
    primary_is_suffixed: bool,
    sidecar_for: impl Fn(&str) -> Result<Option<V>, MlError>,
) -> Result<(&str, Option<&str>, Option<V>), MlError> {
    let ambiguous = |a: &str, b: &str| {
        MlError::InvalidArgument(format!(
            "ambiguous patch file {stem}.safetensors: both {a}.json and {b}.json claim it"
        ))
    };
    let base_start = stem.rfind('/').map_or(0, |i| i + 1);
    let mut declared: Option<(&str, &str, V)> = None;
    let mut last_split: Option<(&str, &str, V)> = None;
    for (rel_dot, _) in stem[base_start..].match_indices('.') {
        let dot = base_start + rel_dot;
        let (id, modality) = (&stem[..dot], &stem[dot + 1..]);
        if id[base_start..].is_empty() || modality.is_empty() {
            continue;
        }
        let Some(sidecar) = sidecar_for(id)? else {
            continue;
        };
        match sidecar_declares(sidecar.borrow(), modality, primary_is_suffixed) {
            Some(true) => {
                if let Some((other, _, _)) = declared {
                    return Err(ambiguous(other, id));
                }
                declared = Some((id, modality, sidecar));
            }
            None if !modality.contains('.') => last_split = Some((id, modality, sidecar)),
            _ => {}
        }
    }
    if let Some(exact) = sidecar_for(stem)? {
        if let Some((other, _, _)) = declared {
            return Err(ambiguous(stem, other));
        }
        return Ok((stem, None, Some(exact)));
    }
    Ok(match declared.or(last_split) {
        Some((id, modality, sidecar)) => (id, Some(modality), Some(sidecar)),
        None => (stem, None, None),
    })
}

/// A kept stem: `(patch_id, modality, sidecar, modality_is_sidecar_primary)`.
type SelectedStem<'a, V> = (&'a str, Option<String>, Option<V>, bool);

/// Resolve `stem` and apply the modality filter: `Some((patch_id, modality, sidecar, ..))` when
/// the file should be loaded as a prediction patch, `None` when it is filtered out. The
/// modality is the name used to detect mixed inputs: the suffix, or for an unsuffixed
/// directory tensor the primary modality its sidecar declares.
fn select_patch_stem<'a, V: Borrow<Value>>(
    stem: &'a str,
    modality_filter: Option<&str>,
    primary_is_suffixed: bool,
    sidecar_for: impl Fn(&str) -> Result<Option<V>, MlError>,
) -> Result<Option<SelectedStem<'a, V>>, MlError> {
    let wanted = |modality: &str| {
        modality != LABEL_MODALITY && modality_filter.is_none_or(|mf| mf == modality)
    };
    let (patch_id, modality, sidecar) = resolve_patch_stem(stem, primary_is_suffixed, sidecar_for)?;
    let base_start = stem.rfind('/').map_or(0, |i| i + 1);
    // In a directory, the unsuffixed tensor of a `chip` patch is its primary modality.
    let primary = sidecar
        .as_ref()
        .filter(|_| modality.is_none() && !primary_is_suffixed)
        .and_then(|sc| sidecar_primary(sc.borrow()));
    let selected = match (modality, &sidecar, modality_filter) {
        (Some(modality), _, _) => wanted(modality).then_some(patch_id),
        // An unsuffixed tensor is no named modality, unless it is a directory primary.
        (None, Some(_), mf) => mf.is_none_or(|mf| primary == Some(mf)).then_some(patch_id),
        // No sidecar knows this file: the filter, if any, names the basename suffix to strip.
        (None, None, Some(mf)) if !mf.is_empty() && !mf.contains('/') => stem
            .strip_suffix(mf)
            .and_then(|s| s.strip_suffix('.'))
            .filter(|id| id.len() > base_start && wanted(mf)),
        (None, None, Some(_)) => None,
        (None, None, None) => stem[base_start..]
            .rsplit_once('.')
            .is_none_or(|(_, last)| wanted(last))
            .then_some(stem),
    };
    let is_primary = modality.is_none() && primary.is_some();
    let name = modality.or(primary).map(str::to_owned);
    Ok(selected.map(|id| (id, name, sidecar, is_primary)))
}

fn load_optional_sidecar(path: &Path) -> Result<Option<Value>, MlError> {
    let raw = match std::fs::read(path) {
        Ok(raw) => raw,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(MlError::Io(e)),
    };
    let val = serde_json::from_slice(&raw).map_err(|e| {
        MlError::InvalidArgument(format!("malformed sidecar JSON {}: {e}", path.display()))
    })?;
    Ok(Some(val))
}

fn load_patches_from_tar_bytes(
    raw: &[u8],
    tensor_name: Option<&str>,
    modality_filter: Option<&str>,
    out: &mut Vec<StitchPatch>,
) -> Result<(), MlError> {
    let mut modalities = BTreeSet::new();
    load_tar_shard(raw, tensor_name, modality_filter, out, &mut modalities)?;
    reject_mixed_modalities(&modalities, &BTreeSet::new())
}

/// Load one TAR shard, recording the modality of every kept tensor in `modalities`.
fn load_tar_shard(
    raw: &[u8],
    tensor_name: Option<&str>,
    modality_filter: Option<&str>,
    out: &mut Vec<StitchPatch>,
    modalities: &mut BTreeSet<Option<String>>,
) -> Result<(), MlError> {
    let entries = parse_tar_entries(raw)?;
    let mut jsons: BTreeMap<String, Result<Value, String>> = BTreeMap::new();
    let mut tensors: Vec<(String, Vec<u8>)> = Vec::new();

    for (name, data) in entries {
        if let Some(stem) = name.strip_suffix(".json") {
            let parsed = serde_json::from_slice::<Value>(&data).map_err(|e| e.to_string());
            jsons.insert(stem.to_string(), parsed);
        } else if let Some(stem) = name.strip_suffix(".safetensors") {
            tensors.push((stem.to_string(), data));
        }
    }

    for (stem, data) in tensors {
        let Some((patch_id, modality, sidecar, _)) =
            select_patch_stem(&stem, modality_filter, true, |id| match jsons.get(id) {
                None => Ok(None),
                Some(Ok(v)) => Ok(Some(v)),
                Some(Err(e)) => Err(MlError::InvalidArgument(format!(
                    "malformed sidecar JSON {id}.json: {e}"
                ))),
            })?
        else {
            continue;
        };
        modalities.insert(modality);
        out.push(decode_patch_safetensors(
            patch_id,
            &data,
            sidecar,
            tensor_name,
        )?);
    }
    Ok(())
}

fn is_auxiliary_mask_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(lower.as_str(), "valid_mask" | "mask" | "nodata_mask")
        || lower.ends_with("_mask")
        || lower.ends_with(".mask")
}

fn affine_from_bbox(
    bbox: [f64; 4],
    width: u32,
    height: u32,
    patch_id: &str,
) -> Result<[f64; 6], MlError> {
    let [xmin, ymin, xmax, ymax] = bbox;
    if width == 0
        || height == 0
        || !bbox.iter().all(|v| v.is_finite())
        || xmax <= xmin
        || ymax <= ymin
    {
        return Err(MlError::InvalidArgument(format!(
            "invalid bbox {bbox:?} for patch {patch_id} ({width}x{height})"
        )));
    }
    Ok([
        (xmax - xmin) / f64::from(width),
        0.0,
        xmin,
        0.0,
        -(ymax - ymin) / f64::from(height),
        ymax,
    ])
}

fn decode_patch_safetensors(
    patch_id: &str,
    raw: &[u8],
    sidecar: Option<&Value>,
    tensor_name: Option<&str>,
) -> Result<StitchPatch, MlError> {
    let dec = decode_safetensors(raw)?;
    let (dtype, shape, bytes) = if let Some(tn) = tensor_name {
        dec.tensors.get(tn).ok_or_else(|| {
            MlError::InvalidArgument(format!("tensor {tn:?} not found in {patch_id}"))
        })?
    } else if let Some(entry) = dec
        .tensors
        .get("data")
        .or_else(|| dec.tensors.get("pred"))
        .or_else(|| dec.tensors.get("label"))
    {
        entry
    } else {
        let mut candidates = dec
            .tensors
            .iter()
            .filter(|(name, _)| !is_auxiliary_mask_tensor(name));
        let Some((_, first)) = candidates.next() else {
            return Err(MlError::InvalidArgument(format!(
                "SafeTensors {patch_id} contains no prediction tensor"
            )));
        };
        if candidates.next().is_some() {
            let names: Vec<&str> = dec
                .tensors
                .keys()
                .filter(|name| !is_auxiliary_mask_tensor(name))
                .map(String::as_str)
                .collect();
            return Err(MlError::InvalidArgument(format!(
                "SafeTensors {patch_id} contains multiple prediction tensor candidates {names:?}; specify tensor_name"
            )));
        }
        first
    };

    let (channels, h, w) = match shape.as_slice() {
        [c, h, w] => (*c, *h, *w),
        [h, w] => (1usize, *h, *w),
        other => {
            return Err(MlError::InvalidArgument(format!(
                "unsupported tensor shape {other:?} in {patch_id} (expected [C,H,W] or [H,W])"
            )));
        }
    };
    let height = u32::try_from(h).map_err(|_| {
        MlError::InvalidArgument(format!("patch {patch_id} height {h} exceeds u32::MAX"))
    })?;
    let width = u32::try_from(w).map_err(|_| {
        MlError::InvalidArgument(format!("patch {patch_id} width {w} exceeds u32::MAX"))
    })?;

    let data = decode_bytes_to_f32(*dtype, bytes)?;
    let exact_i64 = decode_bytes_to_i64(*dtype, bytes, patch_id)?;
    let valid_mask = if let Some((mdtype, mshape, mb)) = dec.tensors.get("valid_mask") {
        if !matches!(mdtype, SafeTensorDtype::U8 | SafeTensorDtype::Bool) {
            return Err(MlError::InvalidArgument(format!(
                "patch {patch_id} valid_mask has unsupported dtype {mdtype:?} (expected U8 or Bool)"
            )));
        }
        let expected_hw = [height as usize, width as usize];
        let expected_1hw = [1usize, height as usize, width as usize];
        if mshape.as_slice() != expected_hw && mshape.as_slice() != expected_1hw {
            return Err(MlError::InvalidArgument(format!(
                "patch {patch_id} valid_mask shape {mshape:?} does not match [{height}, {width}]"
            )));
        }
        Some(mb.to_vec())
    } else {
        None
    };

    // Extract EPSG and affine from sidecar JSON or SafeTensors __metadata__.
    let epsg = sidecar
        .and_then(|v| v.get("epsg").and_then(Value::as_u64))
        .map(|v| {
            u16::try_from(v).ok().filter(|&e| e > 0).ok_or_else(|| {
                MlError::InvalidArgument(format!("invalid EPSG {v} for patch {patch_id}"))
            })
        })
        .transpose()?
        .or_else(|| {
            dec.metadata.get("crs").and_then(|s| {
                s.strip_prefix("EPSG:")
                    .or_else(|| s.strip_prefix("epsg:"))
                    .unwrap_or(s)
                    .parse::<u16>()
                    .ok()
                    .filter(|&e| e > 0)
            })
        })
        .ok_or_else(|| {
            MlError::InvalidArgument(format!("missing CRS/EPSG metadata for patch {patch_id}"))
        })?;

    let affine: [f64; 6] = if let Some(arr) = sidecar.and_then(|v| v.get("affine")) {
        serde_json::from_value(arr.clone())?
    } else if let Some(s) = dec.metadata.get("affine") {
        serde_json::from_str(s)?
    } else if let Some(arr) = sidecar.and_then(|v| v.get("bbox")) {
        let bbox: [f64; 4] = serde_json::from_value(arr.clone())?;
        affine_from_bbox(bbox, width, height, patch_id)?
    } else if let Some(s) = dec.metadata.get("bbox") {
        let bbox: [f64; 4] = serde_json::from_str(s)?;
        affine_from_bbox(bbox, width, height, patch_id)?
    } else {
        return Err(MlError::InvalidArgument(format!(
            "missing affine metadata for patch {patch_id}"
        )));
    };

    let patch = StitchPatch {
        patch_id: patch_id.to_string(),
        epsg,
        affine,
        width,
        height,
        channels,
        data,
        exact_i64,
        valid_mask,
    };
    validate_stitch_patch(&patch)?;
    Ok(patch)
}

fn validate_tensor_bytes(dtype: SafeTensorDtype, bytes: &[u8]) -> Result<(), MlError> {
    let w = dtype.byte_width();
    if w == 0 || !bytes.len().is_multiple_of(w) {
        return Err(MlError::InvalidArgument(format!(
            "tensor byte length {} is not a multiple of element width {w} for {dtype:?}",
            bytes.len()
        )));
    }
    Ok(())
}

#[inline]
fn decode_chunks<const N: usize, T>(bytes: &[u8], f: impl Fn([u8; N]) -> T) -> Vec<T> {
    bytes.as_chunks::<N>().0.iter().copied().map(f).collect()
}

fn decode_bytes_to_f32(dtype: SafeTensorDtype, bytes: &[u8]) -> Result<Vec<f32>, MlError> {
    validate_tensor_bytes(dtype, bytes)?;
    Ok(match dtype {
        SafeTensorDtype::F32 => decode_chunks(bytes, f32::from_le_bytes),
        SafeTensorDtype::F64 => decode_chunks(bytes, |c| f64::from_le_bytes(c) as f32),
        SafeTensorDtype::U8 | SafeTensorDtype::Bool => {
            bytes.iter().map(|&b| f32::from(b)).collect()
        }
        SafeTensorDtype::I8 => bytes.iter().map(|&b| f32::from(b as i8)).collect(),
        SafeTensorDtype::U16 => decode_chunks(bytes, |c| f32::from(u16::from_le_bytes(c))),
        SafeTensorDtype::I16 => decode_chunks(bytes, |c| f32::from(i16::from_le_bytes(c))),
        SafeTensorDtype::U32 => decode_chunks(bytes, |c| u32::from_le_bytes(c) as f32),
        SafeTensorDtype::I32 => decode_chunks(bytes, |c| i32::from_le_bytes(c) as f32),
        SafeTensorDtype::U64 => decode_chunks(bytes, |c| u64::from_le_bytes(c) as f32),
        SafeTensorDtype::I64 => decode_chunks(bytes, |c| i64::from_le_bytes(c) as f32),
        SafeTensorDtype::F16 => {
            return Err(MlError::InvalidArgument(
                "F16 stitch decoding is not yet supported".into(),
            ));
        }
    })
}

fn decode_bytes_to_i64(
    dtype: SafeTensorDtype,
    bytes: &[u8],
    patch_id: &str,
) -> Result<Option<Vec<i64>>, MlError> {
    validate_tensor_bytes(dtype, bytes)?;
    Ok(Some(match dtype {
        SafeTensorDtype::F32 | SafeTensorDtype::F64 | SafeTensorDtype::F16 => return Ok(None),
        SafeTensorDtype::U8 | SafeTensorDtype::Bool => {
            bytes.iter().map(|&b| i64::from(b)).collect()
        }
        SafeTensorDtype::I8 => bytes.iter().map(|&b| i64::from(b as i8)).collect(),
        SafeTensorDtype::U16 => decode_chunks(bytes, |c| i64::from(u16::from_le_bytes(c))),
        SafeTensorDtype::I16 => decode_chunks(bytes, |c| i64::from(i16::from_le_bytes(c))),
        SafeTensorDtype::U32 => decode_chunks(bytes, |c| i64::from(u32::from_le_bytes(c))),
        SafeTensorDtype::I32 => decode_chunks(bytes, |c| i64::from(i32::from_le_bytes(c))),
        SafeTensorDtype::I64 => decode_chunks(bytes, i64::from_le_bytes),
        SafeTensorDtype::U64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| {
                let raw = u64::from_le_bytes(c);
                i64::try_from(raw).map_err(|_| {
                    MlError::InvalidArgument(format!(
                        "patch {patch_id:?} contains U64 value {raw} exceeding i64::MAX"
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?,
    }))
}

struct MosaicLayout {
    epsg: u16,
    channels: usize,
    samples: usize,
    res_x: f64,
    res_y: f64,
    origin_x: f64,
    origin_y: f64,
    width: u32,
    height: u32,
    bbox: [f64; 4],
    /// `(off_x, off_y)` in mosaic pixels for each patch.
    offsets: Vec<(usize, usize)>,
}

const DEFAULT_MAX_WORKING_BYTES: u64 = 16 << 30;

impl MosaicLayout {
    // Widen before multiplying so even a usize-sized sample count can be priced.
    fn grid_bytes(&self, blend: BlendMode) -> u128 {
        let samples = self.samples as u128;
        match blend {
            BlendMode::Hann => samples * 20,
            BlendMode::CenterCrop => {
                let pixels = u128::from(self.width) * u128::from(self.height);
                pixels * 32
            }
        }
    }

    fn check_budget(&self, bytes: u128, max_working_bytes: u64) -> Result<(), MlError> {
        let limit = max_working_bytes.min(isize::MAX as u64);
        if bytes > u128::from(limit) {
            return Err(MlError::InvalidArgument(format!(
                "stitched mosaic ({}x{}x{}) needs an estimated {bytes} working bytes, exceeding the memory budget of {limit} bytes (--max-memory-mb)",
                self.width, self.height, self.channels
            )));
        }
        Ok(())
    }
}

fn validate_stitch_patch(p: &StitchPatch) -> Result<(), MlError> {
    if p.epsg == 0 {
        return Err(MlError::InvalidArgument(format!(
            "patch {:?} has invalid EPSG:0",
            p.patch_id
        )));
    }
    if p.width == 0 || p.height == 0 || p.channels == 0 {
        return Err(MlError::InvalidArgument(format!(
            "patch {:?} has zero dimension ({}x{}x{})",
            p.patch_id, p.channels, p.height, p.width
        )));
    }
    if !p.affine.iter().all(|v| v.is_finite()) {
        return Err(MlError::InvalidArgument(format!(
            "patch {:?} has non-finite affine transform",
            p.patch_id
        )));
    }
    if p.affine[1].abs() > 1e-9 || p.affine[3].abs() > 1e-9 {
        return Err(MlError::InvalidArgument(format!(
            "patch {:?} has rotated/sheared affine (b={}, d={}); stitching requires north-up axis-aligned patches",
            p.patch_id, p.affine[1], p.affine[3]
        )));
    }
    if p.affine[0] <= 0.0 || p.affine[4] >= 0.0 {
        return Err(MlError::InvalidArgument(format!(
            "patch {:?} is not north-up/east-right (a={}, e={}); stitching requires positive x scale and negative y scale",
            p.patch_id, p.affine[0], p.affine[4]
        )));
    }
    let pw = p.width as usize;
    let ph = p.height as usize;
    let pixels = pw.checked_mul(ph).ok_or_else(|| {
        MlError::InvalidArgument(format!(
            "patch {:?} pixel count overflows usize ({}x{})",
            p.patch_id, p.width, p.height
        ))
    })?;
    let expected_data = p.channels.checked_mul(pixels).ok_or_else(|| {
        MlError::InvalidArgument(format!(
            "patch {:?} data element count overflows usize ({}x{}x{})",
            p.patch_id, p.channels, p.height, p.width
        ))
    })?;
    if p.data.len() != expected_data {
        return Err(MlError::InvalidArgument(format!(
            "patch {:?} data length {} does not match channels*height*width ({}*{}*{} = {expected_data})",
            p.patch_id,
            p.data.len(),
            p.channels,
            p.height,
            p.width
        )));
    }
    if let Some(ref ints) = p.exact_i64
        && ints.len() != expected_data
    {
        return Err(MlError::InvalidArgument(format!(
            "patch {:?} exact_i64 length {} does not match channels*height*width ({}*{}*{} = {expected_data})",
            p.patch_id,
            ints.len(),
            p.channels,
            p.height,
            p.width
        )));
    }
    if let Some(ref mask) = p.valid_mask
        && mask.len() != pixels
    {
        return Err(MlError::InvalidArgument(format!(
            "patch {:?} valid_mask length {} does not match height*width ({}*{} = {pixels})",
            p.patch_id,
            mask.len(),
            p.height,
            p.width
        )));
    }
    Ok(())
}

fn compute_mosaic_layout(patches: &[StitchPatch]) -> Result<MosaicLayout, MlError> {
    if patches.is_empty() {
        return Err(MlError::InvalidArgument(
            "cannot stitch zero prediction patches".into(),
        ));
    }
    validate_stitch_patch(&patches[0])?;
    let epsg = patches[0].epsg;
    let channels = patches[0].channels;
    let res_x = patches[0].affine[0];
    let res_y = -patches[0].affine[4];
    let ref_x = patches[0].affine[2];
    let ref_y = patches[0].affine[5];

    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for p in patches {
        validate_stitch_patch(p)?;
        if p.epsg != epsg {
            return Err(MlError::InvalidArgument(format!(
                "mixed CRS in stitch inputs: EPSG:{} vs EPSG:{epsg}",
                p.epsg
            )));
        }
        if p.channels != channels {
            return Err(MlError::InvalidArgument(format!(
                "mixed channel count in stitch inputs: {} vs {channels}",
                p.channels
            )));
        }
        let dx_px = (p.affine[2] - ref_x) / res_x;
        let dy_px = (ref_y - p.affine[5]) / res_y;
        let dx = dx_px - dx_px.round();
        let dy = dy_px - dy_px.round();
        let far_x = dx + f64::from(p.width) * ((p.affine[0] - res_x) / res_x);
        let far_y = dy + f64::from(p.height) * ((-p.affine[4] - res_y) / res_y);
        let skew_x = f64::from(p.height) * p.affine[1] / res_x;
        let skew_y = -f64::from(p.width) * p.affine[3] / res_y;
        if [
            dx,
            dy,
            far_x,
            far_y,
            dx + skew_x,
            dy + skew_y,
            far_x + skew_x,
            far_y + skew_y,
        ]
        .iter()
        .any(|v| !v.is_finite() || v.abs() > GRID_SUBPIXEL_TOLERANCE)
        {
            return Err(MlError::InvalidArgument(format!(
                "patch {:?} has subpixel grid offset relative to {:?}: near ({dx}, {dy}), far ({far_x}, {far_y}) reference pixels",
                p.patch_id, patches[0].patch_id
            )));
        }
        let x0 = p.affine[2];
        let y1 = p.affine[5];
        let x1 = x0 + f64::from(p.width) * res_x;
        let y0 = y1 - f64::from(p.height) * res_y;
        min_x = min_x.min(x0);
        min_y = min_y.min(y0);
        max_x = max_x.max(x1);
        max_y = max_y.max(y1);
    }

    let width_f = ((max_x - min_x) / res_x).round().max(1.0);
    let height_f = ((max_y - min_y) / res_y).round().max(1.0);
    if !width_f.is_finite()
        || !height_f.is_finite()
        || width_f > f64::from(u32::MAX)
        || height_f > f64::from(u32::MAX)
    {
        return Err(MlError::InvalidArgument(format!(
            "stitched mosaic dimensions ({width_f}x{height_f}) exceed u32 bounds"
        )));
    }
    let width = width_f as u32;
    let height = height_f as u32;
    let samples = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or_else(|| {
            MlError::InvalidArgument(format!(
                "stitched mosaic sample count overflows usize ({width}x{height}x{channels})"
            ))
        })?;
    let mut offsets = Vec::with_capacity(patches.len());
    for p in patches {
        let ox_f = ((p.affine[2] - min_x) / res_x).round().max(0.0);
        let oy_f = ((max_y - p.affine[5]) / res_y).round().max(0.0);
        if !ox_f.is_finite()
            || !oy_f.is_finite()
            || ox_f > f64::from(width)
            || oy_f > f64::from(height)
        {
            return Err(MlError::InvalidArgument(format!(
                "patch {:?} offset ({ox_f}, {oy_f}) out of mosaic bounds ({width}x{height})",
                p.patch_id
            )));
        }
        offsets.push((ox_f as usize, oy_f as usize));
    }

    Ok(MosaicLayout {
        epsg,
        channels,
        samples,
        res_x,
        res_y,
        origin_x: min_x,
        origin_y: max_y,
        width,
        height,
        bbox: [min_x, min_y, min_x + f64::from(width) * res_x, max_y],
        offsets,
    })
}

/// Visit every unmasked pixel of `patch` that lands in rows `[row_start .. row_start + strip_h)`
/// of the mosaic, calling `row_state` once per patch row and `on_pixel` with
/// `(state, px, dst_pix, src_pix)`.
#[inline(always)]
fn visit_patch_strip<R>(
    patch: &StitchPatch,
    (ox, oy): (usize, usize),
    out_w: usize,
    row_start: usize,
    strip_h: usize,
    mut row_state: impl FnMut(usize) -> R,
    mut on_pixel: impl FnMut(&R, usize, usize, usize),
) {
    let pw = patch.width as usize;
    let ph = patch.height as usize;
    let row_end = row_start + strip_h;
    let py_start = row_start.saturating_sub(oy);
    let py_end = row_end.saturating_sub(oy).min(ph);
    if py_start >= py_end || oy >= row_end || oy + ph <= row_start {
        return;
    }
    let px_end = pw.min(out_w.saturating_sub(ox));
    for py in py_start..py_end {
        let state = row_state(py);
        let sy = (oy + py) - row_start;
        let mask_row = patch
            .valid_mask
            .as_deref()
            .map(|m| &m[py * pw..(py + 1) * pw]);
        for px in 0..px_end {
            if let Some(mr) = mask_row
                && mr[px] == 0
            {
                continue;
            }
            on_pixel(&state, px, sy * out_w + ox + px, py * pw + px);
        }
    }
}

/// Blend a horizontal strip `[row_start .. row_start + strip_h)` of the output mosaic with
/// bounded RAM (`channels * strip_h * out_w`).
///
/// `hann_wx` caches the Hann column weights of the last patch width seen; callers that blend
/// many strips pass the same buffer so the weights are computed once per width, not per strip.
fn blend_strip(
    patches: &[StitchPatch],
    layout: &MosaicLayout,
    row_start: usize,
    strip_h: usize,
    blend: BlendMode,
    nodata_fill: f32,
    hann_wx: &mut Vec<f64>,
) -> Vec<f32> {
    let out_w = layout.width as usize;
    let channels = layout.channels;
    let strip_pixels = strip_h * out_w;

    if blend == BlendMode::CenterCrop {
        return center_crop_strip(
            patches,
            layout,
            row_start..row_start + strip_h,
            channels,
            nodata_fill,
            |patch, i| patch.data[i].is_finite().then_some(patch.data[i]),
        );
    }
    let mut out = vec![nodata_fill; channels * strip_pixels];
    let mut num = vec![0.0f64; channels * strip_pixels];
    let mut den = vec![0.0f64; channels * strip_pixels];

    for (p_idx, patch) in patches.iter().enumerate() {
        let (pw, ph) = (patch.width as usize, patch.height as usize);
        let oy = layout.offsets[p_idx].1;
        if oy >= row_start + strip_h || oy + ph <= row_start {
            continue;
        }
        if hann_wx.len() != pw {
            hann_wx.clear();
            hann_wx.extend((0..pw).map(|x| hann_weight_1d(x, pw)));
        }
        let wx = &hann_wx[..];
        let patch_pixels = pw * ph;
        visit_patch_strip(
            patch,
            layout.offsets[p_idx],
            out_w,
            row_start,
            strip_h,
            |py| hann_weight_1d(py, ph),
            |&wy, px, dst_pix, src_pix| {
                let w = wy * wx[px];
                for c in 0..channels {
                    let val = patch.data[c * patch_pixels + src_pix];
                    if val.is_finite() {
                        let idx = c * strip_pixels + dst_pix;
                        num[idx] += w * f64::from(val);
                        den[idx] += w;
                    }
                }
            },
        );
    }

    for i in 0..out.len() {
        if den[i] > 0.0 {
            out[i] = (num[i] / den[i]) as f32;
        }
    }
    out
}

/// Select per-band values directly from their native planes. Equal distances keep
/// the first valid patch, just like the floating-point blend.
fn center_crop_strip<'a, T: Copy>(
    patches: &'a [StitchPatch],
    layout: &MosaicLayout,
    rows: std::ops::Range<usize>,
    channels: usize,
    fill: T,
    value: impl Fn(&'a StitchPatch, usize) -> Option<T>,
) -> Vec<T> {
    let width = layout.width as usize;
    let pixels = width * rows.len();
    let mut out = vec![fill; channels * pixels];
    let mut best = vec![f64::INFINITY; out.len()];
    for (patch, &offset) in patches.iter().zip(&layout.offsets) {
        let patch_pixels = patch.width as usize * patch.height as usize;
        let cx = 0.5 * (f64::from(patch.width) - 1.0);
        let cy = 0.5 * (f64::from(patch.height) - 1.0);
        visit_patch_strip(
            patch,
            offset,
            width,
            rows.start,
            rows.len(),
            |y| (y as f64 - cy).abs(),
            |&dy, x, dst, src| {
                let dist = dy.max((x as f64 - cx).abs());
                for c in 0..channels {
                    let idx = c * pixels + dst;
                    if dist < best[idx]
                        && let Some(v) = value(patch, c * patch_pixels + src)
                    {
                        best[idx] = dist;
                        out[idx] = v;
                    }
                }
            },
        );
    }
    out
}

/// Center-crop band 0 directly into `f64` for discrete vector polygonization, preserving exact
/// integer class IDs from `exact_i64` without passing through lossy `f32`.
fn blend_center_crop_band0_f64(
    patches: &[StitchPatch],
    layout: &MosaicLayout,
) -> Result<Vec<f64>, MlError> {
    let selected = center_crop_strip(
        patches,
        layout,
        0..layout.height as usize,
        1,
        Ok(f64::NAN),
        |patch, i| {
            if let Some(ids) = &patch.exact_i64 {
                let id = ids[i];
                Some(if (-MAX_EXACT_F64_INT..=MAX_EXACT_F64_INT).contains(&id) {
                    Ok(id as f64)
                } else {
                    Err((patch.patch_id.as_str(), id))
                })
            } else {
                let v = patch.data[i];
                v.is_finite().then_some(Ok(f64::from(v)))
            }
        },
    );
    selected.into_iter().collect::<Result<_, _>>().map_err(|(patch_id, id)| {
        MlError::InvalidArgument(format!(
            "patch {patch_id:?} class ID {id} exceeds the exact integer range of f64 for polygonization"
        ))
    })
}

/// Flat `(C, H, W)` stitched `f32` grid with spatial metadata: `(data, width, height, channels, epsg, bbox)`.
pub type StitchedF32Grid = (Vec<f32>, u32, u32, usize, u16, [f64; 4]);

/// Stitch `patches` in memory into a flat `(C, H, W)` `f32` buffer (useful for unit tests and
/// vectorization).
pub fn stitch_to_f32_grid(
    patches: &[StitchPatch],
    blend: BlendMode,
    nodata_fill: f32,
) -> Result<StitchedF32Grid, MlError> {
    let layout = compute_mosaic_layout(patches)?;
    // Unlike band-zero vectorization, center-crop here retains all f32 bands
    // and their f64 distances.
    let bytes = layout.grid_bytes(blend).max(layout.samples as u128 * 12);
    layout.check_budget(bytes, DEFAULT_MAX_WORKING_BYTES)?;
    let data = blend_strip(
        patches,
        &layout,
        0,
        layout.height as usize,
        blend,
        nodata_fill,
        &mut Vec::new(),
    );
    Ok((
        data,
        layout.width,
        layout.height,
        layout.channels,
        layout.epsg,
        layout.bbox,
    ))
}

/// Choose an exact signed output type. Reserve an unused fill when none is supplied.
fn integer_cog_type(
    patches: &[StitchPatch],
    nodata: Option<&str>,
) -> Result<(GeoTiffSample, i64), MlError> {
    let explicit = nodata
        .map(|token| {
            token.parse::<i64>().map_err(|_| {
                MlError::InvalidArgument(format!(
                    "integer COG requires integer nodata in i64 range, got {token:?}"
                ))
            })
        })
        .transpose()?;
    let mut min = i64::MAX;
    let mut max = i64::MIN;
    for patch in patches {
        let Some(ids) = &patch.exact_i64 else {
            continue;
        };
        for (i, &id) in ids.iter().enumerate() {
            if explicit == Some(id)
                && patch
                    .valid_mask
                    .as_ref()
                    .is_none_or(|mask| mask[i % mask.len()] != 0)
            {
                return Err(MlError::InvalidArgument(format!(
                    "nodata {id} collides with a valid prediction in patch {:?}",
                    patch.patch_id
                )));
            }
            min = min.min(id);
            max = max.max(id);
        }
    }
    let fits_i32 = i32::try_from(min).is_ok() && i32::try_from(max).is_ok();
    let fill = match explicit {
        Some(v) => v,
        None if fits_i32 && min > i64::from(i32::MIN) => i64::from(i32::MIN),
        None if fits_i32 && max < i64::from(i32::MAX) => i64::from(i32::MAX),
        None if min > i64::MIN => i64::MIN,
        None if max < i64::MAX => i64::MAX,
        None => {
            return Err(MlError::InvalidArgument(
                "supply integer nodata for full-range I64 predictions".into(),
            ));
        }
    };
    let sample = if fits_i32 && i32::try_from(fill).is_ok() {
        GeoTiffSample::I32
    } else {
        GeoTiffSample::I64
    };
    Ok((sample, fill))
}

/// Stitch `patches` and write output as a bounded-RAM tiled COG or vectorized GeoParquet /
/// GeoJSONSeq / GeoJSON file.
pub fn stitch_patches(
    patches: &[StitchPatch],
    cfg: &StitchConfig,
) -> Result<StitchSummary, MlError> {
    stitch_patches_with_budget(patches, cfg, DEFAULT_MAX_WORKING_BYTES)
}

/// Stitch with an explicit byte limit for the estimated mosaic working set.
pub fn stitch_patches_with_budget(
    patches: &[StitchPatch],
    cfg: &StitchConfig,
    max_working_bytes: u64,
) -> Result<StitchSummary, MlError> {
    let layout = compute_mosaic_layout(patches)?;

    let integer_center_crop =
        cfg.blend == BlendMode::CenterCrop && patches.iter().all(|p| p.exact_i64.is_some());
    if cfg.blend == BlendMode::CenterCrop && !integer_center_crop {
        // Round-trip through i128 because casting back to i64 saturates at i64::MAX.
        for patch in patches {
            if let Some(ids) = &patch.exact_i64
                && let Some(&id) = ids
                    .iter()
                    .find(|&&id| (id as f32) as i128 != i128::from(id))
            {
                return Err(MlError::InvalidArgument(format!(
                    "mixed center-crop inputs would lose precision for integer {id} in patch {:?}",
                    patch.patch_id
                )));
            }
        }
    }

    let features_emitted = match cfg.format {
        StitchOutputFormat::Cog => {
            let ts = cfg.tile_size.max(16);
            let integer = integer_center_crop
                .then(|| integer_cog_type(patches, cfg.nodata.as_deref()))
                .transpose()?;
            let (sample, nodata_str, pad, nodata_fill) = if let Some((sample, fill)) = integer {
                (
                    sample,
                    fill.to_string(),
                    fill.to_le_bytes().to_vec(),
                    f32::NAN,
                )
            } else {
                let nodata = cfg
                    .nodata
                    .as_deref()
                    .map(str::parse::<f32>)
                    .transpose()
                    .map_err(|_| MlError::InvalidArgument("invalid float COG nodata".into()))?;
                let fill = nodata.unwrap_or(f32::NAN);
                (
                    GeoTiffSample::F32,
                    nodata.map_or_else(|| "nan".into(), |v| v.to_string()),
                    fill.to_le_bytes().to_vec(),
                    fill,
                )
            };
            let strip = layout.channels as u128
                * u128::from(layout.width)
                * u128::from(ts.min(layout.height))
                * 24;
            let output = layout.samples as u128 * sample.byte_width() as u128 * 4 / 3;
            // With overviews the callback writer retains the base and all reduced
            // levels alongside the encoded output. Count rounded dimensions exactly.
            let mut buffered = 0u128;
            let (mut w, mut h) = (layout.width, layout.height);
            if w > ts || h > ts {
                let bytes_per_pixel = layout.channels as u128 * sample.byte_width() as u128;
                loop {
                    buffered += u128::from(w) * u128::from(h) * bytes_per_pixel;
                    if w <= ts && h <= ts {
                        break;
                    }
                    w = w.div_ceil(2);
                    h = h.div_ceil(2);
                }
            }
            // The planar writer reuses one full padded tile across bands and
            // a compression buffer. Widen before squaring even for u32::MAX.
            let tile = u128::from(ts).pow(2) * sample.byte_width() as u128;
            layout.check_budget(strip + output + buffered + 2 * tile, max_working_bytes)?;
            let extra_samples = vec![0u16; layout.channels.saturating_sub(1)];
            let bands = u16::try_from(layout.channels).map_err(|_| {
                MlError::InvalidArgument(format!(
                    "channel count {} exceeds GeoTIFF u16 band limit",
                    layout.channels
                ))
            })?;
            let spec = GeoTiffSpec {
                width: layout.width,
                height: layout.height,
                bands,
                sample,
                sample_format_tag: true,
                layout: GeoTiffLayout::Planar,
                photometric: GeoTiffPhotometric::MinIsBlack,
                extra_samples: &extra_samples,
                nodata: Some(&nodata_str),
                bbox: layout.bbox,
                epsg: layout.epsg,
            };
            let opts = GeoTiffWriteOptions {
                compression: cogzilla_tiler::Compression::Deflate,
                predictor: None,
                tile_size: Some(ts),
                overviews: true,
                zstd_level: 3,
                bigtiff: BigTiffMode::Auto,
            };

            // The stitch cache holds one strip in addition to the writer’s buffered pyramid.
            let mut cached_ty: Option<u32> = None;
            let mut cached_strip: Vec<u8> = Vec::new();
            let mut cached_strip_h: usize = 0;
            let mut hann_wx: Vec<f64> = Vec::new();

            let cog_bytes =
                try_write_geotiff_tiled_with_options(&spec, opts, |tx, ty, band, dst| {
                    if cached_ty != Some(ty) {
                        let row_start = (ty * ts) as usize;
                        let strip_h =
                            (ts as usize).min((layout.height as usize).saturating_sub(row_start));
                        cached_strip = if let Some((_, fill)) = integer {
                            let ids = center_crop_strip(
                                patches,
                                &layout,
                                row_start..row_start + strip_h,
                                layout.channels,
                                fill,
                                |patch, i| patch.exact_i64.as_ref().map(|ids| ids[i]),
                            );
                            if sample == GeoTiffSample::I32 {
                                ids.into_iter()
                                    .flat_map(|v| (v as i32).to_le_bytes())
                                    .collect()
                            } else {
                                ids.into_iter().flat_map(i64::to_le_bytes).collect()
                            }
                        } else {
                            blend_strip(
                                patches,
                                &layout,
                                row_start,
                                strip_h,
                                cfg.blend,
                                nodata_fill,
                                &mut hann_wx,
                            )
                            .into_iter()
                            .flat_map(f32::to_le_bytes)
                            .collect()
                        };
                        cached_strip_h = strip_h;
                        cached_ty = Some(ty);
                    }
                    let strip_pixels = cached_strip_h * (layout.width as usize);
                    let col_start = (tx * ts) as usize;
                    let tile_w = ts as usize;
                    let valid_w = tile_w.min((layout.width as usize).saturating_sub(col_start));
                    let valid_h = cached_strip_h;
                    let band_base = (band as usize) * strip_pixels;

                    // Pre-fill padded tile area with nodata_fill
                    let size = sample.byte_width();
                    for chunk in dst.chunks_exact_mut(size) {
                        chunk.copy_from_slice(&pad[..size]);
                    }
                    for ly in 0..valid_h {
                        let src = (band_base + ly * layout.width as usize + col_start) * size;
                        let dst_row = ly * tile_w * size;
                        dst[dst_row..dst_row + valid_w * size]
                            .copy_from_slice(&cached_strip[src..src + valid_w * size]);
                    }
                })
                .map_err(|e| MlError::Raster(format!("failed to encode stitched COG: {e}")))?;

            write_atomic(&cfg.out, &cog_bytes)?;
            0
        }
        StitchOutputFormat::GeoParquet
        | StitchOutputFormat::GeoJsonSeq
        | StitchOutputFormat::GeoJson => {
            layout.check_budget(layout.grid_bytes(cfg.blend), max_working_bytes)?;
            let bbox = [
                layout.origin_x,
                layout.origin_y - f64::from(layout.height) * layout.res_y,
                layout.origin_x + f64::from(layout.width) * layout.res_x,
                layout.origin_y,
            ];
            let grid = if cfg.blend == BlendMode::CenterCrop && cfg.isoband_increment.is_none() {
                let values = blend_center_crop_band0_f64(patches, &layout)?;
                ContourGrid::from_pixel_classes_values(
                    bbox,
                    layout.width as usize,
                    layout.height as usize,
                    values,
                )
            } else {
                let mut blended = if cfg.blend == BlendMode::CenterCrop {
                    center_crop_strip(
                        patches,
                        &layout,
                        0..layout.height as usize,
                        1,
                        f32::NAN,
                        |patch, i| patch.data[i].is_finite().then_some(patch.data[i]),
                    )
                } else {
                    blend_strip(
                        patches,
                        &layout,
                        0,
                        layout.height as usize,
                        cfg.blend,
                        f32::NAN,
                        &mut Vec::new(),
                    )
                };
                let pixels = (layout.width as usize) * (layout.height as usize);
                blended.truncate(pixels);
                ContourGrid::from_pixel_classes_values(
                    bbox,
                    layout.width as usize,
                    layout.height as usize,
                    blended,
                )
            }
            .map_err(MlError::Raster)?;

            let src_crs = CrsModel::from_epsg(u32::from(layout.epsg))?;
            let features = extract_vector_features(&grid, &src_crs, cfg)?;
            write_vector_features(&cfg.out, cfg.format, &features)?;
            features.len()
        }
    };
    Ok(StitchSummary {
        width: layout.width,
        height: layout.height,
        channels: layout.channels,
        epsg: layout.epsg,
        bbox: layout.bbox,
        patches_stitched: patches.len(),
        features_emitted,
    })
}

struct VectorFeatureOut {
    class_id: i64,
    min_value: Option<f64>,
    max_value: Option<f64>,
    /// MultiPolygon rings in WGS84 `[lon, lat]`.
    polygons: Vec<Vec<Vec<[f64; 2]>>>,
    bbox: [f64; 4],
}

fn extract_vector_features(
    grid: &ContourGrid,
    src_crs: &CrsModel,
    cfg: &StitchConfig,
) -> Result<Vec<VectorFeatureOut>, MlError> {
    let mut out = Vec::new();
    if let Some(inc) = cfg.isoband_increment {
        if !inc.is_finite() || inc <= 0.0 {
            return Err(MlError::InvalidArgument(
                "isoband increment must be finite and positive".into(),
            ));
        }
        let Some((vmin, vmax)) = grid.finite_min_max() else {
            return Ok(out);
        };
        const MAX_LEVELS: usize = 256;
        let step = f64::from(inc);
        let first = (vmin / step).floor();
        let last = (vmax / step).floor();
        if !first.is_finite() || !last.is_finite() {
            return Err(MlError::InvalidArgument(
                "isoband increment is below grid value precision".into(),
            ));
        }
        let count = last - first + 2.0;
        if !count.is_finite() || count > MAX_LEVELS as f64 {
            return Err(MlError::InvalidArgument(format!(
                "isobands require {count} thresholds, limit is {MAX_LEVELS}"
            )));
        }
        let levels: Vec<_> = (0..count as usize)
            .map(|i| (first + i as f64) * step)
            .collect();
        if levels.iter().any(|v| !v.is_finite()) || levels.windows(2).any(|p| p[0] >= p[1]) {
            return Err(MlError::InvalidArgument(
                "isoband increment is below grid value precision".into(),
            ));
        }
        let bands = grid.isobands(&levels, 0).map_err(MlError::Raster)?;
        for (idx, band) in bands.into_iter().enumerate() {
            let rings: Vec<PolygonRings> = band.polygons.into_iter().map(polygon_rings).collect();
            let (polys_wgs, bb) = reproject_polygons(&rings, src_crs)?;
            if polys_wgs.is_empty() {
                continue;
            }
            out.push(VectorFeatureOut {
                class_id: idx as i64,
                min_value: Some(band.lower),
                max_value: Some(band.upper),
                polygons: polys_wgs,
                bbox: bb,
            });
        }
    } else {
        let classes = grid.polygonize(0).map_err(MlError::Raster)?;
        for cls in classes {
            if cfg.ignore_class == Some(cls.class) {
                continue;
            }
            let rings: Vec<PolygonRings> = cls.polygons.into_iter().map(polygon_rings).collect();
            let (polys_wgs, bb) = reproject_polygons(&rings, src_crs)?;
            if polys_wgs.is_empty() {
                continue;
            }
            out.push(VectorFeatureOut {
                class_id: cls.class,
                min_value: None,
                max_value: None,
                polygons: polys_wgs,
                bbox: bb,
            });
        }
    }
    Ok(out)
}

type PolygonRings = Vec<Vec<[f64; 2]>>;

fn reproject_polygons(
    polygons: &[PolygonRings],
    src_crs: &CrsModel,
) -> Result<(Vec<PolygonRings>, [f64; 4]), MlError> {
    let mut xmin = f64::INFINITY;
    let mut ymin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    let mut out_polys = Vec::with_capacity(polygons.len());

    for poly in polygons {
        let mut out_rings = Vec::with_capacity(poly.len());
        for ring in poly {
            let mut out_ring = Vec::with_capacity(ring.len());
            for &[x, y] in ring {
                let (lon, lat) = if src_crs.is_wgs84_degrees() {
                    (x, y)
                } else {
                    src_crs.to_lonlat_deg_raw(x, y)
                };
                xmin = xmin.min(lon);
                ymin = ymin.min(lat);
                xmax = xmax.max(lon);
                ymax = ymax.max(lat);
                out_ring.push([lon, lat]);
            }
            out_rings.push(out_ring);
        }
        out_polys.push(out_rings);
    }

    Ok((out_polys, [xmin, ymin, xmax, ymax]))
}

fn write_vector_features(
    out_path: &Path,
    format: StitchOutputFormat,
    features: &[VectorFeatureOut],
) -> Result<(), MlError> {
    match format {
        StitchOutputFormat::GeoParquet => {
            let mut class_ids = Vec::with_capacity(features.len());
            let mut bboxes = Vec::with_capacity(features.len());
            let mut geoms = Vec::with_capacity(features.len());
            let mut global_bb = [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ];

            for f in features {
                class_ids.push(f.class_id);
                bboxes.push(f.bbox);
                let wkb = if f.polygons.len() == 1 {
                    encode_wkb_polygon(&f.polygons[0])
                } else {
                    encode_wkb_multipolygon(&f.polygons)
                };
                geoms.push(wkb);
                global_bb[0] = global_bb[0].min(f.bbox[0]);
                global_bb[1] = global_bb[1].min(f.bbox[1]);
                global_bb[2] = global_bb[2].max(f.bbox[2]);
                global_bb[3] = global_bb[3].max(f.bbox[3]);
            }

            let cols = vec![
                Column::new("class_id", ColumnData::Int64(Values::Required(class_ids))),
                Column::new("bbox", ColumnData::Bbox(bboxes)),
                Column::new("geometry", ColumnData::Binary(Values::Required(geoms))),
            ];
            let mut geo =
                GeoParquetSpec::default().with_geometry_types(["Polygon", "MultiPolygon"]);
            if !features.is_empty() {
                geo = geo.with_bbox(global_bb);
            }
            let bytes = write_geoparquet(&cols, &geo, &WriterOptions)?;
            write_atomic(out_path, &bytes)
        }
        StitchOutputFormat::GeoJsonSeq => {
            let mut out = String::new();
            for f in features {
                let feat = feature_to_geojson(f);
                out.push_str(&serde_json::to_string(&feat)?);
                out.push('\n');
            }
            write_atomic(out_path, out.as_bytes())
        }
        StitchOutputFormat::GeoJson => {
            let feats: Vec<Value> = features.iter().map(feature_to_geojson).collect();
            let fc = json!({
                "type": "FeatureCollection",
                "features": feats,
            });
            let bytes = serde_json::to_vec_pretty(&fc)?;
            write_atomic(out_path, &bytes)
        }
        StitchOutputFormat::Cog => unreachable!(),
    }
}

fn feature_to_geojson(f: &VectorFeatureOut) -> Value {
    let geom = if f.polygons.len() == 1 {
        json!({
            "type": "Polygon",
            "coordinates": f.polygons[0],
        })
    } else {
        json!({
            "type": "MultiPolygon",
            "coordinates": f.polygons,
        })
    };
    let mut props = serde_json::Map::new();
    props.insert("class_id".into(), Value::from(f.class_id));
    if let Some(lo) = f.min_value {
        props.insert("min_value".into(), Value::from(lo));
    }
    if let Some(hi) = f.max_value {
        props.insert("max_value".into(), Value::from(hi));
    }
    json!({
        "type": "Feature",
        "properties": Value::Object(props),
        "geometry": geom,
    })
}

#[cfg(test)]
mod tests;
