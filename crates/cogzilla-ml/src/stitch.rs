//! `cogzilla-ml stitch` — halo-blended inference mosaic & vectorizer.
//!
//! Supports:
//! - Strictly-positive raised-cosine Hann blending (`--blend hann`) with nodata-aware `num/den`
//!   normalization (zero border vignetting, zero NaN dilution)
//! - Exact discrete class selection (`--blend center-crop`, $L_\infty$ distance to patch center)
//! - Bounded-RAM tile-strip streaming into compressed tiled COG (`cogzilla_tiler::geotiff`)
//! - Discrete polygonization (`polygonize_grid`) & isobands (`march_isobands`) to GeoParquet v1.1
//!   (`.parquet`), GeoJSONSeq (`.geojsonl`), or GeoJSON (`.geojson`).

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::path::{Path, PathBuf};

use cogzilla_tiler::geotiff::{
    BigTiffMode, GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec,
    GeoTiffWriteOptions, try_write_geotiff_tiled_with_options,
};
use cogzilla_tiler::parquet::writer::{
    GeoParquetV11Spec, ParquetWriterOptions, WriteColumn, WriteColumnData, encode_wkb_multipolygon,
    encode_wkb_polygon, write_geoparquet,
};
use cogzilla_tiler::{ContourGrid, CrsModel, march_isobands, polygonize_grid};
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
    pub nodata: Option<f32>,
    /// Optional isoband increment (when set on vector output, uses `march_isobands` instead of
    /// discrete `polygonize_grid`).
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
/// (used by `ContourGrid` / `polygonize_grid`).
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
            let sidecar = load_optional_sidecar(&input.with_extension("json"));
            let pid = input
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("patch")
                .to_string();
            patches.push(decode_patch_safetensors(&pid, &raw, sidecar.as_ref(), tensor_name)?);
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

    for path in entries {
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        if ext.eq_ignore_ascii_case("tar") {
            let raw = std::fs::read(&path)?;
            load_patches_from_tar_bytes(&raw, tensor_name, modality_filter, &mut patches)?;
        } else if ext.eq_ignore_ascii_case("safetensors") {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("patch");
            let Some(base_id) = filter_patch_stem(stem, modality_filter) else {
                continue;
            };
            let sidecar = load_optional_sidecar(&input.join(format!("{base_id}.json")));
            let raw = std::fs::read(&path)?;
            patches.push(decode_patch_safetensors(base_id, &raw, sidecar.as_ref(), tensor_name)?);
        }
    }

    Ok(patches)
}

fn filter_patch_stem<'a>(stem: &'a str, modality_filter: Option<&str>) -> Option<&'a str> {
    if stem.ends_with(".mask") {
        return None;
    }
    if let Some(mf) = modality_filter
        && !stem.strip_suffix(mf).is_some_and(|s| s.ends_with('.'))
    {
        return None;
    }
    Some(stem.split('.').next().unwrap_or(stem))
}

fn load_optional_sidecar(path: &Path) -> Option<Value> {
    let raw = std::fs::read(path).ok()?;
    serde_json::from_slice(&raw).ok()
}

fn load_patches_from_tar_bytes(
    raw: &[u8],
    tensor_name: Option<&str>,
    modality_filter: Option<&str>,
    out: &mut Vec<StitchPatch>,
) -> Result<(), MlError> {
    let entries = parse_tar_entries(raw)?;
    let mut jsons: BTreeMap<String, Value> = BTreeMap::new();
    let mut tensors: Vec<(String, String, Vec<u8>)> = Vec::new();

    for (name, data) in entries {
        if let Some(stem) = name.strip_suffix(".json") {
            if let Ok(v) = serde_json::from_slice::<Value>(&data) {
                jsons.insert(stem.to_string(), v);
            }
        } else if let Some(stem) = name.strip_suffix(".safetensors") {
            let Some(base) = filter_patch_stem(stem, modality_filter) else {
                continue;
            };
            tensors.push((base.to_string(), name, data));
        }
    }

    for (base, _full_name, data) in tensors {
        let sidecar = jsons.get(&base);
        out.push(decode_patch_safetensors(&base, &data, sidecar, tensor_name)?);
    }
    Ok(())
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
    } else {
        dec.tensors
            .get("data")
            .or_else(|| dec.tensors.get("pred"))
            .or_else(|| dec.tensors.get("label"))
            .or_else(|| dec.tensors.values().next())
            .ok_or_else(|| {
                MlError::InvalidArgument(format!("SafeTensors {patch_id} contains no tensors"))
            })?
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
        SafeTensorDtype::U8 | SafeTensorDtype::Bool => bytes.iter().map(|&b| f32::from(b)).collect(),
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
        SafeTensorDtype::U8 | SafeTensorDtype::Bool => bytes.iter().map(|&b| i64::from(b)).collect(),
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
        if [dx, dy, far_x, far_y, dx + skew_x, dy + skew_y, far_x + skew_x, far_y + skew_y]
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
    let selected = center_crop_strip(patches, layout, 0..layout.height as usize, 1, Ok(f64::NAN), |patch, i| {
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
    });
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
fn integer_cog_type(patches: &[StitchPatch], nodata: Option<f32>) -> Result<(GeoTiffSample, i64), MlError> {
    let mut min = i64::MAX;
    let mut max = i64::MIN;
    for &id in patches.iter().filter_map(|p| p.exact_i64.as_ref()).flatten() {
        min = min.min(id);
        max = max.max(id);
    }
    let fits_i32 = i32::try_from(min).is_ok() && i32::try_from(max).is_ok();
    let fill = match nodata {
        Some(v)
            if v.is_finite()
                && v.fract() == 0.0
                && (-2.0_f64.powi(63)..2.0_f64.powi(63)).contains(&f64::from(v)) =>
        {
            v as i64
        }
        Some(_) => {
            return Err(MlError::InvalidArgument("integer COG requires integer nodata in i64 range".into()));
        }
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
    let sample =
        if fits_i32 && i32::try_from(fill).is_ok() { GeoTiffSample::I32 } else { GeoTiffSample::I64 };
    Ok((sample, fill))
}

/// Stitch `patches` and write output as a bounded-RAM tiled COG or vectorized GeoParquet /
/// GeoJSONSeq / GeoJSON file.
pub fn stitch_patches(
    patches: &[StitchPatch],
    cfg: &StitchConfig,
) -> Result<StitchSummary, MlError> {
    let layout = compute_mosaic_layout(patches)?;
    let nodata_fill = cfg.nodata.unwrap_or(f32::NAN);

    let features_emitted = match cfg.format {
        StitchOutputFormat::Cog => {
            let ts = cfg.tile_size.max(16);
            let integer = (cfg.blend == BlendMode::CenterCrop
                && patches.iter().all(|p| p.exact_i64.is_some()))
            .then(|| integer_cog_type(patches, cfg.nodata))
            .transpose()?;
            let (sample, nodata_str, pad) = if let Some((sample, fill)) = integer {
                (sample, fill.to_string(), fill.to_le_bytes().to_vec())
            } else {
                (
                    GeoTiffSample::F32,
                    cfg.nodata.map_or_else(|| "nan".into(), |v| v.to_string()),
                    nodata_fill.to_le_bytes().to_vec(),
                )
            };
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

            // Bounded-RAM tile-strip cache: only one `ts`-row strip is materialized at a time!
            let mut cached_ty: Option<u32> = None;
            let mut cached_strip: Vec<u8> = Vec::new();
            let mut cached_strip_h: usize = 0;
            let mut hann_wx: Vec<f64> = Vec::new();

            let cog_bytes = try_write_geotiff_tiled_with_options(&spec, opts, |tx, ty, band, dst| {
                if cached_ty != Some(ty) {
                    let row_start = (ty * ts) as usize;
                    let strip_h = (ts as usize).min((layout.height as usize).saturating_sub(row_start));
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
                            ids.into_iter().flat_map(|v| (v as i32).to_le_bytes()).collect()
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
            let values = if cfg.blend == BlendMode::CenterCrop && cfg.isoband_increment.is_none() {
                blend_center_crop_band0_f64(patches, &layout)?
            } else {
                let blended = blend_strip(
                    patches,
                    &layout,
                    0,
                    layout.height as usize,
                    cfg.blend,
                    f32::NAN,
                    &mut Vec::new(),
                );
                let pixels = (layout.width as usize) * (layout.height as usize);
                blended[..pixels].iter().map(|&v| f64::from(v)).collect()
            };
            let grid = ContourGrid {
                width: layout.width as usize,
                height: layout.height as usize,
                origin_x: layout.origin_x + 0.5 * layout.res_x,
                origin_y: layout.origin_y - 0.5 * layout.res_y,
                step_x: layout.res_x,
                step_y: -layout.res_y,
                values,
            };

            let src_crs = CrsModel::from_epsg(layout.epsg)?;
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
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        for &v in &grid.values {
            if v.is_finite() {
                vmin = vmin.min(v);
                vmax = vmax.max(v);
            }
        }
        if !inc.is_finite() || inc <= 0.0 {
            return Err(MlError::InvalidArgument("isoband increment must be finite and positive".into()));
        }
        if !vmin.is_finite() {
            return Ok(out);
        }
        const MAX_LEVELS: usize = 256;
        let step = f64::from(inc);
        let first = (vmin / step).floor();
        let last = (vmax / step).floor();
        if !first.is_finite() || !last.is_finite() {
            return Err(MlError::InvalidArgument("isoband increment is below grid value precision".into()));
        }
        let count = last - first + 2.0;
        if !count.is_finite() || count > MAX_LEVELS as f64 {
            return Err(MlError::InvalidArgument(format!(
                "isobands require {count} thresholds, limit is {MAX_LEVELS}"
            )));
        }
        let levels: Vec<_> = (0..count as usize).map(|i| (first + i as f64) * step).collect();
        if levels.iter().any(|v| !v.is_finite()) || levels.windows(2).any(|p| p[0] >= p[1]) {
            return Err(MlError::InvalidArgument("isoband increment is below grid value precision".into()));
        }
        let bands = march_isobands(grid, &levels, 0).map_err(MlError::Raster)?;
        for (idx, band) in bands.into_iter().enumerate() {
            let (polys_wgs, bb) = reproject_polygons(&band.polygons, src_crs)?;
            if polys_wgs.is_empty() {
                continue;
            }
            out.push(VectorFeatureOut {
                class_id: idx as i64,
                min_value: Some(band.min_elevation),
                max_value: Some(band.max_elevation),
                polygons: polys_wgs,
                bbox: bb,
            });
        }
    } else {
        let classes = polygonize_grid(grid, 0).map_err(MlError::Raster)?;
        for cls in classes {
            if cfg.ignore_class == Some(cls.value) {
                continue;
            }
            let (polys_wgs, bb) = reproject_polygons(&cls.polygons, src_crs)?;
            if polys_wgs.is_empty() {
                continue;
            }
            out.push(VectorFeatureOut {
                class_id: cls.value,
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
                let (lon, lat) =
                    if src_crs.is_wgs84_degrees() { (x, y) } else { src_crs.to_lonlat_deg(x, y) };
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
            let mut global_bb = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];

            for f in features {
                class_ids.push(Some(f.class_id));
                bboxes.push(f.bbox);
                let wkb = if f.polygons.len() == 1 {
                    encode_wkb_polygon(&f.polygons[0])
                } else {
                    encode_wkb_multipolygon(&f.polygons)
                };
                geoms.push(Some(wkb));
                global_bb[0] = global_bb[0].min(f.bbox[0]);
                global_bb[1] = global_bb[1].min(f.bbox[1]);
                global_bb[2] = global_bb[2].max(f.bbox[2]);
                global_bb[3] = global_bb[3].max(f.bbox[3]);
            }

            let cols = vec![
                WriteColumn::required("class_id", WriteColumnData::Int64(class_ids)),
                WriteColumn::required("bbox", WriteColumnData::BboxStruct(bboxes)),
                WriteColumn::required("geometry", WriteColumnData::Binary(geoms)),
            ];
            let geo = GeoParquetV11Spec {
                primary_column: "geometry".into(),
                geometry_types: vec!["Polygon".into(), "MultiPolygon".into()],
                bbox: (!features.is_empty()).then_some(global_bb),
                bbox_column: Some("bbox".into()),
                crs: None,
            };
            let bytes = write_geoparquet(&cols, &geo, ParquetWriterOptions::default())?;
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
mod tests {
    use super::*;

    #[test]
    fn hann_window_is_strictly_positive_and_partition_of_unity_at_half_stride() {
        let n = 64usize;
        for i in 0..n {
            let w = hann_weight_1d(i, n);
            assert!(w > 0.0 && w <= 1.0, "w({i})={w} must be strictly positive");
        }
        for i in 0..(n / 2) {
            let sum = hann_weight_1d(i, n) + hann_weight_1d(i + n / 2, n);
            assert!((sum - 1.0).abs() < 1e-12, "sum={sum} != 1.0 at i={i}");
        }
    }

    #[test]
    fn hann_stitch_reconstructs_linear_ramp_across_borders_and_nodata() {
        // 48x48 mosaic tiled with 32x32 patches at stride 16 (2x2 overlapping grid)
        // plus partial nodata mask on one overlapping patch.
        let mut patches = Vec::new();
        for py in [0u32, 16u32] {
            for px in [0u32, 16u32] {
                let mut data = Vec::with_capacity(32 * 32);
                let mut mask = vec![1u8; 32 * 32];
                for y in 0..32u32 {
                    for x in 0..32u32 {
                        let gx = (px + x) as f32;
                        let gy = (py + y) as f32;
                        let ramp = 2.0 * gx + 3.0 * gy + 10.0;
                        // Inject NaN + nodata on one patch's overlap corner to verify no dilution.
                        if px == 16 && py == 16 && x < 4 && y < 4 {
                            data.push(f32::NAN);
                            mask[(y * 32 + x) as usize] = 0;
                        } else {
                            data.push(ramp);
                        }
                    }
                }
                patches.push(StitchPatch {
                    patch_id: format!("p_{px}_{py}"),
                    epsg: 32610,
                    affine: [10.0, 0.0, 500_000.0 + f64::from(px) * 10.0, 0.0, -10.0, 4_200_000.0 - f64::from(py) * 10.0],
                    width: 32,
                    height: 32,
                    channels: 1,
                    data,
                    exact_i64: None,
                    valid_mask: Some(mask),
                });
            }
        }

        let (grid, w, h, c, _, _) = stitch_to_f32_grid(&patches, BlendMode::Hann, f32::NAN).unwrap();
        assert_eq!((w, h, c), (48, 48, 1));
        let mut max_err = 0.0f32;
        for y in 0..48u32 {
            for x in 0..48u32 {
                let expected = 2.0 * (x as f32) + 3.0 * (y as f32) + 10.0;
                let got = grid[(y * 48 + x) as usize];
                assert!(got.is_finite(), "pixel ({x},{y}) must be finite");
                max_err = max_err.max((got - expected).abs());
            }
        }
        assert!(max_err < 1e-6, "max_abs_err={max_err} >= 1e-6");
    }

    #[test]
    fn hann_strips_sharing_one_weight_buffer_match_the_full_grid_blend() {
        // Overlapping patches 8 and 10 px wide alternate within every 2-row strip, and the
        // lower pair lies outside the top strips, so the one weight buffer is refilled per
        // width and carried from strip to strip.
        let patch = |i: usize, (px, py): (u32, u32), (w, h): (u32, u32)| StitchPatch {
            patch_id: format!("p{i}"),
            epsg: 32610,
            affine: [10.0, 0.0, f64::from(px) * 10.0, 0.0, -10.0, -f64::from(py) * 10.0],
            width: w,
            height: h,
            channels: 1,
            data: (0..w * h).map(|k| (i * 100) as f32 + (k % w) as f32 + 10.0 * (k / w) as f32).collect(),
            exact_i64: None,
            valid_mask: None,
        };
        let patches = [
            patch(0, (0, 0), (8, 6)),
            patch(1, (6, 0), (10, 6)),
            patch(2, (0, 4), (8, 8)),
            patch(3, (6, 4), (10, 8)),
        ];
        let layout = compute_mosaic_layout(&patches).unwrap();
        let (w, h) = (layout.width as usize, layout.height as usize);
        assert_eq!((w, h), (16, 12));
        // Reference: each pixel's Hann-weighted mean, with every weight computed afresh.
        let mut full = vec![f32::NAN; w * h];
        for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (p, &(ox, oy)) in patches.iter().zip(&layout.offsets) {
                let (pw, ph) = (p.width as usize, p.height as usize);
                if (ox..ox + pw).contains(&x) && (oy..oy + ph).contains(&y) {
                    let wt = hann_weight_1d(y - oy, ph) * hann_weight_1d(x - ox, pw);
                    num += wt * f64::from(p.data[(y - oy) * pw + (x - ox)]);
                    den += wt;
                }
            }
            if den > 0.0 {
                full[y * w + x] = (num / den) as f32;
            }
        }
        let mut hann_wx = Vec::new();
        let strips: Vec<f32> = (0..h)
            .step_by(2)
            .flat_map(|row| blend_strip(&patches, &layout, row, 2, BlendMode::Hann, f32::NAN, &mut hann_wx))
            .collect();
        assert_eq!(full.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), strips.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }

    #[test]
    fn center_crop_preserves_exact_discrete_class_ids() {
        let mut patches = Vec::new();
        for px in [0u32, 16u32] {
            let mut data = Vec::with_capacity(32 * 32);
            for y in 0..32u32 {
                for x in 0..32u32 {
                    let gx = px + x;
                    // Discrete classes: 1 on left half, 2 on right half, 3 on bottom stripe.
                    let cls = if y >= 20 { 3.0 } else if gx < 24 { 1.0 } else { 2.0 };
                    data.push(cls);
                }
            }
            patches.push(StitchPatch {
                patch_id: format!("c_{px}"),
                epsg: 32610,
                affine: [10.0, 0.0, 500_000.0 + f64::from(px) * 10.0, 0.0, -10.0, 4_200_000.0],
                width: 32,
                height: 32,
                channels: 1,
                data,
                exact_i64: None,
                valid_mask: None,
            });
        }
        let (grid, w, h, _, _, _) = stitch_to_f32_grid(&patches, BlendMode::CenterCrop, 0.0).unwrap();
        assert_eq!((w, h), (48, 32));
        for &v in &grid {
            assert!(v == 1.0 || v == 2.0 || v == 3.0, "unexpected fractional class {v}");
        }
    }

    #[test]
    fn stitch_rejects_malformed_patch_shapes_and_orientations() {
        let valid = StitchPatch {
            patch_id: "ok".into(),
            epsg: 32610,
            affine: [10.0, 0.0, 500_000.0, 0.0, -10.0, 4_200_000.0],
            width: 4,
            height: 4,
            channels: 1,
            data: vec![1.0; 16],
            exact_i64: None,
            valid_mask: Some(vec![1; 16]),
        };

        // Truncated data buffer
        let mut bad_data = valid.clone();
        bad_data.data.pop();
        assert!(stitch_to_f32_grid(&[bad_data], BlendMode::Hann, f32::NAN).is_err());

        // Mismatched valid_mask length
        let mut bad_mask = valid.clone();
        bad_mask.valid_mask = Some(vec![1; 10]);
        assert!(stitch_to_f32_grid(&[bad_mask], BlendMode::Hann, f32::NAN).is_err());

        // Rotated / sheared affine
        let mut rotated = valid.clone();
        rotated.affine[1] = 0.5;
        assert!(stitch_to_f32_grid(&[rotated], BlendMode::Hann, f32::NAN).is_err());

        // South-up affine (positive e)
        let mut south_up = valid.clone();
        south_up.affine[4] = 10.0;
        assert!(stitch_to_f32_grid(&[south_up], BlendMode::Hann, f32::NAN).is_err());

        // Mixed pixel resolutions
        let mut different_res = valid.clone();
        different_res.patch_id = "res20".into();
        different_res.affine = [20.0, 0.0, 500_040.0, 0.0, -20.0, 4_200_000.0];
        assert!(stitch_to_f32_grid(&[valid, different_res], BlendMode::Hann, f32::NAN).is_err());
    }

    #[test]
    fn stitch_rejects_subpixel_grid_offsets_and_accepts_aligned_control() {
        let base = StitchPatch {
            patch_id: "p0".into(),
            epsg: 3857,
            affine: [1.0, 0.0, 0.0, 0.0, -1.0, 2.0],
            width: 2,
            height: 2,
            channels: 1,
            data: vec![10.0; 4],
            exact_i64: None,
            valid_mask: None,
        };

        let mut tiny = base.clone();
        tiny.epsg = 4326;
        tiny.affine = [1e-6, 0.0, 0.0, 0.0, -1e-6, 2e-6];
        let mut adjacent = tiny.clone();
        adjacent.affine[2] = 2e-6;
        adjacent.affine[0] = 1.5e-6;
        assert!(compute_mosaic_layout(&[tiny, adjacent]).is_err());

        // Aligned control: second patch starts at exact integer pixel offset x = 2.0.
        let aligned = StitchPatch {
            patch_id: "p_aligned".into(),
            epsg: 3857,
            affine: [1.0, 0.0, 2.0, 0.0, -1.0, 2.0],
            width: 2,
            height: 2,
            channels: 1,
            data: vec![20.0; 4],
            exact_i64: None,
            valid_mask: None,
        };
        let (grid, w, h, c, _, _) =
            stitch_to_f32_grid(&[base.clone(), aligned], BlendMode::CenterCrop, f32::NAN).unwrap();
        assert_eq!((w, h, c), (4, 2, 1));
        assert_eq!(grid, vec![10.0, 10.0, 20.0, 20.0, 10.0, 10.0, 20.0, 20.0]);

        // Fractional X offset (2.49 px -> 0.49 px residual) must be rejected naming the patch ID.
        let shifted_x = StitchPatch {
            patch_id: "patch_shifted_x".into(),
            epsg: 3857,
            affine: [1.0, 0.0, 2.49, 0.0, -1.0, 2.0],
            width: 2,
            height: 2,
            channels: 1,
            data: vec![20.0; 4],
            exact_i64: None,
            valid_mask: None,
        };
        let err_x = stitch_to_f32_grid(&[base.clone(), shifted_x], BlendMode::CenterCrop, f32::NAN)
            .unwrap_err()
            .to_string();
        assert!(
            err_x.contains("patch_shifted_x"),
            "expected offending patch ID in error, got: {err_x}"
        );

        // Fractional Y offset (0.49 px residual) must also be rejected naming the patch ID.
        let shifted_y = StitchPatch {
            patch_id: "patch_shifted_y".into(),
            epsg: 3857,
            affine: [1.0, 0.0, 0.0, 0.0, -1.0, 2.49],
            width: 2,
            height: 2,
            channels: 1,
            data: vec![30.0; 4],
            exact_i64: None,
            valid_mask: None,
        };
        let err_y = stitch_to_f32_grid(&[base, shifted_y], BlendMode::CenterCrop, f32::NAN)
            .unwrap_err()
            .to_string();
        assert!(
            err_y.contains("patch_shifted_y"),
            "expected offending patch ID in error, got: {err_y}"
        );
    }

    #[tokio::test]
    async fn center_crop_vector_and_cog_preserve_large_i32_class_ids_across_f32_boundary() {
        use crate::tensor::{TensorEntry, encode_safetensors, i32_slice_to_le_bytes};

        let dir = std::env::temp_dir().join(format!(
            "cogzilla_ml_test_stitch_large_i32_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let raw_i32 = i32_slice_to_le_bytes(&[16_777_216, 16_777_217, 16_777_216, 16_777_217]);
        let mut meta = BTreeMap::new();
        meta.insert("crs".into(), "EPSG:3857".into());
        meta.insert("affine".into(), "[1.0,0.0,0.0,0.0,-1.0,2.0]".into());
        let st_bytes = encode_safetensors(
            &[TensorEntry {
                name: "pred",
                dtype: SafeTensorDtype::I32,
                shape: &[1, 2, 2],
                data: &raw_i32,
            }],
            &meta,
        )
        .unwrap();
        std::fs::write(dir.join("p0.safetensors"), st_bytes).unwrap();

        let patches = load_stitch_patches(&dir, None, None).unwrap();
        assert_eq!(patches.len(), 1);

        let out_geojson = dir.join("classes.geojson");
        let summary = stitch_patches(
            &patches,
            &StitchConfig {
                blend: BlendMode::CenterCrop,
                format: StitchOutputFormat::GeoJson,
                out: out_geojson.clone(),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(summary.features_emitted, 2);

        let fc: Value = serde_json::from_slice(&std::fs::read(&out_geojson).unwrap()).unwrap();
        let feats = fc["features"].as_array().unwrap();
        assert_eq!(feats.len(), 2);
        let mut class_ids: Vec<i64> = feats
            .iter()
            .map(|f| f["properties"]["class_id"].as_i64().unwrap())
            .collect();
        class_ids.sort();
        assert_eq!(class_ids, vec![16_777_216, 16_777_217]);

        use cogzilla_tiler::{CogReader, MemoryByteStore, TilerContext};
        let cog = dir.join("classes.tif");
        stitch_patches(
            &patches,
            &StitchConfig { blend: BlendMode::CenterCrop, out: cog.clone(), ..Default::default() },
        )
        .unwrap();
        let store = MemoryByteStore::new();
        store.insert("mem://classes.tif", std::fs::read(cog).unwrap());
        let reader =
            CogReader::open(std::sync::Arc::new(TilerContext::new(store, 1 << 20)), "mem://classes.tif")
                .await
                .unwrap();
        assert_eq!(reader.cog.index.full_res().sample_type, cogzilla_tiler::SampleType::Int32);
        let tiles = reader.ctx.get_blocks(&reader.cog, 0, &[Some(0)]).await.unwrap();
        let band = &tiles[0].as_ref().unwrap().bands[0].data;
        assert_eq!([band.get_f64(0), band.get_f64(1)], [16_777_216.0, 16_777_217.0]);

        // Also verify out-of-precision I64 class ID (> 2^53) is rejected rather than silently merged.
        let mut overflow_patch = patches[0].clone();
        overflow_patch.patch_id = "p_i64_overflow".into();
        overflow_patch.exact_i64 = Some(vec![(1i64 << 53) + 1; 4]);
        let err = stitch_patches(
            &[overflow_patch],
            &StitchConfig {
                blend: BlendMode::CenterCrop,
                format: StitchOutputFormat::GeoJson,
                out: dir.join("overflow.geojson"),
                ..Default::default()
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("p_i64_overflow"),
            "expected overflow error naming patch ID, got: {err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hann_weight_1d_edge_cases_and_symmetry() {
        assert_eq!(hann_weight_1d(0, 0), 1.0);
        assert_eq!(hann_weight_1d(0, 1), 1.0);
        assert!((hann_weight_1d(0, 2) - 0.5).abs() < 1e-12);
        assert!((hann_weight_1d(1, 2) - 0.5).abs() < 1e-12);

        for n in [3usize, 15, 32] {
            for i in 0..n {
                let w = hann_weight_1d(i, n);
                let w_sym = hann_weight_1d(n - 1 - i, n);
                assert!(w > 0.0 && w <= 1.0);
                assert!((w - w_sym).abs() < 1e-12, "asymmetric at n={n}, i={i}");
            }
        }
    }

    #[test]
    fn stitch_fills_uncovered_gaps_and_all_nodata_pixels_with_nodata() {
        // Two disjoint 2x2 patches separated by a 2-pixel horizontal gap.
        let left = StitchPatch {
            patch_id: "left".into(),
            epsg: 3857,
            affine: [1.0, 0.0, 0.0, 0.0, -1.0, 2.0],
            width: 2,
            height: 2,
            channels: 1,
            data: vec![5.0, 5.0, 5.0, 5.0],
            exact_i64: None,
            valid_mask: Some(vec![1, 0, 1, 1]), // pixel (1,0) masked out
        };
        let right = StitchPatch {
            patch_id: "right".into(),
            epsg: 3857,
            affine: [1.0, 0.0, 4.0, 0.0, -1.0, 2.0],
            width: 2,
            height: 2,
            channels: 1,
            data: vec![9.0, 9.0, f32::NAN, 9.0], // pixel (4,1) is NaN
            exact_i64: None,
            valid_mask: None,
        };

        for mode in [BlendMode::Hann, BlendMode::CenterCrop] {
            let (grid, w, h, c, _, _) =
                stitch_to_f32_grid(&[left.clone(), right.clone()], mode, -999.0).unwrap();
            assert_eq!((w, h, c), (6, 2, 1));
            // Row 0: [5, nodata, gap, gap, 9, 9]
            assert_eq!(grid[0], 5.0);
            assert_eq!(grid[1], -999.0);
            assert_eq!(grid[2], -999.0);
            assert_eq!(grid[3], -999.0);
            assert_eq!(grid[4], 9.0);
            assert_eq!(grid[5], 9.0);
            // Row 1: [5, 5, gap, gap, nodata, 9]
            assert_eq!(grid[6], 5.0);
            assert_eq!(grid[7], 5.0);
            assert_eq!(grid[8], -999.0);
            assert_eq!(grid[9], -999.0);
            assert_eq!(grid[10], -999.0);
            assert_eq!(grid[11], 9.0);
        }
    }

    #[test]
    fn stitch_center_crop_prefers_closer_center_and_falls_back_on_nodata() {
        // Two 4x2 patches overlapping on columns 2..4 (total mosaic 6x2).
        // Left patch covers cols 0..4 (center x = 2.0), value = 10.
        // Right patch covers cols 2..6 (center x = 4.0), value = 20.
        // In overlap: col 2 has pixel center 2.5 (dist 0.5 from left, 1.5 from right -> left=10),
        // col 3 has pixel center 3.5 (dist 1.5 from left, 0.5 from right -> right=20).
        // Mask out (col 3, row 1) on right patch so it must fall back to left=10!
        let left = StitchPatch {
            patch_id: "left".into(),
            epsg: 3857,
            affine: [1.0, 0.0, 0.0, 0.0, -1.0, 2.0],
            width: 4,
            height: 2,
            channels: 1,
            data: vec![10.0; 8],
            exact_i64: None,
            valid_mask: None,
        };
        let mut right_mask = vec![1u8; 8];
        // local (x=1, y=1) corresponds to global (col=3, row=1)
        right_mask[4 + 1] = 0;
        let right = StitchPatch {
            patch_id: "right".into(),
            epsg: 3857,
            affine: [1.0, 0.0, 2.0, 0.0, -1.0, 2.0],
            width: 4,
            height: 2,
            channels: 1,
            data: vec![20.0; 8],
            exact_i64: None,
            valid_mask: Some(right_mask),
        };

        let (grid, w, h, _, _, _) =
            stitch_to_f32_grid(&[left, right], BlendMode::CenterCrop, -1.0).unwrap();
        assert_eq!((w, h), (6, 2));
        // Row 0: cols 0,1,2 -> 10.0; cols 3,4,5 -> 20.0
        assert_eq!(&grid[0..6], &[10.0, 10.0, 10.0, 20.0, 20.0, 20.0]);
        // Row 1: col 3 falls back to left (10.0) because right is masked out
        assert_eq!(&grid[6..12], &[10.0, 10.0, 10.0, 10.0, 20.0, 20.0]);
    }

    #[test]
    fn stitch_multi_channel_and_rejects_empty_crs_or_channel_mismatch() {
        let p0 = StitchPatch {
            patch_id: "p0".into(),
            epsg: 3857,
            affine: [1.0, 0.0, 0.0, 0.0, -1.0, 2.0],
            width: 2,
            height: 2,
            channels: 3,
            data: vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0],
            exact_i64: None,
            valid_mask: None,
        };
        let p1 = StitchPatch {
            patch_id: "p1".into(),
            epsg: 3857,
            affine: [1.0, 0.0, 1.0, 0.0, -1.0, 2.0],
            width: 2,
            height: 2,
            channels: 3,
            data: vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0],
            exact_i64: None,
            valid_mask: None,
        };
        let (grid, w, h, c, _, _) =
            stitch_to_f32_grid(&[p0.clone(), p1], BlendMode::Hann, f32::NAN).unwrap();
        assert_eq!((w, h, c), (3, 2, 3));
        assert!(grid[0..6].iter().all(|&v| (v - 1.0).abs() < 1e-6));
        assert!(grid[6..12].iter().all(|&v| (v - 2.0).abs() < 1e-6));
        assert!(grid[12..18].iter().all(|&v| (v - 3.0).abs() < 1e-6));

        // Empty slice rejected
        assert!(stitch_to_f32_grid(&[], BlendMode::Hann, f32::NAN).is_err());

        // EPSG mismatch rejected
        let mut bad_crs = p0.clone();
        bad_crs.epsg = 32610;
        assert!(stitch_to_f32_grid(&[p0.clone(), bad_crs], BlendMode::Hann, f32::NAN).is_err());

        // Channel mismatch rejected
        let mut bad_ch = p0.clone();
        bad_ch.channels = 1;
        bad_ch.data = vec![1.0; 4];
        assert!(stitch_to_f32_grid(&[p0, bad_ch], BlendMode::Hann, f32::NAN).is_err());
    }

    #[test]
    fn load_stitch_patches_filters_modality_in_tar_and_rejects_unknown_ext() {
        use crate::tensor::{TarWriter, TensorEntry, encode_safetensors, f32_slice_to_le_bytes};

        let dir = std::env::temp_dir().join(format!(
            "cogzilla_ml_test_stitch_load_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let make_st = |val: f32| {
            let mut meta = BTreeMap::new();
            meta.insert("crs".into(), "EPSG:3857".into());
            meta.insert("affine".into(), "[1.0,0.0,0.0,0.0,-1.0,2.0]".into());
            let raw = f32_slice_to_le_bytes(&[val; 4]);
            encode_safetensors(
                &[TensorEntry {
                    name: "data",
                    dtype: SafeTensorDtype::F32,
                    shape: &[1, 2, 2],
                    data: &raw,
                }],
                &meta,
            )
            .unwrap()
        };

        let tar_path = dir.join("shard.tar");
        {
            let f = std::fs::File::create(&tar_path).unwrap();
            let mut tw = TarWriter::new(f);
            tw.write_entry("p0.image.safetensors", &make_st(11.0)).unwrap();
            tw.write_entry("p0.dem.safetensors", &make_st(55.0)).unwrap();
            tw.write_entry("p0.mask.safetensors", &make_st(1.0)).unwrap();
            tw.finish().unwrap();
        }

        let dem_only = load_stitch_patches(&tar_path, None, Some("dem")).unwrap();
        assert_eq!(dem_only.len(), 1);
        assert_eq!(dem_only[0].data, vec![55.0; 4]);

        let all_non_mask = load_stitch_patches(&tar_path, None, None).unwrap();
        assert_eq!(all_non_mask.len(), 2);

        let bad_file = dir.join("notes.txt");
        std::fs::write(&bad_file, "hello").unwrap();
        assert!(load_stitch_patches(&bad_file, None, None).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vector_coordinates_apply_nad27_shift_and_isobands_report_limit() {
        let nad27 = CrsModel::from_epsg(4267).unwrap();
        let (polygons, _) = reproject_polygons(&[vec![vec![[-100.0, 40.0]]]], &nad27).unwrap();
        let [lon, lat] = polygons[0][0][0];
        assert!((lon + 100.00041762).abs() < 1e-8 && (lat - 40.00000948).abs() < 1e-8);

        let grid = ContourGrid {
            width: 2,
            height: 2,
            origin_x: 0.0,
            origin_y: 1.0,
            step_x: 1.0,
            step_y: -1.0,
            values: vec![0.0, 300.0, 0.0, 300.0],
        };
        let cfg = StitchConfig { isoband_increment: Some(1.0), ..Default::default() };
        let err = extract_vector_features(&grid, &CrsModel::Geographic, &cfg).err().unwrap();
        assert!(err.to_string().contains("302 thresholds, limit is 256"));
    }

    #[test]
    fn stitch_isobands_and_ignore_class_vector_outputs() {
        let dir = std::env::temp_dir().join(format!(
            "cogzilla_ml_test_stitch_vec_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 4x4 discrete class grid: background=0 on top half, class=2 on bottom half.
        let mut cls_data = vec![0.0f32; 16];
        for v in cls_data.iter_mut().skip(8) {
            *v = 2.0;
        }
        let cls_patch = StitchPatch {
            patch_id: "cls".into(),
            epsg: 4326,
            affine: [0.01, 0.0, -122.5, 0.0, -0.01, 37.8],
            width: 4,
            height: 4,
            channels: 1,
            data: cls_data,
            exact_i64: None,
            valid_mask: None,
        };

        let geojsonl = dir.join("out.geojsonl");
        let summary = stitch_patches(
            &[cls_patch],
            &StitchConfig {
                blend: BlendMode::CenterCrop,
                format: StitchOutputFormat::GeoJsonSeq,
                ignore_class: Some(0),
                out: geojsonl.clone(),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(summary.features_emitted, 1);
        let text = std::fs::read_to_string(&geojsonl).unwrap();
        let feat: Value = serde_json::from_str(text.trim()).unwrap();
        assert_eq!(feat["properties"]["class_id"], 2);

        // Smooth 4x4 ramp for isobands -> GeoParquet output.
        let ramp: Vec<f32> = (0..16).map(|i| (i % 4) as f32).collect();
        let ramp_patch = StitchPatch {
            patch_id: "ramp".into(),
            epsg: 4326,
            affine: [0.01, 0.0, -122.5, 0.0, -0.01, 37.8],
            width: 4,
            height: 4,
            channels: 1,
            data: ramp,
            exact_i64: None,
            valid_mask: None,
        };
        let pq = dir.join("iso.parquet");
        let iso_summary = stitch_patches(
            &[ramp_patch],
            &StitchConfig {
                blend: BlendMode::Hann,
                format: StitchOutputFormat::GeoParquet,
                isoband_increment: Some(1.0),
                out: pq.clone(),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(iso_summary.features_emitted >= 1);
        let pq_bytes = std::fs::read(&pq).unwrap();
        assert_eq!(&pq_bytes[..4], b"PAR1");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vectorize_isobands_rejects_f64_step_overflow() {
        let grid = ContourGrid {
            width: 2,
            height: 2,
            origin_x: -122.495,
            origin_y: 37.795,
            step_x: 0.01,
            step_y: -0.01,
            values: vec![1e308, 1e308, 1e308, 1e308],
        };
        let cfg = StitchConfig { isoband_increment: Some(0.5), ..Default::default() };
        assert!(extract_vector_features(&grid, &CrsModel::Geographic, &cfg).is_err());
    }
}
