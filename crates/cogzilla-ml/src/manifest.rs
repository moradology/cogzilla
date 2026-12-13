//! Manifest patch schema and GeoParquet v1.1 / JSONL serialization shared by `sample`,
//! `chip`/`pipe`, `stats`, and `stitch`.

use std::path::Path;

use crate::geoparquet_writer::{
    Column, ColumnData, GeoParquetSpec, Values, WriterOptions, write_geoparquet,
};
use cogzilla_tiler::{Affine2D, CrsModel, GeoBox};
use parqour::wkb::encode_wkb_bbox_polygon;
use parqour::{DecodeOptions, ParquetFile, Unbounded};
use serde::{Deserialize, Serialize};

use crate::MlError;

/// One sampled `GeoBox` patch row stored in a manifest (`.parquet` or `.jsonl`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestPatch {
    pub patch_id: String,
    pub epsg: u16,
    /// 6-element GDAL/rasterio affine `[a, b, c, d, e, f]` mapping `(col, row) -> (x, y)` in `epsg`.
    pub affine: [f64; 6],
    pub width: u32,
    pub height: u32,
    /// WGS84 / CRS84 bounding box `[xmin, ymin, xmax, ymax]`.
    pub bbox: [f64; 4],
    /// Scene/asset URIs or STAC item IDs covering this patch.
    #[serde(default)]
    pub scene_ids: Vec<String>,
    /// Optional ISO-8601 timestamp string for temporal Zarr/STAC alignment.
    #[serde(default)]
    pub timestamp: Option<String>,
}

impl ManifestPatch {
    /// Reconstruct the validated [`GeoBox`] for this patch.
    pub fn to_geobox(&self) -> Result<GeoBox, MlError> {
        let crs = CrsModel::from_epsg(u32::from(self.epsg)).map_err(|e| {
            MlError::InvalidArgument(format!("unsupported EPSG:{}: {e}", self.epsg))
        })?;
        let affine = Affine2D {
            a: self.affine[0],
            b: self.affine[1],
            c: self.affine[2],
            d: self.affine[3],
            e: self.affine[4],
            f: self.affine[5],
        };
        GeoBox::new(crs, affine, self.width, self.height)
            .and_then(|gb| gb.try_with_epsg(u32::from(self.epsg)))
            .map_err(|e| MlError::InvalidArgument(format!("invalid patch GeoBox: {e}")))
    }

    /// Native CRS bounds `[min_x, min_y, max_x, max_y]`.
    pub fn native_bounds(&self) -> [f64; 4] {
        let [a, b, c, d, e, f] = self.affine;
        let w = f64::from(self.width);
        let h = f64::from(self.height);
        let corners = [
            (c, f),
            (a * w + c, d * w + f),
            (b * h + c, e * h + f),
            (a * w + b * h + c, d * w + e * h + f),
        ];
        let mut xmin = f64::INFINITY;
        let mut ymin = f64::INFINITY;
        let mut xmax = f64::NEG_INFINITY;
        let mut ymax = f64::NEG_INFINITY;
        for (x, y) in corners {
            xmin = xmin.min(x);
            ymin = ymin.min(y);
            xmax = xmax.max(x);
            ymax = ymax.max(y);
        }
        [xmin, ymin, xmax, ymax]
    }
}

/// Write a manifest to `.parquet` (GeoParquet v1.1) or `.jsonl` based on file extension.
pub fn write_manifest(path: &Path, patches: &[ManifestPatch]) -> Result<(), MlError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    match ext.as_deref() {
        Some("parquet" | "geoparquet" | "parq") => {
            let bytes = encode_manifest_geoparquet(patches)?;
            write_atomic(path, &bytes)
        }
        _ => {
            let mut out = String::new();
            for p in patches {
                let line = serde_json::to_string(p)?;
                out.push_str(&line);
                out.push('\n');
            }
            write_atomic(path, out.as_bytes())
        }
    }
}

/// Encode `patches` as a GeoParquet v1.1 byte buffer with columns:
/// `patch_id`, `epsg`, `affine` (JSON 6-float array), `width`, `height`,
/// `bbox` (`{xmin, ymin, xmax, ymax}`), `geometry` (WKB Polygon), `scene_ids` (JSON array),
/// and `timestamp` (optional UTF-8).
pub fn encode_manifest_geoparquet(patches: &[ManifestPatch]) -> Result<Vec<u8>, MlError> {
    let mut patch_ids = Vec::with_capacity(patches.len());
    let mut epsgs = Vec::with_capacity(patches.len());
    let mut affines = Vec::with_capacity(patches.len());
    let mut widths = Vec::with_capacity(patches.len());
    let mut heights = Vec::with_capacity(patches.len());
    let mut bboxes = Vec::with_capacity(patches.len());
    let mut geoms = Vec::with_capacity(patches.len());
    let mut scene_ids = Vec::with_capacity(patches.len());
    let mut timestamps = Vec::with_capacity(patches.len());

    let mut global_bbox = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];

    for p in patches {
        let w = i32::try_from(p.width).map_err(|_| {
            MlError::InvalidArgument(format!(
                "manifest patch {:?} width {} exceeds i32::MAX",
                p.patch_id, p.width
            ))
        })?;
        let h = i32::try_from(p.height).map_err(|_| {
            MlError::InvalidArgument(format!(
                "manifest patch {:?} height {} exceeds i32::MAX",
                p.patch_id, p.height
            ))
        })?;
        patch_ids.push(p.patch_id.clone());
        epsgs.push(i32::from(p.epsg));
        affines.push(serde_json::to_string(&p.affine)?);
        widths.push(w);
        heights.push(h);
        bboxes.push(p.bbox);
        geoms.push(encode_wkb_bbox_polygon(p.bbox));
        scene_ids.push(serde_json::to_string(&p.scene_ids)?);
        timestamps.push(p.timestamp.clone());

        global_bbox[0] = global_bbox[0].min(p.bbox[0]);
        global_bbox[1] = global_bbox[1].min(p.bbox[1]);
        global_bbox[2] = global_bbox[2].max(p.bbox[2]);
        global_bbox[3] = global_bbox[3].max(p.bbox[3]);
    }

    let cols = vec![
        Column::new("patch_id", ColumnData::Utf8(Values::Required(patch_ids))),
        Column::new("epsg", ColumnData::Int32(Values::Required(epsgs))),
        Column::new("affine", ColumnData::Utf8(Values::Required(affines))),
        Column::new("width", ColumnData::Int32(Values::Required(widths))),
        Column::new("height", ColumnData::Int32(Values::Required(heights))),
        Column::new("bbox", ColumnData::Bbox(bboxes)),
        Column::new("geometry", ColumnData::Binary(Values::Required(geoms))),
        Column::new("scene_ids", ColumnData::Utf8(Values::Required(scene_ids))),
        Column::new("timestamp", ColumnData::Utf8(Values::Optional(timestamps))),
    ];

    let mut geo = GeoParquetSpec::default().with_geometry_types(["Polygon"]);
    if !patches.is_empty() {
        geo = geo.with_bbox(global_bbox);
    }

    write_geoparquet(&cols, &geo, &WriterOptions)
}

/// Read a manifest from `.parquet` (GeoParquet v1.1) or `.jsonl`.
pub fn load_manifest(path: &Path) -> Result<Vec<ManifestPatch>, MlError> {
    let raw = std::fs::read(path)?;
    if raw.len() >= 12 && &raw[..4] == b"PAR1" && &raw[raw.len() - 4..] == b"PAR1" {
        decode_manifest_geoparquet(&raw)
    } else {
        let text = std::str::from_utf8(&raw)
            .map_err(|e| MlError::InvalidArgument(format!("manifest is not valid UTF-8: {e}")))?;
        let mut patches = Vec::new();
        for (line_no, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let p: ManifestPatch = serde_json::from_str(trimmed).map_err(|e| {
                MlError::InvalidArgument(format!(
                    "invalid JSONL manifest line {}: {e}",
                    line_no + 1
                ))
            })?;
            validate_manifest_patch(&p, line_no)?;
            patches.push(p);
        }
        Ok(patches)
    }
}

fn validate_manifest_patch(p: &ManifestPatch, row_idx: usize) -> Result<(), MlError> {
    if p.patch_id.is_empty() {
        return Err(MlError::InvalidArgument(format!(
            "manifest row {row_idx} has empty patch_id"
        )));
    }
    if p.epsg == 0 {
        return Err(MlError::InvalidArgument(format!(
            "manifest row {row_idx} ({:?}) has invalid epsg 0",
            p.patch_id
        )));
    }
    if p.width == 0 || p.height == 0 {
        return Err(MlError::InvalidArgument(format!(
            "manifest row {row_idx} ({:?}) has zero width/height ({}x{})",
            p.patch_id, p.width, p.height
        )));
    }
    if !p.affine.iter().all(|v| v.is_finite()) {
        return Err(MlError::InvalidArgument(format!(
            "manifest row {row_idx} ({:?}) has non-finite affine transform",
            p.patch_id
        )));
    }
    if !p.bbox.iter().all(|v| v.is_finite()) {
        return Err(MlError::InvalidArgument(format!(
            "manifest row {row_idx} ({:?}) has non-finite bbox",
            p.patch_id
        )));
    }
    Ok(())
}

/// Cap initial pre-allocation from untrusted Parquet footer `num_rows`.
const MAX_INITIAL_MANIFEST_RESERVE: usize = 1_000_000;

fn req_pos_int<T: TryFrom<i64> + PartialOrd + Default>(
    raw: Option<i64>,
    rg_idx: usize,
    row: usize,
    patch_id: &str,
    field: &str,
) -> Result<T, MlError> {
    let val = raw.ok_or_else(|| {
        MlError::InvalidArgument(format!(
            "manifest parquet row group {rg_idx} row {row} ({patch_id:?}) missing '{field}'"
        ))
    })?;
    T::try_from(val)
        .ok()
        .filter(|v| *v > T::default())
        .ok_or_else(|| {
            MlError::InvalidArgument(format!(
                "manifest parquet row group {rg_idx} row {row} ({patch_id:?}) has invalid {field} {val}"
            ))
        })
}

/// Decode a GeoParquet v1.1 manifest produced by [`encode_manifest_geoparquet`].
pub fn decode_manifest_geoparquet(bytes: &[u8]) -> Result<Vec<ManifestPatch>, MlError> {
    let file = ParquetFile::from_slice(bytes)?;
    let meta = file.metadata();
    let initial_cap = usize::try_from(meta.num_rows())
        .unwrap_or(MAX_INITIAL_MANIFEST_RESERVE)
        .min(MAX_INITIAL_MANIFEST_RESERVE);
    let mut out = Vec::new();
    out.try_reserve(initial_cap).map_err(|_| {
        MlError::InvalidArgument(format!(
            "manifest parquet requests {initial_cap} rows which exceeds available memory"
        ))
    })?;
    let req_leaf = |name: &str| {
        meta.leaf_by_path(&[name])
            .map(|l| l.leaf_index())
            .ok_or_else(|| MlError::InvalidArgument(format!("manifest parquet missing '{name}'")))
    };
    let leaf_pid = req_leaf("patch_id")?;
    let leaf_epsg = req_leaf("epsg")?;
    let leaf_affine = req_leaf("affine")?;
    let leaf_w = req_leaf("width")?;
    let leaf_h = req_leaf("height")?;
    let leaf_xmin = meta.leaf_by_path(&["bbox", "xmin"]).map(|l| l.leaf_index());
    let leaf_ymin = meta.leaf_by_path(&["bbox", "ymin"]).map(|l| l.leaf_index());
    let leaf_xmax = meta.leaf_by_path(&["bbox", "xmax"]).map(|l| l.leaf_index());
    let leaf_ymax = meta.leaf_by_path(&["bbox", "ymax"]).map(|l| l.leaf_index());
    let bbox_leaf_count = [leaf_xmin, leaf_ymin, leaf_xmax, leaf_ymax]
        .into_iter()
        .flatten()
        .count();
    if bbox_leaf_count != 0 && bbox_leaf_count != 4 {
        return Err(MlError::InvalidArgument(
            "manifest parquet has incomplete 'bbox' struct columns (expected xmin, ymin, xmax, ymax)"
                .into(),
        ));
    }
    let has_bbox_cols = bbox_leaf_count == 4;
    let leaf_scenes = meta.leaf_by_path(&["scene_ids"]).map(|l| l.leaf_index());
    let leaf_ts = meta.leaf_by_path(&["timestamp"]).map(|l| l.leaf_index());

    let mut want_leaves = vec![leaf_pid, leaf_epsg, leaf_affine, leaf_w, leaf_h];
    want_leaves.extend(
        [
            leaf_xmin,
            leaf_ymin,
            leaf_xmax,
            leaf_ymax,
            leaf_scenes,
            leaf_ts,
        ]
        .into_iter()
        .flatten(),
    );

    for (rg_idx, rg) in meta.row_groups().iter().enumerate() {
        for &li in &want_leaves {
            if li >= rg.columns().len() {
                return Err(MlError::InvalidArgument(format!(
                    "manifest parquet row group {rg_idx} missing column {li} (only {} columns)",
                    rg.columns().len()
                )));
            }
        }
        let mut cols = file
            .plan(rg_idx, &want_leaves)?
            .admit(&Unbounded)?
            .decode_file_bytes(bytes, &DecodeOptions::new())?;
        let mut take_req = |li: usize| {
            cols.take(li)
                .ok_or_else(|| MlError::InvalidArgument("missing column metadata".into()))
        };

        let pids = take_req(leaf_pid)?.into_flat_strings()?;
        let epsgs = take_req(leaf_epsg)?.into_flat_i64()?;
        let affines = take_req(leaf_affine)?.into_flat_strings()?;
        let widths = take_req(leaf_w)?.into_flat_i64()?;
        let heights = take_req(leaf_h)?.into_flat_i64()?;
        let n_rows = pids.len();

        let mut opt_f64 = |li: Option<usize>| -> Result<Vec<Option<f64>>, MlError> {
            match li.and_then(|i| cols.take(i)) {
                Some(dc) => Ok(dc.into_flat_f64()?),
                None => Ok(vec![None; n_rows]),
            }
        };
        let xmins = opt_f64(leaf_xmin)?;
        let ymins = opt_f64(leaf_ymin)?;
        let xmaxs = opt_f64(leaf_xmax)?;
        let ymaxs = opt_f64(leaf_ymax)?;
        let mut opt_str = |li: Option<usize>| -> Result<Vec<Option<String>>, MlError> {
            match li.and_then(|i| cols.take(i)) {
                Some(dc) => Ok(dc.into_flat_strings()?),
                None => Ok(vec![None; n_rows]),
            }
        };
        let scenes = opt_str(leaf_scenes)?;
        let timestamps = opt_str(leaf_ts)?;

        for (col_name, len) in [
            ("epsg", epsgs.len()),
            ("affine", affines.len()),
            ("width", widths.len()),
            ("height", heights.len()),
            ("bbox.xmin", xmins.len()),
            ("bbox.ymin", ymins.len()),
            ("bbox.xmax", xmaxs.len()),
            ("bbox.ymax", ymaxs.len()),
            ("scene_ids", scenes.len()),
            ("timestamp", timestamps.len()),
        ] {
            if len != n_rows {
                return Err(MlError::InvalidArgument(format!(
                    "manifest parquet row group {rg_idx} column {col_name:?} length {len} != {n_rows}"
                )));
            }
        }

        out.try_reserve(n_rows).map_err(|_| {
            MlError::InvalidArgument(format!(
                "manifest parquet row group {rg_idx} ({n_rows} rows) exceeds available memory"
            ))
        })?;

        for i in 0..n_rows {
            let patch_id = pids[i].clone().ok_or_else(|| {
                MlError::InvalidArgument(format!(
                    "manifest parquet row group {rg_idx} row {i} missing 'patch_id'"
                ))
            })?;
            let epsg: u16 = req_pos_int(epsgs[i], rg_idx, i, &patch_id, "epsg")?;
            let affine_str = affines[i].as_deref().ok_or_else(|| {
                MlError::InvalidArgument(format!(
                    "manifest parquet row group {rg_idx} row {i} ({patch_id:?}) missing 'affine'"
                ))
            })?;
            let affine: [f64; 6] = serde_json::from_str(affine_str).map_err(|e| {
                MlError::InvalidArgument(format!(
                    "manifest parquet row group {rg_idx} row {i} ({patch_id:?}) invalid 'affine': {e}"
                ))
            })?;
            let width: u32 = req_pos_int(widths[i], rg_idx, i, &patch_id, "width")?;
            let height: u32 = req_pos_int(heights[i], rg_idx, i, &patch_id, "height")?;
            let bbox = if has_bbox_cols {
                let req_coord = |v: Option<f64>, name: &str| -> Result<f64, MlError> {
                    v.ok_or_else(|| {
                        MlError::InvalidArgument(format!(
                            "manifest parquet row group {rg_idx} row {i} ({patch_id:?}) has null 'bbox.{name}'"
                        ))
                    })
                };
                [
                    req_coord(xmins[i], "xmin")?,
                    req_coord(ymins[i], "ymin")?,
                    req_coord(xmaxs[i], "xmax")?,
                    req_coord(ymaxs[i], "ymax")?,
                ]
            } else {
                let crs = CrsModel::from_epsg(u32::from(epsg))?;
                let aff = Affine2D {
                    a: affine[0],
                    b: affine[1],
                    c: affine[2],
                    d: affine[3],
                    e: affine[4],
                    f: affine[5],
                };
                let gb = GeoBox::new(crs, aff, width, height)
                    .map_err(|e| MlError::InvalidArgument(e.to_string()))?;
                gb.bounds_wgs84()
            };
            let scene_ids: Vec<String> = match scenes[i].as_deref() {
                None => Vec::new(),
                Some(s) => serde_json::from_str(s).map_err(|e| {
                    MlError::InvalidArgument(format!(
                        "manifest parquet row group {rg_idx} row {i} ({patch_id:?}) invalid 'scene_ids': {e}"
                    ))
                })?,
            };
            let patch = ManifestPatch {
                patch_id,
                epsg,
                affine,
                width,
                height,
                bbox,
                scene_ids,
                timestamp: timestamps[i].clone(),
            };
            validate_manifest_patch(&patch, i)?;
            out.push(patch);
        }
    }

    Ok(out)
}

pub(crate) struct TempFileGuard<'a> {
    path: std::path::PathBuf,
    target: &'a Path,
    committed: bool,
}

impl<'a> TempFileGuard<'a> {
    // Bind the guard before the file so the file closes before cleanup on error.
    pub(crate) fn sibling(
        target: &'a Path,
        suffix: &str,
    ) -> std::io::Result<(Self, std::fs::File)> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let mut retries = 8;
        loop {
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let ext = target
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("part");
            let path =
                target.with_extension(format!("{ext}.{suffix}.{}.{seq}", std::process::id()));
            match std::fs::File::create_new(&path) {
                Ok(file) => {
                    return Ok((
                        Self {
                            path,
                            target,
                            committed: false,
                        },
                        file,
                    ));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && retries > 0 => {
                    retries -= 1
                }
                Err(e) => return Err(e),
            }
        }
    }

    pub(crate) fn commit(mut self) -> std::io::Result<()> {
        std::fs::rename(&self.path, self.target)?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for TempFileGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Atomically publish bytes via an exclusively created sibling temp file.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), MlError> {
    use std::io::Write;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let (guard, mut file) = TempFileGuard::sibling(path, "tmp")?;
    file.write_all(bytes)?;
    file.flush()?;
    drop(file);
    Ok(guard.commit()?)
}

#[cfg(test)]
mod tests;
