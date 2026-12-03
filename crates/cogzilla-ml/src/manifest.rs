//! Manifest patch schema and GeoParquet v1.1 / JSONL serialization shared by `sample`,
//! `chip`/`pipe`, `stats`, and `stitch`.

use std::path::Path;

use cogzilla_tiler::parquet::writer::{
    GeoParquetV11Spec, ParquetWriterOptions, WriteColumn, WriteColumnData, encode_wkb_bbox_polygon,
    write_geoparquet,
};
use cogzilla_tiler::parquet::{
    FooterParse, decode_row_group_leaves_from_slice, parse_footer_from_tail,
};
use cogzilla_tiler::{Affine2D, CrsModel, GeoBox};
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
        let crs = CrsModel::from_epsg(self.epsg)
            .map_err(|e| MlError::InvalidArgument(format!("unsupported EPSG:{}: {e}", self.epsg)))?;
        let affine = Affine2D {
            a: self.affine[0],
            b: self.affine[1],
            c: self.affine[2],
            d: self.affine[3],
            e: self.affine[4],
            f: self.affine[5],
        };
        GeoBox::new(crs, affine, self.width, self.height)
            .and_then(|gb| gb.try_with_epsg(self.epsg))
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

    let mut global_bbox = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];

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
        patch_ids.push(Some(p.patch_id.clone()));
        epsgs.push(Some(i32::from(p.epsg)));
        affines.push(Some(serde_json::to_string(&p.affine)?));
        widths.push(Some(w));
        heights.push(Some(h));
        bboxes.push(p.bbox);
        geoms.push(Some(encode_wkb_bbox_polygon(p.bbox)));
        scene_ids.push(Some(serde_json::to_string(&p.scene_ids)?));
        timestamps.push(p.timestamp.clone());

        global_bbox[0] = global_bbox[0].min(p.bbox[0]);
        global_bbox[1] = global_bbox[1].min(p.bbox[1]);
        global_bbox[2] = global_bbox[2].max(p.bbox[2]);
        global_bbox[3] = global_bbox[3].max(p.bbox[3]);
    }

    let cols = vec![
        WriteColumn::required("patch_id", WriteColumnData::Utf8(patch_ids)),
        WriteColumn::required("epsg", WriteColumnData::Int32(epsgs)),
        WriteColumn::required("affine", WriteColumnData::Utf8(affines)),
        WriteColumn::required("width", WriteColumnData::Int32(widths)),
        WriteColumn::required("height", WriteColumnData::Int32(heights)),
        WriteColumn::required("bbox", WriteColumnData::BboxStruct(bboxes)),
        WriteColumn::required("geometry", WriteColumnData::Binary(geoms)),
        WriteColumn::required("scene_ids", WriteColumnData::Utf8(scene_ids)),
        WriteColumn::optional("timestamp", WriteColumnData::Utf8(timestamps)),
    ];

    let geo = GeoParquetV11Spec {
        primary_column: "geometry".into(),
        geometry_types: vec!["Polygon".into()],
        bbox: (!patches.is_empty()).then_some(global_bbox),
        bbox_column: Some("bbox".into()),
        crs: None,
    };

    write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).map_err(MlError::Parquet)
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
                MlError::InvalidArgument(format!("invalid JSONL manifest line {}: {e}", line_no + 1))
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

/// Decode a GeoParquet v1.1 manifest produced by [`encode_manifest_geoparquet`].
pub fn decode_manifest_geoparquet(bytes: &[u8]) -> Result<Vec<ManifestPatch>, MlError> {
    let fsize = bytes.len() as u64;
    let FooterParse::Complete(meta) = parse_footer_from_tail(bytes, fsize)? else {
        return Err(MlError::InvalidArgument(
            "incomplete Parquet footer in manifest".into(),
        ));
    };

    if meta.num_rows < 0 {
        return Err(MlError::InvalidArgument(format!(
            "manifest parquet has negative num_rows ({})",
            meta.num_rows
        )));
    }
    let initial_cap = usize::try_from(meta.num_rows)
        .unwrap_or(MAX_INITIAL_MANIFEST_RESERVE)
        .min(MAX_INITIAL_MANIFEST_RESERVE);
    let mut out = Vec::new();
    out.try_reserve(initial_cap).map_err(|_| {
        MlError::InvalidArgument(format!(
            "manifest parquet requests {initial_cap} rows which exceeds available memory"
        ))
    })?;
    let leaf_pid = meta
        .leaf_by_path(&["patch_id"])
        .ok_or_else(|| MlError::InvalidArgument("manifest parquet missing 'patch_id'".into()))?
        .leaf_index;
    let leaf_epsg = meta
        .leaf_by_path(&["epsg"])
        .ok_or_else(|| MlError::InvalidArgument("manifest parquet missing 'epsg'".into()))?
        .leaf_index;
    let leaf_affine = meta
        .leaf_by_path(&["affine"])
        .ok_or_else(|| MlError::InvalidArgument("manifest parquet missing 'affine'".into()))?
        .leaf_index;
    let leaf_w = meta
        .leaf_by_path(&["width"])
        .ok_or_else(|| MlError::InvalidArgument("manifest parquet missing 'width'".into()))?
        .leaf_index;
    let leaf_h = meta
        .leaf_by_path(&["height"])
        .ok_or_else(|| MlError::InvalidArgument("manifest parquet missing 'height'".into()))?
        .leaf_index;
    let leaf_xmin = meta.leaf_by_path(&["bbox", "xmin"]).map(|l| l.leaf_index);
    let leaf_ymin = meta.leaf_by_path(&["bbox", "ymin"]).map(|l| l.leaf_index);
    let leaf_xmax = meta.leaf_by_path(&["bbox", "xmax"]).map(|l| l.leaf_index);
    let leaf_ymax = meta.leaf_by_path(&["bbox", "ymax"]).map(|l| l.leaf_index);
    let leaf_scenes = meta.leaf_by_path(&["scene_ids"]).map(|l| l.leaf_index);
    let leaf_ts = meta.leaf_by_path(&["timestamp"]).map(|l| l.leaf_index);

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

    for (rg_idx, rg) in meta.row_groups.iter().enumerate() {
        for &li in &want_leaves {
            if li >= rg.columns.len() {
                return Err(MlError::InvalidArgument(format!(
                    "manifest parquet row group {rg_idx} missing column {li} (only {} columns)",
                    rg.columns.len()
                )));
            }
        }
        let mut cols = decode_row_group_leaves_from_slice(&meta, rg_idx, bytes, &want_leaves)?;
        let take_req = |li: usize,
                        map: &mut std::collections::HashMap<
                            usize,
                            cogzilla_tiler::parquet::DecodedColumn,
                        >|
         -> Result<cogzilla_tiler::parquet::DecodedColumn, MlError> {
            map.remove(&li)
                .ok_or_else(|| MlError::InvalidArgument("missing column metadata".into()))
        };

        let pids = take_req(leaf_pid, &mut cols)?.into_flat_strings()?;
        let epsgs = take_req(leaf_epsg, &mut cols)?.into_flat_i64()?;
        let affines = take_req(leaf_affine, &mut cols)?.into_flat_strings()?;
        let widths = take_req(leaf_w, &mut cols)?.into_flat_i64()?;
        let heights = take_req(leaf_h, &mut cols)?.into_flat_i64()?;
        let n_rows = pids.len();

        let xmins = match leaf_xmin.and_then(|li| cols.remove(&li)) {
            Some(dc) => dc.into_flat_f64()?,
            None => vec![Some(0.0); n_rows],
        };
        let ymins = match leaf_ymin.and_then(|li| cols.remove(&li)) {
            Some(dc) => dc.into_flat_f64()?,
            None => vec![Some(0.0); n_rows],
        };
        let xmaxs = match leaf_xmax.and_then(|li| cols.remove(&li)) {
            Some(dc) => dc.into_flat_f64()?,
            None => vec![Some(0.0); n_rows],
        };
        let ymaxs = match leaf_ymax.and_then(|li| cols.remove(&li)) {
            Some(dc) => dc.into_flat_f64()?,
            None => vec![Some(0.0); n_rows],
        };
        let scenes = match leaf_scenes.and_then(|li| cols.remove(&li)) {
            Some(dc) => dc.into_flat_strings()?,
            None => vec![None; n_rows],
        };
        let timestamps = match leaf_ts.and_then(|li| cols.remove(&li)) {
            Some(dc) => dc.into_flat_strings()?,
            None => vec![None; n_rows],
        };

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
            let epsg_raw = epsgs[i].ok_or_else(|| {
                MlError::InvalidArgument(format!(
                    "manifest parquet row group {rg_idx} row {i} ({patch_id:?}) missing 'epsg'"
                ))
            })?;
            let epsg = u16::try_from(epsg_raw)
                .ok()
                .filter(|&e| e > 0)
                .ok_or_else(|| {
                    MlError::InvalidArgument(format!(
                        "manifest parquet row group {rg_idx} row {i} ({patch_id:?}) has invalid epsg {epsg_raw}"
                    ))
                })?;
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
            let width_raw = widths[i].ok_or_else(|| {
                MlError::InvalidArgument(format!(
                    "manifest parquet row group {rg_idx} row {i} ({patch_id:?}) missing 'width'"
                ))
            })?;
            let width = u32::try_from(width_raw)
                .ok()
                .filter(|&w| w > 0)
                .ok_or_else(|| {
                    MlError::InvalidArgument(format!(
                        "manifest parquet row group {rg_idx} row {i} ({patch_id:?}) has invalid width {width_raw}"
                    ))
                })?;
            let height_raw = heights[i].ok_or_else(|| {
                MlError::InvalidArgument(format!(
                    "manifest parquet row group {rg_idx} row {i} ({patch_id:?}) missing 'height'"
                ))
            })?;
            let height = u32::try_from(height_raw)
                .ok()
                .filter(|&h| h > 0)
                .ok_or_else(|| {
                    MlError::InvalidArgument(format!(
                        "manifest parquet row group {rg_idx} row {i} ({patch_id:?}) has invalid height {height_raw}"
                    ))
                })?;
            let bbox = [
                xmins[i].unwrap_or(0.0),
                ymins[i].unwrap_or(0.0),
                xmaxs[i].unwrap_or(0.0),
                ymaxs[i].unwrap_or(0.0),
            ];
            let scene_ids: Vec<String> = scenes[i]
                .as_deref()
                .and_then(|s| serde_json::from_str(s).ok())
                .unwrap_or_default();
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

/// Atomically write `bytes` to `path` via an exclusively created unique sibling `.tmp` file +
/// `rename`, unlinking the temp file on any write/rename failure (#1667).
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), MlError> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TmpGuard {
        path: std::path::PathBuf,
        committed: bool,
    }
    impl Drop for TmpGuard {
        fn drop(&mut self) {
            if !self.committed {
                let _ = std::fs::remove_file(&self.path);
            }
        }
    }

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let (mut f, tmp) = {
        let mut attempts = 0u32;
        loop {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let cand = path.with_extension(format!(
                "{}.tmp.{}.{seq}",
                path.extension().and_then(|e| e.to_str()).unwrap_or("part"),
                std::process::id(),
            ));
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&cand)
            {
                Ok(file) => break (file, cand),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempts < 8 => {
                    attempts += 1;
                }
                Err(e) => return Err(e.into()),
            }
        }
    };
    let mut guard = TmpGuard {
        path: tmp.clone(),
        committed: false,
    };
    {
        f.write_all(bytes)?;
        f.flush()?;
    }
    drop(f);
    std::fs::rename(&tmp, path)?;
    guard.committed = true;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_manifest_rejects_invalid_epsg_width_or_height() {
        let bb = [-122.5, 37.7, -122.4, 37.8];
        let cols = vec![
            WriteColumn::required("patch_id", WriteColumnData::Utf8(vec![Some("p0".into())])),
            WriteColumn::optional("epsg", WriteColumnData::Int32(vec![None])),
            WriteColumn::required(
                "affine",
                WriteColumnData::Utf8(vec![Some("[10,0,500000,0,-10,4200000]".into())]),
            ),
            WriteColumn::required("width", WriteColumnData::Int32(vec![Some(64)])),
            WriteColumn::required("height", WriteColumnData::Int32(vec![Some(64)])),
            WriteColumn::required("bbox", WriteColumnData::BboxStruct(vec![bb])),
            WriteColumn::required(
                "geometry",
                WriteColumnData::Binary(vec![Some(encode_wkb_bbox_polygon(bb))]),
            ),
        ];
        let geo = GeoParquetV11Spec {
            primary_column: "geometry".into(),
            geometry_types: vec!["Polygon".into()],
            bbox: Some(bb),
            bbox_column: Some("bbox".into()),
            crs: None,
        };
        let bytes = write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap();
        let err = decode_manifest_geoparquet(&bytes).unwrap_err();
        assert!(
            err.to_string().contains("epsg"),
            "expected missing epsg error, got: {err}"
        );
    }

    fn sample_patch(id: &str, ts: Option<&str>) -> ManifestPatch {
        ManifestPatch {
            patch_id: id.into(),
            epsg: 32610,
            affine: [10.0, 0.0, 500_000.0, 0.0, -10.0, 4_200_000.0],
            width: 32,
            height: 16,
            bbox: [-122.5, 37.7, -122.4, 37.8],
            scene_ids: vec!["scene-a".into(), "scene-b".into()],
            timestamp: ts.map(str::to_string),
        }
    }

    #[test]
    fn manifest_patch_to_geobox_and_native_bounds() {
        let p = sample_patch("p0", None);
        let gb = p.to_geobox().unwrap();
        assert_eq!(gb.width, 32);
        assert_eq!(gb.height, 16);
        assert_eq!(p.native_bounds(), [500_000.0, 4_199_840.0, 500_320.0, 4_200_000.0]);

        // Rotated affine still produces valid min/max native bounds across all 4 corners.
        let mut rot = p.clone();
        rot.affine = [0.0, 10.0, 100.0, -10.0, 0.0, 200.0];
        rot.width = 4;
        rot.height = 2;
        assert_eq!(rot.native_bounds(), [100.0, 160.0, 120.0, 200.0]);

        // Unsupported EPSG fails to_geobox.
        let mut bad = p;
        bad.epsg = 0;
        assert!(bad.to_geobox().is_err());
    }

    #[test]
    fn geoparquet_and_jsonl_roundtrip_preserves_all_fields() {
        let patches = vec![
            sample_patch("patch_000000", Some("2024-06-01T00:00:00Z")),
            sample_patch("patch_000001", None),
        ];

        // In-memory GeoParquet roundtrip (non-empty and empty).
        let bytes = encode_manifest_geoparquet(&patches).unwrap();
        let decoded = decode_manifest_geoparquet(&bytes).unwrap();
        assert_eq!(decoded, patches);

        let empty_bytes = encode_manifest_geoparquet(&[]).unwrap();
        assert!(decode_manifest_geoparquet(&empty_bytes).unwrap().is_empty());

        // File-based write_manifest + load_manifest for both .parquet and .jsonl.
        let pid = std::process::id();
        let pq_path = std::env::temp_dir().join(format!("cogzilla_ml_manifest_{pid}.parquet"));
        let jl_path = std::env::temp_dir().join(format!("cogzilla_ml_manifest_{pid}.jsonl"));
        write_manifest(&pq_path, &patches).unwrap();
        write_manifest(&jl_path, &patches).unwrap();
        assert_eq!(load_manifest(&pq_path).unwrap(), patches);
        assert_eq!(load_manifest(&jl_path).unwrap(), patches);
        let _ = std::fs::remove_file(&pq_path);
        let _ = std::fs::remove_file(&jl_path);
    }

    #[test]
    fn load_manifest_jsonl_and_validator_reject_invalid_rows() {
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("cogzilla_ml_bad_manifest_{pid}.jsonl"));

        // Invalid UTF-8
        std::fs::write(&path, [0xff, 0xfe, 0xfd]).unwrap();
        assert!(load_manifest(&path).is_err());

        // Malformed JSON line
        std::fs::write(&path, "{not json}\n").unwrap();
        let err = load_manifest(&path).unwrap_err().to_string();
        assert!(err.contains("line 1"), "got: {err}");

        // Empty patch_id
        let mut p = sample_patch("", None);
        std::fs::write(&path, format!("{}\n", serde_json::to_string(&p).unwrap())).unwrap();
        assert!(load_manifest(&path).unwrap_err().to_string().contains("patch_id"));

        // Zero width
        p = sample_patch("p0", None);
        p.width = 0;
        std::fs::write(&path, format!("{}\n", serde_json::to_string(&p).unwrap())).unwrap();
        assert!(load_manifest(&path).unwrap_err().to_string().contains("width/height"));

        let _ = std::fs::remove_file(&path);

        // Non-finite affine and bbox directly via validate_manifest_patch.
        let mut bad_aff = sample_patch("p1", None);
        bad_aff.affine[0] = f64::NAN;
        assert!(validate_manifest_patch(&bad_aff, 0).unwrap_err().to_string().contains("affine"));

        let mut bad_bb = sample_patch("p2", None);
        bad_bb.bbox[3] = f64::INFINITY;
        assert!(validate_manifest_patch(&bad_bb, 0).unwrap_err().to_string().contains("bbox"));
    }

    #[test]
    fn decode_manifest_geoparquet_rejects_bad_width_affine_and_missing_columns() {
        let bb = [-122.5, 37.7, -122.4, 37.8];
        let geo = GeoParquetV11Spec {
            primary_column: "geometry".into(),
            geometry_types: vec!["Polygon".into()],
            bbox: Some(bb),
            bbox_column: Some("bbox".into()),
            crs: None,
        };

        // Missing 'affine' column
        let missing_affine = vec![
            WriteColumn::required("patch_id", WriteColumnData::Utf8(vec![Some("p0".into())])),
            WriteColumn::required("epsg", WriteColumnData::Int32(vec![Some(32610)])),
            WriteColumn::required("width", WriteColumnData::Int32(vec![Some(64)])),
            WriteColumn::required("height", WriteColumnData::Int32(vec![Some(64)])),
            WriteColumn::required("bbox", WriteColumnData::BboxStruct(vec![bb])),
            WriteColumn::required(
                "geometry",
                WriteColumnData::Binary(vec![Some(encode_wkb_bbox_polygon(bb))]),
            ),
        ];
        let bytes = write_geoparquet(&missing_affine, &geo, ParquetWriterOptions::default()).unwrap();
        assert!(decode_manifest_geoparquet(&bytes).unwrap_err().to_string().contains("affine"));

        // Zero height
        let zero_h = vec![
            WriteColumn::required("patch_id", WriteColumnData::Utf8(vec![Some("p0".into())])),
            WriteColumn::required("epsg", WriteColumnData::Int32(vec![Some(32610)])),
            WriteColumn::required(
                "affine",
                WriteColumnData::Utf8(vec![Some("[10,0,500000,0,-10,4200000]".into())]),
            ),
            WriteColumn::required("width", WriteColumnData::Int32(vec![Some(64)])),
            WriteColumn::required("height", WriteColumnData::Int32(vec![Some(0)])),
            WriteColumn::required("bbox", WriteColumnData::BboxStruct(vec![bb])),
            WriteColumn::required(
                "geometry",
                WriteColumnData::Binary(vec![Some(encode_wkb_bbox_polygon(bb))]),
            ),
        ];
        let bytes = write_geoparquet(&zero_h, &geo, ParquetWriterOptions::default()).unwrap();
        assert!(decode_manifest_geoparquet(&bytes).unwrap_err().to_string().contains("height"));

        // Corrupt non-parquet bytes
        assert!(decode_manifest_geoparquet(b"not a parquet file").is_err());
    }
}
