//! Manifest patch schema and GeoParquet v1.1 / JSONL serialization shared by `sample`,
//! `chip`/`pipe`, `stats`, and `stitch`.

use std::path::Path;

use cogzilla_parquet::writer::{
    GeoParquetV11Spec, ParquetWriterOptions, WriteColumn, WriteColumnData, encode_wkb_bbox_polygon,
    write_geoparquet,
};
use cogzilla_parquet::{FooterParse, decode_row_group_leaves_from_slice, parse_footer_from_tail};
use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;
use cogzilla_tms::GeoBox;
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
            .map(|gb| gb.with_epsg(self.epsg))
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
        patch_ids.push(Some(p.patch_id.clone()));
        epsgs.push(Some(i32::from(p.epsg)));
        affines.push(Some(serde_json::to_string(&p.affine)?));
        widths.push(Some(p.width as i32));
        heights.push(Some(p.height as i32));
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
            patches.push(p);
        }
        Ok(patches)
    }
}

/// Decode a GeoParquet v1.1 manifest produced by [`encode_manifest_geoparquet`].
pub fn decode_manifest_geoparquet(bytes: &[u8]) -> Result<Vec<ManifestPatch>, MlError> {
    let fsize = bytes.len() as u64;
    let FooterParse::Complete(meta) = parse_footer_from_tail(bytes, fsize)? else {
        return Err(MlError::InvalidArgument(
            "incomplete Parquet footer in manifest".into(),
        ));
    };

    let mut out = Vec::with_capacity(meta.num_rows.max(0) as usize);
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

    for rg_idx in 0..meta.row_groups.len() {
        let mut cols = decode_row_group_leaves_from_slice(&meta, rg_idx, bytes, &want_leaves)?;
        let take_req = |li: usize,
                        map: &mut std::collections::HashMap<usize, cogzilla_parquet::DecodedColumn>|
         -> Result<cogzilla_parquet::DecodedColumn, MlError> {
            map.remove(&li)
                .ok_or_else(|| MlError::InvalidArgument("missing column metadata".into()))
        };

        let pids = take_req(leaf_pid, &mut cols)?.into_flat_strings()?;
        let epsgs = take_req(leaf_epsg, &mut cols)?.into_flat_i64()?;
        let affines = take_req(leaf_affine, &mut cols)?.into_flat_strings()?;
        let widths = take_req(leaf_w, &mut cols)?.into_flat_i64()?;
        let heights = take_req(leaf_h, &mut cols)?.into_flat_i64()?;

        let xmins = match leaf_xmin.and_then(|li| cols.remove(&li)) {
            Some(dc) => dc.into_flat_f64()?,
            None => vec![Some(0.0); pids.len()],
        };
        let ymins = match leaf_ymin.and_then(|li| cols.remove(&li)) {
            Some(dc) => dc.into_flat_f64()?,
            None => vec![Some(0.0); pids.len()],
        };
        let xmaxs = match leaf_xmax.and_then(|li| cols.remove(&li)) {
            Some(dc) => dc.into_flat_f64()?,
            None => vec![Some(0.0); pids.len()],
        };
        let ymaxs = match leaf_ymax.and_then(|li| cols.remove(&li)) {
            Some(dc) => dc.into_flat_f64()?,
            None => vec![Some(0.0); pids.len()],
        };
        let scenes = match leaf_scenes.and_then(|li| cols.remove(&li)) {
            Some(dc) => dc.into_flat_strings()?,
            None => vec![None; pids.len()],
        };
        let timestamps = match leaf_ts.and_then(|li| cols.remove(&li)) {
            Some(dc) => dc.into_flat_strings()?,
            None => vec![None; pids.len()],
        };

        for i in 0..pids.len() {
            let patch_id = pids[i].clone().unwrap_or_else(|| format!("patch_{i:06}"));
            let epsg = epsgs[i].unwrap_or(4326) as u16;
            let affine_str = affines[i].as_deref().unwrap_or("[1,0,0,0,-1,0]");
            let affine: [f64; 6] = serde_json::from_str(affine_str)?;
            let width = widths[i].unwrap_or(0) as u32;
            let height = heights[i].unwrap_or(0) as u32;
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
            out.push(ManifestPatch {
                patch_id,
                epsg,
                affine,
                width,
                height,
                bbox,
                scene_ids,
                timestamp: timestamps[i].clone(),
            });
        }
    }

    Ok(out)
}

/// Atomically write `bytes` to `path` via a sibling `.tmp` file + `rename`.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), MlError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!(
        "{}.tmp",
        path.extension().and_then(|e| e.to_str()).unwrap_or("part")
    ));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}
