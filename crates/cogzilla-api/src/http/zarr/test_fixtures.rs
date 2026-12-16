use super::query::ZarrQuery;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) struct TempDirGuard(pub(super) PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(super) fn make_temp_dir(tag: &str) -> TempDirGuard {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "cogzilla_zarr_test_{}_{}_{}",
        std::process::id(),
        tag,
        id
    ));
    std::fs::create_dir_all(&dir).unwrap();
    TempDirGuard(dir)
}

pub(super) fn parse_zarr_q(qs: &str) -> ZarrQuery {
    let parsed = crate::http::query::parse_zarr_request(qs);
    let crate::http::query::FamilyParams::Zarr(zp) = parsed.family else {
        unreachable!()
    };
    ZarrQuery::from_parts(parsed.common, *zp)
}

pub(super) fn zarr_v3_array_meta(
    shape: &[usize],
    dtype: &str,
    dims: &[&str],
    fill: Value,
    attrs: Value,
) -> Value {
    json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": dtype,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": shape}},
        "chunk_key_encoding": {"name": "default"},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": fill,
        "dimension_names": dims,
        "attributes": attrs
    })
}

/// Write a consolidated EPSG:4326 Zarr v3 store on `(xs, ys)` with 2D `band` (`vals`).
pub(in crate::http) fn write_geo_zarr_v3_grid(
    dir: &Path,
    xs: &[f64],
    ys: &[f64],
    vals: &[f32],
) -> String {
    use cogzilla_zarr::fixture::ZarrFixtureBuilder;
    let band_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    ZarrFixtureBuilder::v3()
        .consolidated(true)
        .group_attrs(json!({"crs": "EPSG:4326"}))
        .coord_f64("x", xs, json!({}))
        .coord_f64("y", ys, json!({}))
        .array_meta(
            "band",
            &[ys.len() as u64, xs.len() as u64],
            &[ys.len() as u64, xs.len() as u64],
            "float32",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk("band", &[0, 0], band_bytes)
        .write_to_dir(dir);
    dir.to_string_lossy().to_string()
}

/// Write a minimal 4×4 geographic (EPSG:4326) Zarr v3 store covering lon [0, 4], lat [0, 4].
pub(in crate::http) fn write_geo_zarr_v3(dir: &Path, vals: &[f32; 16]) -> String {
    write_geo_zarr_v3_grid(dir, &[0.5, 1.5, 2.5, 3.5], &[3.5, 2.5, 1.5, 0.5], vals)
}

/// Write a minimal 2×4×4 (time, y, x) geographic Zarr v3 store for temporal_op tests.
pub(super) fn write_temporal_zarr_v3(dir: &Path) -> String {
    use cogzilla_zarr::fixture::ZarrFixtureBuilder;
    let t_bytes: Vec<u8> = [0_i64, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
    let vals: Vec<u8> = (0..32).flat_map(|i| (i as f32).to_le_bytes()).collect();
    ZarrFixtureBuilder::v3()
        .consolidated(true)
        .group_attrs(json!({"crs": "EPSG:4326"}))
        .array_meta(
            "time",
            &[2],
            &[2],
            "int64",
            &["time"],
            json!(0),
            json!({"units": "days since 2024-01-01"}),
        )
        .chunk("time", &[0], t_bytes)
        .coord_f64("x", &[0.5, 1.5, 2.5, 3.5], json!({}))
        .coord_f64("y", &[3.5, 2.5, 1.5, 0.5], json!({}))
        .array_meta(
            "band",
            &[2, 4, 4],
            &[2, 4, 4],
            "float32",
            &["time", "y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk("band", &[0, 0, 0], vals)
        .write_to_dir(dir);
    dir.to_string_lossy().to_string()
}
