//! Zarr fixture shared by the integration tests and (via `src/test_support.rs`) the unit tests.

use cogzilla_io::MemoryByteStore;

/// Insert a real consolidated 2D Zarr v2 store filled with `value` over `bounds` in WGS84.
pub(crate) fn insert_const_zarr_v2(
    store: &MemoryByteStore,
    base: &str,
    bounds: [f64; 4],
    value: f32,
) {
    let zmeta = serde_json::json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            ".zattrs": {},
            "x/.zarray": {
                "zarr_format": 2, "shape": [4], "chunks": [4],
                "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
            "y/.zarray": {
                "zarr_format": 2, "shape": [4], "chunks": [4],
                "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
            "temp/.zarray": {
                "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
            },
            "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
        }
    });
    store.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
    let dx = (bounds[2] - bounds[0]) / 4.0;
    let dy = (bounds[3] - bounds[1]) / 4.0;
    let xs: Vec<u8> = (0..4)
        .flat_map(|i| (bounds[0] + (i as f64 + 0.5) * dx).to_le_bytes())
        .collect();
    let ys: Vec<u8> = (0..4)
        .flat_map(|i| (bounds[3] - (i as f64 + 0.5) * dy).to_le_bytes())
        .collect();
    let data: Vec<u8> = std::iter::repeat_n(value, 16)
        .flat_map(f32::to_le_bytes)
        .collect();
    store.insert(format!("{base}/x/0"), xs);
    store.insert(format!("{base}/y/0"), ys);
    store.insert(format!("{base}/temp/0.0"), data);
}
