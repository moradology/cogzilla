//! Minimal `ZarrReader<MemoryByteStore>` example: open an in-memory Zarr v2 dataset
//! through `TilerContext::open_zarr` and read a typed `RasterBuffer`.

use std::sync::Arc;

use cogzilla_io::MemoryByteStore;
use cogzilla_proj::CrsModel;
use cogzilla_tiler::{DatasetReader, ReadOpts, TilerContext, ZarrOpenOpts};
use cogzilla_tms::GeoBox;

fn insert_minimal_zarr_v2(store: &MemoryByteStore, prefix: &str) {
    let arr = serde_json::json!({
        "chunks": [4, 4], "compressor": null, "dtype": "<f4", "fill_value": null,
        "filters": null, "order": "C", "shape": [4, 4], "zarr_format": 2
    });
    let coord = serde_json::json!({
        "chunks": [4], "compressor": null, "dtype": "<f8", "fill_value": null,
        "filters": null, "order": "C", "shape": [4], "zarr_format": 2
    });
    let zmetadata = serde_json::json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            ".zattrs": {},
            "temp/.zarray": arr,
            "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["lat", "lon"] },
            "lat/.zarray": coord,
            "lat/.zattrs": { "_ARRAY_DIMENSIONS": ["lat"] },
            "lon/.zarray": coord,
            "lon/.zattrs": { "_ARRAY_DIMENSIONS": ["lon"] }
        }
    });
    store.insert(format!("{prefix}/.zmetadata"), zmetadata.to_string().into_bytes());
    let data: Vec<u8> = (0..16).flat_map(|i| (20.0f32 + i as f32).to_le_bytes()).collect();
    store.insert(format!("{prefix}/temp/0.0"), data);
    let lats: Vec<u8> = [41.0f64, 40.7, 40.3, 40.0].into_iter().flat_map(f64::to_le_bytes).collect();
    store.insert(format!("{prefix}/lat/0"), lats);
    let lons: Vec<u8> = [-10.0f64, -9.7, -9.3, -9.0].into_iter().flat_map(f64::to_le_bytes).collect();
    store.insert(format!("{prefix}/lon/0"), lons);
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let store = MemoryByteStore::new();
    insert_minimal_zarr_v2(&store, "mem://climate.zarr");
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

    let reader = ctx
        .open_zarr("mem://climate.zarr", Some("temp"), None, &ZarrOpenOpts::default())
        .await?;
    let info = reader.info();
    let geobox = GeoBox::from_bbox(info.bounds_wgs84, CrsModel::Geographic, 8, 8)?;
    let buf = reader.read(&geobox, &ReadOpts::default()).await?;

    println!("Zarr {}x{} ({} band) bounds={:?}", buf.width(), buf.height(), buf.bands(), info.bounds_wgs84);
    Ok(())
}
