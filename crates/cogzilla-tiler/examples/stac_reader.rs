//! Minimal `StacReader<MemoryByteStore>` example: evaluate an NDVI band-math expression
//! across two in-memory STAC COG assets (`B08` and `B04`).

use std::sync::Arc;

use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::geotiff::{GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tiler::{DatasetReader, ReadOpts, StacReader, TilerContext};
use cogzilla_tms::GeoBox;

fn make_const_cog(bounds: [f64; 4], val: f32) -> Vec<u8> {
    let raw: Vec<u8> = (0..16 * 16).flat_map(|_| val.to_le_bytes()).collect();
    write_geotiff_typed_f32_chw_with_options(
        &raw, 16, 16, SampleType::Float32, None, bounds, 4326, false, None, |v| v,
        GeoTiffWriteOptions::default(),
    )
    .to_vec()
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    store.insert("mem://s2/b08.tif", make_const_cog(bounds, 0.6));
    store.insert("mem://s2/b04.tif", make_const_cog(bounds, 0.2));
    let item = serde_json::json!({
        "type": "Feature",
        "id": "demo-s2",
        "bbox": bounds,
        "properties": {},
        "assets": {
            "B08": { "href": "mem://s2/b08.tif", "type": "image/tiff; application=geotiff" },
            "B04": { "href": "mem://s2/b04.tif", "type": "image/tiff; application=geotiff" }
        }
    });
    store.insert("mem://s2/item.json", item.to_string().into_bytes());

    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = StacReader::open(
        ctx,
        "mem://s2/item.json",
        &["B08".into(), "B04".into()],
        Some("(B08 - B04) / (B08 + B04)"),
        None,
    )
    .await?;

    let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 8, 8)?;
    let buf = reader.read(&geobox, &ReadOpts::default()).await?;
    let ndvi = buf.band_to_f32(0).expect("ndvi")[0];
    println!("STAC NDVI = {ndvi:.3} (expected 0.500)");
    Ok(())
}
