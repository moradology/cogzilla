//! Minimal `MosaicReader<MemoryByteStore, InMemoryCatalog>` example: composite two overlapping
//! scenes with median pixel selection.

use std::sync::Arc;

use cogzilla_catalog::pixel_selection::Selection;
use cogzilla_catalog::{InMemoryCatalog, SceneEntry, wgs84_bbox_to_3857};
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::geotiff::{GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tiler::{DatasetReader, MosaicQuery, MosaicReader, ReadOpts, TilerContext};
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
    let bbox_3857 = wgs84_bbox_to_3857(bounds);
    let store = MemoryByteStore::new();
    store.insert("mem://m/s1.tif", make_const_cog(bounds, 10.0));
    store.insert("mem://m/s2.tif", make_const_cog(bounds, 30.0));

    let catalog = Arc::new(InMemoryCatalog::new(vec![
        SceneEntry { uri: "mem://m/s1.tif".into(), bbox_3857, priority: 1 },
        SceneEntry { uri: "mem://m/s2.tif".into(), bbox_3857, priority: 2 },
    ]));
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = MosaicReader::new(
        ctx,
        catalog,
        MosaicQuery { pixel_selection: Selection::Median, ..MosaicQuery::default() },
    );

    let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 8, 8)?;
    let buf = reader.read(&geobox, &ReadOpts::default()).await?;
    let val = buf.band_to_f32(0).expect("band 0")[0];
    println!("Mosaic median = {val:.1} (expected 20.0)");
    Ok(())
}
