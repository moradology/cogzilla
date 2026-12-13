//! Self-contained `StacReader` example showcasing `cogzilla-tiler`'s single-crate front-door API:
//! open a STAC item with an NDVI band-math expression across two in-memory COG assets (`B08` and
//! `B04`), inspect `info()`, render an XYZ `WebMercatorQuad` PNG tile, and sample a `point()`.

use std::sync::Arc;

use cogzilla_tiff::geotiff::{GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};
use cogzilla_tiler::{
    ColormapName, DatasetReader, GeoBox, MemoryByteStore, OutputFormat, PointOpts, RenderPlan,
    RenderStyle, SampleType, StacReader, TilerContext, TilerOutputFormat, lookup_tms_or_err,
};

fn make_const_cog(bounds: [f64; 4], val: f32) -> Vec<u8> {
    let raw: Vec<u8> = (0..16 * 16).flat_map(|_| val.to_le_bytes()).collect();
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        SampleType::Float32,
        None,
        None,
        |v| v,
        cogzilla_tiff::geotiff::GeoTiffGridSpec {
            width: 16,
            height: 16,
            bbox: bounds,
            epsg: 4326,
            return_mask: false,
            options: GeoTiffWriteOptions::default(),
        },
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

    // 1. Dataset metadata
    let info = reader.info();
    println!(
        "info: {}x{} ({} band, {:?}) bounds={:?}",
        info.width, info.height, info.band_count, info.sample_type, info.bounds_wgs84
    );

    // 2. Render an XYZ WebMercatorQuad PNG tile of the NDVI expression
    let tms = lookup_tms_or_err("WebMercatorQuad")?;
    let tile_box = GeoBox::from_tms_tile(tms, 7, 60, 48, None)?;
    let plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let out = reader.render(&tile_box, &plan).await?;
    println!(
        "tile(7/60/48): {} bytes ({}, path={})",
        out.bytes.len(),
        out.content_type,
        out.path
    );

    // 3. Sample asset values at the item center
    let pt = reader.point(-9.5, 40.5, &PointOpts::default()).await?;
    println!(
        "point(-9.5, 40.5): bands={:?} values={:?}",
        pt.band_names, pt.values
    );

    Ok(())
}
