//! Self-contained `MosaicReader` example showcasing `cogzilla-tiler`'s single-crate front-door API:
//! composite two overlapping in-memory scenes via `InMemoryCatalog` with median pixel selection,
//! inspect `info()`, render an XYZ `WebMercatorQuad` PNG tile, and sample a `point()`.

use std::sync::Arc;

use cogzilla_tiff::geotiff::{GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};
use cogzilla_tiler::{
    ColormapName, DatasetReader, GeoBox, InMemoryCatalog, MemoryByteStore, MosaicQuery,
    MosaicReader, OutputFormat, PointOpts, RenderPlan, RenderStyle, SampleType, Selection,
    TilerContext, TilerOutputFormat, lookup_tms_or_err,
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
    store.insert("mem://m/s1.tif", make_const_cog(bounds, 10.0));
    store.insert("mem://m/s2.tif", make_const_cog(bounds, 30.0));

    let catalog_json = serde_json::json!([
        { "url": "mem://m/s1.tif", "bbox": bounds, "priority": 1 },
        { "url": "mem://m/s2.tif", "bbox": bounds, "priority": 2 }
    ]);
    let catalog = Arc::new(InMemoryCatalog::from_json_str(&catalog_json.to_string())?);
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = MosaicReader::new(
        ctx,
        catalog,
        MosaicQuery {
            pixel_selection: Selection::Median,
            ..MosaicQuery::default()
        },
    );

    // 1. Mosaic metadata
    let info = reader.info();
    println!(
        "info: bounds={:?} zoom={}..={}",
        info.bounds_wgs84, info.minzoom, info.maxzoom
    );

    // 2. Render an XYZ WebMercatorQuad PNG tile
    let tms = lookup_tms_or_err("WebMercatorQuad")?;
    let tile_box = GeoBox::from_tms_tile(tms, 7, 60, 48, None)?;
    let plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 40.0),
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

    // 3. Sample a point at the mosaic center (median of 10.0 and 30.0 -> 20.0)
    let pt = reader.point(-9.5, 40.5, &PointOpts::default()).await?;
    println!("point(-9.5, 40.5): {:?} (expected 20.0)", pt.values);

    Ok(())
}
