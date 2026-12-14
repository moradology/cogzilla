//! Self-contained `CogReader` example showcasing `cogzilla-tiler`'s single-crate front-door API:
//! open a synthetic in-memory COG, inspect `info()`, render an XYZ `WebMercatorQuad` PNG tile,
//! read a `GeoBox` window, sample a `point()`, and compute `statistics()`.

use std::sync::Arc;

use cogzilla_tiff::geotiff::{GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};
use cogzilla_tiler::{
    CogReader, ColormapName, CrsModel, DatasetReader, DatasetStatsOpts, GeoBox, MemoryByteStore,
    OutputFormat, PointOpts, ReadOpts, RenderPlan, RenderStyle, SampleType, TilerContext,
    TilerOutputFormat, lookup_tms_or_err,
};

fn synthesize_dem_cog(bounds: [f64; 4]) -> Vec<u8> {
    let raw: Vec<u8> = (0..16 * 16)
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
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
    store.insert("mem://dem.tif", synthesize_dem_cog(bounds));
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

    let reader = CogReader::open(ctx, "mem://dem.tif").await?;

    // 1. Dataset metadata
    let info = reader.info();
    println!(
        "info: {}x{} ({} band, {:?}) bounds={:?} zoom={}..={}",
        info.width,
        info.height,
        info.band_count,
        info.sample_type,
        info.bounds_wgs84,
        info.minzoom,
        info.maxzoom
    );

    // 2. Render an XYZ WebMercatorQuad tile with Viridis colormap -> PNG
    let tms = lookup_tms_or_err("WebMercatorQuad")?;
    let tile_box = GeoBox::from_tms_tile(tms, 7, 60, 48, None)?;
    let plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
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

    // 3. Read a typed GeoBox window
    let window = GeoBox::from_bbox(info.bounds_wgs84, CrsModel::WGS84, 16, 16)?;
    let buf = reader.read(&window, &ReadOpts::default()).await?;
    println!(
        "window: {}x{} ({} band)",
        buf.width(),
        buf.height(),
        buf.bands()
    );

    // 4. Sample a point at the dataset center
    let pt = reader.point(-9.5, 40.5, &PointOpts::default()).await?;
    println!("point(-9.5, 40.5): {:?}", pt.values);

    // 5. Compute per-band summary statistics
    let stats = reader.statistics(&DatasetStatsOpts::default()).await?;
    for (band, s) in &stats.bands {
        println!(
            "stats[{band}]: min={:?} max={:?} mean={:?} valid={:.0}%",
            s.min, s.max, s.mean, s.valid_percent
        );
    }

    Ok(())
}
