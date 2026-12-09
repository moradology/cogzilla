//! Read a window from a tiled in-memory GeoTIFF and render WebMercatorQuad 10/484/385.
use std::sync::Arc;

use cogzilla_tiler::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64_with_options};
use cogzilla_tiler::{
    CogReader, ColormapName, CrsModel, DatasetReader, GeoBox, MemoryByteStore, OutputFormat,
    ReadOpts, RenderPlan, RenderStyle, SampleType, TilerContext, TilerOutputFormat,
    lookup_tms_or_err,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut grid = GeoTiffGridSpec::uncompressed(16, 16, [-10., 40., -9., 41.], 4326, false);
    grid.options.tile_size = Some(16);
    let values: Vec<_> = (0..256).map(f64::from).collect();
    let bytes = write_geotiff_typed_f64_with_options(&values, 1, SampleType::Uint8, grid);
    let store = MemoryByteStore::new();
    store.insert("mem://gradient.tif", bytes);
    let ctx = Arc::new(TilerContext::new(store, 4 << 20));
    let reader = CogReader::open(ctx, "mem://gradient.tif").await?;
    let info = reader.try_info()?;
    println!(
        "{}×{} pixels covering {:?}",
        info.width, info.height, info.bounds_wgs84
    );

    // The northwest quarter covers the first eight rows and columns at native resolution.
    let window = GeoBox::from_bbox([-10., 40.5, -9.5, 41.], CrsModel::Geographic, 8, 8)?;
    let samples = reader.read(&window, &ReadOpts::default()).await?;
    assert_eq!((samples.width(), samples.height()), (8, 8));
    assert_eq!(samples.band_to_f32(0).unwrap()[63], 119.0);

    let tms = lookup_tms_or_err("WebMercatorQuad")?;
    let tile = GeoBox::from_tms_tile(tms, 10, 484, 385, Some(256))?;
    let plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0., 255.),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let png = reader.render(&tile, &plan).await?;
    assert!(png.bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    println!("Rendered a 256×256 PNG tile ({} bytes)", png.bytes.len());
    Ok(())
}
