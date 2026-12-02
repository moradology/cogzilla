//! Self-contained `cogzilla-tiler` example:
//! builds a tiny in-memory GeoTIFF with `cogzilla_tiff`, opens it via `CogReader` +
//! `MemoryByteStore`, prints metadata (`try_info()` / `info()`), reads a small `GeoBox` window,
//! and renders a PNG preview.

use std::sync::Arc;

use cogzilla_tiff::geotiff::{
    GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
};
use cogzilla_tiler::{
    CogReader, ColormapName, CrsModel, DatasetReader, GeoBox, MemoryByteStore, OutputFormat,
    ReadOpts, RenderPlan, RenderStyle, SampleType, TilerContext, TilerOutputFormat,
};

fn build_synthetic_geotiff(bounds: [f64; 4], width: u32, height: u32) -> Vec<u8> {
    let mut raw = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for row in 0..height {
        for col in 0..width {
            let elevation = (row * width + col) as f32;
            raw.extend_from_slice(&elevation.to_le_bytes());
        }
    }
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        SampleType::Float32,
        None,
        None,
        |v| v,
        GeoTiffGridSpec {
            width,
            height,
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
    let bounds = [-122.5, 37.5, -122.0, 38.0];
    let store = MemoryByteStore::new();
    store.insert("mem://preview.tif", build_synthetic_geotiff(bounds, 16, 16));

    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://preview.tif").await?;

    // 1. Inspect metadata (explicit fallible `try_info()` and infallible `info()`).
    let info = reader.try_info()?;
    assert_eq!(info.bounds_wgs84, reader.info().bounds_wgs84);
    println!(
        "metadata: {}x{}, {} band(s), {:?}, crs={:?}, bounds={:?}, zoom={}..={}",
        info.width,
        info.height,
        info.band_count,
        info.sample_type,
        info.crs,
        info.bounds_wgs84,
        info.minzoom,
        info.maxzoom,
    );

    // 2. Read a small 8x8 window over the dataset bounds.
    let window = GeoBox::from_bbox(info.bounds_wgs84, CrsModel::Geographic, 8, 8)?;
    let raster = reader.read(&window, &ReadOpts::default()).await?;
    println!(
        "window: {}x{} ({} band)",
        raster.width(),
        raster.height(),
        raster.bands()
    );

    // 3. Render a PNG preview of the full extent with the Viridis colormap.
    let preview_box = GeoBox::from_bbox(info.bounds_wgs84, CrsModel::Geographic, 32, 32)?;
    let plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let png = reader.render(&preview_box, &plan).await?;
    assert_eq!(png.content_type, "image/png");
    assert!(
        png.bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "rendered preview must be a valid PNG"
    );
    println!(
        "preview: {} bytes ({}, path={})",
        png.bytes.len(),
        png.content_type,
        png.path
    );

    Ok(())
}
