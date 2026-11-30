//! Minimal `CogReader<MemoryByteStore>` example: synthesize a 1-band GeoTIFF in memory,
//! read a typed `(C, H, W)` [`RasterBuffer`], and render a PNG tile.

use std::sync::Arc;

use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::geotiff::{GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};
use cogzilla_kernel::{ColormapName, OutputFormat};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tiler::{
    CogReader, DatasetReader, ReadOpts, RenderPlan, RenderStyle, TilerContext, TilerOutputFormat,
};
use cogzilla_tms::GeoBox;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let raw: Vec<u8> = (0..16 * 16)
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    let tif = write_geotiff_typed_f32_chw_with_options(
        &raw,
        16,
        16,
        SampleType::Float32,
        None,
        bounds,
        4326,
        false,
        None,
        |v| v,
        GeoTiffWriteOptions::default(),
    );

    let store = MemoryByteStore::new();
    store.insert("mem://dem.tif", tif.to_vec());
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

    let reader = CogReader::open(ctx, "mem://dem.tif").await?;
    let geobox = GeoBox::from_bbox(bounds, CrsModel::Geographic, 16, 16)?;
    let buf = reader.read(&geobox, &ReadOpts::default()).await?;
    let png = reader
        .render(
            &geobox,
            &RenderPlan::new(
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 255.0),
                    colormap: ColormapName::Viridis,
                },
                TilerOutputFormat::Raster(OutputFormat::Png),
            ),
        )
        .await?;

    println!("COG {}x{} -> {} bytes ({})", buf.width(), buf.height(), png.bytes.len(), png.content_type);
    Ok(())
}
