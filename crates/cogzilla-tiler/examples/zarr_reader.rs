//! Self-contained `ZarrReader` example showcasing `cogzilla-tiler`'s single-crate front-door API:
//! open an in-memory Zarr v2 dataset, inspect `info()`, render an XYZ `WebMercatorQuad` PNG tile,
//! and sample a `point()`.

use std::sync::Arc;

use cogzilla_tiler::{
    ColormapName, DatasetReader, GeoBox, MemoryByteStore, OutputFormat, PointOpts, RenderPlan,
    RenderStyle, TilerContext, TilerOutputFormat, ZarrOpenOpts, lookup_tms_or_err,
};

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
    store.insert(
        format!("{prefix}/.zmetadata"),
        zmetadata.to_string().into_bytes(),
    );
    let data: Vec<u8> = (0..16)
        .flat_map(|i| (20.0f32 + i as f32).to_le_bytes())
        .collect();
    store.insert(format!("{prefix}/temp/0.0"), data);
    let lats: Vec<u8> = [41.0f64, 40.7, 40.3, 40.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    store.insert(format!("{prefix}/lat/0"), lats);
    let lons: Vec<u8> = [-10.0f64, -9.7, -9.3, -9.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    store.insert(format!("{prefix}/lon/0"), lons);
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let store = MemoryByteStore::new();
    insert_minimal_zarr_v2(&store, "mem://climate.zarr");
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

    let reader = ctx
        .open_zarr(
            "mem://climate.zarr",
            Some("temp"),
            None,
            &ZarrOpenOpts::default(),
        )
        .await?;

    // 1. Dataset metadata
    let info = reader.info();
    println!(
        "info: {}x{} ({} band, {:?}) bounds={:?}",
        info.width, info.height, info.band_count, info.sample_type, info.bounds_wgs84
    );

    // 2. Render an XYZ WebMercatorQuad PNG tile
    let tms = lookup_tms_or_err("WebMercatorQuad")?;
    let tile_box = GeoBox::from_tms_tile(tms, 7, 60, 48, None)?;
    let plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (20.0, 35.0),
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

    // 3. Sample a point at the dataset center
    let pt = reader.point(-9.5, 40.5, &PointOpts::default()).await?;
    println!("point(-9.5, 40.5): {:?}", pt.values);

    Ok(())
}
