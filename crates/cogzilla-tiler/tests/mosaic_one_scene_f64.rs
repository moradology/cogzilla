//! #2031: a one-scene mosaic must return the same `NpyF64` / `RawF64` bytes as `CogReader`.

#![cfg(all(feature = "native-io", feature = "mosaic"))]

use std::sync::Arc;

use cogzilla_catalog::{InMemoryCatalog, SceneEntry};
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord, tile_bounds_3857};
use cogzilla_raster::SampleType;
use cogzilla_tiff::geotiff::{GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};
use cogzilla_tiler::{
    CogReader, DatasetReader, MosaicQuery, MosaicReader, RenderPlan, RenderStyle, TilerContext, TilerOutputFormat,
};
use cogzilla_tms::GeoBox;

#[tokio::test]
async fn one_scene_mosaic_f64_output_matches_cog_reader() {
    let (minx, miny, maxx, maxy) = tile_bounds_3857(TileCoord { z: 4, x: 8, y: 5 });
    let bbox = [minx, miny, maxx, maxy];
    let geobox = GeoBox::from_bbox(bbox, CrsModel::Epsg3857, 256, 256).unwrap();
    for (st, nodata, hole) in [
        (SampleType::Uint8, Some(0.0), 0.0),
        (SampleType::Float32, None, f32::NAN),
        (SampleType::Float64, None, f32::NAN),
    ] {
        // A nodata corner so the mask matters; values stay in range for every type.
        let raw: Vec<u8> = (0..256u32 * 256)
            .map(|i| if i % 256 < 16 && i / 256 < 16 { hole } else { (i % 251 + 1) as f32 * 0.75 })
            .flat_map(f32::to_le_bytes)
            .collect();
        let grid = GeoTiffGridSpec { width: 256, height: 256, bbox, epsg: 3857, return_mask: false, options: GeoTiffWriteOptions::default() };
        let cog_bytes = write_geotiff_typed_f32_chw_with_options(&raw, st, None, nodata, |v| v, grid);

        let uri = format!("mem://one-scene/{st:?}.tif");
        let store = MemoryByteStore::new();
        store.insert(&uri, cog_bytes.to_vec());
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let cog = CogReader::open(Arc::clone(&ctx), &uri).await.unwrap();
        let catalog = Arc::new(InMemoryCatalog::new(vec![SceneEntry { uri: uri.clone(), bbox_3857: bbox, priority: 1 }]));
        let mosaic = MosaicReader::new(ctx, catalog, MosaicQuery::default());

        for format in [OutputFormat::NpyF64, OutputFormat::RawF64] {
            for return_mask in [true, false] {
                let plan = RenderPlan {
                    style: RenderStyle::SingleBand { band_1based: 1, rescale: (0.0, 255.0), colormap: ColormapName::Grayscale },
                    // Nearest: resampled integer NPY rounding differs on mosaic paths (#2059).
                    resample: ResampleMode::Nearest,
                    format: TilerOutputFormat::Raster(format),
                    return_mask,
                    ..RenderPlan::default()
                };
                let want = cog.render(&geobox, &plan).await.unwrap().bytes;
                let got = mosaic.render(&geobox, &plan).await.unwrap().bytes;
                assert!(got == want, "{st:?} {format:?} return_mask={return_mask}: {} vs {} bytes", got.len(), want.len());
            }
        }
    }
}
