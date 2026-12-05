//! Regression tests for issue #2031: 1-scene `MosaicReader::render` returning raw float32
//! for `NpyF64` / `RawF64` WebMercator XYZ tiles on `uint8` and `float32` COGs.

#![cfg(all(feature = "native-io", feature = "mosaic"))]

use std::sync::Arc;

use cogzilla_catalog::{InMemoryCatalog, SceneEntry};
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::pixel_selection::Selection;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord, tile_bounds_3857};
use cogzilla_raster::SampleType;
use cogzilla_tiff::geotiff::{
    GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
};
use cogzilla_tiler::{
    CogReader, DatasetReader, MosaicQuery, MosaicReader, RenderPlan, RenderStyle, TilerContext,
    TilerOutputFormat,
};
use cogzilla_tms::GeoBox;

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";
const TILE: TileCoord = TileCoord { z: 4, x: 8, y: 5 };
const TILE_SIZE: u32 = 256;

fn make_3857_cog_typed(
    tile: TileCoord,
    dim: u32,
    sample_type: SampleType,
    nodata: Option<f64>,
    pixel_fn: impl Fn(u32, u32) -> f32,
) -> Vec<u8> {
    let (minx, miny, maxx, maxy) = tile_bounds_3857(tile);
    let mut raw = Vec::with_capacity((dim * dim) as usize * 4);
    for y in 0..dim {
        for x in 0..dim {
            raw.extend_from_slice(&pixel_fn(x, y).to_le_bytes());
        }
    }
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        sample_type,
        None,
        nodata,
        |v| v,
        GeoTiffGridSpec {
            width: dim,
            height: dim,
            bbox: [minx, miny, maxx, maxy],
            epsg: 3857,
            return_mask: false,
            options: GeoTiffWriteOptions::default(),
        },
    )
    .to_vec()
}

fn xyz_geobox(tile: TileCoord, dim: u32) -> GeoBox {
    let (minx, miny, maxx, maxy) = tile_bounds_3857(tile);
    GeoBox::from_bbox([minx, miny, maxx, maxy], CrsModel::Epsg3857, dim, dim).unwrap()
}

fn single_band_plan(format: OutputFormat, return_mask: bool) -> RenderPlan {
    RenderPlan {
        style: RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        },
        resample: ResampleMode::Nearest,
        format: TilerOutputFormat::Raster(format),
        return_mask,
        ..RenderPlan::default()
    }
}

async fn make_readers(
    uri: &str,
    cog_bytes: Vec<u8>,
) -> (CogReader<MemoryByteStore>, MosaicReader<MemoryByteStore, InMemoryCatalog>) {
    let (minx, miny, maxx, maxy) = tile_bounds_3857(TILE);
    let store = MemoryByteStore::new();
    store.insert(uri, cog_bytes);
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let cog = CogReader::open(Arc::clone(&ctx), uri).await.unwrap();
    let catalog = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
        uri: uri.to_string(),
        bbox_3857: [minx, miny, maxx, maxy],
        priority: 1,
    }]));
    let mosaic = MosaicReader::new(
        ctx,
        catalog,
        MosaicQuery {
            pixel_selection: Selection::First,
            ..MosaicQuery::default()
        },
    );
    (cog, mosaic)
}

#[tokio::test]
async fn one_scene_mosaic_uint8_npy_f64_and_raw_f64_match_cog_reader() {
    let cog_bytes = make_3857_cog_typed(TILE, TILE_SIZE, SampleType::Uint8, Some(0.0), |x, y| {
        if x < 16 && y < 16 {
            0.0
        } else {
            (((x + y) % 254) + 1) as f32
        }
    });
    let (cog, mosaic) = make_readers("mem://one-scene/u8.tif", cog_bytes).await;
    let geobox = xyz_geobox(TILE, TILE_SIZE);

    // NpyF64 with return_mask = true: valid .npy, 128 + 2 * 256 * 256 * 1 = 131_200 bytes.
    let plan_npy = single_band_plan(OutputFormat::NpyF64, true);
    let cog_npy = cog.render(&geobox, &plan_npy).await.unwrap();
    let mosaic_npy = mosaic.render(&geobox, &plan_npy).await.unwrap();
    assert!(mosaic_npy.bytes.starts_with(NPY_MAGIC));
    assert_eq!(mosaic_npy.bytes.len(), 131_200);
    assert_eq!(mosaic_npy.bytes, cog_npy.bytes);

    // RawF64 with return_mask = true: 256 * 256 * 8 = 524_288 bytes.
    let plan_raw = single_band_plan(OutputFormat::RawF64, true);
    let cog_raw = cog.render(&geobox, &plan_raw).await.unwrap();
    let mosaic_raw = mosaic.render(&geobox, &plan_raw).await.unwrap();
    assert_eq!(mosaic_raw.bytes.len(), 524_288);
    assert_eq!(mosaic_raw.bytes, cog_raw.bytes);

    // return_mask = false for both NpyF64 and RawF64.
    let plan_npy_nomask = single_band_plan(OutputFormat::NpyF64, false);
    let cog_npy_nomask = cog.render(&geobox, &plan_npy_nomask).await.unwrap();
    let mosaic_npy_nomask = mosaic.render(&geobox, &plan_npy_nomask).await.unwrap();
    assert!(mosaic_npy_nomask.bytes.starts_with(NPY_MAGIC));
    assert_eq!(mosaic_npy_nomask.bytes, cog_npy_nomask.bytes);

    let plan_raw_nomask = single_band_plan(OutputFormat::RawF64, false);
    let cog_raw_nomask = cog.render(&geobox, &plan_raw_nomask).await.unwrap();
    let mosaic_raw_nomask = mosaic.render(&geobox, &plan_raw_nomask).await.unwrap();
    assert_eq!(mosaic_raw_nomask.bytes.len(), 524_288);
    assert_eq!(mosaic_raw_nomask.bytes, cog_raw_nomask.bytes);
}

#[tokio::test]
async fn one_scene_mosaic_float32_npy_f64_and_raw_f64_match_cog_reader() {
    let cog_bytes = make_3857_cog_typed(TILE, TILE_SIZE, SampleType::Float32, None, |x, y| {
        if x < 16 && y < 16 {
            f32::NAN
        } else {
            (x as f32) * 0.25 + (y as f32) * 0.5 - 10.0
        }
    });
    let (cog, mosaic) = make_readers("mem://one-scene/f32.tif", cog_bytes).await;
    let geobox = xyz_geobox(TILE, TILE_SIZE);

    // NpyF64 with return_mask = true: valid .npy, 128 + 2 * 256 * 256 * 4 = 524_416 bytes.
    let plan_npy = single_band_plan(OutputFormat::NpyF64, true);
    let cog_npy = cog.render(&geobox, &plan_npy).await.unwrap();
    let mosaic_npy = mosaic.render(&geobox, &plan_npy).await.unwrap();
    assert!(mosaic_npy.bytes.starts_with(NPY_MAGIC));
    assert_eq!(mosaic_npy.bytes.len(), 524_416);
    assert_eq!(mosaic_npy.bytes, cog_npy.bytes);

    // RawF64 with return_mask = true: 256 * 256 * 8 = 524_288 bytes.
    let plan_raw = single_band_plan(OutputFormat::RawF64, true);
    let cog_raw = cog.render(&geobox, &plan_raw).await.unwrap();
    let mosaic_raw = mosaic.render(&geobox, &plan_raw).await.unwrap();
    assert_eq!(mosaic_raw.bytes.len(), 524_288);
    assert_eq!(mosaic_raw.bytes, cog_raw.bytes);

    // return_mask = false for both NpyF64 and RawF64.
    let plan_npy_nomask = single_band_plan(OutputFormat::NpyF64, false);
    let cog_npy_nomask = cog.render(&geobox, &plan_npy_nomask).await.unwrap();
    let mosaic_npy_nomask = mosaic.render(&geobox, &plan_npy_nomask).await.unwrap();
    assert!(mosaic_npy_nomask.bytes.starts_with(NPY_MAGIC));
    assert_eq!(mosaic_npy_nomask.bytes, cog_npy_nomask.bytes);

    let plan_raw_nomask = single_band_plan(OutputFormat::RawF64, false);
    let cog_raw_nomask = cog.render(&geobox, &plan_raw_nomask).await.unwrap();
    let mosaic_raw_nomask = mosaic.render(&geobox, &plan_raw_nomask).await.unwrap();
    assert_eq!(mosaic_raw_nomask.bytes.len(), 524_288);
    assert_eq!(mosaic_raw_nomask.bytes, cog_raw_nomask.bytes);
}

#[tokio::test]
async fn one_scene_mosaic_float64_npy_f64_and_raw_f64_match_cog_reader() {
    let cog_bytes = make_3857_cog_typed(TILE, TILE_SIZE, SampleType::Float64, None, |x, y| {
        if x < 16 && y < 16 {
            f32::NAN
        } else {
            (x as f32) * 1.5 + (y as f32) * 0.125
        }
    });
    let (cog, mosaic) = make_readers("mem://one-scene/f64.tif", cog_bytes).await;
    let geobox = xyz_geobox(TILE, TILE_SIZE);

    let plan_npy = single_band_plan(OutputFormat::NpyF64, true);
    let cog_npy = cog.render(&geobox, &plan_npy).await.unwrap();
    let mosaic_npy = mosaic.render(&geobox, &plan_npy).await.unwrap();
    assert!(mosaic_npy.bytes.starts_with(NPY_MAGIC));
    assert_eq!(mosaic_npy.bytes.len(), 1_048_704);
    assert_eq!(mosaic_npy.bytes, cog_npy.bytes);

    let plan_raw = single_band_plan(OutputFormat::RawF64, true);
    let cog_raw = cog.render(&geobox, &plan_raw).await.unwrap();
    let mosaic_raw = mosaic.render(&geobox, &plan_raw).await.unwrap();
    assert_eq!(mosaic_raw.bytes.len(), 524_288);
    assert_eq!(mosaic_raw.bytes, cog_raw.bytes);
}
