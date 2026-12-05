//! Two contexts that share one GPU backend must not read each other's cached GPU slabs.
//! `cogzilla-py` builds one context per in-memory COG and shares the main context's backend.
#![cfg(feature = "gpu")]
use std::sync::Arc;

use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_raster::{SampleType, TileCoord};
use cogzilla_tiff::geotiff::{
    GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
};
use cogzilla_tiler::{
    CogReader, DatasetReader, RenderPlan, RenderStyle, TilerContext, TilerOutputFormat,
};
use cogzilla_tms::GeoBox;

const URI: &str = "memory://buffer.tif";

fn cog(val: f32) -> Vec<u8> {
    let (w, h) = (512u32, 512u32);
    let raw: Vec<u8> = std::iter::repeat_n(val, (w * h) as usize)
        .flat_map(|v| v.to_le_bytes())
        .collect();
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        SampleType::Float32,
        None,
        None,
        |v| v,
        GeoTiffGridSpec {
            width: w,
            height: h,
            bbox: [-10.0, 40.0, -9.0, 41.0],
            epsg: 4326,
            return_mask: false,
            options: GeoTiffWriteOptions::default(),
        },
    )
    .to_vec()
}

fn ctx_with(bytes: Vec<u8>) -> TilerContext<MemoryByteStore> {
    let store = MemoryByteStore::new();
    store.insert(URI, bytes);
    TilerContext::new(store, 16 * 1024 * 1024)
}

/// Render the z10 Web Mercator tile containing (-9.5, 40.5): the XYZ fast path, which caches
/// GPU slabs by dataset id.
async fn render(ctx: TilerContext<MemoryByteStore>) -> Vec<u8> {
    let reader = CogReader::open(Arc::new(ctx), URI).await.unwrap();
    let (x0, y0, x1, y1) = cogzilla_proj::tile_bounds_3857(TileCoord { z: 10, x: 484, y: 385 });
    let geobox = GeoBox::from_bbox([x0, y0, x1, y1], CrsModel::Epsg3857, 2048, 2048).unwrap();
    let mut plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 200.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    plan.resample = ResampleMode::Lanczos;
    reader.render(&geobox, &plan).await.unwrap().bytes.to_vec()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn contexts_sharing_a_gpu_backend_keep_their_datasets_apart() {
    let main = ctx_with(cog(10.0));
    let Some(shared_gpu) = main.gpu.cloned() else {
        eprintln!("skipping: no GPU adapter");
        return;
    };
    // References, each on its own backend.
    let a_own = render(ctx_with(cog(10.0))).await;
    let b_own = render(ctx_with(cog(190.0))).await;
    assert_ne!(a_own, b_own);

    let mut ctx_a = ctx_with(cog(10.0));
    ctx_a.gpu = cogzilla_tiler::GpuSlot::ready(shared_gpu.clone());
    let mut ctx_b = ctx_with(cog(190.0));
    ctx_b.gpu = cogzilla_tiler::GpuSlot::ready(shared_gpu.clone());
    assert!(render(ctx_a).await == a_own);
    assert!(
        render(ctx_b).await == b_own,
        "second dataset was rendered from the first dataset's cached GPU slabs"
    );
}
