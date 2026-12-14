//! CPU benchmark for the two-variable vector-field products and Quantized-Mesh 1.0 terrain.
//!
//! Every row prints the median and mean wall time plus an FNV-1a hash of the output bytes, so two
//! builds can be compared for speed and checked for byte-identical output in one run.
//!
//! `cargo bench -p cogzilla-tiler --bench vector_terrain_bench [-- <name substring>]`

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::vector::quantized_mesh::encode_quantized_mesh;
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_tiler::ortho::OrthoOptions;
use cogzilla_tiler::terrain::{TerrainTileRequest, render_cog_terrain_tile};
use cogzilla_tiler::vector_field::{VectorFieldOpts, finish_vector_field};
use cogzilla_tiler::{
    CogReader, ColormapName, CrsModel, GeoBox, OutputFormat, RenderStyle, TileCoord, TilerContext,
    UvFrame, VectorAlgorithm,
};

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

/// Whether `name` matches the optional command-line filter.
fn selected(name: &str) -> bool {
    std::env::args()
        .skip(1)
        .find(|a| !a.starts_with('-'))
        .is_none_or(|filter| name.contains(&filter))
}

fn bench(name: &str, iters: usize, mut f: impl FnMut() -> Vec<u8>) {
    if !selected(name) {
        return;
    }
    let mut out = Vec::new();
    for _ in 0..iters.div_ceil(5).max(2) {
        out = black_box(f());
    }
    let mut us: Vec<f64> = (0..iters)
        .map(|_| {
            let t = Instant::now();
            black_box(f());
            t.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    us.sort_by(f64::total_cmp);
    let mean = us.iter().sum::<f64>() / iters as f64;
    println!(
        "{name:<44} median {:>10.1} us   mean {:>10.1} us   out {:>8} B   fnv {:016x}",
        us[iters / 2],
        mean,
        out.len(),
        fnv(&out)
    );
}

/// Smooth ridged terrain with a little high-frequency texture, metres.
fn dem(x: f64, y: f64) -> f32 {
    let ridge = 1850.0
        + 920.0 * (x * 5.2 + y * 2.7).sin()
        + 410.0 * (x * 11.0 - y * 8.5).cos()
        + 95.0 * (x * 29.0 + y * 23.0).sin();
    let micro = ((((x * 4096.0) as u32).wrapping_mul(73) ^ ((y * 4096.0) as u32).wrapping_mul(137))
        & 15) as f64
        * 0.4;
    (ridge + micro) as f32
}

fn terrain_kernel() {
    let bounds = [7.03125, 45.703125, 7.734375, 46.40625];
    for grid in [65usize, 129, 257] {
        let h: Vec<f32> = (0..grid * grid)
            .map(|i| {
                dem(
                    (i % grid) as f64 / grid as f64,
                    (i / grid) as f64 / grid as f64,
                )
            })
            .collect();
        for err in [1.0f32, 0.0] {
            let iters = if grid == 257 { 60 } else { 200 };
            bench(
                &format!("qmesh encode grid={grid} max_error={err}"),
                iters,
                || encode_quantized_mesh(&h, grid, bounds, err).unwrap(),
            );
        }
    }
}

fn terrain_tile(rt: &tokio::runtime::Runtime) {
    if !selected("terrain tile e2e grid=65") && !selected("terrain tile e2e grid=257") {
        return;
    }
    let (w, hgt) = (2048u32, 2048u32);
    let bytes = GeoTiffBuilder::new(w, hgt)
        .bounds([6.0, 45.0, 8.0, 47.0])
        .build_f32_fn(1, |_, x, y| {
            dem(f64::from(x) / f64::from(w), f64::from(y) / f64::from(hgt))
        });
    let store = MemoryByteStore::new();
    store.insert("mem://dem.tif", bytes);
    let ctx = Arc::new(TilerContext::new(store, 256 * 1024 * 1024));
    let reader = rt
        .block_on(CogReader::open(Arc::clone(&ctx), "mem://dem.tif"))
        .unwrap();
    let bands = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Viridis,
    };
    let ortho = OrthoOptions::default();
    // WorldCRS84Quad z=9 tiles inside the DEM.
    for grid_size in [65u32, 257] {
        let req = TerrainTileRequest {
            tile: TileCoord::new(9, 532, 125),
            grid_size,
            max_error: 1.0,
            bands: &bands,
            nodata: None,
            unscale: false,
            ortho: &ortho,
        };
        let cogs = [Arc::clone(&reader.cog)];
        bench(&format!("terrain tile e2e grid={grid_size}"), 60, || {
            rt.block_on(render_cog_terrain_tile(&ctx, &cogs, &req))
                .unwrap()
                .unwrap()
                .to_vec()
        });
    }
}

fn vector_fields() {
    // A 256² WebMercator tile around 65°N, 20°W.
    let bbox = [-2_504_688.5, 9_391_357.6, -1_878_516.4, 10_017_529.7];
    let tile = GeoBox::from_bbox(bbox, CrsModel::WEB_MERCATOR, 256, 256).unwrap();
    let cases: [(&str, VectorAlgorithm, CrsModel, UvFrame); 7] = [
        (
            "wind_barbs",
            VectorAlgorithm::WindBarbs,
            CrsModel::WGS84,
            UvFrame::Auto,
        ),
        (
            "quiver",
            VectorAlgorithm::Quiver,
            CrsModel::WGS84,
            UvFrame::Auto,
        ),
        (
            "wind_png",
            VectorAlgorithm::WindPng,
            CrsModel::WGS84,
            UvFrame::Auto,
        ),
        (
            "vorticity",
            VectorAlgorithm::Vorticity,
            CrsModel::WGS84,
            UvFrame::Auto,
        ),
        (
            "shear_strain",
            VectorAlgorithm::ShearStrain,
            CrsModel::WGS84,
            UvFrame::Auto,
        ),
        (
            "wind_barbs grid-relative EPSG:3413",
            VectorAlgorithm::WindBarbs,
            CrsModel::from_epsg(3413).unwrap(),
            UvFrame::Grid,
        ),
        (
            "wind_png grid-relative EPSG:3413",
            VectorAlgorithm::WindPng,
            CrsModel::from_epsg(3413).unwrap(),
            UvFrame::Grid,
        ),
    ];
    for (name, alg, source, frame) in cases {
        let opts = VectorFieldOpts::new(alg, frame, None, None, None, None);
        let halo = opts.halo();
        let grid = if halo > 0 {
            tile.pad_pixels(halo as u32).unwrap()
        } else {
            tile.clone()
        };
        let (w, h) = (grid.width as usize, grid.height as usize);
        let (u, v): (Vec<f32>, Vec<f32>) = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 / 37.0, (i / w) as f32 / 53.0);
                (
                    18.0 * x.sin() + 6.0 * (y * 1.7).cos(),
                    14.0 * (x * 0.6 + y).cos() - 3.0,
                )
            })
            .unzip();
        bench(&format!("vector {name} raw"), 100, || {
            let (mut u, mut v) = (u.clone(), v.clone());
            finish_vector_field(
                &mut u,
                &mut v,
                &grid,
                halo,
                &source,
                &[],
                ColormapName::Viridis,
                true,
                &opts,
                OutputFormat::RawRgba,
            )
            .unwrap()
            .0
            .to_vec()
        });
    }
}

fn main() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    terrain_kernel();
    terrain_tile(&rt);
    vector_fields();
}
