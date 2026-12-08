use super::*;
use crate::{OrthoOptions, RenderStyle, TileRequest, TilerContext};
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{ColormapName, ResampleMode};
use cogzilla_pmtiles::PmTilesHeader;

#[test]
fn bake_tiles_are_ascending_and_pruned_to_bounds() {
    let tiles: Vec<_> = bake_tiles([10.0, 10.0, 20.0, 20.0], 0, 6).collect();
    assert!(tiles.windows(2).all(|w| w[0].0 < w[1].0));
    assert_eq!(&tiles[..2], &[(0, TileCoord { z: 0, x: 0, y: 0 }), (4, TileCoord { z: 1, x: 1, y: 0 })]);
    // z6: lon 10..20 → x 33..=35, lat 20..10 → y 28..=30.
    assert_eq!(tiles.iter().filter(|t| t.1.z == 6).count(), 9);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bake_cog_round_trips_every_non_empty_tile_and_omits_empty_ones() {
    let bounds = [10.0, 10.0, 20.0, 20.0];
    let cog = cogzilla_tiff::fixture::GeoTiffBuilder::new(128, 128)
        .bounds(bounds)
        .build_f32_fn(1, |_, x, y| (x + y) as f32);
    let store = MemoryByteStore::new();
    store.insert("mem://ramp.tif", cog);
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);
    let cog = ctx.open_cog("mem://ramp.tif").await.unwrap();
    let render = |tile: TileCoord| {
        let (ctx, cog) = (&ctx, &cog);
        async move {
            let req = TileRequest {
                tile,
                tile_size: 256,
                bands: RenderStyle::SingleBand { band_1based: 1, rescale: (0.0, 254.0), colormap: ColormapName::Viridis },
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawRgba,
                unscale: false,
            };
            match ctx.render_tile_with_ortho(cog, &req, &OrthoOptions::default()).await {
                Ok(b) => Ok(Some(b.to_vec())),
                Err(TilerError::Empty | TilerError::NotFound(_)) => Ok(None),
                Err(e) => Err(e),
            }
        }
    };

    let dir = std::env::temp_dir().join(format!("cogzilla-bake-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ramp.pmtiles");
    let opts = BakeOptions {
        // Widen the bounds so some enumerated tiles fall outside the COG and render empty.
        bounds: [0.0, 0.0, 30.0, 30.0],
        min_zoom: 0,
        max_zoom: 5,
        format: OutputFormat::Png,
        concurrency: 4,
        metadata: json!({"name": "ramp"}),
    };
    let summary = bake_pmtiles(&path, &opts, render).await.unwrap();
    let archive = fs::read(&path).unwrap();
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1, "temp files must be cleaned up");
    fs::remove_dir_all(&dir).unwrap();

    let hdr = PmTilesHeader::parse(&archive).unwrap();
    assert_eq!((hdr.min_zoom, hdr.max_zoom, hdr.tile_type), (0, 5, TileType::Png));
    assert_eq!(hdr.wgs84_bounds(), [0.0, 0.0, 30.0, 30.0]);
    assert_eq!(summary.archive_bytes, archive.len() as u64);
    assert_eq!(hdr.addressed_tiles_count, summary.tiles_written);
    let (mut written, mut empty) = (0, 0);
    for (_, tile) in bake_tiles(opts.bounds, 0, 5) {
        let found = hdr
            .find_tile(tile, |r| Ok(&archive[r.start as usize..r.end as usize]))
            .unwrap()
            .map(|t| archive[t.range().start as usize..t.range().end as usize].to_vec());
        let expected = render(tile).await.unwrap().and_then(|rgba| encode_non_empty(&rgba, opts.format).unwrap());
        if expected.is_some() { written += 1 } else { empty += 1 }
        assert_eq!(found, expected, "tile {tile:?}");
    }
    assert_eq!(written, summary.tiles_written);
    assert!(empty > 0, "bounds should include fully transparent tiles");
    assert_eq!(written + empty, summary.tiles_rendered);
}
