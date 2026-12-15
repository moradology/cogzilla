use super::*;
use crate::{OrthoOptions, RenderStyle, TileRequest, TilerContext};
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{ColormapName, ResampleMode};
use cogzilla_pmtiles::PmTilesHeader;

#[test]
fn bake_tiles_are_ascending_and_pruned_to_bounds() {
    let tiles: Vec<_> = bake_tiles([10.0, 10.0, 20.0, 20.0], 0, 6).collect();
    assert!(tiles.windows(2).all(|w| w[0].0 < w[1].0));
    assert_eq!(
        &tiles[..2],
        &[(0, TileCoord::new(0, 0, 0)), (4, TileCoord::new(1, 1, 0))]
    );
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
                bands: RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 254.0),
                    colormap: ColormapName::Viridis,
                },
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawRgba,
                unscale: false,
            };
            match ctx
                .render_tile_with_ortho(cog, &req, &OrthoOptions::default())
                .await
            {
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
        return_mask: true,
        force_colour: false,
        concurrency: 4,
        metadata: json!({"name": "ramp"}),
    };
    let summary = bake_pmtiles(&path, &opts, render).await.unwrap();
    let archive = fs::read(&path).unwrap();
    assert_eq!(
        fs::read_dir(&dir).unwrap().count(),
        1,
        "temp files must be cleaned up"
    );
    fs::remove_dir_all(&dir).unwrap();

    let hdr = PmTilesHeader::parse(&archive).unwrap();
    assert_eq!(
        (hdr.min_zoom, hdr.max_zoom, hdr.tile_type),
        (0, 5, TileType::Png)
    );
    assert_eq!(hdr.wgs84_bounds(), [0.0, 0.0, 30.0, 30.0]);
    assert_eq!(summary.archive_bytes, archive.len() as u64);
    assert_eq!(hdr.addressed_tiles_count, summary.tiles_written);
    let (mut written, mut empty) = (0, 0);
    for (_, tile) in bake_tiles(opts.bounds, 0, 5) {
        let found = hdr
            .find_tile(tile, |r| Ok(&archive[r.start as usize..r.end as usize]))
            .unwrap()
            .map(|t| archive[t.range().start as usize..t.range().end as usize].to_vec());
        let expected = render(tile).await.unwrap().and_then(|rgba| {
            encode_non_empty(&rgba, opts.format, opts.return_mask, opts.force_colour).unwrap()
        });
        if expected.is_some() {
            written += 1
        } else {
            empty += 1
        }
        assert_eq!(found, expected, "tile {tile:?}");
    }
    assert_eq!(written, summary.tiles_written);
    assert!(empty > 0, "bounds should include fully transparent tiles");
    assert_eq!(written + empty, summary.tiles_rendered);
}

#[test]
fn lazy_hilbert_walk_matches_sorted_enumeration() {
    for bounds in [
        [-180.0, -85.0, 180.0, 85.0],
        [10.0, 10.0, 20.0, 20.0],
        [-75.3, -40.0, 3.1, 61.0],
    ] {
        let lazy: Vec<_> = bake_tiles(bounds, 0, 4).collect();
        let mut sorted = Vec::new();
        for z in 0..=4u8 {
            let n = f64::from(1u32 << z);
            let col = |lon: f64| ((lon + 180.0) / 360.0 * n).clamp(0.0, n - 1.0) as u32;
            let row = |lat: f64| {
                let lat = lat
                    .clamp(-WEB_MERCATOR_MAX_LAT, WEB_MERCATOR_MAX_LAT)
                    .to_radians();
                ((1.0 - lat.tan().asinh() / std::f64::consts::PI) / 2.0 * n).clamp(0.0, n - 1.0)
                    as u32
            };
            let mut zs: Vec<_> = (row(bounds[3])..=row(bounds[1]))
                .flat_map(|y| (col(bounds[0])..=col(bounds[2])).map(move |x| (x, y)))
                .map(|(x, y)| (zxy_to_tile_id(z, x, y).unwrap(), TileCoord::new(z, x, y)))
                .collect();
            zs.sort_unstable_by_key(|t| (t.0, t.1.x, t.1.y));
            sorted.extend(zs);
        }
        assert_eq!(lazy, sorted, "{bounds:?}");
        assert!(lazy.windows(2).all(|w| w[0].0 < w[1].0));
    }
}

#[test]
fn antimeridian_bounds_visit_both_sides_and_normalize_header() {
    for bounds in [[170.0, -20.0, 190.0, 0.0], [-190.0, -20.0, -170.0, 0.0]] {
        let z4: Vec<_> = bake_tiles(bounds, 4, 4).map(|t| (t.1.x, t.1.y)).collect();
        assert!(z4.windows(2).all(|w| w[0] != w[1]));
        let mut xy = z4.clone();
        xy.sort_unstable();
        assert_eq!(xy, vec![(0, 8), (15, 8)], "{bounds:?}");
        assert_eq!(normalized_bounds(bounds), [-180.0, -20.0, 180.0, 0.0]);
    }
    assert_eq!(
        normalized_bounds([190.0, -95.0, 200.0, 95.0]),
        [-170.0, -90.0, -160.0, 90.0]
    );
    assert_eq!(
        normalized_bounds([-200.0, 0.0, 200.0, 1.0]),
        [-180.0, 0.0, 180.0, 1.0]
    );
}

#[test]
fn temp_files_are_exclusive_and_unique() {
    let dir = std::env::temp_dir().join(format!("cogzilla-bake-tmp-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let out = dir.join("a.pmtiles");
    let mut cleanup = TempFiles(Vec::new());
    let (_, p1) = create_unique_temp(&out, "a.pmtiles", "out", &mut cleanup).unwrap();
    let (_, p2) = create_unique_temp(&out, "a.pmtiles", "out", &mut cleanup).unwrap();
    assert_ne!(p1, p2);
    assert_eq!(cleanup.0, vec![p1, p2]);
    drop(cleanup);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn bake_unmasked_nodata_is_opaque_black_instead_of_skipped() {
    let empty = [0; 4];
    assert!(
        encode_non_empty(&empty, OutputFormat::Png, true, false)
            .unwrap()
            .is_none()
    );
    let png = encode_non_empty(&empty, OutputFormat::Png, false, false)
        .unwrap()
        .unwrap();
    assert_eq!(crate::decode_png_rgba(&png).unwrap().2, [0, 0, 0, 255]);
}
