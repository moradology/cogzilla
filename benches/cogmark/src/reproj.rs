use super::*;
use cogzilla_io::{MemoryByteStore, OpenedCog};
use cogzilla_proj::{CoordPlan, CrsModel, tile_bounds_3857};

/// Keep 512 source columns inside each 256-pixel tile at every zoom. This exercises
/// scaled cubic and prevents low-zoom plans that miss every source pixel (#1573).
pub async fn run(metrics: &mut metrics::Metrics) {
    for z in 2..=8 {
        let tile = TileCoord {
            z,
            x: 41 >> (8 - z),
            y: 99 >> (8 - z),
        };
        let [west, south, east, north] = tile_bounds_3857(tile).to_array();
        let mut datasets = Vec::new();
        for (name, crs, epsg, shift) in [
            ("aligned-control", CrsModel::WEB_MERCATOR, 3857, 0.),
            ("unaligned", CrsModel::WEB_MERCATOR, 3857, 0.5),
            (
                "utm10-to-3857",
                CrsModel::from_epsg(32610).unwrap(),
                32610,
                0.,
            ),
        ] {
            let [w, s, e, n] = if epsg == 3857 {
                [west, south, east, north]
            } else {
                // Enclose the curved tile footprint in source CRS.
                let mut bounds = [
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                ];
                for y in 0..=8 {
                    for x in 0..=8 {
                        let (u, v) = cogzilla_proj::tiles::from_3857(
                            &crs,
                            west + (east - west) * f64::from(x) / 8.,
                            south + (north - south) * f64::from(y) / 8.,
                        );
                        bounds = [
                            bounds[0].min(u),
                            bounds[1].min(v),
                            bounds[2].max(u),
                            bounds[3].max(v),
                        ];
                    }
                }
                bounds
            };
            let dx = (e - w) / 512.;
            let dy = (n - s) / 512.;
            let bounds = [
                w - shift * dx,
                s - (512. - shift) * dy,
                e + (512. - shift) * dx,
                n + shift * dy,
            ];
            let data = fixtures::tiff(bounds, epsg, 0, 1024);
            let index = parse_cog(&data).unwrap();
            let affine = index.full_res().crs_to_pixel;
            let store = MemoryByteStore::new();
            let uri = "mem://reproj.tif";
            store.insert(uri, data);
            let cog = Arc::new(OpenedCog::from_index(epsg as u64, uri, index));
            let ctx = Arc::new(TilerContext::new(store, 4 << 20));
            datasets.push((name, crs, affine, CogReader::from_opened(ctx, cog)));
        }
        let modes = [
            ResampleMode::Nearest,
            ResampleMode::Bilinear,
            ResampleMode::Cubic,
        ];
        let mut samples = vec![Vec::new(); 12];
        for i in metrics::timings(samples.len()) {
            let (_, crs, affine, reader) = &datasets[i / 4];
            if i % 4 == 0 {
                let start = Instant::now();
                let plan = CoordPlan::<256>::build(crs, affine, None, 1024, 1024, tile).unwrap();
                samples[i].push(fixtures::elapsed_us(start));
                assert!(
                    std::hint::black_box(plan)
                        .src_pixel_window(1024, 1024)
                        .is_some()
                );
                let center =
                    cogzilla_proj::tiles::from_3857(crs, (west + east) / 2., (south + north) / 2.);
                let (u, v) = affine.forward(center.0, center.1);
                assert!((0.0..1024.).contains(&u) && (0.0..1024.).contains(&v));
            } else {
                let req = fixtures::tile(tile, 256, modes[i % 4 - 1]);
                let gb = req.geobox();
                if samples[i].is_empty() {
                    let mut raw_plan = req.plan.clone();
                    raw_plan.format = TilerOutputFormat::Raster(OutputFormat::RawF32);
                    let raw = reader.render(&gb, &raw_plan).await.unwrap();
                    let (min, max) = raw
                        .bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                        .filter(|v| v.is_finite())
                        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
                            (lo.min(v), hi.max(v))
                        });
                    assert!(min < max, "empty or constant reprojected tile at z{z}");
                }
                reader.render(&gb, &req.plan).await.unwrap();
                let start = Instant::now();
                let out = reader.render(&gb, &req.plan).await.unwrap();
                samples[i].push(fixtures::elapsed_us(start));
                assert!(out.bytes.starts_with(b"\x89PNG"));
            }
        }
        for (i, times) in samples.into_iter().enumerate() {
            let stage = [
                "coord-plan-build",
                "tile-nearest",
                "tile-bilinear",
                "tile-scaled-cubic",
            ][i % 4];
            metrics.time(&format!("BM-18-z{z}-{}-{stage}", datasets[i / 4].0), times);
        }
    }
}
