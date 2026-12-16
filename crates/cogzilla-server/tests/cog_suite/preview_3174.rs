use crate::common;
use cogzilla_tiff::{
    fixture::GeoTiffBuilder,
    geotiff::{GeoTiffLayout, GeoTiffSample},
};
use common::{TempDir, get, test_engine};

#[tokio::test]
async fn fractional_preview_3174() {
    let tmp = TempDir::new("preview_3174");
    let engine = test_engine();
    for (row, mode, expected) in [
        (
            vec![1, 1, 1, 1, 201, 201, 201, 201],
            "q1",
            vec![1u8, 1, 1, 201, 201, 201],
        ),
        (vec![1, 1, 1, 3], "average", vec![1, 1, 3]),
    ] {
        let path = tmp.path().join(format!("{mode}.tif"));
        let data = GeoTiffBuilder::new(row.len() as u32, 2).build_raw(
            1,
            GeoTiffSample::U8,
            GeoTiffLayout::Chunky,
            |b| b.extend_from_slice(&row.repeat(2)),
        );
        std::fs::write(&path, data).unwrap();
        let dir = tmp.path().join(format!("{mode}.zarr"));
        let shape = [2, row.len() as u64];
        let lon: Vec<_> = (0..row.len()).map(|i| i as f64 + 0.5).collect();
        cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
            .lat_lon_f64(&[1.5, 0.5], &lon)
            .array_meta(
                "data",
                &shape,
                &shape,
                "uint8",
                &["y", "x"],
                serde_json::json!(0),
                serde_json::json!({}),
            )
            .chunk("data", &[0, 0], row.repeat(2))
            .write_to_dir(&dir);
        for (source, url) in [
            ("cog", path.display().to_string()),
            ("zarr", format!("{}&variable=data", dir.display())),
        ] {
            let q = format!("url={url}&max_size={}&resampling={mode}", expected.len());
            let expected = expected.repeat(2);
            for fmt in ["npy", "png", "tif"] {
                let resp = get(&engine, &format!("/{source}/preview.{fmt}?{q}")).await;
                assert_eq!(resp.status, 200, "{}", String::from_utf8_lossy(&resp.body));
                let pixels: Vec<f32> = match fmt {
                    "npy" => {
                        let parsed = common::parse_npy(&resp.body);
                        if parsed.descr == "<f4" {
                            parsed.as_f32()[..expected.len()].to_vec()
                        } else {
                            common::parse_u8_npy_band0(&resp.body)
                                .into_iter()
                                .map(f32::from)
                                .collect()
                        }
                    }
                    "png" => common::decode_png_rgba(&resp.body)
                        .2
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|p| f32::from(p[0]))
                        .collect(),
                    _ => {
                        let index = cogzilla_tiff::parse_cog(&resp.body).unwrap();
                        let ifd = index.full_res();
                        let (off, len) = ifd.tile_byte_range(0, 0, 0).unwrap();
                        let tile = cogzilla_codec::decode_tile_rows_with_nodata(
                            &resp.body[off as usize..off as usize + len as usize],
                            &ifd.layout,
                            cogzilla_codec::TileNodata {
                                f64: index.nodata_f64,
                                i64: index.nodata_i64,
                                u64: index.nodata_u64,
                            },
                            ifd.height,
                        )
                        .unwrap();
                        (0..expected.len())
                            .map(|i| tile.bands[0].data.get_f32(i))
                            .collect()
                    }
                };
                assert_eq!(
                    pixels,
                    expected.iter().copied().map(f32::from).collect::<Vec<_>>(),
                    "{source} {mode} {fmt}"
                );
            }
            let stats = common::get_ok_json(&engine, &format!("/{source}/statistics?{q}")).await;
            assert_eq!(
                stats["b1"]["sum"].as_f64(),
                Some(expected.iter().map(|&x| f64::from(x)).sum())
            );
        }
    }
}
