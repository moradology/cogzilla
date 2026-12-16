use crate::common::{TempDir, get, parse_npy, test_engine};
use cogzilla_raster::SampleType::*;
use cogzilla_tiff::fixture::GeoTiffBuilder;

const ORDER: [(&str, [u8; 8], u8); 3] = [
    ("q1", [1, 1, 1, 1, 201, 201, 201, 201], 201),
    ("q3", [201, 201, 201, 201, 1, 1, 1, 1], 1),
    ("med", [201, 201, 201, 201, 1, 201, 201, 201], 1),
];

#[tokio::test]
async fn cog_bbox_native_footprints() {
    let tmp = TempDir::new("cog_3219");
    let engine = test_engine();
    for (mode, row, want) in ORDER {
        let path = tmp.path().join(format!("{mode}.tif"));
        std::fs::write(
            &path,
            GeoTiffBuilder::new(8, 8).build_typed_f64(Uint8, 1, &row.map(f64::from).repeat(8)),
        )
        .unwrap();
        let resp = get(
            &engine,
            &format!(
                "/cog/bbox/0,0,8,8/6x6.npy?url={}&resampling={mode}&return_mask=false",
                path.display()
            ),
        )
        .await;
        assert_eq!(resp.status, 200);
        let npy = parse_npy(&resp.body);
        assert_eq!(npy.body.len(), 36);
        for line in npy.body.chunks_exact(6) {
            assert_eq!(line[3], want, "{mode}");
        }
    }
}

#[tokio::test]
async fn cog_bbox_integer_average() {
    let tmp = TempDir::new("avg_3219");
    let engine = test_engine();
    for (kind, bytes) in [
        (Uint8, 1),
        (Int8, 1),
        (Uint16, 2),
        (Int16, 2),
        (Uint32, 4),
        (Int32, 4),
    ] {
        let path = tmp.path().join(format!("{kind:?}.tif"));
        std::fs::write(
            &path,
            GeoTiffBuilder::new(4, 4).build_typed_f64(kind, 1, &[1., 1., 1., 3.].repeat(4)),
        )
        .unwrap();
        let resp = get(
            &engine,
            &format!(
                "/cog/bbox/0,0,4,4/3x3.npy?url={}&resampling=average&return_mask=false",
                path.display()
            ),
        )
        .await;
        assert_eq!(resp.status, 200);
        let expected: Vec<_> = [1u32, 1, 3]
            .repeat(3)
            .into_iter()
            .flat_map(|v| v.to_le_bytes().into_iter().take(bytes))
            .collect();
        assert_eq!(parse_npy(&resp.body).body, expected, "{kind:?}");
    }
}

async fn zarr_case(dtype: &str, mode: &str, row: &[u8], size: usize, want: u8) {
    let tmp = TempDir::new(&format!("{dtype}_{mode}_3219"));
    let engine = test_engine();
    let dir = tmp.path().join("data.zarr");
    let n = row.len();
    let shape = [n as u64; 2];
    let lon: Vec<_> = (0..n).map(|i| i as f64 + 0.5).collect();
    let lat: Vec<_> = lon.iter().copied().rev().collect();
    let encode = |v: u8| match dtype {
        "float64" => f64::from(v).to_le_bytes().to_vec(),
        _ => u32::from(v).to_le_bytes().to_vec(),
    };
    cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
        .lat_lon_f64(&lat, &lon)
        .array_meta(
            "data",
            &shape,
            &shape,
            dtype,
            &["y", "x"],
            serde_json::json!(0),
            serde_json::json!({}),
        )
        .chunk(
            "data",
            &[0, 0],
            row.repeat(n)
                .into_iter()
                .flat_map(encode)
                .collect::<Vec<_>>(),
        )
        .write_to_dir(&dir);
    for route in [
        format!("bbox/0,0,{n},{n}/{size}x{size}.npy?"),
        format!("preview.npy?max_size={size}&"),
    ] {
        let resp = get(
            &engine,
            &format!(
                "/zarr/{route}url={}&variable=data&resampling={mode}&return_mask=false",
                dir.display()
            ),
        )
        .await;
        assert_eq!(resp.status, 200, "{}", String::from_utf8_lossy(&resp.body));
        let npy = parse_npy(&resp.body);
        let value = encode(want);
        assert_eq!(npy.body.len(), size * size * value.len());
        for (i, pixel) in npy.body.chunks_exact(value.len()).enumerate() {
            if n == 4 || i % size == 3 {
                assert_eq!(pixel, value, "{route} {dtype} {mode} pixel {i}");
            }
        }
    }
}

#[tokio::test]
async fn zarr_wide_native_footprints() {
    for dtype in ["int32", "float64"] {
        for (mode, row, want) in ORDER {
            zarr_case(dtype, mode, &row, 6, want).await;
        }
    }
}

#[tokio::test]
async fn zarr_integer_rounding() {
    for dtype in ["int32", "uint32"] {
        for mode in ["average", "rms"] {
            zarr_case(dtype, mode, &[1, 2, 1, 2], 2, 2).await;
        }
        zarr_case(dtype, "sum", &[1; 4], 3, 2).await;
    }
}
