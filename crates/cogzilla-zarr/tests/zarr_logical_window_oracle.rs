//! Empirical Oracle #2: Zarr logical-window, non-self-inverse v3 transpose (`[1,2,0,3]`),
//! missing-chunk fill, and exact 64-bit integer CF `valid_min`/`valid_max`/`valid_range` oracle.

use cogzilla_raster::PixelWindow;
use cogzilla_zarr::fixture::ZarrFixtureBuilder;
use cogzilla_zarr::{ZarrArray, ZarrWindowData};
use serde_json::json;

fn add_v3_1d(
    b: ZarrFixtureBuilder,
    name: &str,
    dtype: &str,
    len: usize,
    raw: Vec<u8>,
    attrs: serde_json::Value,
) -> ZarrFixtureBuilder {
    let sh = [1, len as u64];
    b.array_meta(name, &sh, &sh, dtype, &["y", "x"], json!(0), attrs)
        .chunk(name, &[0, 0], raw)
}

#[tokio::test]
async fn zarr_u64_and_i64_cf_valid_bounds_exact_above_2_pow_53() {
    let two_53: u64 = 1u64 << 53; // 9007199254740992
    let neg_two_53: i64 = -(1i64 << 53);
    let u64_le = |vals: &[u64]| {
        vals.iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let i64_le = |vals: &[i64]| {
        vals.iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    };

    let mut b = ZarrFixtureBuilder::v3();
    b = add_v3_1d(
        b,
        "u64_vmax_exact",
        "uint64",
        3,
        u64_le(&[two_53, two_53 + 1, two_53 + 2]),
        json!({ "valid_max": two_53 }),
    );
    b = add_v3_1d(
        b,
        "u64_vmax_odd",
        "uint64",
        3,
        u64_le(&[two_53, two_53 + 1, two_53 + 2]),
        json!({ "valid_max": two_53 + 1 }),
    );
    b = add_v3_1d(
        b,
        "u64_vrange",
        "uint64",
        5,
        u64_le(&[two_53, two_53 + 1, two_53 + 2, two_53 + 3, two_53 + 4]),
        json!({ "valid_range": [two_53 + 1, two_53 + 3] }),
    );
    b = add_v3_1d(
        b,
        "i64_vmin_odd",
        "int64",
        3,
        i64_le(&[neg_two_53 - 2, neg_two_53 - 1, neg_two_53]),
        json!({ "valid_min": neg_two_53 - 1 }),
    );
    b = add_v3_1d(
        b,
        "u64_max_edge",
        "uint64",
        3,
        u64_le(&[u64::MAX - 2, u64::MAX - 1, u64::MAX]),
        json!({ "valid_max": u64::MAX - 1 }),
    );
    b = add_v3_1d(
        b,
        "i64_frac_bounds",
        "int64",
        5,
        i64_le(&[-2, -1, 0, 1, 2]),
        json!({ "valid_min": -1.5, "valid_max": 1.5 }),
    );
    let store = b.build_memory();

    for (path, expected, msg) in [
        (
            "/u64_vmax_exact",
            &[true, false, false][..],
            "u64 valid_max=2^53 must reject 2^53+1 (not round it to f64)",
        ),
        (
            "/u64_vmax_odd",
            &[true, true, false][..],
            "u64 valid_max=2^53+1 must accept 2^53+1 and reject 2^53+2",
        ),
        (
            "/u64_vrange",
            &[false, true, true, true, false][..],
            "u64 valid_range=[2^53+1, 2^53+3] must be bit-exact",
        ),
        (
            "/i64_vmin_odd",
            &[false, true, true][..],
            "i64 valid_min=-(2^53+1) must reject -(2^53+2) and accept -(2^53+1)",
        ),
        (
            "/u64_max_edge",
            &[true, true, false][..],
            "u64 valid_max=u64::MAX-1 must accept u64::MAX-1 and reject u64::MAX",
        ),
        (
            "/i64_frac_bounds",
            &[false, true, true, true, false][..],
            "fractional valid_min=-1.5 / valid_max=1.5 on i64 must accept [-1,0,1] and reject -2 and 2",
        ),
    ] {
        let arr = ZarrArray::open(&store, path).await.unwrap();
        let win = arr
            .read_cf_window(PixelWindow::new(0..(expected.len() as u32), 0..1).unwrap())
            .await
            .unwrap();
        let got: Vec<bool> = (0..expected.len() as u32)
            .map(|x| win.is_valid(x, 0).unwrap())
            .collect();
        assert_eq!(got, expected, "{msg}");
    }
}

/// Encode a chunk's logical `(ct, cl, cy, cx)` array using Zarr v3 `transpose` order `[1, 2, 0, 3]`:
/// output axis 0 = input axis 1 (l), output axis 1 = input axis 2 (y),
/// output axis 2 = input axis 0 (t), output axis 3 = input axis 3 (x).
fn encode_transposed_chunk_1203(c_shape: [usize; 4], logical: &[i32]) -> Vec<u8> {
    let [ct, cl, cy, cx] = c_shape;
    let mut raw = Vec::with_capacity(ct * cl * cy * cx * 4);
    for l in 0..cl {
        for y in 0..cy {
            for t in 0..ct {
                for x in 0..cx {
                    let idx = ((t * cl + l) * cy + y) * cx + x;
                    raw.extend_from_slice(&logical[idx].to_le_bytes());
                }
            }
        }
    }
    raw
}

#[tokio::test]
async fn zarr_v3_4d_non_self_inverse_transpose_1203_partial_chunks_and_missing_chunk() {
    // Unequal axis lengths: (T=3, L=3, Y=7, X=9), chunk shape (2, 2, 3, 4) -> partial edge chunks on all 4 axes.
    const T: usize = 3;
    const L: usize = 3;
    const Y: usize = 7;
    const X: usize = 9;
    const CT: usize = 2;
    const CL: usize = 2;
    const CY: usize = 3;
    const CX: usize = 4;
    const FILL: i32 = -7777;

    let cell_val = |t: usize, l: usize, y: usize, x: usize| -> i32 {
        (t * 10_000 + l * 1_000 + y * 100 + x) as i32
    };

    let mut b = ZarrFixtureBuilder::v3().meta_file("cube_1203/zarr.json", json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [T, L, Y, X],
        "data_type": "int32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [CT, CL, CY, CX] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": FILL,
        "codecs": [
            { "name": "transpose", "configuration": { "order": [1, 2, 0, 3] } },
            { "name": "bytes", "configuration": { "endian": "little" } }
        ],
        "dimension_names": ["time", "level", "y", "x"],
        "attributes": { "_FillValue": FILL }
    }));

    // Populate all chunks EXCEPT missing inner chunk (t_c=0, l_c=1, y_c=1, x_c=1).
    let missing_chunk = (0usize, 1usize, 1usize, 1usize);
    for tc in 0..T.div_ceil(CT) {
        for lc in 0..L.div_ceil(CL) {
            for yc in 0..Y.div_ceil(CY) {
                for xc in 0..X.div_ceil(CX) {
                    if (tc, lc, yc, xc) == missing_chunk {
                        continue;
                    }
                    let mut logical = vec![FILL; CT * CL * CY * CX];
                    for lt in 0..CT {
                        let t = tc * CT + lt;
                        if t >= T {
                            continue;
                        }
                        for ll in 0..CL {
                            let l = lc * CL + ll;
                            if l >= L {
                                continue;
                            }
                            for ly in 0..CY {
                                let y = yc * CY + ly;
                                if y >= Y {
                                    continue;
                                }
                                for lx in 0..CX {
                                    let x = xc * CX + lx;
                                    if x >= X {
                                        continue;
                                    }
                                    let idx = ((lt * CL + ll) * CY + ly) * CX + lx;
                                    logical[idx] = cell_val(t, l, y, x);
                                }
                            }
                        }
                    }
                    b = b.chunk(
                        "cube_1203",
                        &[tc, lc, yc, xc],
                        encode_transposed_chunk_1203([CT, CL, CY, CX], &logical),
                    );
                }
            }
        }
    }
    let store = b.build_memory();

    let arr = ZarrArray::open(&store, "/cube_1203").await.unwrap();

    // Off-origin window spanning chunk boundaries on BOTH y (1..7, crossing y=3 & y=6)
    // and x (2..9, crossing x=4 & x=8) across ALL (t, l) slices!
    let y0 = 1usize;
    let y1 = 7usize;
    let x0 = 2usize;
    let x1 = 9usize;
    let win_w = x1 - x0;
    let mut saw_missing_cells = 0usize;

    for t in 0..T {
        for l in 0..L {
            let plane = arr
                .select_index("time", t)
                .unwrap()
                .select_index("level", l)
                .unwrap();
            let cf = plane
                .read_cf_window(
                    PixelWindow::new((x0 as u32)..(x1 as u32), (y0 as u32)..(y1 as u32)).unwrap(),
                )
                .await
                .unwrap();
            let ZarrWindowData::I32(vals) = cf.data() else {
                panic!("expected I32 window");
            };
            for y in y0..y1 {
                for x in x0..x1 {
                    let row = y - y0;
                    let col = x - x0;
                    let idx = row * win_w + col;
                    let in_missing = (t / CT, l / CL, y / CY, x / CX) == missing_chunk;
                    if in_missing {
                        saw_missing_cells += 1;
                        assert_eq!(
                            vals[idx], FILL,
                            "missing chunk cell ({t},{l},{y},{x}) must equal FILL"
                        );
                        assert_eq!(
                            cf.is_valid(col as u32, row as u32),
                            Some(false),
                            "missing chunk cell ({t},{l},{y},{x}) must be invalid under _FillValue"
                        );
                    } else {
                        assert_eq!(
                            vals[idx],
                            cell_val(t, l, y, x),
                            "transpose [1,2,0,3] mismatch at ({t},{l},{y},{x})"
                        );
                        assert_eq!(
                            cf.is_valid(col as u32, row as u32),
                            Some(true),
                            "present cell ({t},{l},{y},{x}) must be valid"
                        );
                    }
                }
            }
        }
    }
    assert!(
        saw_missing_cells > 0,
        "window must actually intersect the missing inner chunk"
    );
}

#[tokio::test]
async fn zarr_v3_plain_fill_value_stays_valid_while_v2_fill_value_masks_missing_chunk() {
    let c00: Vec<u8> = [10i32, 11, 20, 21]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();

    // Zarr v3: plain storage fill_value WITHOUT CF _FillValue -> missing chunk cells are VALID.
    let store = ZarrFixtureBuilder::v3()
        .array_meta(
            "v3_plain",
            &[2, 4],
            &[2, 2],
            "int32",
            &["y", "x"],
            json!(-999),
            json!({}),
        )
        .chunk("v3_plain", &[0, 0], c00.clone())
        .build_memory();
    let arr_v3 = ZarrArray::open(&store, "/v3_plain").await.unwrap();
    let cf_v3 = arr_v3
        .read_cf_window(PixelWindow::new(0..4, 0..2).unwrap())
        .await
        .unwrap();
    let ZarrWindowData::I32(vals_v3) = cf_v3.data() else {
        panic!("expected I32");
    };
    assert_eq!(vals_v3, &[10, 11, -999, -999, 20, 21, -999, -999]);
    for row in 0..2u32 {
        for col in 0..4u32 {
            assert_eq!(
                cf_v3.is_valid(col, row),
                Some(true),
                "Zarr v3 plain storage fill_value without CF _FillValue must stay valid at ({col},{row})"
            );
        }
    }

    // Zarr v2: fill_value IS CF nodata -> missing chunk cells are INVALID.
    let v2_store = ZarrFixtureBuilder::v2()
        .array_meta(
            "",
            &[2, 4],
            &[2, 2],
            "<i4",
            &["y", "x"],
            json!(-999),
            json!({}),
        )
        .chunk("", &[0, 0], c00)
        .build_memory();
    let arr_v2 = ZarrArray::open(&v2_store, "/").await.unwrap();
    let cf_v2 = arr_v2
        .read_cf_window(PixelWindow::new(0..4, 0..2).unwrap())
        .await
        .unwrap();
    let ZarrWindowData::I32(vals_v2) = cf_v2.data() else {
        panic!("expected I32");
    };
    assert_eq!(vals_v2, &[10, 11, -999, -999, 20, 21, -999, -999]);
    for row in 0..2u32 {
        for col in 0..4u32 {
            assert_eq!(
                cf_v2.is_valid(col, row),
                Some(col < 2),
                "Zarr v2 fill_value must mask missing chunk at ({col},{row})"
            );
        }
    }
}
