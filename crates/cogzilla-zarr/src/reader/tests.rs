use super::*;
use crate::fixture::{ZarrFixtureBuilder, codec, little_endian_bytes};
use crate::{ChunkKeyEncoding, Endianness, MemoryStore, ZarrVersion};
use serde_json::json;
use std::collections::HashMap;
use std::sync::atomic::Ordering::Relaxed;

/// Decoded-chunk cache methods backed by the store's `decoded` map.
macro_rules! decoded_map_cache {
    () => {
        fn has_decoded_chunk_cache(&self) -> bool {
            true
        }
        fn get_decoded_chunk_at(
            &self,
            key: &str,
            _token: crate::DecodedChunkToken,
        ) -> Option<Arc<crate::ValidatedChunkEntry>> {
            self.decoded.lock().unwrap().get(key).cloned()
        }
        fn put_decoded_chunk_at(
            &self,
            key: &str,
            _token: crate::DecodedChunkToken,
            entry: Arc<crate::ValidatedChunkEntry>,
        ) {
            self.decoded.lock().unwrap().insert(key.to_string(), entry);
        }
    };
}

fn make_2d_meta(
    h: u64,
    w: u64,
    ch: u64,
    cw: u64,
    dtype: SampleType,
    fill: Option<f64>,
) -> ArrayMeta {
    ArrayMeta {
        version: ZarrVersion::V3,
        shape: vec![h, w],
        chunk_shape: vec![ch, cw],
        dtype,
        string_dtype: None,
        endianness: Endianness::Little,
        fill_value: fill,
        fill_value_typed: None,
        codecs: vec![crate::fixture::little_endian_bytes()],
        chunk_key: ChunkKeyEncoding::Default { separator: '/' },
        dimension_names: Some(vec![Some("y".into()), Some("x".into())]),
        attributes: Default::default(),
        unreadable: None,
        cf_unsigned: false,
        stage_plan: None,
    }
}

fn window_reference_zstd_chunk(byte: u8, decoded_bytes: u32) -> Vec<u8> {
    const BLOCK_BYTES: u32 = 128 * 1024;
    // A single-segment Zstd frame with a four-byte content size and run-length blocks.
    let mut encoded = vec![0x28, 0xb5, 0x2f, 0xfd, 0xa0];
    encoded.extend_from_slice(&decoded_bytes.to_le_bytes());
    let block_count = decoded_bytes / BLOCK_BYTES;
    for block in 1..=block_count {
        let header = (BLOCK_BYTES << 3) | 0b10 | u32::from(block == block_count);
        encoded.extend_from_slice(&header.to_le_bytes()[..3]);
        encoded.push(byte);
    }
    encoded
}

async fn check_packed_validity(
    dtype: &str,
    attrs: serde_json::Value,
    bytes: Vec<u8>,
    expected: &[bool],
) {
    let n = expected.len();
    let shape = [1, 1, n as u64];
    let fill = if dtype == "complex64" {
        json!([0, 0])
    } else {
        json!(0)
    };
    let store = ZarrFixtureBuilder::v3()
        .array_meta("a", &shape, &shape, dtype, &["time", "y", "x"], fill, attrs)
        .chunk("a", &[0, 0, 0], bytes)
        .build_memory();
    let array = crate::ZarrArray::open(&store, "a")
        .await
        .unwrap()
        .select_index("time", 0)
        .unwrap();
    let cf = array
        .read_cf_window(PixelWindow::new(0..n as u32, 0..1).unwrap())
        .await
        .unwrap();
    let meta = array.meta();
    if meta.dtype.is_complex() {
        assert!(meta.nodata_values().is_empty());
        assert_eq!(meta.effective_nodata(), None);
    }
    let dims = arrange_dims(meta).unwrap();
    let spatial = ChunkWindowRequest::new("a", meta, 0, 0, n as u32, 1)
        .with_slices(&dims, &[(0, 0)])
        .read_chunk_window(&store)
        .await
        .unwrap();
    let band = &spatial.blocks[0].as_ref().unwrap().data;
    let slices = [TemporalSlice {
        slice_idx: 0,
        t_val: 0.0,
        duration_days: 1.0,
        is_last: true,
    }];
    let plan = TemporalChunkPlan::new(meta, &dims, 0, &[], &slices, None, false).unwrap();
    let raw = store.get("a/c/0/0/0").await.unwrap().unwrap();
    let native = decode_chunk_bytes(meta, &raw, "a/c/0/0/0").unwrap();
    let spatial_mask: Vec<_> = (0..n).map(|i| band.sample(i).unwrap().valid).collect();
    let temporal_mask: Vec<_> = (0..n)
        .map(|i| !plan.decode_sample(&native, 0, 0, i).is_nan())
        .collect();
    assert_eq!(cf.validity().unwrap(), expected, "{dtype} CF window");
    assert_eq!(spatial_mask, expected, "{dtype} spatial");
    assert_eq!(temporal_mask, expected, "{dtype} temporal");
}

#[tokio::test]
async fn complex_missing_value_is_one_pair_across_readers() {
    for missing in [json!([3, 4]), json!([[3, 4]])] {
        let bytes = [3.0f32, 4.0, 3.0, 0.0, 4.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        check_packed_validity(
            "complex64",
            json!({"missing_value": missing}),
            bytes,
            &[false, true, true],
        )
        .await;
    }
}

#[tokio::test]
async fn int16_missing_value_must_be_exact_across_readers() {
    let near_one = 1.0 + 2f64.powi(-25);
    let bytes: Vec<_> = [1i16, 2].into_iter().flat_map(i16::to_le_bytes).collect();
    check_packed_validity(
        "int16",
        json!({"missing_value": near_one}),
        bytes.clone(),
        &[true, true],
    )
    .await;
    check_packed_validity(
        "int16",
        json!({"missing_value": [near_one, 2]}),
        bytes,
        &[true, false],
    )
    .await;
}

#[tokio::test]
async fn overflowing_float_sentinel_keeps_stored_infinity_across_readers() {
    let bytes = [f32::INFINITY, f32::NAN]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    check_packed_validity(
        "float32",
        json!({"missing_value": 1e39}),
        bytes,
        &[true, false],
    )
    .await;
    let bytes = [half::f16::INFINITY, half::f16::NAN]
        .into_iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    check_packed_validity(
        "float16",
        json!({"missing_value": 65520}),
        bytes,
        &[true, false],
    )
    .await;
}

#[tokio::test]
async fn wide_integer_missing_values_and_bounds_are_exact_across_readers() {
    let signed = -(1i64 << 55);
    let unsigned = 1u64 << 63;
    let bytes = [signed, signed - 1, signed - 2, signed - 3]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    check_packed_validity(
        "int64",
        json!({"missing_value": signed - 1, "valid_min": signed - 2}),
        bytes,
        &[true, false, true, false],
    )
    .await;
    let bytes = [unsigned, unsigned + 1, unsigned + 2, unsigned + 3]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
    check_packed_validity(
        "uint64",
        json!({"missing_value": unsigned + 1, "valid_max": unsigned + 2}),
        bytes,
        &[true, false, true, false],
    )
    .await;
}

#[tokio::test]
async fn temporal_thresholds_use_exact_packed_values_and_interval_days() {
    use crate::sel::{CfCalendar, CfTimeUnits};
    use crate::temporal::{TrendUnit, normalize_temporal_slices};

    async fn reduce(
        op: TemporalOp,
        threshold: f64,
        first: i64,
        fill: i64,
        times: &[f64],
        step_seconds: f64,
    ) -> f64 {
        let meta = ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [times.len(), 1, 1],
            "data_type": "int64", "fill_value": fill, "dimension_names": ["time", "y", "x"],
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 1, 1]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
        }))
        .unwrap();
        let cf = CfTimeUnits {
            step_seconds,
            ref_days: 0,
            ref_sec_of_day: 0,
            ref_fraction: 0.,
            calendar: CfCalendar::NoLeap,
        };
        let times: Vec<_> = times.iter().copied().enumerate().collect();
        let slices = normalize_temporal_slices(&times, TrendUnit::Year, Some(&cf)).unwrap();
        let mut store = MemoryStore::new();
        store.insert("v/c/0/0/0", first.to_le_bytes().to_vec());
        let dims = crate::select::arrange_dims(&meta).unwrap();
        TemporalWindowRequest::new(
            "v",
            &meta,
            &dims,
            op,
            &slices,
            PixelWindow::new(0..1, 0..1).unwrap(),
        )
        .with_params(TemporalParams {
            threshold: Some(threshold),
            ..Default::default()
        })
        .read_temporal_window(&store)
        .await
        .unwrap()
        .sample_f64_checked(0, 0)
    }

    let exact = 9_007_199_254_740_993;
    assert_eq!(
        reduce(
            TemporalOp::CountAbove,
            9_007_199_254_740_992.,
            exact,
            exact,
            &[0.],
            1.
        )
        .await,
        1.
    );
    assert_eq!(
        reduce(
            TemporalOp::CountBelow,
            -9_007_199_254_740_992.,
            -exact,
            -exact,
            &[0., 1.],
            1.
        )
        .await,
        2.
    );
    // Descending interval starts [5, 2, 0] cover [3, 3, 2] days.
    assert_eq!(
        reduce(TemporalOp::DegreeDays, 10., 14, 11, &[5., 2., 0.], 86400.).await,
        17.
    );
    let hourly: Vec<_> = (0..24).rev().map(f64::from).collect();
    let daily = reduce(TemporalOp::DegreeDays, 10., 11, 11, &[0.], 86400.).await;
    assert_eq!(daily, 1.);
    assert_eq!(
        reduce(TemporalOp::DegreeDays, 10., 11, 11, &[0.], 1.).await,
        daily
    );
    assert!(
        (reduce(TemporalOp::DegreeDays, 10., 11, 11, &hourly, 3600.).await - daily).abs() < 1e-14
    );
}

#[tokio::test]
async fn window_read_matches_serial_reference() {
    use serde_json::json;

    let _test = crate::decode_pool::TEST_LOCK.lock().await;

    const CHUNK_SIDE: u32 = 512;
    const ARRAY_SIDE: u32 = 4 * CHUNK_SIDE;
    const MISSING_SLOT: usize = 5;
    const CORRUPT_SLOT: usize = 11;

    let bytes_codec = json!({"name": "bytes", "configuration": {"endian": "little"}});
    let chunk_codecs = json!([bytes_codec, {"name": "zstd", "configuration": {"level": 3}}]);
    let make_meta = |chunk_side, codecs| {
        ArrayMeta::from_v3_value(&json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [ARRAY_SIDE, ARRAY_SIDE],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [chunk_side, chunk_side]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "dimension_names": ["y", "x"],
            "fill_value": -9999.0,
            "attributes": {"_FillValue": -9999.0},
            "codecs": codecs,
        }))
        .unwrap()
    };
    let inner_meta = make_meta(CHUNK_SIDE, chunk_codecs.clone());
    let sharded_meta = make_meta(
        ARRAY_SIDE,
        json!([{
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [CHUNK_SIDE, CHUNK_SIDE],
                "codecs": chunk_codecs,
                "index_codecs": [bytes_codec],
                "index_location": "end",
            }
        }]),
    );

    let mut payloads = Vec::new();
    let mut reference = Vec::new();
    let mut keys = Vec::new();
    for slot in 0..16 {
        let key = format!(
            "arr/{}",
            inner_meta.chunk_key(&[(slot / 4) as u64, (slot % 4) as u64])
        );
        let raw = (slot != MISSING_SLOT)
            .then(|| window_reference_zstd_chunk(0x40 + slot as u8, 4 * CHUNK_SIDE * CHUNK_SIDE));
        reference.push(raw.as_ref().map(|raw| {
            let bytes = decode_chunk_bytes(&inner_meta, raw, &key).unwrap();
            bytes_to_decoded_band(
                &bytes,
                ChunkBlockDims {
                    tile_w: CHUNK_SIDE,
                    tile_h: CHUNK_SIDE,
                    valid_w: CHUNK_SIDE,
                    valid_h: CHUNK_SIDE,
                },
                &PackedValidity::from_meta(&inner_meta, None),
            )
        }));
        payloads.push(raw);
        keys.push(key);
    }

    let make_store = |sharded: bool, payloads: &[Option<Vec<u8>>]| {
        let mut store = MemoryStore::new();
        if sharded {
            let mut shard = Vec::new();
            let mut index = Vec::new();
            for raw in payloads {
                let (offset, len) = match raw {
                    Some(raw) => (shard.len() as u64, raw.len() as u64),
                    None => (u64::MAX, u64::MAX),
                };
                index.extend_from_slice(&offset.to_le_bytes());
                index.extend_from_slice(&len.to_le_bytes());
                if let Some(raw) = raw {
                    shard.extend_from_slice(raw);
                }
            }
            shard.extend_from_slice(&index);
            store.insert(format!("arr/{}", sharded_meta.chunk_key(&[0, 0])), shard);
        } else {
            for (key, raw) in keys.iter().zip(payloads) {
                if let Some(raw) = raw {
                    store.insert(key, raw.clone());
                }
            }
        }
        store
    };

    let mut damaged = payloads.clone();
    damaged[CORRUPT_SLOT] = Some(vec![0]);
    for (meta, sharded, expected_error) in [
        (
            &inner_meta,
            false,
            r#"codec "zstd" failed on chunk "arr/c/2/3": zstd decompression failed: truncated zstd frame"#,
        ),
        (
            &sharded_meta,
            true,
            r#"codec "zstd" failed on chunk "arr/c/0/0#[2, 3]": zstd decompression failed: truncated zstd frame"#,
        ),
    ] {
        let store = make_store(sharded, &payloads);
        let window = read_chunk_window(&store, "arr", meta, 0, 0, ARRAY_SIDE, ARRAY_SIDE)
            .await
            .unwrap();
        assert_eq!(window.blocks.len(), reference.len());
        for (actual, expected) in window.blocks.iter().zip(&reference) {
            let Some(expected) = expected else {
                assert!(actual.is_none());
                continue;
            };
            let actual = actual.as_ref().unwrap();
            assert_eq!(actual.data.as_f32_slice(), expected.data.as_f32_slice());
            assert_eq!(
                (actual.width, actual.height),
                (expected.width, expected.height)
            );
            assert_eq!(actual.stats.no_nodata, expected.stats.no_nodata);
            assert_eq!(actual.stats.all_nodata, expected.stats.all_nodata);
            assert_eq!(actual.stats.min, expected.stats.min);
            assert_eq!(actual.stats.max, expected.stats.max);
        }

        let store = make_store(sharded, &damaged);
        let error = read_chunk_window(&store, "arr", meta, 0, 0, ARRAY_SIDE, ARRAY_SIDE)
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), expected_error);
    }
}

#[tokio::test]
async fn edge_chunk_returns_truncated_dims_and_exact_stats() {
    // 10x10 array with 8x8 chunks -> chunk (1,1) has valid dims (2, 2)
    let meta = make_2d_meta(10, 10, 8, 8, SampleType::Float32, Some(f64::NAN));
    let mut store = MemoryStore::new();
    let mut chunk = vec![999.0f32; 64]; // overhang sentinel must NOT pollute stats
    chunk[0] = 10.0;
    chunk[1] = 20.0;
    chunk[8] = 30.0;
    chunk[9] = f32::NAN;
    let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
    store.insert("arr/c/1/1", bytes);

    let wb = read_chunk_window(&store, "arr", &meta, 8, 8, 10, 10)
        .await
        .unwrap();
    assert_eq!(wb.blocks.len(), 1);
    let blk = wb.blocks[0].as_ref().unwrap();
    assert_eq!((blk.width, blk.height), (2, 2));
    assert!(!blk.stats.all_nodata);
    assert!(!blk.stats.no_nodata);
    assert_eq!(blk.stats.min, 10.0);
    assert_eq!(blk.stats.max, 30.0);

    let refs = wb.block_refs();
    let src = wb.as_band_source(&refs);
    assert_eq!(src.sample_checked(8, 8), 10.0);
    assert_eq!(src.sample_checked(9, 8), 20.0);
    assert_eq!(src.sample_checked(8, 9), 30.0);
    assert!(src.sample_checked(9, 9).is_nan());
    assert!(src.sample_checked(10, 8).is_nan()); // out of array bounds
}

#[tokio::test]
async fn missing_chunk_with_no_fill_value_is_error() {
    let meta = make_2d_meta(16, 16, 8, 8, SampleType::Float32, None);
    let store = MemoryStore::new();
    let err = read_chunk_window(&store, "arr", &meta, 0, 0, 8, 8)
        .await
        .expect_err("expected MissingChunk");
    assert!(matches!(err, ZarrError::MissingChunk { .. }), "{err}");
}

#[tokio::test]
async fn wide_dtype_int32_stays_exact_in_f64_band_data() {
    let mut meta = make_2d_meta(4, 4, 4, 4, SampleType::Int32, Some(-9999.0));
    meta.attributes
        .insert("_FillValue".into(), serde_json::json!(-9999.0));
    let mut store = MemoryStore::new();
    // Value > 2^24 that would lose precision if cast through f32!
    let exact_val: i32 = 16_777_217;
    let mut vals = [exact_val; 16];
    vals[0] = -9999;
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    store.insert("wide/c/0/0", bytes);

    let wb = read_chunk_window(&store, "wide", &meta, 0, 0, 4, 4)
        .await
        .unwrap();
    let blk = wb.blocks[0].as_ref().unwrap();
    assert!(matches!(blk.data, BandData::F64(_)));
    let refs = wb.block_refs();
    let src = wb.as_band_source(&refs);
    assert!(src.sample_f64_checked(0, 0).is_nan());
    assert_eq!(src.sample_f64_checked(1, 0), exact_val as f64);
}

#[tokio::test]
async fn caps_refuse_oversized_fanout_before_first_fetch() {
    // 1024x1024 array with 16x16 chunks = 64x64 = 4096 chunks
    let meta = make_2d_meta(1024, 1024, 16, 16, SampleType::Float32, Some(f64::NAN));
    let store = MemoryStore::new();
    let caps = ZarrCaps {
        max_chunks_per_request: 16,
        max_decoded_window_bytes: 1024 * 1024,
        ..ZarrCaps::default()
    };
    let err = ChunkWindowRequest::new("arr", &meta, 0, 0, 1024, 1024)
        .with_concurrency(4)
        .with_caps(caps)
        .read_chunk_window(&store)
        .await
        .expect_err("expected CapExceeded");
    assert!(
        matches!(
            err,
            ZarrError::CapExceeded {
                computed: 4096,
                cap: 16,
                ..
            }
        ),
        "{err}"
    );
    assert_eq!(
        store.get_count(),
        0,
        "cap refusal must happen before any upstream GET"
    );
}

#[tokio::test]
async fn float16_fill_value_quantizes_to_binary16() {
    // CF _FillValue = -9999.0 quantizes to -10000.0 (0xF0E2) in IEEE-754 binary16.
    let mut meta = make_2d_meta(4, 4, 4, 4, SampleType::Float16, Some(-9999.0));
    meta.attributes
        .insert("_FillValue".into(), serde_json::json!(-9999.0));
    let mut store = MemoryStore::new();
    let mut bits = [0x4900u16; 16]; // 10.0 in binary16
    bits[0] = 0xF0E2; // -10000.0 in binary16 (nearest f16 to -9999.0)
    let bytes: Vec<u8> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
    store.insert("f16/c/0/0", bytes);

    let wb = read_chunk_window(&store, "f16", &meta, 0, 0, 4, 4)
        .await
        .unwrap();
    let refs = wb.block_refs();
    let src = wb.as_band_source(&refs);
    assert!(
        src.sample_checked(0, 0).is_nan(),
        "binary16 -10000.0 must match fill_value -9999.0"
    );
    assert_eq!(src.sample_checked(1, 0), 10.0);
}

#[tokio::test]
async fn temporal_window_fetches_unique_chunks_once_handles_scale_and_enforces_caps() {
    use crate::temporal::{TrendUnit, normalize_temporal_slices};
    use crate::{CfCalendar, CfTimeUnits};

    // 36 monthly slices chunked as [12, 4, 4] -> exactly 3 unique chunks total!
    let mut attrs = std::collections::BTreeMap::new();
    attrs.insert("scale_factor".into(), serde_json::json!(0.1));
    attrs.insert("add_offset".into(), serde_json::json!(273.15));
    let meta = ArrayMeta {
        version: crate::ZarrVersion::V3,
        shape: vec![36, 4, 4],
        chunk_shape: vec![12, 4, 4],
        dtype: SampleType::Float64,
        string_dtype: None,
        endianness: crate::Endianness::Little,
        fill_value: Some(f64::NAN),
        fill_value_typed: None,
        codecs: vec![crate::fixture::little_endian_bytes()],
        chunk_key: crate::ChunkKeyEncoding::Default { separator: '/' },
        dimension_names: Some(vec![
            Some("time".into()),
            Some("y".into()),
            Some("x".into()),
        ]),
        attributes: attrs,
        unreadable: None,
        cf_unsigned: false,
        stage_plan: None,
    };
    let dims = arrange_dims(&meta).unwrap();

    let mut store = MemoryStore::new();
    for tz in 0..3usize {
        let mut vals = Vec::with_capacity(12 * 4 * 4);
        for lz in 0..12usize {
            let m = tz * 12 + lz;
            let t_yr = (m as f64) / 12.0;
            for r in 0..4usize {
                for c in 0..4usize {
                    // Raw value unscaled by scale_factor=0.1, add_offset=273.15:
                    // physical y = 10.0 + 0.25 * t_yr (+ 1.5 * sin(2*pi*m/12) orthogonal over exact whole years!)
                    let phys = if r == 0 && c == 0 && matches!(m % 12, 0 | 1 | 11) {
                        f64::NAN
                    } else {
                        // Orthogonal 1-yr harmonic on (r==1) vs pure linear on others
                        let seasonal = if r == 1 {
                            1.5 * (2.0 * std::f64::consts::PI * (m as f64) / 12.0).sin()
                        } else {
                            0.0
                        };
                        10.0 + 0.25 * t_yr + seasonal
                    };
                    let raw = if phys.is_nan() {
                        f64::NAN
                    } else {
                        (phys - 273.15) / 0.1
                    };
                    vals.push(raw);
                }
            }
        }
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert(format!("var/c/{tz}/0/0"), bytes);
    }

    let cf = CfTimeUnits {
        step_seconds: 86400.0,
        ref_days: 0,
        ref_sec_of_day: 0,
        ref_fraction: 0.0,
        calendar: CfCalendar::Days360,
    };
    let raw_slices: Vec<(usize, f64)> = (0..36).map(|m| (m, (m as f64) * 30.0)).collect();
    let slices = normalize_temporal_slices(&raw_slices, TrendUnit::Year, Some(&cf)).unwrap();

    // 1. Cap enforcement stops BEFORE any GET!
    let small_caps = ZarrCaps {
        max_chunks_per_request: 2,
        max_decoded_window_bytes: 1024 * 1024,
        ..ZarrCaps::default()
    };
    let err = read_temporal_window_with_caps(
        &store,
        &TemporalWindowRequest::new(
            "var",
            &meta,
            &dims,
            TemporalOp::TrendSlope,
            &slices,
            PixelWindow::new(0..4, 0..4).unwrap(),
        )
        .with_concurrency(4)
        .with_caps(small_caps)
        .with_unscale(true),
    )
    .await
    .expect_err("3 time chunks exceed cap=2");
    assert!(matches!(
        err,
        ZarrError::CapExceeded {
            computed: 3,
            cap: 2,
            ..
        }
    ));
    assert_eq!(store.get_count(), 0, "cap refusal must not fetch chunks");

    // 2. Full 36-step temporal reduction reads ONLY 3 unique chunks total and yields F64 slope!
    let wb = read_temporal_window_with_caps(
        &store,
        &TemporalWindowRequest::new(
            "var",
            &meta,
            &dims,
            TemporalOp::TrendSlope,
            &slices,
            PixelWindow::new(0..4, 0..4).unwrap(),
        )
        .with_concurrency(4)
        .with_unscale(true),
    )
    .await
    .unwrap();
    assert_eq!(
        store.get_count(),
        3,
        "must read each (tz, ty, tx) chunk exactly once"
    );
    assert!(
        wb.scale_offset.is_none(),
        "scale_offset must not be reapplied downstream"
    );
    let refs = wb.block_refs();
    let src = wb.as_band_source(&refs);
    // Pixel (2, 0): pure linear 0.25/yr; pixel (0, 0) has winter NaN gaps; pixel (0, 1) has sinusoid.
    assert!((src.sample_f64_checked(2, 0) - 0.25).abs() < 1e-12);
    assert!((src.sample_f64_checked(0, 0) - 0.25).abs() < 1e-12);
    // Harmonic at full integer years has slight residual covariance with t -> exact analytical slope match check:
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let tm = 35.0 / 24.0;
    for m in 0..36 {
        let t = (m as f64) / 12.0;
        let y = 10.0 + 0.25 * t + 1.5 * (2.0 * std::f64::consts::PI * (m as f64) / 12.0).sin();
        num += (t - tm) * y;
        den += (t - tm) * (t - tm);
    }
    assert!((src.sample_f64_checked(0, 1) - (num / den)).abs() < 1e-12);
}

#[tokio::test]
async fn reads_4d_non_unit_chunks_and_5d_sharded_and_non_canonical_axes() {
    // 1. 4-D [time=3, level=3, y=5, x=6] with chunks=[2, 2, 4, 4] (non-unit non-spatial & edge truncation)
    let meta4 = ArrayMeta {
        version: ZarrVersion::V3,
        shape: vec![3, 3, 5, 6],
        chunk_shape: vec![2, 2, 4, 4],
        dtype: SampleType::Float32,
        string_dtype: None,
        endianness: Endianness::Little,
        fill_value: Some(f64::NAN),
        fill_value_typed: None,
        codecs: vec![crate::fixture::little_endian_bytes()],
        chunk_key: ChunkKeyEncoding::Default { separator: '/' },
        dimension_names: Some(vec![
            Some("time".into()),
            Some("level".into()),
            Some("y".into()),
            Some("x".into()),
        ]),
        attributes: Default::default(),
        unreadable: None,
        cf_unsigned: false,
        stage_plan: None,
    };
    let dims4 = arrange_dims(&meta4).unwrap();
    let mut store4 = MemoryStore::new();
    for ct in 0..2u64 {
        for cl in 0..2u64 {
            for cy in 0..2u64 {
                for cx in 0..2u64 {
                    let mut buf = Vec::with_capacity(2 * 2 * 4 * 4 * 4);
                    for lt in 0..2u64 {
                        let gt = ct * 2 + lt;
                        for ll in 0..2u64 {
                            let gl = cl * 2 + ll;
                            for ly in 0..4u64 {
                                let gy = cy * 4 + ly;
                                for lx in 0..4u64 {
                                    let gx = cx * 4 + lx;
                                    let val = (gt * 1000 + gl * 100 + gy * 10 + gx) as f32;
                                    buf.extend_from_slice(&val.to_le_bytes());
                                }
                            }
                        }
                    }
                    store4.insert(format!("t/c/{ct}/{cl}/{cy}/{cx}"), buf);
                }
            }
        }
    }
    let wb4 = ChunkWindowRequest::new("t", &meta4, 0, 0, 6, 5)
        .with_slices(&dims4, &[(0, 2), (1, 1)])
        .with_concurrency(4)
        .read_chunk_window(&store4)
        .await
        .unwrap();
    let refs4 = wb4.block_refs();
    let src4 = wb4.as_band_source(&refs4);
    assert_eq!(src4.sample_checked(5, 4), 2145.0);
    assert_eq!(src4.sample_checked(0, 0), 2100.0);

    // 2. Non-canonical 4-D [time=2, y=3, x=4, level=2] (y_axis=1, x_axis=2, non_spatial=[0,3])
    let meta_nc = ArrayMeta {
        version: ZarrVersion::V2,
        shape: vec![2, 3, 4, 2],
        chunk_shape: vec![2, 3, 4, 2],
        dtype: SampleType::Int64,
        string_dtype: None,
        endianness: Endianness::Little,
        fill_value: None,
        fill_value_typed: None,
        codecs: vec![],
        chunk_key: ChunkKeyEncoding::V2 { separator: '.' },
        dimension_names: Some(vec![
            Some("time".into()),
            Some("lat".into()),
            Some("lon".into()),
            Some("level".into()),
        ]),
        attributes: Default::default(),
        unreadable: None,
        cf_unsigned: false,
        stage_plan: None,
    };
    let dims_nc = arrange_dims(&meta_nc).unwrap();
    assert!(!dims_nc.is_canonical());
    assert_eq!((dims_nc.y_axis, dims_nc.x_axis), (1, 2));
    let mut store_nc = MemoryStore::new();
    let mut nc_bytes = Vec::new();
    for t in 0..2i64 {
        for y in 0..3i64 {
            for x in 0..4i64 {
                for l in 0..2i64 {
                    let v = 10_000_000_000i64 + t * 1000 + l * 100 + y * 10 + x;
                    nc_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    store_nc.insert("nc/0.0.0.0", nc_bytes);
    let wb_nc = ChunkWindowRequest::new("nc", &meta_nc, 0, 0, 4, 3)
        .with_slices(&dims_nc, &[(0, 1), (3, 1)])
        .with_concurrency(1)
        .read_chunk_window(&store_nc)
        .await
        .unwrap();
    let refs_nc = wb_nc.block_refs();
    let src_nc = wb_nc.as_band_source(&refs_nc);
    assert_eq!(src_nc.sample_f64_checked(3, 2), 10_000_001_123.0);

    // 3. 5-D sharded array [ens=2, time=2, lev=2, y=4, x=4] with index_location="start"
    let s5_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2, 2, 4, 4],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 2, 4, 4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": "NaN",
            "dimension_names": ["member", "time", "level", "y", "x"],
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [1, 1, 2, 2, 2],
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_location": "start"
                }
            }]
        }"#;
    let meta5 = ArrayMeta::from_v3(s5_json).unwrap();
    let dims5 = arrange_dims(&meta5).unwrap();
    // Shard 1 covers member=1, time=0..2, lev=0..2, y=0..4, x=0..4 -> chunks_per_shard = [1, 2, 1, 2, 2] = 8 inner chunks
    let index_bytes = 8 * 16usize;
    let mut shard_buf = vec![0u8; index_bytes];
    let mut idx_table = Vec::with_capacity(8);
    for it in 0..2u64 {
        for iy in 0..2u64 {
            for ix in 0..2u64 {
                let off = shard_buf.len() as u64;
                let mut inner = Vec::new();
                for ll in 0..2u64 {
                    for ly in 0..2u64 {
                        let gy = iy * 2 + ly;
                        for lx in 0..2u64 {
                            let gx = ix * 2 + lx;
                            let v = (10_000 + it * 1000 + ll * 100 + gy * 10 + gx) as f32;
                            inner.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                }
                let len = inner.len() as u64;
                shard_buf.extend_from_slice(&inner);
                idx_table.push((off, len));
            }
        }
    }
    for (i, (off, len)) in idx_table.iter().enumerate() {
        shard_buf[i * 16..i * 16 + 8].copy_from_slice(&off.to_le_bytes());
        shard_buf[i * 16 + 8..i * 16 + 16].copy_from_slice(&len.to_le_bytes());
    }
    let mut store5 = MemoryStore::new();
    store5.insert("s5/c/1/0/0/0/0", shard_buf);
    let wb5 = ChunkWindowRequest::new("s5", &meta5, 0, 0, 4, 4)
        .with_slices(&dims5, &[(0, 1), (1, 1), (2, 1)])
        .with_concurrency(4)
        .read_chunk_window(&store5)
        .await
        .unwrap();
    let refs5 = wb5.block_refs();
    let src5 = wb5.as_band_source(&refs5);
    assert_eq!(src5.sample_checked(3, 2), 11123.0);

    let reduced = TemporalWindowRequest::from_ranges(
        "s5",
        &meta5,
        &dims5,
        TemporalOp::Mean,
        &reduction_slices(2),
        0..4,
        0..4,
    )
    .with_time_axis(1)
    .with_pinned(&[(0, 1), (2, 1)])
    .read_temporal_window(&store5)
    .await
    .unwrap();
    assert_eq!(
        reduced.sample_f64_checked(3, 2).to_bits(),
        10623.0f64.to_bits()
    );
}

#[tokio::test]
async fn non_canonical_xy_dims_window_reads_exact_transposed_pixels() {
    let meta_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 3],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": "NaN",
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "dimension_names": ["x", "y"]
        }"#;
    let meta = ArrayMeta::from_v3(meta_json).unwrap();
    let dims = arrange_dims(&meta).unwrap();
    assert_eq!((dims.x_axis, dims.y_axis), (0, 1));
    let mut store = MemoryStore::new();
    for cx in 0..2u64 {
        for cy in 0..2u64 {
            let mut buf = Vec::new();
            for lx in 0..2u64 {
                for ly in 0..2u64 {
                    let gx = cx * 2 + lx;
                    let gy = cy * 2 + ly;
                    let val = if gx < 4 && gy < 3 {
                        (gy * 100 + gx) as f32
                    } else {
                        f32::NAN
                    };
                    buf.extend_from_slice(&val.to_le_bytes());
                }
            }
            store.insert(format!("a/c/{cx}/{cy}"), buf);
        }
    }
    let wb = ChunkWindowRequest::new("a", &meta, 1, 1, 4, 3)
        .with_slices(&dims, &[])
        .with_concurrency(16)
        .read_chunk_window(&store)
        .await
        .unwrap();
    let refs = wb.block_refs();
    let src = wb.as_band_source(&refs);
    assert_eq!(src.sample_checked(1, 1), 101.0);
    assert_eq!(src.sample_checked(3, 2), 203.0);
}

#[tokio::test]
async fn timeseries_chunk_plan_4d_and_active_slot_pruning_and_caps() {
    use crate::temporal::{TrendUnit, normalize_temporal_slices};
    use crate::{CfCalendar, CfTimeUnits};

    // 4-D (time=6, level=3, y=8, x=8), chunked [2, 2, 4, 4] -> 3 time chunks, 2x2 spatial chunks.
    // Pin level=2 (chunk_idx=1, local_lev=0).
    let meta = ArrayMeta {
        version: crate::ZarrVersion::V3,
        shape: vec![6, 3, 8, 8],
        chunk_shape: vec![2, 2, 4, 4],
        dtype: SampleType::Float64,
        string_dtype: None,
        endianness: crate::Endianness::Little,
        fill_value: Some(f64::NAN),
        fill_value_typed: None,
        codecs: vec![crate::fixture::little_endian_bytes()],
        chunk_key: crate::ChunkKeyEncoding::Default { separator: '/' },
        dimension_names: Some(vec![
            Some("time".into()),
            Some("level".into()),
            Some("y".into()),
            Some("x".into()),
        ]),
        attributes: BTreeMap::new(),
        unreadable: None,
        cf_unsigned: false,
        stage_plan: None,
    };
    let dims = arrange_dims(&meta).unwrap();
    let mut store = MemoryStore::new();
    for tz in 0..3u64 {
        for ty in 0..2u64 {
            for tx in 0..2u64 {
                let mut vals = vec![0.0_f64; 2 * 2 * 4 * 4];
                for lt in 0..2usize {
                    let t = (tz as usize) * 2 + lt;
                    for ll in 0..2usize {
                        let lev = 2 + ll; // chunk_idx 1 covers level=2..4
                        for ly in 0..4usize {
                            let gy = (ty as usize) * 4 + ly;
                            for lx in 0..4usize {
                                let gx = (tx as usize) * 4 + lx;
                                let off = lt * (2 * 4 * 4) + ll * (4 * 4) + ly * 4 + lx;
                                vals[off] = (t as f64) * 1000.0
                                    + (lev as f64) * 100.0
                                    + (gy as f64) * 10.0
                                    + (gx as f64);
                            }
                        }
                    }
                }
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                store.insert(format!("var/c/{tz}/1/{ty}/{tx}"), bytes);
            }
        }
    }

    let cf = CfTimeUnits {
        step_seconds: 86400.0,
        ref_days: 0,
        ref_sec_of_day: 0,
        ref_fraction: 0.0,
        calendar: CfCalendar::Days360,
    };
    let raw_slices: Vec<(usize, f64)> = (0..6).map(|i| (i, (i as f64) * 30.0)).collect();
    let slices = normalize_temporal_slices(&raw_slices, TrendUnit::Year, Some(&cf)).unwrap();
    let plan =
        Arc::new(TemporalChunkPlan::new(&meta, &dims, 0, &[(1, 2)], &slices, None, false).unwrap());

    // 1. Cap refusal on max_timeseries_chunks stops BEFORE any GET!
    let tiny_caps = ZarrCaps {
        max_chunks_per_request: 256,
        max_decoded_window_bytes: 256 * 1024 * 1024,
        max_timeseries_chunks: 5, // 3 time chunks * 2 spatial slots = 6 > 5
        ..ZarrCaps::default()
    };
    let store_arc: Arc<dyn ZarrStore> = Arc::new(store);
    let meta_arc = Arc::new(meta);
    assert!(
        stream_timeseries_chunks(
            Arc::clone(&store_arc),
            "var".into(),
            Arc::clone(&meta_arc),
            Arc::clone(&plan),
            vec![(0, 0), (1, 1)],
            4,
            &tiny_caps,
        )
        .is_err()
    );

    // 2. Active-slot pruning: only (0,0) and (1,1) requested -> 3 * 2 = 6 GETs (not 12!).
    let mut s = stream_timeseries_chunks(
        Arc::clone(&store_arc),
        "var".into(),
        Arc::clone(&meta_arc),
        Arc::clone(&plan),
        vec![(0, 0), (1, 1)],
        4,
        &ZarrCaps::default(),
    )
    .unwrap();
    let mut seen = Vec::new();
    while let Some(res) = s.next().await {
        let slab = res.unwrap();
        for sl in &slab.slices {
            let b0 = slab.chunks[0].as_ref().unwrap();
            let b1 = slab.chunks[1].as_ref().unwrap();
            let v0 = plan.decode_sample(b0, sl.lz, 2, 3); // (gy=2, gx=3)
            let v1 = plan.decode_sample(b1, sl.lz, 1, 2); // (gy=5, gx=6)
            seen.push((sl.slice_idx, v0, v1));
        }
    }
    assert_eq!(seen.len(), 6);
    for (t, v0, v1) in seen {
        assert_eq!(v0, (t as f64) * 1000.0 + 200.0 + 23.0);
        assert_eq!(v1, (t as f64) * 1000.0 + 200.0 + 56.0);
    }

    // 3. read_temporal_window_with_gpu on 4-D array with TheilSen > 256 cap returns Err before fetch.
    let over_slices: Vec<TemporalSlice> = (0..257)
        .map(|i| TemporalSlice {
            slice_idx: i % 6,
            t_val: i as f64,
            duration_days: 1.0,
            is_last: i == 256,
        })
        .collect();
    let fresh_store = MemoryStore::new();
    let err = TemporalWindowRequest::new(
        "var",
        &meta_arc,
        &dims,
        TemporalOp::TheilSen,
        &over_slices,
        PixelWindow::new(0..8, 0..8).unwrap(),
    )
    .with_time_axis(0)
    .with_pinned(&[(1, 2)])
    .with_concurrency(4)
    .read_temporal_window_with_gpu(&fresh_store, None)
    .await
    .expect_err("TheilSen > 256 slices must be rejected");
    assert!(matches!(err, ZarrError::InvalidSelection { .. }));
    assert_eq!(fresh_store.get_count(), 0);
}

#[tokio::test]
async fn sharded_v3_fixedscaleoffset_and_holes_and_widening_zarr_caps() {
    use base64::Engine;
    // Python-generated 4x4 float64 sharded array (inner chunks 2x2) with numcodecs.fixedscaleoffset
    let zjson = br#"{
            "shape":[4,4],
            "node_type":"array",
            "data_type":"float64",
            "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4,4]}},
            "chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},
            "fill_value":0.0,
            "codecs":[{
                "name":"sharding_indexed",
                "configuration":{
                    "chunk_shape":[2,2],
                    "codecs":[
                        {"name":"numcodecs.fixedscaleoffset","configuration":{"offset":100.0,"scale":4.0,"dtype":"float64","astype":"int16"}},
                        {"name":"bytes","configuration":{"endian":"little"}},
                        {"name":"zstd","configuration":{"level":3,"checksum":false}}
                    ],
                    "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"crc32c"}],
                    "index_location":"end"
                }
            }],
            "zarr_format":3
        }"#;
    let meta = ArrayMeta::from_v3(zjson).unwrap();
    let shard_bytes = base64::engine::general_purpose::STANDARD
        .decode("KLUv/SAIQQAAAAABAAQABQAotS/9IAhBAAAIAAkADAANACi1L/0gCEEAAAIAAwAGAAcAKLUv/SAIQQAACgALAA4ADwAAAAAAAAAAABEAAAAAAAAAIgAAAAAAAAARAAAAAAAAABEAAAAAAAAAEQAAAAAAAAAzAAAAAAAAABEAAAAAAAAA55jZ7g==")
        .unwrap();
    let mut store = MemoryStore::new();
    store.insert("sh/c/0/0", shard_bytes);

    let wb = read_chunk_window(&store, "sh", &meta, 0, 0, 4, 4)
        .await
        .unwrap();
    let refs = wb.block_refs();
    let src = wb.as_band_source(&refs);
    for y in 0..4i32 {
        for x in 0..4i32 {
            let expected = (y * 4 + x) as f64 * 0.25 + 100.0;
            assert_eq!(src.sample_checked(x, y) as f64, expected);
        }
    }

    // Missing-chunk hole with finite logical fill_value (-3276.8) and FixedScaleOffset
    let hole_zarray = br#"{
            "zarr_format":2,
            "shape":[4,4],
            "chunks":[2,2],
            "dtype":"<f8",
            "fill_value":-3276.8,
            "filters":[{"id":"fixedscaleoffset","scale":10.0,"offset":0.0,"dtype":"<f8","astype":"<i2"}],
            "compressor":null
        }"#;
    let hole_meta = ArrayMeta::from_v2(hole_zarray, None).unwrap();
    let mut hole_store = MemoryStore::new();
    // Only write chunk 0.0 (with one sentinel -32768 -> -3276.8 nodata); 0.1/1.0/1.1 are holes.
    let c00: Vec<u8> = [100i16, 200, 300, -32768]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    hole_store.insert("hole/0.0", c00);
    let hole_wb = read_chunk_window(&hole_store, "hole", &hole_meta, 0, 0, 4, 4)
        .await
        .unwrap();
    let b0 = hole_wb.blocks[0].as_ref().unwrap();
    assert!(!b0.stats.all_nodata);
    assert!(!b0.stats.no_nodata);
    assert_eq!(b0.stats.min, 10.0);
    assert_eq!(b0.stats.max, 30.0);
    assert!(hole_wb.blocks[1].is_none());
    assert!(hole_wb.blocks[2].is_none());
    assert!(hole_wb.blocks[3].is_none());

    // ZarrCaps must account for widening inner codec (f32 logical -> f64 wire inside sharding_indexed)
    let wide_shard_json = br#"{
            "shape":[8,8],
            "data_type":"float32",
            "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[8,8]}},
            "chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},
            "fill_value":0.0,
            "codecs":[{
                "name":"sharding_indexed",
                "configuration":{
                    "chunk_shape":[4,4],
                    "codecs":[
                        {"name":"numcodecs.astype","configuration":{"encode_dtype":"float64","decode_dtype":"float32"}},
                        {"name":"bytes","configuration":{"endian":"little"}}
                    ],
                    "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}}],
                    "index_location":"end"
                }
            }],
            "node_type":"array",
            "zarr_format":3
        }"#;
    let wide_meta = ArrayMeta::from_v3(wide_shard_json).unwrap();
    // 16 elems * 8 bytes (wire f64) = 128 bytes per inner chunk (vs 64 bytes at logical f32).
    let cap_100 = ZarrCaps {
        max_chunks_per_request: 16,
        max_decoded_window_bytes: 100,
        ..ZarrCaps::default()
    };
    let empty_store = MemoryStore::new();
    let err = ChunkWindowRequest::new("w", &wide_meta, 0, 0, 1, 1)
        .with_concurrency(1)
        .with_caps(cap_100)
        .read_chunk_window(&empty_store)
        .await
        .expect_err("widening inner codec should exceed 100-byte ZarrCaps");
    assert!(
        matches!(
            err,
            ZarrError::CapExceeded {
                computed: 128,
                cap: 100,
                ..
            }
        ),
        "{err}"
    );

    // Sharded V3 inner chunks combining numcodecs.delta(i64 <- i32) + numcodecs.pcodec + zstd
    #[cfg(feature = "pcodec")]
    {
        let delta_pco_json = br#"{
                "shape":[4,4],
                "data_type":"int64",
                "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4,4]}},
                "chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},
                "fill_value":0,
                "codecs":[{
                    "name":"sharding_indexed",
                    "configuration":{
                        "chunk_shape":[2,2],
                        "codecs":[
                            {"name":"numcodecs.delta","configuration":{"dtype":"int64","astype":"int32"}},
                            {"name":"numcodecs.pcodec","configuration":{"level":4}},
                            {"name":"zstd","configuration":{"level":0,"checksum":false}}
                        ],
                        "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"crc32c"}],
                        "index_location":"end"
                    }
                }],
                "node_type":"array",
                "zarr_format":3
            }"#;
        let dp_meta = ArrayMeta::from_v3(delta_pco_json).unwrap();
        let dp_shard = base64::engine::general_purpose::STANDARD
            .decode("KLUv/SAkIQEAcGNvIQMAAgEEAQMDAAAAMgAIILy+EABgNDwSAEBZcxcAIQAAKLUv/SAkIQEAcGNvIQMAAgEEAQMDAAAAMgAIILy+EABgNDwSAEA6aR0AIQAAKLUv/SAkIQEAcGNvIQMAAgEEAQMDAAAAMgAIILy+EABgNDwSAIDR8BgAIQAAKLUv/SAkIQEAcGNvIQMAAgEEAQMDAAAAMgAIILy+EABgNDwSAICy5h4AIQAAAAAAAAAAAAAtAAAAAAAAAFoAAAAAAAAALQAAAAAAAAAtAAAAAAAAAC0AAAAAAAAAhwAAAAAAAAAtAAAAAAAAANPKylQ=")
            .unwrap();
        let mut dp_store = MemoryStore::new();
        dp_store.insert("dp/c/0/0", dp_shard);
        let dp_wb = read_chunk_window(&dp_store, "dp", &dp_meta, 0, 0, 4, 4)
            .await
            .unwrap();
        let dp_refs = dp_wb.block_refs();
        let dp_src = dp_wb.as_band_source(&dp_refs);
        for y in 0..4i32 {
            for x in 0..4i32 {
                let expected = 1_000_000_000_i64 + ((y * 4 + x) as i64) * 100_000_000;
                assert_eq!(dp_src.sample_f64_checked(x, y), expected as f64);
            }
        }
    }
}

#[tokio::test]
async fn chunk_and_temporal_window_request_builders_work() {
    // 3-D array: shape [2, 4, 4], chunk_shape [1, 4, 4], f32
    let meta = ArrayMeta::from_v3(
        br#"{
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 4, 4],
                "data_type": "float32",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 4, 4]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": "NaN",
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "dimension_names": ["time", "y", "x"]
            }"#,
    )
    .unwrap();

    let mut store = MemoryStore::new();
    let slice0: Vec<u8> = [10.0f32; 16].iter().flat_map(|v| v.to_le_bytes()).collect();
    let slice1: Vec<u8> = [30.0f32; 16].iter().flat_map(|v| v.to_le_bytes()).collect();
    store.insert("var/c/0/0/0", slice0);
    store.insert("var/c/1/0/0", slice1);

    // 1. ChunkWindowRequest with band selection + Clone + Debug
    let req = ChunkWindowRequest::new("var", &meta, 0, 0, 4, 4)
        .with_band(Some(1))
        .with_concurrency(2)
        .with_caps(ZarrCaps::default());
    let cloned = req.clone();
    assert!(!format!("{cloned:?}").is_empty());
    let wb = req.read_chunk_window(&store).await.unwrap();
    let refs = wb.block_refs();
    let src = wb.as_band_source(&refs);
    assert_eq!(src.sample_f64_checked(2, 2), 30.0);

    // 2. ChunkWindowRequest with explicit N-D slices
    let dims = arrange_dims(&meta).unwrap();
    let wb_slice = ChunkWindowRequest::new("var", &meta, 0, 0, 4, 4)
        .with_slices(&dims, &[(0, 0)])
        .read_chunk_window(&store)
        .await
        .unwrap();
    let refs_slice = wb_slice.block_refs();
    let src_slice = wb_slice.as_band_source(&refs_slice);
    assert_eq!(src_slice.sample_f64_checked(1, 1), 10.0);

    // 3. TemporalWindowRequest mean across both time slices => 20.0
    let slices = [
        TemporalSlice {
            slice_idx: 0,
            t_val: 0.0,
            duration_days: 1.0,
            is_last: false,
        },
        TemporalSlice {
            slice_idx: 1,
            t_val: 1.0,
            duration_days: 1.0,
            is_last: true,
        },
    ];
    let treq = TemporalWindowRequest::new(
        "var",
        &meta,
        &dims,
        TemporalOp::Mean,
        &slices,
        PixelWindow::new(0..4, 0..4).unwrap(),
    )
    .with_concurrency(2)
    .with_caps(ZarrCaps::default());
    let treq_clone = treq.clone();
    assert!(!format!("{treq_clone:?}").is_empty());
    let twb = treq.read_temporal_window(&store).await.unwrap();
    let trefs = twb.block_refs();
    let tsrc = twb.as_band_source(&trefs);
    assert_eq!(tsrc.sample_f64_checked(0, 0), 20.0);
    assert_eq!(tsrc.sample_f64_checked(3, 3), 20.0);
}

#[test]
fn zarr_caps_from_lookup_parses_trimmed_and_falls_back_on_zero_or_invalid() {
    assert_eq!(ZarrCaps::from_lookup(&|_| None), ZarrCaps::default());

    let custom = ZarrCaps::from_lookup(&|k| match k {
        ZARR_MAX_CHUNKS_PER_REQUEST_ENV => Some(" 512 ".into()),
        ZARR_MAX_DECODED_WINDOW_BYTES_ENV => Some("1048576".into()),
        ZARR_MAX_COORD_BYTES_ENV => Some(" 2097152 ".into()),
        ZARR_MAX_TIMESERIES_CHUNKS_ENV => Some("1024".into()),
        _ => None,
    });
    assert_eq!(custom.max_chunks_per_request, 512);
    assert_eq!(custom.max_decoded_window_bytes, 1_048_576);
    assert_eq!(custom.max_curvilinear_coord_bytes, 2_097_152);
    assert_eq!(custom.max_timeseries_chunks, 1024);

    let fallback = ZarrCaps::from_lookup(&|k| match k {
        ZARR_MAX_CHUNKS_PER_REQUEST_ENV => Some("0".into()),
        ZARR_MAX_DECODED_WINDOW_BYTES_ENV => Some("not-a-number".into()),
        ZARR_MAX_COORD_BYTES_ENV => Some("   ".into()),
        ZARR_MAX_TIMESERIES_CHUNKS_ENV => Some("-10".into()),
        _ => None,
    });
    assert_eq!(fallback, ZarrCaps::default());
}

#[tokio::test]
async fn exact_uint64_above_2_pow_53_preserves_values_and_fill_mask() {
    let zarr_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "uint64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 9007199254740992,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {"_FillValue": 9007199254740992}
        }"#;
    let meta = ArrayMeta::from_v3(zarr_json).unwrap();
    let samples: [u64; 4] = [
        9_007_199_254_740_992,
        9_007_199_254_740_993,
        9_007_199_254_740_995,
        u64::MAX,
    ];
    let raw: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut store = MemoryStore::new();
    store.insert("u64var/zarr.json", zarr_json.to_vec());
    store.insert("u64var/c/0/0", raw);

    // 1. Exact 64-bit integer window preserves all values bit-exact and masks only _FillValue.
    let win = ChunkWindowRequest::new("u64var", &meta, 0, 0, 2, 2)
        .read_chunk_window_exact_int64(&store, None)
        .await
        .unwrap();
    assert_eq!(win.sample_u64_checked(0, 0), None);
    assert_eq!(win.sample_u64_checked(1, 0), Some(9_007_199_254_740_993));
    assert_eq!(win.sample_u64_checked(0, 1), Some(9_007_199_254_740_995));
    assert_eq!(win.sample_u64_checked(1, 1), Some(u64::MAX));
    assert_eq!(
        win.sample_nearest_u64(0.5_f64.next_down(), 1.0),
        Some(9_007_199_254_740_995)
    );
    assert_eq!(win.sample_nearest_u64(0.5, 1.0), Some(u64::MAX));

    // 2. Standard BandData::F64 window must NOT falsely mask 9007199254740993 as nodata!
    let wb = read_chunk_window(&store, "u64var", &meta, 0, 0, 2, 2)
        .await
        .unwrap();
    assert!(wb.sample_f64_checked(0, 0).is_nan());
    assert!(!wb.sample_f64_checked(1, 0).is_nan());
    assert!(!wb.sample_f64_checked(0, 1).is_nan());
    assert!(!wb.sample_f64_checked(1, 1).is_nan());

    // 3. Odd _FillValue above 2^53 (not representable in f64) is preserved in v3 attributes,
    //    and v2 `.zarray` storage fill_value above 2^53 is re-read from `.zarray`!
    let odd_fill_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "uint64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {"_FillValue": 9007199254740993}
        }"#;
    let odd_meta = ArrayMeta::from_v3(odd_fill_json).unwrap();
    let mut odd_store = MemoryStore::new();
    odd_store.insert("u64odd/zarr.json", odd_fill_json.to_vec());
    odd_store.insert(
        "u64odd/c/0/0",
        samples
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let odd_win = ChunkWindowRequest::new("u64odd", &odd_meta, 0, 0, 2, 2)
        .read_chunk_window_exact_int64(&odd_store, None)
        .await
        .unwrap();
    assert_eq!(
        odd_win.sample_u64_checked(0, 0),
        Some(9_007_199_254_740_992)
    );
    assert_eq!(odd_win.sample_u64_checked(1, 0), None);
    assert_eq!(
        odd_win.sample_u64_checked(0, 1),
        Some(9_007_199_254_740_995)
    );
    assert_eq!(odd_win.sample_u64_checked(1, 1), Some(u64::MAX));

    // V2 `.zarray` odd storage fill_value fallback
    let v2_odd_zarray = br#"{
            "zarr_format": 2,
            "shape": [2, 2],
            "chunks": [2, 2],
            "dtype": "<u8",
            "fill_value": 9007199254740993,
            "order": "C",
            "compressor": null,
            "filters": null
        }"#;
    let v2_odd_meta = ArrayMeta::from_v2(v2_odd_zarray, None).unwrap();
    let mut v2_odd_store = MemoryStore::new();
    v2_odd_store.insert("u64v2/.zarray", v2_odd_zarray.to_vec());
    v2_odd_store.insert(
        "u64v2/0.0",
        samples
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let v2_odd_win = ChunkWindowRequest::new("u64v2", &v2_odd_meta, 0, 0, 2, 2)
        .read_chunk_window_exact_int64(&v2_odd_store, None)
        .await
        .unwrap();
    assert_eq!(
        v2_odd_win.sample_u64_checked(0, 0),
        Some(9_007_199_254_740_992)
    );
    assert_eq!(v2_odd_win.sample_u64_checked(1, 0), None);
    assert_eq!(
        v2_odd_win.sample_u64_checked(0, 1),
        Some(9_007_199_254_740_995)
    );
    assert_eq!(v2_odd_win.sample_u64_checked(1, 1), Some(u64::MAX));
}

#[tokio::test]
async fn exact_int64_above_2_pow_53_preserves_values_and_fill_mask() {
    let zarr_json = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "int64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": -9007199254740992,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {"_FillValue": -9007199254740992}
        }"#;
    let meta = ArrayMeta::from_v3(zarr_json).unwrap();
    let samples: [i64; 4] = [
        -9_007_199_254_740_992,
        -9_007_199_254_740_993,
        -9_007_199_254_740_995,
        i64::MAX,
    ];
    let raw: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut store = MemoryStore::new();
    store.insert("i64var/zarr.json", zarr_json.to_vec());
    store.insert("i64var/c/0/0", raw);

    let win = ChunkWindowRequest::new("i64var", &meta, 0, 0, 2, 2)
        .read_chunk_window_exact_int64(&store, None)
        .await
        .unwrap();
    assert_eq!(win.sample_i64_checked(0, 0), None);
    assert_eq!(win.sample_i64_checked(1, 0), Some(-9_007_199_254_740_993));
    assert_eq!(win.sample_i64_checked(0, 1), Some(-9_007_199_254_740_995));
    assert_eq!(win.sample_i64_checked(1, 1), Some(i64::MAX));
    assert_eq!(
        win.sample_nearest_i64(0.5_f64.next_down(), 1.0),
        Some(-9_007_199_254_740_995)
    );
    assert_eq!(win.sample_nearest_i64(0.5, 1.0), Some(i64::MAX));

    // Standard BandData::F64 window must NOT falsely mask -9007199254740993 as nodata!
    let wb = read_chunk_window(&store, "i64var", &meta, 0, 0, 2, 2)
        .await
        .unwrap();
    assert!(wb.sample_f64_checked(0, 0).is_nan());
    assert!(!wb.sample_f64_checked(1, 0).is_nan());
    assert!(!wb.sample_f64_checked(0, 1).is_nan());
    assert!(!wb.sample_f64_checked(1, 1).is_nan());
}

#[tokio::test]
async fn cf_unsigned_int16_reinterprets_values_scale_offset_and_fill_value() {
    // 1) int16 with _Unsigned = "true": stored -1, -2, -32768, 42 -> 65535, 65534, 32768, 42
    let zarray = br#"{
            "zarr_format": 2,
            "shape": [2, 2],
            "chunks": [2, 2],
            "dtype": "<i2",
            "fill_value": null,
            "order": "C",
            "compressor": null
        }"#;
    let zattrs = br#"{"_ARRAY_DIMENSIONS": ["y", "x"], "_Unsigned": "true"}"#;
    let meta = ArrayMeta::from_v2(zarray, Some(zattrs)).unwrap();
    assert_eq!(meta.dtype, SampleType::Uint16);

    let samples: [i16; 4] = [-1, -2, -32768, 42];
    let raw: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut store = MemoryStore::new();
    store.insert("u16/0.0", raw.clone());

    let wb = read_chunk_window(&store, "u16", &meta, 0, 0, 2, 2)
        .await
        .unwrap();
    assert_eq!(wb.sample_f64_checked(0, 0), 65535.0);
    assert_eq!(wb.sample_f64_checked(1, 0), 65534.0);
    assert_eq!(wb.sample_f64_checked(0, 1), 32768.0);
    assert_eq!(wb.sample_f64_checked(1, 1), 42.0);

    // 2) Same values with scale_factor = 0.01, add_offset = 100 -> -1 becomes 65535 * 0.01 + 100 = 755.35
    let zattrs_scaled = br#"{
            "_ARRAY_DIMENSIONS": ["y", "x"],
            "_Unsigned": "true",
            "scale_factor": 0.01,
            "add_offset": 100.0
        }"#;
    let meta_scaled = ArrayMeta::from_v2(zarray, Some(zattrs_scaled)).unwrap();
    let wb_scaled = read_chunk_window(&store, "u16", &meta_scaled, 0, 0, 2, 2)
        .await
        .unwrap();
    assert!((wb_scaled.sample_f64_checked(0, 0) - 755.35).abs() < 1e-3);
    assert!((wb_scaled.sample_f64_checked(1, 0) - 755.34).abs() < 1e-3);
    assert!((wb_scaled.sample_f64_checked(0, 1) - 427.68).abs() < 1e-3);

    // 3) _FillValue = -1 with _Unsigned = "true" masks stored -1 (65535) and keeps -2 (65534)
    let zattrs_fill = br#"{
            "_ARRAY_DIMENSIONS": ["y", "x"],
            "_Unsigned": "true",
            "_FillValue": -1
        }"#;
    let meta_fill = ArrayMeta::from_v2(zarray, Some(zattrs_fill)).unwrap();
    assert_eq!(meta_fill.effective_nodata(), Some(65535.0));
    let wb_fill = read_chunk_window(&store, "u16", &meta_fill, 0, 0, 2, 2)
        .await
        .unwrap();
    assert!(wb_fill.sample_f64_checked(0, 0).is_nan());
    assert_eq!(wb_fill.sample_f64_checked(1, 0), 65534.0);
    assert_eq!(wb_fill.sample_f64_checked(0, 1), 32768.0);
    assert_eq!(wb_fill.sample_f64_checked(1, 1), 42.0);
}

#[tokio::test]
async fn missing_value_and_fill_value_both_mask_across_dtypes_and_temporal() {
    // 1) Float32 with _FillValue = -9999 and missing_value = -999
    let zarray_f32 = br#"{
            "zarr_format": 2,
            "shape": [2, 2],
            "chunks": [2, 2],
            "dtype": "<f4",
            "fill_value": -9999.0,
            "order": "C",
            "compressor": null
        }"#;
    let zattrs_both = br#"{
            "_ARRAY_DIMENSIONS": ["y", "x"],
            "_FillValue": -9999.0,
            "missing_value": -999.0
        }"#;
    let meta_f32 = ArrayMeta::from_v2(zarray_f32, Some(zattrs_both)).unwrap();
    let f32_raw: Vec<u8> = [-9999.0_f32, -999.0, 10.0, 20.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut store = MemoryStore::new();
    store.insert("f32v/0.0", f32_raw);
    let wb = read_chunk_window(&store, "f32v", &meta_f32, 0, 0, 2, 2)
        .await
        .unwrap();
    assert!(wb.sample_f64_checked(0, 0).is_nan());
    assert!(wb.sample_f64_checked(1, 0).is_nan());
    assert_eq!(wb.sample_f64_checked(0, 1), 10.0);
    assert_eq!(wb.sample_f64_checked(1, 1), 20.0);

    // 2) Uint16 (from int16 + _Unsigned = "true") with BOTH _FillValue = -1 (65535) and missing_value = -2 (65534)
    let zarray_i16 = br#"{
            "zarr_format": 2,
            "shape": [2, 2],
            "chunks": [2, 2],
            "dtype": "<i2",
            "fill_value": -1,
            "order": "C",
            "compressor": null
        }"#;
    let zattrs_u16_both = br#"{
            "_ARRAY_DIMENSIONS": ["y", "x"],
            "_Unsigned": "true",
            "_FillValue": -1,
            "missing_value": -2
        }"#;
    let meta_u16 = ArrayMeta::from_v2(zarray_i16, Some(zattrs_u16_both)).unwrap();
    let i16_raw: Vec<u8> = [-1_i16, -2, -32768, 7]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    store.insert("u16v/0.0", i16_raw);
    let wb_u16 = read_chunk_window(&store, "u16v", &meta_u16, 0, 0, 2, 2)
        .await
        .unwrap();
    assert!(wb_u16.sample_f64_checked(0, 0).is_nan());
    assert!(wb_u16.sample_f64_checked(1, 0).is_nan());
    assert_eq!(wb_u16.sample_f64_checked(0, 1), 32768.0);
    assert_eq!(wb_u16.sample_f64_checked(1, 1), 7.0);

    // 3) Int64 exact path with _FillValue = -9999 and missing_value = -999
    let zarr_i64 = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "int64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": -9999,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {"_FillValue": -9999, "missing_value": -999}
        }"#;
    let meta_i64 = ArrayMeta::from_v3(zarr_i64).unwrap();
    let i64_raw: Vec<u8> = [-9999_i64, -999, 9_007_199_254_740_993, 42]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    store.insert("i64both/zarr.json", zarr_i64.to_vec());
    store.insert("i64both/c/0/0", i64_raw);
    let exact = ChunkWindowRequest::new("i64both", &meta_i64, 0, 0, 2, 2)
        .read_chunk_window_exact_int64(&store, None)
        .await
        .unwrap();
    assert_eq!(exact.sample_i64_checked(0, 0), None);
    assert_eq!(exact.sample_i64_checked(1, 0), None);
    assert_eq!(exact.sample_i64_checked(0, 1), Some(9_007_199_254_740_993));
    assert_eq!(exact.sample_i64_checked(1, 1), Some(42));

    // 4) 3-D temporal mean with _FillValue = -9999 and missing_value = -999
    let zarr_t = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [3, 1, 1],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3, 1, 1]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": -9999.0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["time", "y", "x"],
            "attributes": {"_FillValue": -9999.0, "missing_value": -999.0}
        }"#;
    let meta_t = ArrayMeta::from_v3(zarr_t).unwrap();
    let dims_t = arrange_dims(&meta_t).unwrap();
    let t_raw: Vec<u8> = [-9999.0_f32, -999.0, 25.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    store.insert("t3d/c/0/0/0", t_raw);
    let slices = vec![
        TemporalSlice {
            slice_idx: 0,
            t_val: 0.0,
            duration_days: 1.0,
            is_last: false,
        },
        TemporalSlice {
            slice_idx: 1,
            t_val: 1.0,
            duration_days: 1.0,
            is_last: false,
        },
        TemporalSlice {
            slice_idx: 2,
            t_val: 2.0,
            duration_days: 1.0,
            is_last: true,
        },
    ];
    let wb_t = read_temporal_window_with_caps(
        &store,
        &TemporalWindowRequest::new(
            "t3d",
            &meta_t,
            &dims_t,
            TemporalOp::Mean,
            &slices,
            PixelWindow::new(0..1, 0..1).unwrap(),
        )
        .with_concurrency(4),
    )
    .await
    .unwrap();
    assert_eq!(wb_t.sample_f64_checked(0, 0), 25.0);
}

#[tokio::test]
async fn zarr_v3_storage_fill_value_does_not_mask_written_zeros() {
    let make_v3 = |dtype: &str, attrs: serde_json::Value| {
        ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 4],
            "data_type": dtype,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": attrs,
        }))
        .unwrap()
    };

    let mut store = MemoryStore::new();
    // Chunk (0, 0) written with [0, 1, 2, 255]; chunk (0, 1) left unwritten.
    store.insert("cls/c/0/0", vec![0u8, 1, 2, 255]);

    // 1) No CF attributes: written 0 is valid, and unwritten chunk (0, 1) materializes valid
    //    storage fill 0 (#1878).
    let meta_no_cf = make_v3("uint8", serde_json::json!({}));
    let wb = read_chunk_window(&store, "cls", &meta_no_cf, 0, 0, 4, 2)
        .await
        .unwrap();
    assert_eq!(wb.sample_f64_checked(0, 0), 0.0);
    assert_eq!(wb.sample_f64_checked(1, 0), 1.0);
    assert_eq!(wb.sample_f64_checked(0, 1), 2.0);
    assert_eq!(wb.sample_f64_checked(1, 1), 255.0);
    assert!(
        wb.blocks[1].is_some(),
        "unwritten v3 chunk with valid storage fill must materialize fill samples"
    );
    assert_eq!(wb.sample_f64_checked(2, 0), 0.0);
    assert_eq!(wb.sample_f64_checked(3, 1), 0.0);

    // 2) CF _FillValue = 0: written 0 AND unwritten chunk (0, 1) ARE masked.
    let meta_cf_fill = make_v3("uint8", serde_json::json!({"_FillValue": 0}));
    let wb_fill = read_chunk_window(&store, "cls", &meta_cf_fill, 0, 0, 4, 2)
        .await
        .unwrap();
    assert!(wb_fill.sample_f64_checked(0, 0).is_nan());
    assert_eq!(wb_fill.sample_f64_checked(1, 0), 1.0);
    assert!(
        wb_fill.blocks[1].is_none(),
        "unwritten v3 chunk masked by CF _FillValue remains absent/masked"
    );
    assert!(wb_fill.sample_f64_checked(2, 0).is_nan());

    // 3) CF missing_value = 255: 255 IS masked, 0 remains valid.
    let meta_cf_miss = make_v3("uint8", serde_json::json!({"missing_value": 255}));
    let wb_miss = read_chunk_window(&store, "cls", &meta_cf_miss, 0, 0, 2, 2)
        .await
        .unwrap();
    assert_eq!(wb_miss.sample_f64_checked(0, 0), 0.0);
    assert!(wb_miss.sample_f64_checked(1, 1).is_nan());

    // 4) Exact int64/uint64 path on Zarr v3 with fill_value = 0 and no CF attributes keeps 0 valid.
    let meta_u64 = make_v3("uint64", serde_json::json!({}));
    let u64_raw: Vec<u8> = [0u64, 1, 2, 3]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    store.insert("u64_zero/c/0/0", u64_raw);
    let win_u64 = ChunkWindowRequest::new("u64_zero", &meta_u64, 0, 0, 2, 2)
        .read_chunk_window_exact_int64(&store, None)
        .await
        .unwrap();
    assert_eq!(win_u64.sample_u64_checked(0, 0), Some(0));
    assert_eq!(win_u64.sample_u64_checked(1, 0), Some(1));
}

#[tokio::test]
async fn vector_missing_value_masks_all_entries_before_scaling_and_preserves_v3_fill() {
    // Issue #1249: 2x3 int16 variable with missing_value: [-9999, -32768] and separate storage
    // fill_value: -12345. All 6 samples written: [[-9999, -32768, 10], [20, 30, 40]].
    let raw_i16: Vec<u8> = [-9999i16, -32768, 10, 20, 30, 40]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    // 1) Zarr v2 with vector missing_value + separate storage fill_value
    let mut meta_v2 = ArrayMeta::from_v2_value(
        &serde_json::json!({
            "zarr_format": 2,
            "shape": [2, 3],
            "chunks": [2, 3],
            "dtype": "<i2",
            "compressor": null,
            "fill_value": -12345,
            "order": "C",
            "filters": null
        }),
        Some(&serde_json::json!({
            "missing_value": [-9999, -32768]
        })),
    )
    .unwrap();
    let mut store = MemoryStore::new();
    store.insert("v/0.0", raw_i16.clone());

    let wb = read_chunk_window(&store, "v", &meta_v2, 0, 0, 3, 2)
        .await
        .unwrap();
    assert!(wb.sample_f64_checked(0, 0).is_nan());
    assert!(wb.sample_f64_checked(1, 0).is_nan());
    assert_eq!(wb.sample_f64_checked(2, 0), 10.0);
    assert_eq!(wb.sample_f64_checked(0, 1), 20.0);
    assert_eq!(wb.sample_f64_checked(1, 1), 30.0);
    assert_eq!(wb.sample_f64_checked(2, 1), 40.0);

    // 2) Vector missing_value masked BEFORE scale_factor / add_offset
    meta_v2
        .attributes
        .insert("scale_factor".into(), serde_json::json!(0.5));
    meta_v2
        .attributes
        .insert("add_offset".into(), serde_json::json!(100.0));
    let wb_scaled = read_chunk_window(&store, "v", &meta_v2, 0, 0, 3, 2)
        .await
        .unwrap();
    assert!(wb_scaled.sample_f64_checked(0, 0).is_nan());
    assert!(wb_scaled.sample_f64_checked(1, 0).is_nan());
    assert_eq!(wb_scaled.sample_f64_checked(2, 0), 105.0);
    assert_eq!(wb_scaled.sample_f64_checked(0, 1), 110.0);

    // 3) Zarr v3: vector missing_value masks both entries, while storage fill_value (-12345)
    // remains valid when written and not declared in CF _FillValue / missing_value (#1334).
    let raw_v3: Vec<u8> = [-9999i16, -32768, -12345, 20, 30, 40]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let meta_v3 = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 3],
        "data_type": "int16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 3]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": -12345,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["y", "x"],
        "attributes": {"missing_value": [-9999, -32768]},
    }))
    .unwrap();
    store.insert("v3/c/0/0", raw_v3);
    let wb_v3 = read_chunk_window(&store, "v3", &meta_v3, 0, 0, 3, 2)
        .await
        .unwrap();
    assert!(wb_v3.sample_f64_checked(0, 0).is_nan());
    assert!(wb_v3.sample_f64_checked(1, 0).is_nan());
    assert_eq!(wb_v3.sample_f64_checked(2, 0), -12345.0);
}

#[tokio::test]
async fn nodata_override_adds_to_metadata_sentinels_at_decode_boundary_across_paths() {
    // Issue #1250: Zarr v3 int16 (time=2, y=2, x=4) with chunk_shape [1, 2, 3] so
    // chunk (t, 0, 0) has written [-9999, -7, 10] in row 0 and chunk (t, 0, 1) is unwritten.
    let meta = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2, 4],
        "data_type": "int16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 3]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": -9999,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["time", "y", "x"],
        "attributes": {"_FillValue": -9999},
    }))
    .unwrap();
    let t0_bytes: Vec<u8> = [-9999i16, -7, 10, 20, 30, 40]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let t1_bytes: Vec<u8> = [-9999i16, -7, 11, 21, 31, 41]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut store = MemoryStore::new();
    store.insert("v/c/0/0/0", t0_bytes);
    store.insert("v/c/1/0/0", t1_bytes);
    // Chunk x=1 (col 3) is intentionally unwritten.

    // 1) ChunkWindowRequest without override: [-9999 -> NaN, -7, 10, unwritten -> NaN]
    let wb_default = ChunkWindowRequest::new("v", &meta, 0, 0, 4, 2)
        .with_band(Some(0))
        .read_chunk_window(&store)
        .await
        .unwrap();
    assert!(wb_default.sample_f64_checked(0, 0).is_nan());
    assert_eq!(wb_default.sample_f64_checked(1, 0), -7.0);
    assert_eq!(wb_default.sample_f64_checked(2, 0), 10.0);
    assert!(wb_default.sample_f64_checked(3, 0).is_nan());

    // 2) ChunkWindowRequest with nodata_override = Some(-7.0): -7 is masked in addition to
    //    the CF sentinel -9999 (TiTiler's Zarr behaviour); the unwritten chunk stays masked.
    let wb_override = ChunkWindowRequest::new("v", &meta, 0, 0, 4, 2)
        .with_band(Some(0))
        .with_nodata_override(Some(-7.0))
        .read_chunk_window(&store)
        .await
        .unwrap();
    assert!(wb_override.sample_f64_checked(0, 0).is_nan());
    assert!(wb_override.sample_f64_checked(1, 0).is_nan());
    assert_eq!(wb_override.sample_f64_checked(2, 0), 10.0);
    assert!(wb_override.sample_f64_checked(3, 0).is_nan());

    // 3) SparseChunksRequest with nodata_override = Some(-7.0): the same additive policy.
    let sparse = SparseChunksRequest::new("v", &meta, &[(0, 0), (1, 0)])
        .with_band(Some(0))
        .with_nodata_override(Some(-7.0))
        .read_sparse_chunks(&store)
        .await
        .unwrap();
    let blk0 = sparse.chunks.get(&(0, 0)).unwrap().as_ref().unwrap();
    assert!(blk0.data.get_f64(0).is_nan());
    assert!(blk0.data.get_f64(1).is_nan());
    assert_eq!(blk0.data.get_f64(2), 10.0);
    assert!(sparse.chunks.get(&(1, 0)).unwrap().is_none());

    // 4) Exact int64 window with nodata_override = Some(-7.0) and non-integer Some(0.5):
    let meta_i64 = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [1, 3],
        "data_type": "int64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 3]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": -9999,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["y", "x"],
        "attributes": {"_FillValue": -9999, "missing_value": [-32768]},
    }))
    .unwrap();
    let i64_bytes: Vec<u8> = [-9999i64, -7, -32768]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    store.insert("i64v/c/0/0", i64_bytes);
    let exact_override = ChunkWindowRequest::new("i64v", &meta_i64, 0, 0, 3, 1)
        .read_chunk_window_exact_int64(&store, Some(-7.0))
        .await
        .unwrap();
    assert_eq!(exact_override.sample_i64_checked(0, 0), None);
    assert_eq!(exact_override.sample_i64_checked(1, 0), None);
    assert_eq!(exact_override.sample_i64_checked(2, 0), None);

    let exact_frac = ChunkWindowRequest::new("i64v", &meta_i64, 0, 0, 3, 1)
        .read_chunk_window_exact_int64(&store, Some(0.5))
        .await
        .unwrap();
    // A non-integer override cannot match an int64 sample; the CF sentinels stay masked.
    assert_eq!(exact_frac.sample_i64_checked(0, 0), None);
    assert_eq!(exact_frac.sample_i64_checked(1, 0), Some(-7));
    assert_eq!(exact_frac.sample_i64_checked(2, 0), None);

    // 5) Ordinary window & sparse reads on Int64 and Uint64 with CF sentinels + nodata_override:
    let i64_bytes2: Vec<u8> = [-9999i64, -7, 10]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    store.insert("i64w/c/0/0", i64_bytes2);
    let i64_win = ChunkWindowRequest::new("i64w", &meta_i64, 0, 0, 3, 1)
        .with_nodata_override(Some(-7.0))
        .read_chunk_window(&store)
        .await
        .unwrap();
    let i64_blk = i64_win.blocks[0].as_ref().unwrap();
    assert!(
        i64_blk.data.get_f64(0).is_nan(),
        "CF _FillValue -9999 must be masked"
    );
    assert!(
        i64_blk.data.get_f64(1).is_nan(),
        "override -7 must be masked on ordinary Int64 window"
    );
    assert_eq!(i64_blk.data.get_f64(2), 10.0);

    let i64_sparse = SparseChunksRequest::new("i64w", &meta_i64, &[(0, 0)])
        .with_nodata_override(Some(-7.0))
        .read_sparse_chunks(&store)
        .await
        .unwrap();
    let i64_sblk = i64_sparse.chunks.get(&(0, 0)).unwrap().as_ref().unwrap();
    assert!(i64_sblk.data.get_f64(0).is_nan());
    assert!(i64_sblk.data.get_f64(1).is_nan());
    assert_eq!(i64_sblk.data.get_f64(2), 10.0);

    let meta_u64 = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [1, 3],
        "data_type": "uint64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 3]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 9999,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["y", "x"],
        "attributes": {"_FillValue": 9999},
    }))
    .unwrap();
    let u64_bytes: Vec<u8> = [9999u64, 7, 10]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    store.insert("u64w/c/0/0", u64_bytes);
    let u64_win = ChunkWindowRequest::new("u64w", &meta_u64, 0, 0, 3, 1)
        .with_nodata_override(Some(7.0))
        .read_chunk_window(&store)
        .await
        .unwrap();
    let u64_blk = u64_win.blocks[0].as_ref().unwrap();
    assert!(
        u64_blk.data.get_f64(0).is_nan(),
        "CF _FillValue 9999 must be masked"
    );
    assert!(
        u64_blk.data.get_f64(1).is_nan(),
        "override 7 must be masked on ordinary Uint64 window"
    );
    assert_eq!(u64_blk.data.get_f64(2), 10.0);

    let u64_sparse = SparseChunksRequest::new("u64w", &meta_u64, &[(0, 0)])
        .with_nodata_override(Some(7.0))
        .read_sparse_chunks(&store)
        .await
        .unwrap();
    let u64_sblk = u64_sparse.chunks.get(&(0, 0)).unwrap().as_ref().unwrap();
    assert!(u64_sblk.data.get_f64(0).is_nan());
    assert!(u64_sblk.data.get_f64(1).is_nan());
    assert_eq!(u64_sblk.data.get_f64(2), 10.0);
}

#[tokio::test]
async fn decoded_chunk_cache_reuses_decoded_5d_chunk_across_distinct_slices() {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CachingCountingStore {
        inner: MemoryStore,
        gets: AtomicUsize,
        decoded: Mutex<HashMap<String, Arc<crate::ValidatedChunkEntry>>>,
    }

    impl ZarrStore for CachingCountingStore {
        fn get<'a>(
            &'a self,
            key: &'a str,
        ) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            self.gets.fetch_add(1, Ordering::SeqCst);
            self.inner.get(key)
        }

        fn get_range<'a>(
            &'a self,
            key: &'a str,
            start: u64,
            end: u64,
        ) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            self.gets.fetch_add(1, Ordering::SeqCst);
            self.inner.get_range(key, start, end)
        }

        fn get_suffix_with_size_and_validator<'a>(
            &'a self,
            key: &'a str,
            suffix_bytes: u64,
        ) -> crate::BoxFuture<'a, Result<Option<crate::store::SuffixWithSizeAndValidator>, ZarrError>>
        {
            self.inner
                .get_suffix_with_size_and_validator(key, suffix_bytes)
        }

        decoded_map_cache!();
    }

    // 5D cube: (ensemble=2, time=3, level=2, y=4, x=4) in a single chunk [2, 3, 2, 4, 4]
    let meta = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 3, 2, 4, 4],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 3, 2, 4, 4]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": "NaN",
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["ensemble", "time", "level", "y", "x"],
        "attributes": {},
    }))
    .unwrap();

    let mut raw = Vec::with_capacity(2 * 3 * 2 * 4 * 4 * 4);
    for ens in 0..2u32 {
        for t in 0..3u32 {
            for lv in 0..2u32 {
                for y in 0..4u32 {
                    for x in 0..4u32 {
                        let val = (ens * 1000 + t * 100 + lv * 10 + y * 4 + x) as f32;
                        raw.extend_from_slice(&val.to_le_bytes());
                    }
                }
            }
        }
    }

    let mut inner = MemoryStore::new();
    inner.insert("cube5d/c/0/0/0/0/0", raw);
    let store = CachingCountingStore {
        inner,
        gets: AtomicUsize::new(0),
        decoded: Mutex::new(HashMap::new()),
    };

    let dims = crate::select::arrange_dims(&meta).unwrap();

    // Read 6 distinct (ensemble, time, level) slices from the SAME 5D chunk.
    for (ens, t, lv) in [
        (0, 0, 0),
        (0, 1, 0),
        (0, 2, 1),
        (1, 0, 1),
        (1, 1, 0),
        (1, 2, 1),
    ] {
        let pinned = [
            (0usize, ens as u64),
            (1usize, t as u64),
            (2usize, lv as u64),
        ];
        let wb = ChunkWindowRequest::new("cube5d", &meta, 0, 0, 4, 4)
            .with_slices(&dims, &pinned)
            .read_chunk_window(&store)
            .await
            .unwrap();
        let blk = wb.blocks[0].as_ref().expect("5D slice block present");
        let expected = (ens * 1000 + t * 100 + lv * 10 + 2 * 4 + 3) as f64;
        assert_eq!(blk.data.get_f64(2 * 4 + 3), expected);
    }

    // Underlying store `get()` must have been called ONLY ONCE across all 6 distinct 5D slices!
    assert_eq!(
        store.gets.load(Ordering::SeqCst),
        1,
        "all 6 distinct 5D slices in the same chunk must share 1 decoded-chunk entry"
    );

    // Sharded 3D array: (time=2, y=4, x=4), shard=[2, 4, 4], inner chunk=[2, 4, 4].
    // Reading t=0 then t=1 must hit the sharded decoded-chunk cache on t=1 (zero extra range GETs).
    let sharded_meta = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 4, 4],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 4, 4]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": "NaN",
        "codecs": [{
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [2, 4, 4],
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "index_codecs": [
                    {"name": "bytes", "configuration": {"endian": "little"}},
                    {"name": "crc32c"}
                ],
                "index_location": "end"
            }
        }],
        "dimension_names": ["time", "y", "x"],
        "attributes": {},
    }))
    .unwrap();
    let mut inner_bytes = Vec::with_capacity(2 * 4 * 4 * 4);
    for t in 0..2u32 {
        for y in 0..4u32 {
            for x in 0..4u32 {
                inner_bytes.extend_from_slice(&((t * 100 + y * 4 + x) as f32).to_le_bytes());
            }
        }
    }
    let mut shard_blob = inner_bytes.clone();
    let mut index_raw = Vec::with_capacity(20);
    index_raw.extend_from_slice(&0u64.to_le_bytes());
    index_raw.extend_from_slice(&(inner_bytes.len() as u64).to_le_bytes());
    let crc = crc32c::crc32c(&index_raw);
    index_raw.extend_from_slice(&crc.to_le_bytes());
    shard_blob.extend_from_slice(&index_raw);

    let mut sharded_inner = MemoryStore::new();
    sharded_inner.insert("sh3d/c/0/0/0", shard_blob);
    let sharded_store = CachingCountingStore {
        inner: sharded_inner,
        gets: AtomicUsize::new(0),
        decoded: Mutex::new(HashMap::new()),
    };
    let sharded_dims = crate::select::arrange_dims(&sharded_meta).unwrap();
    for t in [0u64, 1u64] {
        let wb = ChunkWindowRequest::new("sh3d", &sharded_meta, 0, 0, 4, 4)
            .with_slices(&sharded_dims, &[(0usize, t)])
            .read_chunk_window(&sharded_store)
            .await
            .unwrap();
        let blk = wb.blocks[0].as_ref().expect("sharded 3D slice present");
        assert_eq!(
            blk.data.get_f64(2 * 4 + 3),
            (t as u32 * 100 + 2 * 4 + 3) as f64
        );
    }
    assert_eq!(
        sharded_store.gets.load(Ordering::SeqCst),
        1,
        "second slice of sharded 3D inner chunk must hit decoded cache with 0 extra range GETs"
    );
}

fn encode_test_blosc_lz4(raw: &[u8], typesize: usize, blocksize: usize, shuffle: bool) -> Vec<u8> {
    const BLOSC_DOSHUFFLE: u8 = 0x01;
    const BLOSC_NON_SPLIT: u8 = 0x10;
    const COMP_LZ4: u8 = 1;
    let nbytes = raw.len();
    let nblocks = nbytes.div_ceil(blocksize);
    let mut flags = BLOSC_NON_SPLIT | (COMP_LZ4 << 5);
    if shuffle && typesize > 1 {
        flags |= BLOSC_DOSHUFFLE;
    }
    let header_and_bstarts = 16 + nblocks * 4;
    let mut buf = vec![0u8; header_and_bstarts];
    let mut bstarts = Vec::with_capacity(nblocks);
    for j in 0..nblocks {
        let start = j * blocksize;
        let end = (start + blocksize).min(nbytes);
        let blk = &raw[start..end];
        let filtered: Vec<u8> = if shuffle && typesize > 1 {
            let count = blk.len() / typesize;
            let mut out = vec![0u8; blk.len()];
            for i in 0..count {
                for b in 0..typesize {
                    out[b * count + i] = blk[i * typesize + b];
                }
            }
            let rem = count * typesize;
            out[rem..].copy_from_slice(&blk[rem..]);
            out
        } else {
            blk.to_vec()
        };
        let comp = lz4_flex::block::compress(&filtered);
        bstarts.push(buf.len() as i32);
        if comp.len() < filtered.len() {
            buf.extend_from_slice(&(comp.len() as i32).to_le_bytes());
            buf.extend_from_slice(&comp);
        } else {
            buf.extend_from_slice(&(filtered.len() as i32).to_le_bytes());
            buf.extend_from_slice(&filtered);
        }
    }
    let cbytes = buf.len() as i32;
    buf[0] = 2;
    buf[1] = 1;
    buf[2] = flags;
    buf[3] = typesize as u8;
    buf[4..8].copy_from_slice(&(nbytes as i32).to_le_bytes());
    buf[8..12].copy_from_slice(&(blocksize as i32).to_le_bytes());
    buf[12..16].copy_from_slice(&cbytes.to_le_bytes());
    for (j, bs) in bstarts.iter().enumerate() {
        let p = 16 + j * 4;
        buf[p..p + 4].copy_from_slice(&bs.to_le_bytes());
    }
    buf
}

#[tokio::test]
async fn nd_slice_pushdown_density_endian_transposed_and_whole_chunk_validity() {
    use crate::CodecSpec;
    // 1) Dense 2-D [Y, X] and singleton [1, Y, X] must return None from PlaneSlicePlan::try_compile
    //    so they stay on the bulk decode path.
    let dense_codecs = vec![
        little_endian_bytes(),
        codec(
            "blosc",
            serde_json::json!({
                "cname": "lz4",
                "clevel": 1,
                "shuffle": "shuffle",
                "typesize": 4,
                "blocksize": 256,
            }),
        ),
    ];
    let mk_meta = |shape: Vec<u64>,
                   endianness: Endianness,
                   codecs: Vec<CodecSpec>,
                   dim_names: Option<Vec<&str>>| ArrayMeta {
        version: ZarrVersion::V3,
        shape: shape.clone(),
        chunk_shape: shape,
        dtype: SampleType::Float32,
        string_dtype: None,
        endianness,
        fill_value: None,
        fill_value_typed: None,
        codecs,
        chunk_key: ChunkKeyEncoding::Default { separator: '/' },
        dimension_names: dim_names.map(|v| v.into_iter().map(|s| Some(s.to_string())).collect()),
        attributes: Default::default(),
        unreadable: None,
        cf_unsigned: false,
        stage_plan: None,
    };
    let meta_2d = mk_meta(vec![8, 8], Endianness::Little, dense_codecs.clone(), None);
    assert!(
        PlaneSlicePlan::try_compile(&meta_2d, &[8, 8], &meta_2d.codecs, 0, 1, &[], "c/0/0")
            .unwrap()
            .is_none(),
        "2-D dense plane must use bulk path"
    );
    let meta_singleton = mk_meta(
        vec![1, 8, 8],
        Endianness::Little,
        dense_codecs.clone(),
        None,
    );
    assert!(
        PlaneSlicePlan::try_compile(
            &meta_singleton,
            &[1, 8, 8],
            &meta_singleton.codecs,
            1,
            2,
            &[(0, 0)],
            "c/0/0/0",
        )
        .unwrap()
        .is_none(),
        "singleton [1, Y, X] dense plane must use bulk path"
    );

    // 2) Transposed Fortran-order [T=4, Y=8, X=8] with Big-Endian f32 + Blosc LZ4:
    //    verify exact parity with full decode across every time slice.
    let (nt, ny, nx) = (4usize, 8usize, 8usize);
    let mut wire = Vec::with_capacity(nt * ny * nx * 4);
    // Stored order [2, 1, 0] -> X slowest, Y middle, T fastest
    for x in 0..nx {
        for y in 0..ny {
            for t in 0..nt {
                let v = (t * 1000 + y * 10 + x) as f32 + 0.25;
                wire.extend_from_slice(&v.to_be_bytes());
            }
        }
    }
    let blosc_payload = encode_test_blosc_lz4(&wire, 4, 128, true);
    let codecs = vec![
        codec("transpose", serde_json::json!({ "order": [2, 1, 0] })),
        codec("bytes", serde_json::json!({ "endian": "big" })),
        codec(
            "blosc",
            serde_json::json!({
                "cname": "lz4",
                "clevel": 1,
                "shuffle": "shuffle",
                "typesize": 4,
                "blocksize": 128,
            }),
        ),
    ];
    let meta = mk_meta(
        vec![nt as u64, ny as u64, nx as u64],
        Endianness::Big,
        codecs,
        Some(vec!["time", "y", "x"]),
    );
    let mut store = MemoryStore::new();
    store.insert("be3d/c/0/0/0", blosc_payload);
    let dims = crate::select::arrange_dims(&meta).unwrap();
    for t in 0..nt {
        let wb = ChunkWindowRequest::new("be3d", &meta, 0, 0, nx as u32, ny as u32)
            .with_slices(&dims, &[(0usize, t as u64)])
            .read_chunk_window(&store)
            .await
            .unwrap();
        let blk = wb.blocks[0].as_ref().expect("plane present");
        for y in 0..ny {
            for x in 0..nx {
                let expected = (t * 1000 + y * 10 + x) as f64 + 0.25;
                assert_eq!(blk.data.get_f64(y * nx + x), expected);
            }
        }
    }

    // 3) Whole-chunk validity: corrupting a block that does NOT intersect slice t=0
    //    must still return an error (matching full-chunk decode semantics).
    let mut c_wire = Vec::with_capacity(nt * ny * nx * 4);
    for t in 0..nt {
        for y in 0..ny {
            for x in 0..nx {
                let v = (t * 100 + y * 10 + x) as f32;
                c_wire.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let mut corrupt_blosc = encode_test_blosc_lz4(&c_wire, 4, 256, true);
    let nblocks = c_wire.len().div_ceil(256);
    let last_bstart_pos = 16 + (nblocks - 1) * 4;
    let last_bstart = i32::from_le_bytes(
        corrupt_blosc[last_bstart_pos..last_bstart_pos + 4]
            .try_into()
            .unwrap(),
    ) as usize;
    corrupt_blosc[last_bstart..last_bstart + 4].copy_from_slice(&(-999i32).to_le_bytes());

    let c_meta = mk_meta(
        vec![nt as u64, ny as u64, nx as u64],
        Endianness::Little,
        dense_codecs,
        Some(vec!["time", "y", "x"]),
    );
    let mut corrupt_store = MemoryStore::new();
    corrupt_store.insert("bad/c/0/0/0", corrupt_blosc);
    let c_dims = crate::select::arrange_dims(&c_meta).unwrap();
    let res = ChunkWindowRequest::new("bad", &c_meta, 0, 0, nx as u32, ny as u32)
        .with_slices(&c_dims, &[(0usize, 0)])
        .read_chunk_window(&corrupt_store)
        .await;
    assert!(
        res.is_err(),
        "corrupt unread Blosc block must still fail under default whole-chunk validity"
    );

    // 4) Overlong raw uncompressed chunk must be rejected (matching full-chunk decode).
    let raw_codecs = vec![little_endian_bytes()];
    let raw_meta = mk_meta(
        vec![nt as u64, ny as u64, nx as u64],
        Endianness::Little,
        raw_codecs,
        Some(vec!["time", "y", "x"]),
    );
    let mut overlong_wire = c_wire.clone();
    overlong_wire.extend_from_slice(&[0u8; 4]);
    let mut overlong_store = MemoryStore::new();
    overlong_store.insert("over/c/0/0/0", overlong_wire);
    let raw_dims = crate::select::arrange_dims(&raw_meta).unwrap();
    assert!(
        ChunkWindowRequest::new("over", &raw_meta, 0, 0, nx as u32, ny as u32)
            .with_slices(&raw_dims, &[(0usize, 0)])
            .read_chunk_window(&overlong_store)
            .await
            .is_err(),
        "overlong raw chunk must fail pushdown identically to full decode"
    );

    // 5) Unwritten chunk exceeding 128 MiB decode cap with fill_value must succeed without
    //    tripping planner errors: valid v3 storage fill materializes the 2-D plane, while
    //    masked (NaN) storage fill returns None.
    let mut huge_meta = mk_meta(
        vec![48, 1024, 1024],
        Endianness::Little,
        vec![little_endian_bytes()],
        Some(vec!["time", "y", "x"]),
    );
    huge_meta.fill_value = Some(0.0);
    let empty_store = MemoryStore::new();
    let huge_dims = crate::select::arrange_dims(&huge_meta).unwrap();
    let huge_wb = ChunkWindowRequest::new("empty", &huge_meta, 0, 0, 1024, 1024)
        .with_slices(&huge_dims, &[(0usize, 0)])
        .read_chunk_window(&empty_store)
        .await
        .unwrap();
    assert!(huge_wb.blocks[0].is_some());
    assert_eq!(huge_wb.sample_f64_checked(0, 0), 0.0);
    huge_meta.fill_value = Some(f64::NAN);
    let huge_nan_wb = ChunkWindowRequest::new("empty", &huge_meta, 0, 0, 1024, 1024)
        .with_slices(&huge_dims, &[(0usize, 0)])
        .read_chunk_window(&empty_store)
        .await
        .unwrap();
    assert!(huge_nan_wb.blocks[0].is_none());

    // 6) Repeated `bytes` stage must be declined by PlaneSlicePlan::try_compile.
    let double_bytes = vec![
        codec("bytes", serde_json::json!({ "endian": "big" })),
        codec("bytes", serde_json::json!({ "endian": "big" })),
    ];
    let dbl_meta = mk_meta(
        vec![nt as u64, ny as u64, nx as u64],
        Endianness::Big,
        double_bytes,
        Some(vec!["time", "y", "x"]),
    );
    assert!(
        PlaneSlicePlan::try_compile(
            &dbl_meta,
            &dbl_meta.chunk_shape,
            &dbl_meta.codecs,
            1,
            2,
            &[(0, 0)],
            "c/0/0/0",
        )
        .is_err(),
        "repeated bytes stage must fail compilation"
    );

    // 7) Empty v2 codec chain with Big endianness must match full decode (no spurious byte swap).
    let mut empty_meta = mk_meta(
        vec![2, 1, 1],
        Endianness::Big,
        vec![],
        Some(vec!["time", "y", "x"]),
    );
    empty_meta.version = ZarrVersion::V2;
    empty_meta.dtype = SampleType::Uint16;
    let empty_plan = PlaneSlicePlan::try_compile(
        &empty_meta,
        &empty_meta.chunk_shape,
        &empty_meta.codecs,
        1,
        2,
        &[(0, 0)],
        "0.0.0",
    )
    .unwrap()
    .expect("non-dense empty-codec chunk compiles");
    let raw_u16 = [0x00u8, 0x01u8, 0x00u8, 0x02u8];
    let pushdown_bytes = empty_plan.extract_plane_bytes(&raw_u16, "0.0.0").unwrap();
    let full_bytes = crate::codecs::decode_chunk_bytes(&empty_meta, &raw_u16, "0.0.0").unwrap();
    assert_eq!(pushdown_bytes.as_ref(), &full_bytes[..2]);
}

#[tokio::test]
async fn consolidated_only_v2_and_v3_exact_int64_storage_fill_1628() {
    // Consolidated-only v2 store (NO per-array `.zarray` key in store!):
    // fill_value = 2^53 + 1 = 9007199254740993, neighbor = 2^53 = 9007199254740992.
    // Without typed storage fill on `ArrayMeta`, `f64` rounds 2^53+1 to 2^53 and
    // either masks the valid neighbor or fails to mask the fill value!
    let fill_i64: i64 = 9_007_199_254_740_993;
    let valid_i64: i64 = 9_007_199_254_740_992;
    let zmeta_v2 = serde_json::json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            "band/.zarray": {
                "zarr_format": 2,
                "shape": [2, 2],
                "chunks": [2, 2],
                "dtype": "<i8",
                "compressor": null,
                "fill_value": fill_i64,
                "order": "C",
                "filters": null
            },
            "band/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
        }
    });
    let mut store = MemoryStore::default();
    store.insert(".zmetadata", serde_json::to_vec(&zmeta_v2).unwrap());
    let mut chunk_bytes = Vec::with_capacity(4 * 8);
    for v in [fill_i64, valid_i64, valid_i64, fill_i64] {
        chunk_bytes.extend_from_slice(&v.to_le_bytes());
    }
    store.insert("band/0.0", chunk_bytes);

    let arr = crate::ZarrArray::open(&store, "band").await.unwrap();
    assert_eq!(arr.meta().storage_fill_i64(), Some(fill_i64));
    let win = arr
        .read_cf_window(PixelWindow::new(0..2, 0..2).unwrap())
        .await
        .unwrap();
    assert_eq!(win.validity(), Some(&[false, true, true, false][..]));

    // Uint64 `u64::MAX` fill_value via numeric string in v2 + CF `_Unsigned` reinterpretation:
    let u64_meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<u8","compressor":null,"fill_value":"18446744073709551615","order":"C","filters":null}"#,
        None,
    )
    .unwrap();
    assert_eq!(u64_meta.storage_fill_u64(), Some(u64::MAX));
    let PackedValidity::U64(rule) = PackedValidity::from_meta(&u64_meta, None) else {
        unreachable!()
    };
    assert_eq!(rule.missing, [u64::MAX]);

    // Zarr v3 storage fill_value = 2^53+1 without CF `_FillValue`: unwritten chunk materializes
    // exact 2^53+1, while written sample equal to 2^53+1 stays valid!
    let v3_meta = ArrayMeta::from_v3(
        br#"{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"int64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":9007199254740993,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"dimension_names":["y","x"],"attributes":{}}"#,
    )
    .unwrap();
    assert_eq!(v3_meta.storage_fill_i64(), Some(fill_i64));
    assert!(
        matches!(PackedValidity::from_meta(&v3_meta, None), PackedValidity::I64(rule) if rule.missing.is_empty()),
        "v3 storage fill_value alone must not mark written samples as nodata"
    );
}

fn four_f32_le(v: f32) -> Vec<u8> {
    [v; 4].iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Two inner chunks followed by a checksummed shard index.
fn build_two_chunk_shard(c0: &[u8], c1: &[u8]) -> Vec<u8> {
    let mut buf = crate::fixture::shard_bytes(&[Some(c0), Some(c1)]);
    let crc = crc32c::crc32c(&buf[buf.len() - 32..]);
    buf.extend_from_slice(&crc.to_le_bytes());
    buf
}

struct DecodedCachingShardStore {
    shard: std::sync::Mutex<(String, Vec<u8>)>,
    decoded: std::sync::Mutex<HashMap<String, Arc<crate::ValidatedChunkEntry>>>,
}

impl ZarrStore for DecodedCachingShardStore {
    decoded_map_cache!();

    fn get<'a>(
        &'a self,
        _key: &'a str,
    ) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async { Ok(None) })
    }

    fn get_suffix_with_size_and_validator<'a>(
        &'a self,
        _key: &'a str,
        suffix_bytes: u64,
    ) -> crate::BoxFuture<'a, Result<Option<crate::store::SuffixWithSizeAndValidator>, ZarrError>>
    {
        Box::pin(async move {
            let (rev, bytes) = self.shard.lock().unwrap().clone();
            let total = bytes.len() as u64;
            let start = total.saturating_sub(suffix_bytes) as usize;
            // Suspend after each response so a test can replace the shard between requests.
            tokio::task::yield_now().await;
            Ok(Some((bytes[start..].to_vec(), total, Some(rev))))
        })
    }

    fn get_range_validated<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
        validator: Option<&'a str>,
    ) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let key = key.to_string();
        let expected = validator.map(str::to_string);
        Box::pin(async move {
            let (rev, bytes) = self.shard.lock().unwrap().clone();
            if let Some(ref exp) = expected
                && *exp != rev
            {
                return Err(ZarrError::SourceChanged { key });
            }
            tokio::task::yield_now().await;
            Ok(Some(bytes[start as usize..end as usize].to_vec()))
        })
    }
}

/// 2x4 float32 array with 1 shard of shape [2, 4] and 2 inner chunks of shape [2, 2], stored at
/// revision `rev-A` as all 1.0 and all 2.0.
fn two_chunk_shard_fixture() -> (ArrayMeta, DecodedCachingShardStore) {
    let meta = ArrayMeta::from_v3(
        br#"{
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 4],
                "data_type": "float32",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 4]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": "NaN",
                "codecs": [{
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": [2, 2],
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "index_codecs": [
                            {"name": "bytes", "configuration": {"endian": "little"}},
                            {"name": "crc32c"}
                        ],
                        "index_location": "end"
                    }
                }],
                "dimension_names": ["y", "x"],
                "attributes": {}
            }"#,
    )
    .unwrap();
    let shard = build_two_chunk_shard(&four_f32_le(1.0), &four_f32_le(2.0));
    let store = DecodedCachingShardStore {
        shard: std::sync::Mutex::new(("rev-A".to_string(), shard)),
        decoded: std::sync::Mutex::new(HashMap::new()),
    };
    (meta, store)
}

#[tokio::test]
async fn window_read_does_not_mix_warm_and_cold_siblings_across_shard_replacement_1703() {
    let (meta, store) = two_chunk_shard_fixture();
    let [b0, b1] = [10.0f32, 20.0].map(four_f32_le);

    let dims = arrange_dims(&meta).unwrap();
    let grid = ChunkGridDims {
        ifd_w: 4,
        ifd_h: 2,
        tile_w: 2,
        tile_h: 2,
    };
    let caps = ZarrCaps::default();

    // 1. Warm ONLY inner chunk (0, 0) from shard revision A.
    let req_warm = ChunkCoordsReadRequest {
        array_prefix: "",
        meta: &meta,
        grid,
        coords: &[(0, 0)],
        max_concurrency: 2,
        caps: &caps,
        nodata_override: None,
    };
    let warm_blocks = read_chunk_coords_with_slices_and_caps(
        &store,
        &req_warm,
        &dims,
        &[],
        &CancelProbe::default(),
    )
    .await
    .unwrap();
    assert_eq!(
        warm_blocks[0].as_ref().unwrap().data.as_f32_slice(),
        Some(&[1.0f32; 4][..])
    );

    // 2. Replace the shard with revision B (distinct values for BOTH inner chunks).
    *store.shard.lock().unwrap() = ("rev-B".to_string(), build_two_chunk_shard(&b0, &b1));

    // 3. Request BOTH inner chunks (0, 0) [warm from A] and (1, 0) [cold from B] in one window:
    //    window MUST NOT mix A and B — both blocks must come from revision B!
    let req_both = ChunkCoordsReadRequest {
        array_prefix: "",
        meta: &meta,
        grid,
        coords: &[(0, 0), (1, 0)],
        max_concurrency: 2,
        caps: &caps,
        nodata_override: None,
    };
    let both_blocks = read_chunk_coords_with_slices_and_caps(
        &store,
        &req_both,
        &dims,
        &[],
        &CancelProbe::default(),
    )
    .await
    .unwrap();
    assert_eq!(
        both_blocks[0].as_ref().unwrap().data.as_f32_slice(),
        Some(&[10.0f32; 4][..]),
        "warm sibling block (0, 0) must be refreshed to rev-B, not left at rev-A"
    );
    assert_eq!(
        both_blocks[1].as_ref().unwrap().data.as_f32_slice(),
        Some(&[20.0f32; 4][..]),
        "cold sibling block (1, 0) must be rev-B"
    );
}

#[tokio::test]
async fn window_read_does_not_mix_two_warm_siblings_from_different_shard_revisions() {
    let (meta, store) = two_chunk_shard_fixture();
    let [b0, b1] = [10.0f32, 20.0].map(four_f32_le);

    let dims = arrange_dims(&meta).unwrap();
    let grid = ChunkGridDims {
        ifd_w: 4,
        ifd_h: 2,
        tile_w: 2,
        tile_h: 2,
    };
    let caps = ZarrCaps::default();

    // 1. Warm chunk (0, 0) at rev-A.
    let req0 = ChunkCoordsReadRequest {
        array_prefix: "",
        meta: &meta,
        grid,
        coords: &[(0, 0)],
        max_concurrency: 2,
        caps: &caps,
        nodata_override: None,
    };
    let b_a0 =
        read_chunk_coords_with_slices_and_caps(&store, &req0, &dims, &[], &CancelProbe::default())
            .await
            .unwrap();
    assert_eq!(
        b_a0[0].as_ref().unwrap().data.as_f32_slice(),
        Some(&[1.0f32; 4][..])
    );

    // 2. Replace shard with rev-B, then warm chunk (1, 0) at rev-B.
    *store.shard.lock().unwrap() = ("rev-B".to_string(), build_two_chunk_shard(&b0, &b1));
    let req1 = ChunkCoordsReadRequest {
        array_prefix: "",
        meta: &meta,
        grid,
        coords: &[(1, 0)],
        max_concurrency: 2,
        caps: &caps,
        nodata_override: None,
    };
    let b_b1 =
        read_chunk_coords_with_slices_and_caps(&store, &req1, &dims, &[], &CancelProbe::default())
            .await
            .unwrap();
    assert_eq!(
        b_b1[0].as_ref().unwrap().data.as_f32_slice(),
        Some(&[20.0f32; 4][..])
    );

    // 3. Now BOTH (0, 0) [rev-A] and (1, 0) [rev-B] are warm in the decoded cache.
    //    A window covering both must detect the validator mismatch and return [10, 20], not [1, 20].
    let req_both = ChunkCoordsReadRequest {
        array_prefix: "",
        meta: &meta,
        grid,
        coords: &[(0, 0), (1, 0)],
        max_concurrency: 2,
        caps: &caps,
        nodata_override: None,
    };
    let both_blocks = read_chunk_coords_with_slices_and_caps(
        &store,
        &req_both,
        &dims,
        &[],
        &CancelProbe::default(),
    )
    .await
    .unwrap();
    assert_eq!(
        both_blocks[0].as_ref().unwrap().data.as_f32_slice(),
        Some(&[10.0f32; 4][..]),
        "double-warm window must not return stale rev-A chunk alongside rev-B sibling"
    );
    assert_eq!(
        both_blocks[1].as_ref().unwrap().data.as_f32_slice(),
        Some(&[20.0f32; 4][..]),
        "double-warm window must return rev-B chunk (1, 0)"
    );
}

/// Two time steps of a 1x2 grid in one shard: (1, 2) and (3, 4) at `rev-A`.
fn two_step_shard_fixture() -> (ArrayMeta, DecodedCachingShardStore) {
    let mut meta = two_chunk_shard_fixture().0;
    meta.shape = vec![2, 1, 2];
    meta.chunk_shape = vec![2, 1, 2];
    meta.dimension_names = Some(["time", "y", "x"].map(|d| Some(d.into())).to_vec());
    meta.codecs[0].configuration["chunk_shape"] = json!([1, 1, 2]);
    let store = DecodedCachingShardStore {
        shard: std::sync::Mutex::new(two_step_shard("rev-A", [1.0, 2.0], [3.0, 4.0])),
        decoded: Default::default(),
    };
    (meta, store)
}

fn two_step_shard(rev: &str, t0: [f32; 2], t1: [f32; 2]) -> (String, Vec<u8>) {
    let [t0, t1] = [t0, t1].map(|t| t.map(f32::to_le_bytes).concat());
    (rev.into(), build_two_chunk_shard(&t0, &t1))
}

#[tokio::test]
async fn temporal_reduction_never_mixes_shard_revisions_3473() {
    // Means: (2, 3) at rev-A, (20, 30) at rev-B, (15.5, 21) when mixed.
    for (concurrency, polls_before_replacement) in [
        (1, 2), // step 0 was read from rev-A, step 1 was not requested yet
        (2, 1), // both steps hold the rev-A index, neither has read its chunk
    ] {
        let (meta, store) = two_step_shard_fixture();
        let dims = arrange_dims(&meta).unwrap();
        let slices = reduction_slices(2);
        let req = TemporalWindowRequest::from_ranges(
            "",
            &meta,
            &dims,
            TemporalOp::Mean,
            &slices,
            0..2,
            0..1,
        )
        .with_concurrency(concurrency);
        let mut read = Box::pin(req.read_temporal_window(&store));
        for _ in 0..polls_before_replacement {
            let poll = std::future::poll_fn(|cx| std::task::Poll::Ready(read.as_mut().poll(cx)));
            assert!(poll.await.is_pending());
            tokio::task::yield_now().await;
        }
        *store.shard.lock().unwrap() = two_step_shard("rev-B", [10.0, 20.0], [30.0, 40.0]);
        let got = read
            .await
            .map(|w| [0, 1].map(|x| w.sample_f64_checked(x, 0)));
        if concurrency == 1 {
            assert!(
                matches!(got, Err(ZarrError::SourceChanged { .. })),
                "{got:?}"
            );
        } else {
            assert_eq!(got.unwrap(), [20.0, 30.0]);
        }
    }
}

#[tokio::test]
async fn timeseries_never_mixes_shard_revisions_across_slabs_3473() {
    let (meta, store) = two_step_shard_fixture();
    let store = Arc::new(store);
    let dims = arrange_dims(&meta).unwrap();
    let slices = reduction_slices(2);
    let plan =
        Arc::new(TemporalChunkPlan::new(&meta, &dims, 0, &[], &slices, None, false).unwrap());
    let mut slabs = stream_timeseries_chunks(
        Arc::clone(&store) as Arc<dyn ZarrStore>,
        String::new(),
        Arc::new(meta),
        Arc::clone(&plan),
        vec![(0, 0)],
        2,
        &ZarrCaps::default(),
    )
    .unwrap();
    let first =
        |slab: TimeseriesTzSlab| plan.decode_sample(slab.chunks[0].as_ref().unwrap(), 0, 0, 0);
    assert_eq!(slabs.next().await.unwrap().map(first).unwrap(), 1.0);
    *store.shard.lock().unwrap() = two_step_shard("rev-B", [10.0, 20.0], [30.0, 40.0]);
    let second = slabs.next().await.unwrap().map(first);
    assert!(
        matches!(second, Err(ZarrError::SourceChanged { .. })),
        "{second:?}"
    );
}

#[test]
fn chunk_window_u64_count_prevents_32bit_overflow_1687() {
    let win = ChunkWindow {
        ifd_w: u32::MAX,
        ifd_h: u32::MAX,
        tile_w: 1,
        tile_h: 1,
        tx0: 0,
        ty0: 0,
        grid_w: 65_536,
        grid_h: 65_536,
    };
    assert_eq!(win.chunk_count_u64(), 1u64 << 32);
    let meta = ArrayMeta::from_v3(
        br#"{"zarr_format":3,"node_type":"array","shape":[65536,65536],"data_type":"float32","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1,1]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0.0,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"dimension_names":["y","x"],"attributes":{}}"#,
    )
    .unwrap();
    let err = win.check_caps(&meta, &ZarrCaps::default()).unwrap_err();
    assert!(matches!(
        err,
        ZarrError::CapExceeded {
            kind: "covering chunk count",
            ..
        }
    ));
}

#[tokio::test]
async fn valid_range_handles_exact_int64_cf_unsigned_f32_endpoint_and_cap_1857() {
    // 1. Exact int64 window export applies valid_max without f64 conversion.
    let i64_meta = ArrayMeta::from_v3(
        br#"{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"int64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"dimension_names":["y","x"],"attributes":{"valid_max":100}}"#,
    )
    .unwrap();
    let mut i64_store = MemoryStore::new();
    let mut i64_bytes = Vec::new();
    for v in [99_i64, 100, 101, 102] {
        i64_bytes.extend_from_slice(&v.to_le_bytes());
    }
    i64_store.insert("c/0/0", i64_bytes);
    let exact_win = ChunkWindowRequest::new("", &i64_meta, 0, 0, 2, 2)
        .read_chunk_window_exact_int64(&i64_store, None)
        .await
        .unwrap();
    assert_eq!(exact_win.sample_i64_checked(0, 0), Some(99));
    assert_eq!(exact_win.sample_i64_checked(1, 0), Some(100));
    assert_eq!(exact_win.sample_i64_checked(0, 1), None);
    assert_eq!(exact_win.sample_i64_checked(1, 1), None);

    // 2. CF `_Unsigned: "true"` int16 with valid_range [0, -2] -> [0, 65534].
    let u16_meta = ArrayMeta::from_v3(
        br#"{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"int16","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"dimension_names":["y","x"],"attributes":{"_Unsigned":"true","valid_range":[0,-2]}}"#,
    )
    .unwrap();
    let PackedValidity::U16(vr_u16) = PackedValidity::from_meta(&u16_meta, None) else {
        unreachable!()
    };
    assert!(vr_u16.accepts(0));
    assert!(vr_u16.accepts(65534));
    assert!(!vr_u16.accepts(65535));

    // 3. Float32 inclusive endpoint `valid_max: 0.1` accepts `0.1f32` and rejects next representable f32.
    let f32_meta = ArrayMeta::from_v3(
        br#"{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"float32","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0.0,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"dimension_names":["y","x"],"attributes":{"valid_max":0.1}}"#,
    )
    .unwrap();
    let PackedValidity::F32(vr_f32) = PackedValidity::from_meta(&f32_meta, None) else {
        unreachable!()
    };
    let endpoint = 0.1_f32;
    let next_up = f32::from_bits(endpoint.to_bits() + 1);
    assert!(
        vr_f32.accepts(endpoint),
        "inclusive 0.1f32 endpoint must be accepted"
    );
    assert!(
        !vr_f32.accepts(next_up),
        "next f32 above 0.1 must be rejected"
    );

    // 4. `check_caps` accounts for U8 -> F32 promotion (4 bytes/sample) when valid_range is active.
    let u8_meta = ArrayMeta::from_v3(
        br#"{"zarr_format":3,"node_type":"array","shape":[4,4],"data_type":"uint8","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4,4]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"dimension_names":["y","x"],"attributes":{"valid_range":[1,250]}}"#,
    )
    .unwrap();
    let win = ChunkWindow::from_pixel_window(&u8_meta, 0, 0, 4, 4).unwrap();
    let tight_caps = ZarrCaps {
        max_decoded_window_bytes: 32, // fits 16*1B u8, must reject 16*4B=64B promoted f32
        ..ZarrCaps::default()
    };
    assert!(matches!(
        win.check_caps(&u8_meta, &tight_caps),
        Err(ZarrError::CapExceeded {
            kind: "decoded window bytes",
            computed: 64,
            cap: 32
        })
    ));
}

#[tokio::test]
async fn zarr_v3_unwritten_chunk_materializes_valid_storage_fill_1878() {
    let u16_bytes =
        |vals: &[u16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

    let left = u16_bytes(&[1, 3, 2, 4]);
    let fill_chunk = u16_bytes(&[7, 7, 7, 7]);

    // 1. Unsharded 2D uint16 [2, 4], chunk [2, 2], storage fill_value=7:
    //    sparse (right chunk unwritten) vs explicit (right chunk physically written [7,7,7,7]).
    let make_unsharded = |attrs: serde_json::Value| {
        ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 4],
            "data_type": "uint16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 7,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": attrs,
        }))
        .unwrap()
    };
    let make_sharded = |attrs: serde_json::Value| {
        ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 4],
            "data_type": "uint16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 7,
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [2, 2],
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_location": "end"
                }
            }],
            "dimension_names": ["y", "x"],
            "attributes": attrs,
        }))
        .unwrap()
    };

    let mut sparse_unsharded = MemoryStore::new();
    sparse_unsharded.insert("elev/c/0/0", left.clone());
    let mut explicit_unsharded = MemoryStore::new();
    explicit_unsharded.insert("elev/c/0/0", left.clone());
    explicit_unsharded.insert("elev/c/0/1", fill_chunk.clone());

    let mut sparse_sharded = MemoryStore::new();
    sparse_sharded.insert(
        "elev/c/0/0",
        crate::fixture::shard_bytes(&[Some(&left), None]),
    );
    let mut explicit_sharded = MemoryStore::new();
    explicit_sharded.insert(
        "elev/c/0/0",
        crate::fixture::shard_bytes(&[Some(&left), Some(&fill_chunk)]),
    );

    let expected_valid = [1.0, 3.0, 7.0, 7.0, 2.0, 4.0, 7.0, 7.0];
    for (meta_no_cf, meta_cf_fill, sparse, explicit, label) in [
        (
            make_unsharded(serde_json::json!({})),
            make_unsharded(serde_json::json!({"_FillValue": 7})),
            &sparse_unsharded,
            &explicit_unsharded,
            "unsharded",
        ),
        (
            make_sharded(serde_json::json!({})),
            make_sharded(serde_json::json!({"_FillValue": 7})),
            &sparse_sharded,
            &explicit_sharded,
            "sharded",
        ),
    ] {
        let wb_sparse = read_chunk_window(sparse, "elev", &meta_no_cf, 0, 0, 4, 2)
            .await
            .unwrap();
        let wb_explicit = read_chunk_window(explicit, "elev", &meta_no_cf, 0, 0, 4, 2)
            .await
            .unwrap();
        for y in 0..2 {
            for x in 0..4 {
                let want = expected_valid[(y * 4 + x) as usize];
                assert_eq!(
                    wb_sparse.sample_f64_checked(x, y),
                    want,
                    "{label} sparse ({x},{y})"
                );
                assert_eq!(
                    wb_explicit.sample_f64_checked(x, y),
                    want,
                    "{label} explicit ({x},{y})"
                );
            }
        }

        // Control: explicit CF `_FillValue: 7` masks the fill chunk in BOTH stores.
        let wb_cf_sparse = read_chunk_window(sparse, "elev", &meta_cf_fill, 0, 0, 4, 2)
            .await
            .unwrap();
        let wb_cf_explicit = read_chunk_window(explicit, "elev", &meta_cf_fill, 0, 0, 4, 2)
            .await
            .unwrap();
        for y in 0..2 {
            for x in 0..4 {
                let s = wb_cf_sparse.sample_f64_checked(x, y);
                let e = wb_cf_explicit.sample_f64_checked(x, y);
                if x >= 2 {
                    assert!(s.is_nan(), "{label} CF sparse ({x},{y}) should be NaN");
                    assert!(e.is_nan(), "{label} CF explicit ({x},{y}) should be NaN");
                } else {
                    assert_eq!(s, expected_valid[(y * 4 + x) as usize]);
                    assert_eq!(e, expected_valid[(y * 4 + x) as usize]);
                }
            }
        }
    }

    // 2. Exact uint64 path: unwritten chunk with storage fill > 2^53 materializes exact value,
    //    and explicit CF `_FillValue` masks it.
    let big_fill: u64 = (1u64 << 53) + 77;
    let meta_u64_valid = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 4],
        "data_type": "uint64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": big_fill,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["y", "x"],
        "attributes": {},
    }))
    .unwrap();
    let meta_u64_masked = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 4],
        "data_type": "uint64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": big_fill,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["y", "x"],
        "attributes": {"_FillValue": big_fill},
    }))
    .unwrap();
    let mut u64_store = MemoryStore::new();
    let u64_left: Vec<u8> = [10u64, 20, 30, 40]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    u64_store.insert("u64v/c/0/0", u64_left);
    let win_valid = ChunkWindowRequest::new("u64v", &meta_u64_valid, 0, 0, 4, 2)
        .read_chunk_window_exact_int64(&u64_store, None)
        .await
        .unwrap();
    assert_eq!(win_valid.sample_u64_checked(0, 0), Some(10));
    assert_eq!(win_valid.sample_u64_checked(2, 0), Some(big_fill));
    let win_masked = ChunkWindowRequest::new("u64v", &meta_u64_masked, 0, 0, 4, 2)
        .read_chunk_window_exact_int64(&u64_store, None)
        .await
        .unwrap();
    assert_eq!(win_masked.sample_u64_checked(0, 0), Some(10));
    assert_eq!(win_masked.sample_u64_checked(2, 0), None);

    // 3. 3D temporal reduction and timeseries slab: unwritten time chunk matches written fill chunk.
    let make_3d = |attrs: serde_json::Value| {
        ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2, 2],
            "data_type": "uint16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 7,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["time", "y", "x"],
            "attributes": attrs,
        }))
        .unwrap()
    };
    let meta_3d_valid = make_3d(serde_json::json!({}));
    let meta_3d_masked = make_3d(serde_json::json!({"_FillValue": 7}));
    let dims_3d = crate::select::arrange_dims(&meta_3d_valid).unwrap();
    let t0 = u16_bytes(&[1, 3, 2, 4]);
    let mut sparse_3d = MemoryStore::new();
    sparse_3d.insert("t3/c/0/0/0", t0.clone());
    let mut explicit_3d = MemoryStore::new();
    explicit_3d.insert("t3/c/0/0/0", t0);
    explicit_3d.insert("t3/c/1/0/0", fill_chunk.clone());

    let slices = [
        TemporalSlice {
            slice_idx: 0,
            t_val: 0.0,
            duration_days: 1.0,
            is_last: false,
        },
        TemporalSlice {
            slice_idx: 1,
            t_val: 1.0,
            duration_days: 1.0,
            is_last: true,
        },
    ];
    let tr_sparse = TemporalWindowRequest::new(
        "t3",
        &meta_3d_valid,
        &dims_3d,
        TemporalOp::Mean,
        &slices,
        PixelWindow::new(0..2, 0..2).unwrap(),
    )
    .read_temporal_window(&sparse_3d)
    .await
    .unwrap();
    let tr_explicit = TemporalWindowRequest::new(
        "t3",
        &meta_3d_valid,
        &dims_3d,
        TemporalOp::Mean,
        &slices,
        PixelWindow::new(0..2, 0..2).unwrap(),
    )
    .read_temporal_window(&explicit_3d)
    .await
    .unwrap();
    // Mean of [1, 7] = 4.0, [3, 7] = 5.0, [2, 7] = 4.5, [4, 7] = 5.5
    for (x, y, want) in [(0, 0, 4.0), (1, 0, 5.0), (0, 1, 4.5), (1, 1, 5.5)] {
        assert_eq!(tr_sparse.sample_f64_checked(x, y), want);
        assert_eq!(tr_explicit.sample_f64_checked(x, y), want);
    }

    // Control: CF `_FillValue: 7` masks t=1 in BOTH sparse and explicit 3D stores -> mean equals t=0.
    let tr_cf_sparse = TemporalWindowRequest::new(
        "t3",
        &meta_3d_masked,
        &dims_3d,
        TemporalOp::Mean,
        &slices,
        PixelWindow::new(0..2, 0..2).unwrap(),
    )
    .read_temporal_window(&sparse_3d)
    .await
    .unwrap();
    let tr_cf_explicit = TemporalWindowRequest::new(
        "t3",
        &meta_3d_masked,
        &dims_3d,
        TemporalOp::Mean,
        &slices,
        PixelWindow::new(0..2, 0..2).unwrap(),
    )
    .read_temporal_window(&explicit_3d)
    .await
    .unwrap();
    for (x, y, want) in [(0, 0, 1.0), (1, 0, 3.0), (0, 1, 2.0), (1, 1, 4.0)] {
        assert_eq!(tr_cf_sparse.sample_f64_checked(x, y), want);
        assert_eq!(tr_cf_explicit.sample_f64_checked(x, y), want);
    }

    // Timeseries tz slab for tz=1 (unwritten in sparse_3d) materializes 7 when valid, None when CF-masked.
    let plan_valid =
        TemporalChunkPlan::new(&meta_3d_valid, &dims_3d, 0, &[], &slices, None, false).unwrap();
    let plan_masked =
        TemporalChunkPlan::new(&meta_3d_masked, &dims_3d, 0, &[], &slices, None, false).unwrap();
    let idx_cache = ShardIndexCache::new();
    let slab_valid = read_timeseries_tz_slab(
        &sparse_3d,
        &TimeseriesTzSlabRequest {
            array_prefix: "t3",
            meta: &meta_3d_valid,
            plan: &plan_valid,
            index_cache: &idx_cache,
            tz_pos: 1,
            spatial_coords: &[(0, 0)],
            max_concurrency: 2,
        },
    )
    .await
    .unwrap();
    let bytes = slab_valid.chunks[0]
        .as_deref()
        .expect("unwritten v3 slab chunk must materialize");
    assert_eq!(plan_valid.decode_sample(bytes, 0, 0, 0), 7.0);
    let slab_masked = read_timeseries_tz_slab(
        &sparse_3d,
        &TimeseriesTzSlabRequest {
            array_prefix: "t3",
            meta: &meta_3d_masked,
            plan: &plan_masked,
            index_cache: &idx_cache,
            tz_pos: 1,
            spatial_coords: &[(0, 0)],
            max_concurrency: 2,
        },
    )
    .await
    .unwrap();
    assert!(
        slab_masked.chunks[0].is_none(),
        "CF-masked unwritten v3 slab chunk must stay None"
    );

    // 4. Zarr v2 control: storage `fill_value: 7` IS nodata, so unwritten chunk stays masked.
    let meta_v2 = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2,4],"chunks":[2,2],"dtype":"<u2","compressor":null,"fill_value":7,"order":"C","filters":null}"#,
        None,
    )
    .unwrap();
    let mut v2_store = MemoryStore::new();
    v2_store.insert("v2/0.0", left);
    let wb_v2 = read_chunk_window(&v2_store, "v2", &meta_v2, 0, 0, 4, 2)
        .await
        .unwrap();
    assert_eq!(wb_v2.sample_f64_checked(0, 0), 1.0);
    assert!(wb_v2.blocks[1].is_none());
    assert!(wb_v2.sample_f64_checked(2, 0).is_nan());

    // 5. complex64 unwritten chunk with `fill_value = _FillValue = [3, 4]` stays masked (None).
    let meta_c64_masked = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2],
        "data_type": "complex64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": [3.0, 4.0],
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["y", "x"],
        "attributes": {"_FillValue": [3.0, 4.0]},
    }))
    .unwrap();
    let empty = MemoryStore::new();
    let wb_c64 = read_chunk_window(&empty, "c64", &meta_c64_masked, 0, 0, 2, 2)
        .await
        .unwrap();
    assert!(
        wb_c64.blocks[0].is_none(),
        "complex64 unwritten chunk with fill_value == _FillValue == [3, 4] must stay masked"
    );

    // 6. uint64 unwritten chunk with `fill_value = _FillValue = 9007199254740993` (2^53 + 1)
    //    stays masked in temporal reduction (exact u64 comparison, no f64 rounding collision).
    let meta_u64_t = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2, 2],
        "data_type": "uint64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 9007199254740993u64,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["time", "y", "x"],
        "attributes": {"_FillValue": 9007199254740993u64},
    }))
    .unwrap();
    let dims_u64_t = crate::select::arrange_dims(&meta_u64_t).unwrap();
    let mut u64_t_store = MemoryStore::new();
    let u64_t0: Vec<u8> = [10u64, 20, 30, 40]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    u64_t_store.insert("u64t/c/0/0/0", u64_t0);
    let tr_u64 = TemporalWindowRequest::new(
        "u64t",
        &meta_u64_t,
        &dims_u64_t,
        TemporalOp::Mean,
        &slices,
        PixelWindow::new(0..2, 0..2).unwrap(),
    )
    .read_temporal_window(&u64_t_store)
    .await
    .unwrap();
    assert_eq!(tr_u64.sample_f64_checked(0, 0), 10.0);
    assert_eq!(tr_u64.sample_f64_checked(1, 1), 40.0);

    // 7. Float16 unwritten chunk with `fill_value = _FillValue = 1.00048830` stays masked
    //    in both spatial and temporal reads (unified half::f16::from_f64 rounding).
    let meta_f16_2d = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2],
        "data_type": "float16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 1.00048830,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["y", "x"],
        "attributes": {"_FillValue": 1.00048830},
    }))
    .unwrap();
    let wb_f16 = read_chunk_window(&empty, "f16", &meta_f16_2d, 0, 0, 2, 2)
        .await
        .unwrap();
    assert!(
        wb_f16.blocks[0].is_none(),
        "Float16 unwritten chunk with fill_value == _FillValue == 1.00048830 must stay masked"
    );
    let meta_f16_3d = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2, 2],
        "data_type": "float16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 1.00048830,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["time", "y", "x"],
        "attributes": {"_FillValue": 1.00048830},
    }))
    .unwrap();
    let dims_f16_3d = crate::select::arrange_dims(&meta_f16_3d).unwrap();
    let tr_f16 = TemporalWindowRequest::new(
        "f16t",
        &meta_f16_3d,
        &dims_f16_3d,
        TemporalOp::Mean,
        &slices,
        PixelWindow::new(0..2, 0..2).unwrap(),
    )
    .read_temporal_window(&empty)
    .await
    .unwrap();
    assert!(
        tr_f16.blocks[0].is_none(),
        "Float16 temporal unwritten chunks with fill_value == _FillValue == 1.00048830 must stay masked"
    );
}

struct DecodedMapStore {
    inner: MemoryStore,
    decoded: std::sync::Mutex<HashMap<String, Arc<crate::ValidatedChunkEntry>>>,
}
impl ZarrStore for DecodedMapStore {
    fn get<'a>(&'a self, key: &'a str) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.inner.get(key)
    }
    decoded_map_cache!();
}

fn render_store() -> DecodedMapStore {
    let mut inner = MemoryStore::new();
    inner.insert(
        "c/0/0",
        (1..=4)
            .flat_map(|v| (v as f32).to_le_bytes())
            .collect::<Vec<_>>(),
    );
    DecodedMapStore {
        inner,
        decoded: Default::default(),
    }
}

#[tokio::test]
async fn warm_window_shares_band_without_working_memory() {
    let store = render_store();
    let meta = make_2d_meta(2, 2, 2, 2, SampleType::Float32, None);
    let budget = Arc::new(cogzilla_rt::WorkingMemoryBudget::new(16));
    let probe = CancelProbe::default();
    let mut cold = budget.try_acquire(0).unwrap();
    let first = ChunkWindowRequest::new("", &meta, 0, 0, 1, 1)
        .read_chunk_window_with_lease(&store, &probe, &mut cold)
        .await
        .unwrap();
    assert_eq!(cold.bytes(), 16);
    let mut warm = budget.try_acquire(0).unwrap();
    let next = ChunkWindowRequest::new("", &meta, 1, 1, 2, 2)
        .read_chunk_window_with_lease(&store, &probe, &mut warm)
        .await
        .unwrap();
    assert_eq!(warm.bytes(), 0);
    assert!(Arc::ptr_eq(
        first.blocks[0].as_ref().unwrap(),
        next.blocks[0].as_ref().unwrap()
    ));
}

#[tokio::test]
async fn render_band_cache_separates_mask_and_scale_policy() {
    let store = render_store();
    let meta = make_2d_meta(2, 2, 2, 2, SampleType::Float32, None);
    let read = async |nodata, unscale| {
        ChunkWindowRequest::new("", &meta, 0, 0, 2, 2)
            .with_nodata_override(nodata)
            .with_unscale(unscale)
            .read_chunk_window(&store)
            .await
            .unwrap()
            .blocks
            .remove(0)
            .unwrap()
    };
    let first = read(Some(1.0), false).await;
    let second = read(Some(2.0), false).await;
    assert!(!Arc::ptr_eq(&first, &second));
    assert!(first.data.get_f64(0).is_nan());
    assert_eq!(second.data.get_f64(0), 1.0);
    assert!(second.data.get_f64(1).is_nan());
    let scaled = read(Some(2.0), true).await;
    assert!(!Arc::ptr_eq(&second, &scaled));
    assert!(Arc::ptr_eq(&scaled, &read(Some(2.0), true).await));
}

#[tokio::test]
async fn unsharded_decoded_cache_rejects_mismatched_payload_len_and_refetches() {
    use std::collections::HashMap;
    use std::sync::Mutex;

    let meta = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": "NaN",
        "dimension_names": ["y", "x"]
    }))
    .unwrap();
    let expected: Vec<f32> = vec![10.0, 20.0, 30.0, 40.0];
    let raw: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut inner = MemoryStore::new();
    inner.insert("c/0/0", raw.clone());
    let store = DecodedMapStore {
        inner,
        decoded: Mutex::new(HashMap::new()),
    };

    for bad in [vec![0u8; raw.len() - 4], vec![99u8; raw.len() + 8]] {
        store.decoded.lock().unwrap().insert(
            "c/0/0".into(),
            Arc::new(crate::ValidatedChunkEntry::unvalidated(bad)),
        );
        let blocks = read_chunk_window(&store, "", &meta, 0, 0, 2, 2)
            .await
            .unwrap();
        let got: Vec<f32> = blocks.blocks[0]
            .as_ref()
            .unwrap()
            .data
            .as_f32_slice()
            .unwrap()
            .to_vec();
        assert_eq!(got, expected);
        assert_eq!(
            store.decoded.lock().unwrap().get("c/0/0").unwrap().payload,
            raw
        );
    }
}

#[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
#[tokio::test]
async fn large_nd_zstd_chunk_caches_plane_only_and_separates_slices() {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingDecodedStore {
        inner: MemoryStore,
        gets: AtomicUsize,
        decoded: Mutex<HashMap<String, Arc<crate::ValidatedChunkEntry>>>,
    }
    impl ZarrStore for CountingDecodedStore {
        fn get<'a>(
            &'a self,
            key: &'a str,
        ) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            self.gets.fetch_add(1, Ordering::Relaxed);
            self.inner.get(key)
        }
        decoded_map_cache!();
    }

    // 4-D chunk [1, 16, 256, 128] int8 = 512 KiB decoded; 2-D plane = 32 KiB (1/16th).
    let meta = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [1, 16, 256, 128],
        "data_type": "int8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 16, 256, 128]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [
            {"name": "bytes"},
            {"name": "zstd", "configuration": {"level": 1, "checksum": false}}
        ],
        "fill_value": 0,
        "dimension_names": ["time", "band", "y", "x"]
    }))
    .unwrap();

    let plane_len = 256 * 128;
    let mut raw_chunk = vec![0u8; 16 * plane_len];
    for band in 0..16usize {
        let val = (band as i8 + 1) as u8;
        raw_chunk[band * plane_len..(band + 1) * plane_len].fill(val);
    }
    let compressed = cogzilla_codec::compress_zstd(&raw_chunk, 1).unwrap();
    let mut inner = MemoryStore::new();
    inner.insert("c/0/0/0/0", compressed);
    let store = CountingDecodedStore {
        inner,
        gets: AtomicUsize::new(0),
        decoded: Mutex::new(HashMap::new()),
    };
    let dims = arrange_dims(&meta).unwrap();
    let grid = ChunkGridDims {
        ifd_w: 128,
        ifd_h: 256,
        tile_w: 128,
        tile_h: 256,
    };
    let caps = ZarrCaps::default();
    let req = ChunkCoordsReadRequest {
        array_prefix: "",
        meta: &meta,
        grid,
        coords: &[(0, 0)],
        max_concurrency: 4,
        caps: &caps,
        nodata_override: None,
    };

    // Read band 0: caches only the 32 KiB plane (not the full 512 KiB chunk).
    let b0 = read_chunk_coords_with_slices_and_caps(
        &store,
        &req,
        &dims,
        &[(0, 0), (1, 0)],
        &CancelProbe::default(),
    )
    .await
    .unwrap();
    assert_eq!(b0[0].as_ref().unwrap().data.as_f32_slice().unwrap()[0], 1.0);
    assert_eq!(store.gets.load(Ordering::Relaxed), 1);
    {
        let map = store.decoded.lock().unwrap();
        assert_eq!(map.len(), 1);
        let entry = map.values().next().unwrap();
        assert_eq!(entry.payload.len(), plane_len);
    }

    // Re-read band 0: served from plane-scoped decoded cache with 0 additional fetches.
    let b0_warm = read_chunk_coords_with_slices_and_caps(
        &store,
        &req,
        &dims,
        &[(0, 0), (1, 0)],
        &CancelProbe::default(),
    )
    .await
    .unwrap();
    assert_eq!(
        b0_warm[0].as_ref().unwrap().data.as_f32_slice().unwrap()[0],
        1.0
    );
    assert_eq!(store.gets.load(Ordering::Relaxed), 1);

    // Read band 5: distinct slice key, returns band 5 values without colliding with band 0.
    let b5 = read_chunk_coords_with_slices_and_caps(
        &store,
        &req,
        &dims,
        &[(0, 0), (1, 5)],
        &CancelProbe::default(),
    )
    .await
    .unwrap();
    assert_eq!(b5[0].as_ref().unwrap().data.as_f32_slice().unwrap()[0], 6.0);
    assert_eq!(store.decoded.lock().unwrap().len(), 2);
}

#[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
#[tokio::test]
async fn sharded_zstd_prefix_populates_plane_cache_and_saves_range_bytes() {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    // Build a 1-inner-chunk sharded v3 file ([1, 64, 128, 128] int8 = 1 MiB decoded, > 256 KiB compressed).
    let plane_len = 128 * 128;
    let mut raw_inner = vec![0u8; 64 * plane_len];
    raw_inner[..plane_len].fill(42u8);
    let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
    for byte in &mut raw_inner[plane_len..] {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        *byte = (z ^ (z >> 31)) as u8;
    }
    let compressed = cogzilla_codec::compress_zstd(&raw_inner, 1).unwrap();
    assert!(
        compressed.len() > 512 * 1024,
        "test inner chunk must exceed 512 KiB compressed"
    );

    let mut shard = compressed.clone();
    let mut index = Vec::with_capacity(20);
    index.extend_from_slice(&0u64.to_le_bytes());
    index.extend_from_slice(&(compressed.len() as u64).to_le_bytes());
    let crc = crc32c::crc32c(&index);
    index.extend_from_slice(&crc.to_le_bytes());
    shard.extend_from_slice(&index);

    struct PrefixTrackingShardStore {
        shard: Vec<u8>,
        range_bytes: AtomicU64,
        decoded: Mutex<HashMap<String, Arc<crate::ValidatedChunkEntry>>>,
    }
    impl ZarrStore for PrefixTrackingShardStore {
        fn get<'a>(
            &'a self,
            _key: &'a str,
        ) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            Box::pin(async { Ok(Some(self.shard.clone())) })
        }
        fn get_suffix_with_size_and_validator<'a>(
            &'a self,
            _key: &'a str,
            suffix_bytes: u64,
        ) -> crate::BoxFuture<'a, Result<Option<crate::store::SuffixWithSizeAndValidator>, ZarrError>>
        {
            let total = self.shard.len() as u64;
            let keep = (suffix_bytes as usize).min(self.shard.len());
            let tail = self.shard[self.shard.len() - keep..].to_vec();
            Box::pin(async move { Ok(Some((tail, total, Some("v1".into())))) })
        }
        fn get_ranges_for_key_validated<'a>(
            &'a self,
            _key: &'a str,
            ranges: &'a [(u64, u64)],
            _validator: Option<&'a str>,
        ) -> crate::BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
            let mut out = Vec::with_capacity(ranges.len());
            for &(s, len) in ranges {
                self.range_bytes.fetch_add(len, Ordering::Relaxed);
                out.push(Some(self.shard[s as usize..(s + len) as usize].to_vec()));
            }
            Box::pin(async move { Ok(out) })
        }
        decoded_map_cache!();
    }

    let meta = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [1, 64, 128, 128],
        "data_type": "int8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 64, 128, 128]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [1, 64, 128, 128],
                "codecs": [
                    {"name": "bytes"},
                    {"name": "zstd", "configuration": {"level": 1, "checksum": false}}
                ],
                "index_codecs": [
                    {"name": "bytes", "configuration": {"endian": "little"}},
                    {"name": "crc32c"}
                ],
                "index_location": "end"
            }
        }],
        "fill_value": 0,
        "dimension_names": ["time", "band", "y", "x"]
    }))
    .unwrap();

    let store = PrefixTrackingShardStore {
        shard,
        range_bytes: AtomicU64::new(0),
        decoded: Mutex::new(HashMap::new()),
    };
    let dims = arrange_dims(&meta).unwrap();
    let req = ChunkCoordsReadRequest {
        array_prefix: "",
        meta: &meta,
        grid: ChunkGridDims {
            ifd_w: 128,
            ifd_h: 128,
            tile_w: 128,
            tile_h: 128,
        },
        coords: &[(0, 0)],
        max_concurrency: 4,
        caps: &ZarrCaps::default(),
        nodata_override: None,
    };

    // Cold read fetches only the ~128 KiB prefix (< compressed.len() / 2) and caches the 16 KiB plane.
    let b0 = read_chunk_coords_with_slices_and_caps(
        &store,
        &req,
        &dims,
        &[(0, 0), (1, 0)],
        &CancelProbe::default(),
    )
    .await
    .unwrap();
    assert!(
        b0[0]
            .as_ref()
            .unwrap()
            .data
            .as_f32_slice()
            .unwrap()
            .iter()
            .all(|&v| v == 42.0)
    );
    let fetched = store.range_bytes.load(Ordering::Relaxed);
    assert!(
        fetched > 0 && fetched < (compressed.len() as u64) / 2,
        "expected sub-chunk prefix read, fetched {fetched} vs full {}",
        compressed.len()
    );
    {
        let map = store.decoded.lock().unwrap();
        assert_eq!(map.len(), 1);
        let entry = map.values().next().unwrap();
        assert_eq!(entry.payload.len(), plane_len);
        assert_eq!(entry.validator.as_deref(), Some("v1"));
    }

    // Second read hits the plane-scoped decoded cache with 0 additional range bytes!
    let b0_warm = read_chunk_coords_with_slices_and_caps(
        &store,
        &req,
        &dims,
        &[(0, 0), (1, 0)],
        &CancelProbe::default(),
    )
    .await
    .unwrap();
    assert!(
        b0_warm[0]
            .as_ref()
            .unwrap()
            .data
            .as_f32_slice()
            .unwrap()
            .iter()
            .all(|&v| v == 42.0)
    );
    assert_eq!(store.range_bytes.load(Ordering::Relaxed), fetched);
}

#[tokio::test]
async fn v2_null_fill_numeric_zero_3006() {
    // zarr-python 3.4.2: create_array(..., zarr_format=2, fill_value=None,
    // chunks=(1, 1)) omits all-zero chunks and reads them back as unmasked
    // zeros. Compare to an explicitly stored zero across all v2 numeric types.
    for dtype in [
        "|b1", "|i1", "|u1", "<i2", ">i2", "<i4", ">i4", "<i8", ">i8", "<u2", ">u2", "<u4", ">u4",
        "<u8", ">u8", "<f2", ">f2", "<f4", ">f4", "<f8", ">f8", "<c8", ">c8", "<c16", ">c16",
    ] {
        let width = dtype[2..].parse::<usize>().unwrap();
        let store = ZarrFixtureBuilder::v2()
            .array_meta(
                "a",
                &[1, 2],
                &[1, 1],
                dtype,
                &["y", "x"],
                json!(null),
                json!({}),
            )
            .chunk("a", &[0, 1], vec![0; width])
            .array_meta("t", &[1], &[1], dtype, &["t"], json!(null), json!({}))
            .build_memory();
        let array = crate::ZarrArray::open(&store, "a").await.unwrap();
        let meta = array.meta();
        assert!(!meta.has_fill_value());
        assert_eq!(meta.effective_nodata(), None);
        let cf = array
            .read_cf_window(PixelWindow::new(0..2, 0..1).unwrap())
            .await
            .unwrap();
        assert_eq!(cf.validity().unwrap(), &[true, true], "{dtype}");
        assert_eq!(cf.value(0, 0), cf.value(1, 0), "{dtype}");
        let wb = read_chunk_window(&store, "a", meta, 0, 0, 2, 1)
            .await
            .unwrap();
        let refs = wb.block_refs();
        let src = wb.as_band_source(&refs);
        assert_eq!(src.sample_checked(0, 0), 0., "{dtype}");
        assert_eq!(src.sample_checked(1, 0), 0., "{dtype}");

        if matches!(meta.dtype, SampleType::Int64 | SampleType::Uint64) {
            let exact = ChunkWindowRequest::new("a", meta, 0, 0, 2, 1)
                .read_chunk_window_exact_int64(&store, None)
                .await
                .unwrap();
            if meta.dtype == SampleType::Int64 {
                assert_eq!(exact.sample_i64_checked(0, 0), Some(0));
            } else {
                assert_eq!(exact.sample_u64_checked(0, 0), Some(0));
            }
        }

        let hierarchy = crate::ZarrHierarchy::open(&store).await.unwrap();
        let axis = crate::read_coord_1d(&store, "t", hierarchy.array("t").unwrap()).await;
        if meta.dtype.is_complex() {
            assert!(matches!(axis, Err(ZarrError::UnsupportedSampleType(_))));
        } else {
            assert_eq!(axis.unwrap(), [0.], "{dtype}");
        }
    }
}

#[tokio::test]
async fn v2_null_fill_respects_cf_masks_3006() {
    for attrs in [
        json!({"_FillValue":0}),
        json!({"missing_value":0}),
        json!({"valid_range":[1,10]}),
    ] {
        let store = ZarrFixtureBuilder::v2()
            .array_meta(
                "a",
                &[1, 2],
                &[1, 1],
                ">i2",
                &["y", "x"],
                json!(null),
                attrs,
            )
            .chunk("a", &[0, 1], vec![0; 2])
            .build_memory();
        let array = crate::ZarrArray::open(&store, "a").await.unwrap();
        let cf = array
            .read_cf_window(PixelWindow::new(0..2, 0..1).unwrap())
            .await
            .unwrap();
        assert_eq!(cf.validity().unwrap(), &[false, false]);
        let wb = read_chunk_window(&store, "a", array.meta(), 0, 0, 2, 1)
            .await
            .unwrap();
        let refs = wb.block_refs();
        let src = wb.as_band_source(&refs);
        assert!(src.sample_checked(0, 0).is_nan());
        assert!(src.sample_checked(1, 0).is_nan());
    }
}

#[tokio::test]
async fn v2_null_fill_does_not_invent_string_labels_3006() {
    for dtype in ["|S3", "<U3", "|O"] {
        let meta = ArrayMeta::from_v2_value(
            &json!({
                "zarr_format":2, "shape":[1], "chunks":[1], "dtype":dtype,
                "compressor":null, "order":"C", "fill_value":null,
                "filters":if dtype == "|O" {json!([{"id":"vlen-utf8"}])} else {json!(null)}
            }),
            None,
        )
        .unwrap();
        let result = crate::read_coord_1d_values(&MemoryStore::new(), "t", &meta).await;
        assert!(
            matches!(result, Err(ZarrError::MissingChunk { .. })),
            "{dtype}: {result:?}"
        );
    }
}

#[test]
fn blosc_prefix_requires_complete_blocks_and_matches_full_planes_2961() {
    let meta = ArrayMeta::from_v3_value(&json!({
        "zarr_format":3,"node_type":"array","shape":[4,3,5],"data_type":"uint16",
        "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4,3,5]}},
        "fill_value":0,"codecs":[{"name":"transpose","configuration":{"order":[0,2,1]}},
        {"name":"bytes","configuration":{"endian":"big"}},{"name":"blosc"}]
    }))
    .unwrap();
    let wire: Vec<_> = (1u16..=60).flat_map(u16::to_be_bytes).collect();
    let encoded = encode_test_blosc_lz4(&wire, 2, 16, true);
    let full = decode_chunk_bytes(&meta, &encoded, "c").unwrap();
    for band in 0..4 {
        let plan = PlaneSlicePlan::try_compile(
            &meta,
            &meta.chunk_shape,
            &meta.codecs,
            1,
            2,
            &[(0, band)],
            "c",
        )
        .unwrap()
        .unwrap();
        let expected = &full[band * 30..(band + 1) * 30];
        let mut earliest = None;
        for len in 0..=encoded.len() {
            if let Some(prefix) = plan
                .try_extract_plane_from_prefix(&encoded[..len], encoded.len() as u64, "c")
                .unwrap()
            {
                assert_eq!(prefix.into_plane(&plan).unwrap(), expected);
                earliest.get_or_insert(len);
            }
        }
        assert_eq!(earliest.unwrap() < encoded.len(), band < 3);
        for short in [0, 16, 28, 64] {
            let bad = encode_test_blosc_lz4(&wire[..short], 2, 16, true);
            assert!(
                plan.try_extract_plane_from_prefix(&bad, bad.len() as u64, "c")
                    .unwrap()
                    .is_none()
            );
            assert!(plan.extract_plane_bytes(&bad, "c").is_err());
            assert!(decode_chunk_bytes(&meta, &bad, "c").is_err());
        }
    }
}

fn reduction_slices(n: usize) -> Vec<TemporalSlice> {
    (0..n)
        .map(|i| TemporalSlice {
            slice_idx: i,
            t_val: i as f64 * 0.31 - 0.5,
            duration_days: 1.25 + i as f64,
            is_last: i + 1 == n,
        })
        .collect()
}

#[tokio::test]
async fn temporal_strided_rows_match_scalar_bits_for_every_dtype_and_op() {
    use SampleType::*;
    let slices = reduction_slices(5);
    let params = TemporalParams {
        threshold: Some(5.25),
        harmonic_omega: Some(2.3),
        ..Default::default()
    };
    for dtype in [
        Uint8, Int8, Uint16, Int16, Uint32, Int32, Uint64, Int64, Float16, Float32, Float64,
        CInt16, CInt32, CFloat32, CFloat64,
    ] {
        let mut meta = make_2d_meta(2, 3, 2, 3, dtype, None);
        meta.shape.push(5);
        meta.chunk_shape.push(5);
        meta.dimension_names
            .as_mut()
            .unwrap()
            .push(Some("time".into()));
        meta.attributes.insert("scale_factor".into(), json!(0.73));
        meta.attributes.insert("add_offset".into(), json!(-1.1));
        let dims = arrange_dims(&meta).unwrap();
        let mut bytes = Vec::new();
        for i in 0..30 {
            let v = ((i * 7 + 3) % 17) as u8;
            macro_rules! push {
                ($ty:ty) => {{
                    bytes.extend((v as $ty).to_ne_bytes());
                    if dtype.is_complex() {
                        bytes.extend(((v % 3) as $ty).to_ne_bytes());
                    }
                }};
            }
            match dtype {
                Uint8 | Int8 => bytes.push(v),
                Uint16 | Int16 | CInt16 => push!(u16),
                Uint32 | Int32 | CInt32 => push!(u32),
                Uint64 | Int64 => push!(u64),
                Float16 => bytes.extend(half::f16::from_f32(f32::from(v)).to_ne_bytes()),
                Float32 | CFloat32 => push!(f32),
                Float64 | CFloat64 => push!(f64),
                _ => unreachable!(),
            }
        }
        meta.endianness = if cfg!(target_endian = "little") {
            Endianness::Little
        } else {
            Endianness::Big
        };
        let mut store = MemoryStore::new();
        store.insert("c/0/0/0", bytes.clone());
        for unscale in [false, true] {
            let plan =
                TemporalChunkPlan::new(&meta, &dims, 2, &[], &slices, Some(0.), unscale).unwrap();
            assert_eq!(plan.sx, 5);
            for op in TemporalOp::ALL {
                let mut reference =
                    TileTemporalAccumulator::new_with_params(op, &params, 3, 2, 3, 2);
                for s in &slices {
                    let trig = (params.harmonic_omega.unwrap() * s.t_val).sin_cos();
                    for i in 0..6 {
                        reference.update_pixel_with_trig(
                            i,
                            plan.sample_at(&bytes, i * 5 + s.slice_idx),
                            s.t_val,
                            trig,
                            s.is_last,
                            s.duration_days,
                        );
                    }
                }
                let result =
                    TemporalWindowRequest::from_ranges("", &meta, &dims, op, &slices, 0..3, 0..2)
                        .with_params(params)
                        .with_nodata_override(Some(0.))
                        .with_unscale(unscale)
                        .read_temporal_window(&store)
                        .await
                        .unwrap();
                for (i, y) in reference.finalize_plane().iter().enumerate() {
                    assert_eq!(
                        result
                            .sample_f64_checked(i as u32 % 3, i as u32 / 3)
                            .to_bits(),
                        y.to_bits(),
                        "{dtype:?} {op:?} unscale={unscale} pixel={i}"
                    );
                }
            }
        }
    }
}

fn temporal_tile_meta(dtype: SampleType) -> ArrayMeta {
    let mut meta = make_2d_meta(1, 4, 1, 2, dtype, None);
    meta.shape.insert(0, 2);
    meta.chunk_shape.insert(0, 2);
    meta.dimension_names
        .as_mut()
        .unwrap()
        .insert(0, Some("time".into()));
    meta
}

#[tokio::test]
async fn temporal_u64_count_preserves_integer_above_two_to_53() {
    let meta = temporal_tile_meta(SampleType::Uint64);
    let dims = arrange_dims(&meta).unwrap();
    let mut store = MemoryStore::new();
    let boundary = 1u64 << 53;
    store.insert(
        "c/0/0/0",
        [boundary + 1, boundary, boundary, boundary]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect::<Vec<_>>(),
    );
    let result = TemporalWindowRequest::from_ranges(
        "",
        &meta,
        &dims,
        TemporalOp::CountAbove,
        &reduction_slices(2),
        0..2,
        0..1,
    )
    .with_params(TemporalParams {
        threshold: Some(boundary as f64),
        ..Default::default()
    })
    .read_temporal_window(&store)
    .await
    .unwrap();
    assert_eq!(result.sample_f64_checked(0, 0), 1.);
    assert_eq!(result.sample_f64_checked(1, 0), 0.);
}

#[tokio::test]
async fn temporal_cache_reuses_full_planes_and_nodata_across_windows() {
    let mut store = render_store();
    store.inner.insert("v/c/0/0/0", vec![1, 4, 2, 9]);
    store.inner.insert("v/c/0/0/1", vec![0; 4]);
    let meta = temporal_tile_meta(SampleType::Uint8);
    let dims = arrange_dims(&meta).unwrap();
    let slices = reduction_slices(2);
    let mut req = TemporalWindowRequest::from_ranges(
        "/v/",
        &meta,
        &dims,
        TemporalOp::Mean,
        &slices,
        0..1,
        0..1,
    )
    .with_nodata_override(Some(0.));
    for _ in 0..2 {
        let result = req.read_temporal_window(&store).await.unwrap();
        assert_eq!(result.sample_f64_checked(0, 0).to_bits(), 1.5f64.to_bits());
        assert_eq!(store.inner.get_count(), 1);
    }
    req.x0 = 1;
    req.x1 = 4;
    req.params.threshold = Some(13.);
    req.params.harmonic_omega = Some(1.);
    req.unscale = true; // no scale attributes
    for _ in 0..2 {
        let result = req.read_temporal_window(&store).await.unwrap();
        assert_eq!(result.sample_f64_checked(1, 0), 6.5);
        assert!(result.blocks[1].is_none());
        assert_eq!(store.inner.get_count(), 2);
    }
    {
        let mut entries = store.decoded.lock().unwrap();
        let (key, entry) = entries
            .iter_mut()
            .find(|(k, _)| k.ends_with("/c1.0"))
            .unwrap();
        assert!(key.starts_with("v/#tr1/mean/a0.1.2/p/s2."));
        assert_eq!(entry.payload.len(), 1);
        *entry = Arc::new(crate::ValidatedChunkEntry::unvalidated(vec![1, 2]));
    }
    assert!(req.read_temporal_window(&store).await.unwrap().blocks[1].is_none());
    assert_eq!(store.inner.get_count(), 3);
}

#[tokio::test]
async fn temporal_plane_cache_distinguishes_reduction_inputs() {
    let mut store = render_store();
    store
        .inner
        .insert("c/0/0/0/0", vec![1, 4, 2, 9, 3, 5, 6, 8]);
    let mut meta = temporal_tile_meta(SampleType::Uint8);
    meta.shape.insert(0, 2);
    meta.chunk_shape.insert(0, 2);
    meta.dimension_names
        .as_mut()
        .unwrap()
        .insert(0, Some("member".into()));
    meta.attributes.insert("scale_factor".into(), json!(2.));
    let dims = arrange_dims(&meta).unwrap();
    let slices = reduction_slices(2);
    let req =
        TemporalWindowRequest::from_ranges("", &meta, &dims, TemporalOp::Mean, &slices, 0..2, 0..1)
            .with_time_axis(1)
            .with_pinned(&[(0, 0)]);
    let mut variants = vec![
        req.clone(),
        req.clone().with_unscale(true),
        req.clone().with_nodata_override(Some(1.)),
        req.clone().with_pinned(&[(0, 1)]),
    ];
    for value in [1., 2.] {
        for op in [TemporalOp::CountAbove, TemporalOp::HarmonicAmp] {
            variants.push(TemporalWindowRequest {
                op,
                params: TemporalParams {
                    threshold: Some(value),
                    harmonic_omega: Some(value),
                    ..Default::default()
                },
                ..req.clone()
            });
        }
    }
    let mut edits = vec![slices.clone(); 4];
    edits[0].reverse();
    edits[1][0].is_last = true;
    edits[2][1].duration_days += 1.;
    edits[3][0].t_val += 1.;
    for edit in &edits {
        variants.push(TemporalWindowRequest {
            slices: edit,
            ..req.clone()
        });
    }
    for (i, variant) in variants.iter().enumerate() {
        variant.read_temporal_window(&store).await.unwrap();
        assert_eq!(store.inner.get_count(), i + 1, "{variant:?}");
    }
}

#[tokio::test]
async fn temporal_flights_share_work_retry_cancel_and_respect_clear() {
    use crate::{
        DecodedChunkClaim, DecodedChunkFlightLeader, DecodedChunkToken, DecodedFlightResult,
        ValidatedChunkEntry,
    };
    use std::sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    };
    use tokio::sync::oneshot;

    // A single shared key with a yield in GET gives the test control over
    // cancellation and epoch changes between claim and publication.
    #[derive(Default)]
    struct Store {
        inner: MemoryStore,
        epoch: AtomicU64,
        waiter: Mutex<Option<oneshot::Receiver<DecodedFlightResult>>>,
        published: Mutex<Option<Arc<ValidatedChunkEntry>>>,
    }
    struct Leader<'a> {
        store: &'a Store,
        key: String,
        token: DecodedChunkToken,
        sender: oneshot::Sender<DecodedFlightResult>,
    }
    impl DecodedChunkFlightLeader for Leader<'_> {
        fn finish(self: Box<Self>, result: DecodedFlightResult) {
            if let DecodedFlightResult::Ready(entry) = &result {
                self.store
                    .put_decoded_chunk_at(&self.key, self.token, Arc::clone(entry));
            }
            let _ = self.sender.send(result);
        }
    }
    impl ZarrStore for Store {
        fn get<'a>(
            &'a self,
            key: &'a str,
        ) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            let get = self.inner.get(key);
            Box::pin(async move {
                tokio::task::yield_now().await;
                get.await
            })
        }
        fn has_decoded_chunk_cache(&self) -> bool {
            true
        }
        fn decoded_chunk_token(&self) -> DecodedChunkToken {
            DecodedChunkToken {
                clear_epoch: self.epoch.load(Ordering::Relaxed),
                ..Default::default()
            }
        }
        fn claim_decoded_chunks_at<'a>(
            &'a self,
            keys: &[String],
            token: DecodedChunkToken,
        ) -> Option<Vec<DecodedChunkClaim<'a>>> {
            assert_eq!(keys.len(), 1);
            assert_eq!(token, self.decoded_chunk_token());
            let mut waiter = self.waiter.lock().unwrap();
            let claim = if let Some(rx) = waiter.take() {
                DecodedChunkClaim::Follower(Box::pin(async move { rx.await.ok() }))
            } else {
                let (sender, rx) = oneshot::channel();
                *waiter = Some(rx);
                DecodedChunkClaim::Owner(Box::new(Leader {
                    store: self,
                    key: keys[0].clone(),
                    token,
                    sender,
                }))
            };
            Some(vec![claim])
        }
        fn put_decoded_chunk_at(
            &self,
            _key: &str,
            token: DecodedChunkToken,
            entry: Arc<ValidatedChunkEntry>,
        ) {
            if self.decoded_chunk_token() == token {
                *self.published.lock().unwrap() = Some(entry);
            }
        }
    }
    let meta = temporal_tile_meta(SampleType::Uint8);
    let dims = arrange_dims(&meta).unwrap();
    let slices = reduction_slices(2);
    let req =
        TemporalWindowRequest::from_ranges("", &meta, &dims, TemporalOp::Mean, &slices, 0..1, 0..1);
    let overlap = TemporalWindowRequest {
        x1: 2,
        ..req.clone()
    };
    for cancel in [false, true] {
        for clear in [false, true] {
            let mut store = Store::default();
            store.inner.insert("c/0/0/0", vec![1, 4, 2, 9]);
            store.epoch.store(7, Ordering::Relaxed);
            let mut leader = Box::pin(req.read_temporal_window(&store));
            let mut follower = Box::pin(overlap.read_temporal_window(&store));
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            assert!(leader.as_mut().poll(&mut cx).is_pending());
            assert!(follower.as_mut().poll(&mut cx).is_pending());
            assert_eq!(store.inner.get_count(), 1);
            if clear {
                store.epoch.fetch_add(1, Ordering::Relaxed);
            }
            if cancel {
                drop(leader);
            } else {
                leader.await.unwrap();
            }
            let result = follower.await.unwrap();
            assert_eq!(result.sample_f64_checked(1, 0), 6.5);
            assert_eq!(store.inner.get_count(), 1 + usize::from(cancel));
            assert_eq!(store.published.lock().unwrap().is_none(), clear);
        }
    }
}

#[tokio::test]
async fn temporal_gpu_bypasses_warm_cpu_plane() {
    struct Gpu;
    impl TemporalCubeGpu for Gpu {
        fn should_use_gpu(&self, _: TemporalOp, _: usize, _: usize, _: usize, _: usize) -> bool {
            true
        }
        fn start_session(&self, _: usize) -> Result<Box<dyn TemporalGpuSession>, String> {
            Ok(Box::new(Gpu))
        }
    }
    impl TemporalGpuSession for Gpu {
        fn push_slot_batch(&mut self, batch: TemporalGpuSlotBatch<'_>) -> Result<(), String> {
            assert_eq!(batch.slices_f32, &[1., 4., 2., 9.]);
            Ok(())
        }
        fn finish_grid(self: Box<Self>, _: TemporalOp, _: u32) -> Result<Vec<f32>, String> {
            Ok(vec![1.5, 6.5])
        }
    }
    let mut store = render_store();
    store.inner.insert("c/0/0/0", vec![1, 4, 2, 9]);
    let meta = temporal_tile_meta(SampleType::Uint8);
    let dims = arrange_dims(&meta).unwrap();
    let slices = reduction_slices(2);
    let req =
        TemporalWindowRequest::from_ranges("", &meta, &dims, TemporalOp::Mean, &slices, 0..2, 0..1);
    req.read_temporal_window(&store).await.unwrap();
    let gpu = req
        .read_temporal_window_with_gpu(&store, Some(&Gpu))
        .await
        .unwrap();
    assert!(matches!(
        gpu.blocks[0].as_ref().unwrap().data,
        BandData::F32(_)
    ));
    assert_eq!(store.inner.get_count(), 2);
    let cpu = req.read_temporal_window(&store).await.unwrap();
    assert!(matches!(
        cpu.blocks[0].as_ref().unwrap().data,
        BandData::F64(_)
    ));
    assert_eq!(store.inner.get_count(), 2);
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum GpuStage {
    Start,
    Push,
    Finish,
}

/// GPU hook that runs `hook` when a session reaches `stage`, then fails there if `fail`.
#[derive(Clone)]
struct ScriptedGpu {
    stage: GpuStage,
    fail: bool,
    hook: Arc<dyn Fn() + Send + Sync>,
    sessions: Arc<std::sync::atomic::AtomicUsize>,
    failures: Arc<std::sync::atomic::AtomicUsize>,
}

impl ScriptedGpu {
    fn new(stage: GpuStage, fail: bool, hook: impl Fn() + Send + Sync + 'static) -> Self {
        Self {
            stage,
            fail,
            hook: Arc::new(hook),
            sessions: Default::default(),
            failures: Default::default(),
        }
    }

    fn reach(&self, stage: GpuStage) -> Result<(), String> {
        if stage == self.stage {
            (self.hook)();
            if self.fail {
                self.failures.fetch_add(1, Relaxed);
                return Err("device lost".into());
            }
        }
        Ok(())
    }

    /// Sessions started and failures reported.
    fn counts(&self) -> (usize, usize) {
        (self.sessions.load(Relaxed), self.failures.load(Relaxed))
    }
}

impl TemporalCubeGpu for ScriptedGpu {
    fn should_use_gpu(&self, _: TemporalOp, _: usize, _: usize, _: usize, _: usize) -> bool {
        true
    }
    fn start_session(&self, _: usize) -> Result<Box<dyn TemporalGpuSession>, String> {
        self.sessions.fetch_add(1, Relaxed);
        self.reach(GpuStage::Start)?;
        Ok(Box::new(self.clone()))
    }
}

impl TemporalGpuSession for ScriptedGpu {
    fn push_slot_batch(&mut self, _: TemporalGpuSlotBatch<'_>) -> Result<(), String> {
        self.reach(GpuStage::Push)
    }
    fn finish_grid(self: Box<Self>, _: TemporalOp, _: u32) -> Result<Vec<f32>, String> {
        self.reach(GpuStage::Finish)?;
        unreachable!("only failing sessions finish")
    }
}

#[tokio::test]
async fn temporal_gpu_failure_falls_back_to_cpu_unless_cancelled_3474() {
    let meta = temporal_tile_meta(SampleType::Uint8);
    let dims = arrange_dims(&meta).unwrap();
    let slices = reduction_slices(2);
    let req =
        TemporalWindowRequest::from_ranges("", &meta, &dims, TemporalOp::Std, &slices, 0..4, 0..1);
    let mut store = MemoryStore::new();
    store.insert("c/0/0/0", vec![1, 4, 2, 9]);
    store.insert("c/0/0/1", vec![3, 5, 8, 6]);
    let cpu = req.read_temporal_window(&store).await.unwrap();

    for stage in [GpuStage::Start, GpuStage::Push, GpuStage::Finish] {
        let gpu = ScriptedGpu::new(stage, true, || {});
        let got = req
            .read_temporal_window_with_gpu(&store, Some(&gpu))
            .await
            .unwrap_or_else(|e| panic!("{stage:?}: {e}"));
        for x in 0..4 {
            assert_eq!(
                got.sample_f64_checked(x, 0).to_bits(),
                cpu.sample_f64_checked(x, 0).to_bits(),
                "{stage:?} x={x}"
            );
        }
        assert_eq!(gpu.counts(), (1, 1));

        let trigger = cogzilla_rt::work::CancelTrigger::default();
        let probe = trigger.probe();
        let trigger = std::sync::Mutex::new(Some(trigger));
        let gpu = ScriptedGpu::new(stage, true, move || drop(trigger.lock().unwrap().take()));
        let before = store.get_count();
        let err = req
            .clone()
            .with_concurrency(1)
            .read_temporal_window_with_gpu_and_probe(&store, Some(&gpu), &probe)
            .await
            .unwrap_err();
        assert!(
            matches!(err, ZarrError::Work(cogzilla_rt::WorkError::Cancelled)),
            "{stage:?}: {err:?}"
        );
        assert_eq!(gpu.counts(), (1, 1));
        let gpu_reads = match stage {
            GpuStage::Start => 0,
            GpuStage::Push => 1,
            GpuStage::Finish => 2,
        };
        assert_eq!(store.get_count() - before, gpu_reads, "no CPU reads");
    }

    // A chunk the CPU cannot decode either is a source error, not a GPU failure.
    store.insert("c/0/0/0", vec![1]);
    let before = store.get_count();
    let gpu = ScriptedGpu::new(GpuStage::Push, true, || {});
    let err = req
        .with_concurrency(1)
        .read_temporal_window_with_gpu(&store, Some(&gpu))
        .await
        .unwrap_err();
    assert!(!err.to_string().contains("gpu-temporal"), "{err}");
    assert_eq!(gpu.counts(), (1, 0));
    assert_eq!(store.get_count() - before, 1, "no CPU retry");
}

#[tokio::test]
async fn temporal_gpu_fallback_reads_one_shard_revision_3474() {
    let (mut meta, _) = two_chunk_shard_fixture();
    meta.shape.insert(0, 1);
    meta.chunk_shape.insert(0, 1);
    meta.codecs[0].configuration["chunk_shape"] = json!([1, 2, 2]);
    meta.dimension_names
        .as_mut()
        .unwrap()
        .insert(0, Some("time".into()));
    let dims = arrange_dims(&meta).unwrap();
    let slices = reduction_slices(1);
    let req =
        TemporalWindowRequest::from_ranges("", &meta, &dims, TemporalOp::Mean, &slices, 0..4, 0..2)
            .with_concurrency(1);
    let store = || Arc::new(two_chunk_shard_fixture().1);
    let replace = |store: &DecodedCachingShardStore| {
        *store.shard.lock().unwrap() = (
            "rev-B".into(),
            build_two_chunk_shard(&four_f32_le(10.), &four_f32_le(20.)),
        );
    };

    // Replaced during the GPU attempt even when the left tile is warm in the decoded-plane cache:
    // the CPU retry bypasses the cache and reads one consistent rev-B snapshot across both tiles.
    let s = store();
    let warm_left =
        TemporalWindowRequest::from_ranges("", &meta, &dims, TemporalOp::Mean, &slices, 0..2, 0..2)
            .read_temporal_window(&*s)
            .await
            .unwrap();
    assert_eq!(warm_left.sample_f64_checked(0, 0), 1.);
    let shared = Arc::clone(&s);
    let gpu = ScriptedGpu::new(GpuStage::Push, true, move || replace(&shared));
    let got = req
        .read_temporal_window_with_gpu(&*s, Some(&gpu))
        .await
        .unwrap();
    assert_eq!(got.sample_f64_checked(0, 0), 10.);
    assert_eq!(got.sample_f64_checked(2, 0), 20.);

    // Replaced between the two chunks of the CPU retry.
    let s = store();
    let gpu = ScriptedGpu::new(GpuStage::Push, true, || {});
    let mut read = Box::pin(req.read_temporal_window_with_gpu(&*s, Some(&gpu)));
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    // The store's yields wake through the runtime, so hand control back after each poll.
    while gpu.counts().1 == 0 {
        assert!(read.as_mut().poll(&mut cx).is_pending());
        tokio::task::yield_now().await;
    }
    // The retry has requested the index. One more poll reads the first chunk.
    assert!(read.as_mut().poll(&mut cx).is_pending());
    replace(&s);
    let err = read.await.unwrap_err();
    assert!(matches!(err, ZarrError::SourceChanged { .. }), "{err:?}");

    // Replaced under a working GPU session: the caller must see it, with no CPU retry.
    let s = store();
    let shared = Arc::clone(&s);
    let gpu = ScriptedGpu::new(GpuStage::Push, false, move || replace(&shared));
    let err = req
        .read_temporal_window_with_gpu(&*s, Some(&gpu))
        .await
        .unwrap_err();
    assert!(matches!(err, ZarrError::SourceChanged { .. }), "{err:?}");
    assert_eq!(gpu.counts(), (1, 0));
}

/// Validator and bytes of one shard.
type ValidatedShard = (Option<String>, Vec<u8>);

/// Shards by key with optional validators, a decoded cache, and a count of origin reads.
#[derive(Default)]
struct ShardMapStore {
    shards: std::sync::Mutex<HashMap<String, ValidatedShard>>,
    decoded: std::sync::Mutex<HashMap<String, Arc<crate::ValidatedChunkEntry>>>,
    reads: std::sync::atomic::AtomicUsize,
    /// Deliver cached planes as peer flights instead of cache hits. The first uncached plane is
    /// owned and the peers reducing the others are cancelled.
    follow: std::sync::atomic::AtomicBool,
    /// Replacement for time shard 0, written once the next plane is published.
    replace_on_publish: std::sync::Mutex<Option<(Option<&'static str>, [f32; 4])>>,
}

struct ShardMapLeader<'a>(&'a ShardMapStore, String);

impl crate::DecodedChunkFlightLeader for ShardMapLeader<'_> {
    fn finish(self: Box<Self>, result: crate::DecodedFlightResult) {
        if let crate::DecodedFlightResult::Ready(entry) = result {
            self.0
                .put_decoded_chunk_at(&self.1, Default::default(), entry);
        }
    }
}

impl ShardMapStore {
    /// Write time shard `t` of a 1x4 grid.
    fn put(&self, t: usize, validator: Option<&str>, row: [f32; 4]) {
        let raw = row.map(f32::to_le_bytes).concat();
        let shard = build_two_chunk_shard(&raw[..8], &raw[8..]);
        self.shards
            .lock()
            .unwrap()
            .insert(format!("c/{t}/0/0"), (validator.map(Into::into), shard));
    }

    async fn mean(&self, meta: &ArrayMeta, cols: Range<u32>) -> Result<Vec<f64>, ZarrError> {
        let dims = arrange_dims(meta).unwrap();
        let slices = reduction_slices(meta.shape[0] as usize);
        let window = TemporalWindowRequest::from_ranges(
            "",
            meta,
            &dims,
            TemporalOp::Mean,
            &slices,
            cols.clone(),
            0..1,
        )
        .with_concurrency(1)
        .read_temporal_window(self)
        .await?;
        Ok(cols.map(|x| window.sample_f64_checked(x, 0)).collect())
    }
}

impl ZarrStore for ShardMapStore {
    fn has_decoded_chunk_cache(&self) -> bool {
        true
    }

    fn get_decoded_chunk_at(
        &self,
        key: &str,
        _token: crate::DecodedChunkToken,
    ) -> Option<Arc<crate::ValidatedChunkEntry>> {
        self.decoded.lock().unwrap().get(key).cloned()
    }

    fn put_decoded_chunk_at(
        &self,
        key: &str,
        _token: crate::DecodedChunkToken,
        entry: Arc<crate::ValidatedChunkEntry>,
    ) {
        self.decoded.lock().unwrap().insert(key.into(), entry);
        if let Some((validator, row)) = self.replace_on_publish.lock().unwrap().take() {
            self.put(0, validator, row);
        }
    }

    fn claim_decoded_chunks_at<'a>(
        &'a self,
        keys: &[String],
        token: crate::DecodedChunkToken,
    ) -> Option<Vec<crate::DecodedChunkClaim<'a>>> {
        use crate::{DecodedChunkClaim, DecodedFlightResult};
        self.follow.load(Relaxed).then(|| {
            let mut owned = false;
            keys.iter()
                .map(|key| {
                    let entry = self.get_decoded_chunk_at(key, token);
                    if entry.is_none() && !std::mem::replace(&mut owned, true) {
                        return DecodedChunkClaim::Owner(Box::new(ShardMapLeader(
                            self,
                            key.clone(),
                        )));
                    }
                    let result = entry.map(DecodedFlightResult::Ready);
                    DecodedChunkClaim::Follower(Box::pin(async { result }))
                })
                .collect()
        })
    }

    fn get<'a>(
        &'a self,
        _key: &'a str,
    ) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        unreachable!("sharded reads use ranges")
    }

    fn get_suffix_with_size_and_validator<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> crate::BoxFuture<'a, Result<Option<crate::store::SuffixWithSizeAndValidator>, ZarrError>>
    {
        Box::pin(async move {
            self.reads.fetch_add(1, Relaxed);
            let shard = self.shards.lock().unwrap().get(key).cloned();
            tokio::task::yield_now().await;
            Ok(shard.map(|(validator, bytes)| {
                let start = bytes.len() - suffix_bytes as usize;
                (bytes[start..].to_vec(), bytes.len() as u64, validator)
            }))
        })
    }

    fn get_range_validated<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
        validator: Option<&'a str>,
    ) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async move {
            self.reads.fetch_add(1, Relaxed);
            let (current, bytes) = self.shards.lock().unwrap()[key].clone();
            if validator.is_some() && validator != current.as_deref() {
                return Err(ZarrError::SourceChanged { key: key.into() });
            }
            tokio::task::yield_now().await;
            Ok(Some(bytes[start as usize..end as usize].to_vec()))
        })
    }
}

/// `steps` time shards, each holding two 1x2 spatial chunks.
fn spatial_shard_meta(steps: u64) -> ArrayMeta {
    let mut meta = two_chunk_shard_fixture().0;
    meta.shape = vec![steps, 1, 4];
    meta.chunk_shape = vec![1, 1, 4];
    meta.dimension_names = Some(["time", "y", "x"].map(|d| Some(d.into())).to_vec());
    meta.codecs[0].configuration["chunk_shape"] = json!([1, 1, 2]);
    meta
}

#[tokio::test]
async fn cached_temporal_plane_never_sits_beside_newer_shard_revision_3517() {
    let meta = spatial_shard_meta(1);
    // Without validators nothing shows that a cached plane and a fresh one match.
    for (rev_a, rev_b) in [(Some("rev-A"), Some("rev-B")), (None, None)] {
        for follow in [false, true] {
            let store = ShardMapStore::default();
            store.follow.store(follow, Relaxed);
            store.put(0, rev_a, [1., 2., 3., 4.]);
            assert_eq!(store.mean(&meta, 0..2).await.unwrap(), [1., 2.]);
            store.put(0, rev_b, [10., 20., 30., 40.]);
            let got = store.mean(&meta, 0..4).await.unwrap();
            assert_eq!(got, [10., 20., 30., 40.], "{rev_a:?} follow={follow}");
            // The stale plane was replaced in the cache too.
            let reads = store.reads.load(Relaxed);
            assert_eq!(store.mean(&meta, 0..2).await.unwrap(), [10., 20.]);
            assert_eq!(store.reads.load(Relaxed), reads);
        }
    }
}

#[tokio::test]
async fn cached_temporal_planes_from_different_shard_revisions_are_reread_3517() {
    let meta = spatial_shard_meta(1);
    for (rev_a, rev_b) in [(Some("rev-A"), Some("rev-B")), (None, None)] {
        let store = ShardMapStore::default();
        store.put(0, rev_a, [1., 2., 3., 4.]);
        assert_eq!(store.mean(&meta, 0..2).await.unwrap(), [1., 2.]);
        store.put(0, rev_b, [10., 20., 30., 40.]);
        assert_eq!(store.mean(&meta, 2..4).await.unwrap(), [30., 40.]);
        let got = store.mean(&meta, 0..4).await.unwrap();
        assert_eq!(got, [10., 20., 30., 40.], "{rev_a:?}");
    }
}

#[tokio::test]
async fn cached_temporal_plane_tracks_every_time_shard_3517() {
    let meta = spatial_shard_meta(2);
    for changed in [0, 1] {
        for warm_both in [false, true] {
            let store = ShardMapStore::default();
            store.put(0, Some("t0-A"), [1., 2., 3., 4.]);
            store.put(1, Some("t1-A"), [1., 2., 3., 4.]);
            assert_eq!(store.mean(&meta, 0..2).await.unwrap(), [1., 2.]);
            store.put(changed, Some("B"), [11., 22., 33., 44.]);
            if warm_both {
                assert_eq!(store.mean(&meta, 2..4).await.unwrap(), [18., 24.]);
            }
            let got = store.mean(&meta, 0..4).await.unwrap();
            assert_eq!(got, [6., 12., 18., 24.], "t{changed} both={warm_both}");
            // The cache budget covers the shard keys and validators.
            for entry in store.decoded.lock().unwrap().values() {
                let revisions = ["c/0/0/0", "c/1/0/0", "tN-A", "B"].concat().len();
                assert!(entry.byte_len() >= (entry.payload.len() + revisions) as u64);
            }
        }
    }
}

#[tokio::test]
async fn unchanged_cached_temporal_planes_need_no_origin_reads_3517() {
    let meta = spatial_shard_meta(2);
    for validator in [Some("rev-A"), None] {
        let store = ShardMapStore::default();
        // Time shard 1 is absent, so it contributes the NaN fill.
        store.put(0, validator, [1., 2., 3., 4.]);
        assert_eq!(store.mean(&meta, 0..4).await.unwrap(), [1., 2., 3., 4.]);
        let reads = store.reads.load(Relaxed);
        assert_eq!(store.mean(&meta, 0..4).await.unwrap(), [1., 2., 3., 4.]);
        assert_eq!(store.reads.load(Relaxed), reads, "{validator:?}");
    }

    // Matching validators also let planes cached by separate reads be combined.
    let store = ShardMapStore::default();
    store.put(0, Some("rev-A"), [1., 2., 3., 4.]);
    store.mean(&meta, 0..2).await.unwrap();
    store.mean(&meta, 2..4).await.unwrap();
    let reads = store.reads.load(Relaxed);
    assert_eq!(store.mean(&meta, 0..4).await.unwrap(), [1., 2., 3., 4.]);
    assert_eq!(store.reads.load(Relaxed), reads);
}

#[tokio::test]
async fn shard_replaced_again_while_rereading_cached_plane_errors_3517() {
    let meta = spatial_shard_meta(1);
    let store = ShardMapStore::default();
    store.put(0, Some("rev-A"), [1., 2., 3., 4.]);
    store.mean(&meta, 0..2).await.unwrap();
    store.put(0, Some("rev-B"), [10., 20., 30., 40.]);
    // The right tile is published from rev-B before the left tile is reduced again.
    *store.replace_on_publish.lock().unwrap() = Some((Some("rev-C"), [100., 200., 300., 400.]));
    let got = store.mean(&meta, 0..4).await;
    assert!(
        matches!(got, Err(ZarrError::SourceChanged { .. })),
        "{got:?}"
    );
}

#[tokio::test]
async fn unvalidated_shard_is_never_split_across_temporal_passes_3517() {
    let meta = spatial_shard_meta(1);
    // The second pass is caused by a stale cached tile, or by a cancelled peer.
    for (warm_left, follow) in [(true, false), (true, true), (false, true)] {
        let store = ShardMapStore::default();
        store.follow.store(follow, Relaxed);
        if warm_left {
            store.put(0, None, [1., 2., 3., 4.]);
            assert_eq!(store.mean(&meta, 0..2).await.unwrap(), [1., 2.]);
        }
        store.put(0, None, [10., 20., 30., 40.]);
        *store.replace_on_publish.lock().unwrap() = Some((None, [100., 200., 300., 400.]));
        for pass in ["cold", "warm"] {
            let reads = store.reads.load(Relaxed);
            let got = store.mean(&meta, 0..4).await.unwrap();
            assert_eq!(
                got,
                [100., 200., 300., 400.],
                "{pass} warm_left={warm_left} follow={follow}"
            );
            assert_eq!(store.reads.load(Relaxed) == reads, pass == "warm");
        }
    }
}

#[tokio::test]
async fn cached_temporal_planes_follow_shard_creation_and_removal_3517() {
    let meta = spatial_shard_meta(2);
    let (without, with) = ([1., 2., 3., 4.], [6., 12., 18., 24.]);
    for validator in [Some("t1"), None] {
        for created in [false, true] {
            for warm_both in [false, true] {
                let store = ShardMapStore::default();
                let set_t1 = |present: bool| {
                    if present {
                        store.put(1, validator, [11., 22., 33., 44.]);
                    } else {
                        store.shards.lock().unwrap().remove("c/1/0/0");
                    }
                };
                store.put(0, Some("t0"), [1., 2., 3., 4.]);
                let (before, after) = if created {
                    (without, with)
                } else {
                    (with, without)
                };
                set_t1(!created);
                assert_eq!(store.mean(&meta, 0..2).await.unwrap(), before[..2]);
                set_t1(created);
                if warm_both {
                    assert_eq!(store.mean(&meta, 2..4).await.unwrap(), after[2..]);
                }
                let got = store.mean(&meta, 0..4).await.unwrap();
                assert_eq!(
                    got, after,
                    "{validator:?} created={created} both={warm_both}"
                );
            }
        }
    }
}

#[tokio::test]
async fn unvalidated_time_shard_rereads_every_tile_it_links_3517() {
    // Only the left tile is stale through shard 0, but rereading it also rereads the unvalidated
    // shard 1, which the cached right tile shares.
    let meta = spatial_shard_meta(2);
    let store = ShardMapStore::default();
    store.put(0, Some("A"), [1., 2., 3., 4.]);
    store.put(1, None, [1., 2., 3., 4.]);
    store.mean(&meta, 0..2).await.unwrap();
    store.put(0, Some("B"), [11., 22., 33., 44.]);
    store.mean(&meta, 2..4).await.unwrap();
    for _ in 0..2 {
        let got = store.mean(&meta, 0..4).await.unwrap();
        assert_eq!(got, [6., 12., 18., 24.]);
    }
}
