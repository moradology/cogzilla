//! Ignored differential oracle cases surfacing #2842 and #2843 (`cogzilla-zarr`).

use cogzilla_zarr::{ArrayMeta, SelDimSpec, SelMethod, ShardingConfig, resolve_sel_indices};
use serde_json::json;

#[test]
#[ignore = "tracks #2842: Zarr v3 non-empty storage_transformers are silently ignored"]
fn v3_non_empty_storage_transformers_rejected_2842() {
    let meta_json = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4, 4],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2] } },
        "chunk_key_encoding": { "name": "default" },
        "fill_value": 0.0,
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "storage_transformers": [{ "name": "custom_transformer", "configuration": {} }]
    });
    assert!(
        ArrayMeta::from_v3_value(&meta_json).is_err(),
        "unsupported non-empty storage_transformers must not silently open as readable"
    );
}

#[test]
#[ignore = "tracks #2842: Zarr v3 omits mandatory fill_value validation"]
fn v3_missing_fill_value_rejected_2842() {
    let meta_json = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4, 4],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2] } },
        "chunk_key_encoding": { "name": "default" },
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }]
    });
    assert!(
        ArrayMeta::from_v3_value(&meta_json).is_err(),
        "Zarr v3 metadata missing mandatory fill_value must be rejected"
    );
}

#[test]
#[ignore = "tracks #2842: ShardingConfig::from_meta accepts empty index_codecs (missing bytes codec)"]
fn sharding_index_codecs_requires_bytes_codec_2842() {
    let meta_json = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4, 4],
        "data_type": "uint8",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [4, 4] } },
        "chunk_key_encoding": { "name": "default" },
        "fill_value": 0,
        "codecs": [{
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [2, 2],
                "codecs": [{ "name": "bytes" }],
                "index_codecs": []
            }
        }]
    });
    let meta = ArrayMeta::from_v3_value(&meta_json).expect("v3 meta parses");
    assert!(
        ShardingConfig::from_meta(&meta).is_err(),
        "sharding_indexed with empty index_codecs must be rejected"
    );
}

#[test]
#[ignore = "tracks #2842: ArrayMeta::chunk_count overflows u64 product on huge shapes"]
fn array_meta_chunk_count_does_not_overflow_2842() {
    let meta_json = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [u64::MAX, u64::MAX],
        "data_type": "uint8",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1, 1] } },
        "chunk_key_encoding": { "name": "default" },
        "fill_value": 0,
        "codecs": [{ "name": "bytes" }]
    });
    let meta = ArrayMeta::from_v3_value(&meta_json).expect("v3 meta parses");
    let count = meta.chunk_count();
    assert_eq!(
        count,
        u64::MAX,
        "chunk_count must saturate instead of panicking/wrapping"
    );
}

#[test]
#[ignore = "tracks #2843: sel=pad picks wrong side (> target) on large coordinates due to 1e-12 relative tolerance"]
fn sel_pad_respects_direction_on_large_coordinates_2843() {
    let coords = [1e12_f64, 1e12_f64 + 1.0];
    let spec = SelDimSpec {
        dim: "x".to_string(),
        values: vec![format!("{}", 1e12_f64 + 0.75)],
        method: SelMethod::Pad,
    };
    let idx = resolve_sel_indices(&spec, &coords, None).expect("pad selection must succeed");
    assert_eq!(
        idx,
        vec![0],
        "ascending Pad for 1e12+0.75 on [1e12, 1e12+1] must pick index 0 (<= target), got {idx:?}"
    );
}
