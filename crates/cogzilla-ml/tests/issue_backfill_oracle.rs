//! Ignored differential oracle cases surfacing #2846 (`cogzilla-ml`).

use std::collections::BTreeMap;

use cogzilla_ml::recipe::parse_simple_toml_recipe;
use cogzilla_ml::stitch::load_stitch_patches;
use cogzilla_ml::tensor::{
    SafeTensorDtype, TensorEntry, encode_safetensors, f32_slice_to_le_bytes,
};

#[test]
#[ignore = "tracks #2846: parse_simple_toml_recipe delegates {...} to serde_json and rejects valid TOML inline tables"]
fn toml_recipe_accepts_inline_table_class_map_2846() {
    let toml = r#"
[dataset]
name = "demo"
patch_size = 64
resolution = 10.0
crs = "EPSG:32610"

[[modalities]]
name = "labels"
kind = "geoparquet_label"
source = "labels.parquet"
class_map = { forest = 1, water = 2 }
"#;
    let res = parse_simple_toml_recipe(toml);
    assert!(
        res.is_ok(),
        "valid TOML inline table class_map must parse, got {res:?}"
    );
}

#[test]
#[ignore = "tracks #2846: stitching fallback selects valid_mask as prediction tensor when prediction name sorts after valid_mask"]
fn load_stitch_patches_skips_valid_mask_as_prediction_tensor_2846() {
    let dir = std::env::temp_dir().join(format!(
        "cogzilla_ml_oracle_2846_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mask_bytes = vec![1u8; 4];
    let pred_bytes = f32_slice_to_le_bytes(&[7.0f32, 7.0, 7.0, 7.0]);
    let mut meta = BTreeMap::new();
    meta.insert("patch_id".into(), "p0".into());
    meta.insert("crs".into(), "EPSG:32610".into());
    meta.insert("bbox".into(), "[0.0,0.0,20.0,20.0]".into());
    let st = encode_safetensors(
        &[
            TensorEntry {
                name: "valid_mask",
                dtype: SafeTensorDtype::U8,
                shape: &[2, 2],
                data: &mask_bytes,
            },
            TensorEntry {
                name: "z_logits",
                dtype: SafeTensorDtype::F32,
                shape: &[1, 2, 2],
                data: &pred_bytes,
            },
        ],
        &meta,
    )
    .unwrap();
    std::fs::write(dir.join("p0.safetensors"), &st).unwrap();

    let patches = load_stitch_patches(&dir, None, None).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(patches.len(), 1);
    assert!(
        (patches[0].data[0] - 7.0).abs() < 1e-6,
        "must select z_logits (7.0) rather than valid_mask (1.0), got {}",
        patches[0].data[0]
    );
}
