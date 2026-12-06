use super::*;

#[tokio::test]
async fn boot_engine_invalid_mosaic_error_is_flag_neutral() {
    let err = boot_engine(None, &["missing_equals".to_string()], true)
        .await
        .expect_err("strict boot should reject invalid mosaic spec");
    let msg = err.to_string();
    assert!(
        !msg.contains("--mosaic"),
        "error should not assume CLI flag source: {msg}"
    );
    assert!(msg.contains("missing_equals"), "unexpected error: {msg}");
}
