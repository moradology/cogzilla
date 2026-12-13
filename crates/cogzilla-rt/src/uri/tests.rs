use super::*;

#[test]
fn scheme_vsi_dot_segments_and_origin_split() {
    assert!(is_remote_uri("HTTPS://example.com/a.tif"));
    assert!(is_remote_uri("S3://bucket/key.tif"));
    assert!(is_remote_uri("/vsicurl/HTTPS://example.com/a.tif"));
    assert!(is_remote_uri("/vsis3/bucket/key.tif"));
    assert!(!is_remote_uri("file:///tmp/a.tif"));
    assert!(!is_remote_uri("mem://bucket/a.tif"));
    assert!(href_is_absolute("mem://bucket/a.tif") && href_is_absolute("/vsimem/a.tif"));
    assert_eq!(
        remove_dot_segments("/a/b/../qa//mask.tif"),
        "/a/qa//mask.tif"
    );
    assert_eq!(
        split_remote_origin_and_path("/vsicurl/https://example.com/dir/item.json?k=1"),
        Some(("/vsicurl/https://example.com", "/dir/item.json"))
    );
    assert_eq!(
        split_remote_origin_and_path("mem://bucket/dir/item.json"),
        Some(("mem://bucket", "/dir/item.json"))
    );
}
