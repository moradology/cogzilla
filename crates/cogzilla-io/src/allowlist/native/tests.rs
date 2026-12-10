use super::*;

fn list(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

#[test]
fn parses_comma_separated_prefixes() {
    assert_eq!(
        parse_prefixes(" https://a.example/ , s3://bucket/,, "),
        list(&["https://a.example/", "s3://bucket/"])
    );
}

#[test]
fn matches_only_at_a_path_boundary() {
    let p = list(&["https://bucket.example.com", "s3://imagery/public/"]);
    assert!(matches_any_prefix(&p, "https://bucket.example.com/a.tif"));
    assert!(matches_any_prefix(&p, "https://bucket.example.com"));
    assert!(matches_any_prefix(&p, "s3://imagery/public/scene/B4.tif"));
    assert!(!matches_any_prefix(
        &p,
        "https://bucket.example.com.evil.test/a.tif"
    ));
    assert!(!matches_any_prefix(
        &p,
        "https://bucket.example.com@evil.test/a.tif"
    ));
    assert!(!matches_any_prefix(&p, "s3://imagery/private/a.tif"));
    assert!(!matches_any_prefix(&p, "/etc/passwd"));
    assert!(!matches_any_prefix(
        &p,
        "http://169.254.169.254/latest/meta-data/"
    ));

    // Uppercase host or explicit default port (:443 / :80) in prefix matches canonicalized URLs
    // without relaxing path-boundary or lowercase-scheme checks.
    let p_norm = list(&[
        "https://Bucket.Example.com/",
        "https://port.example.com:443/public/",
        "http://plain.example.com:80/data",
    ]);
    assert!(matches_any_prefix(
        &p_norm,
        "https://Bucket.Example.com/a.tif"
    ));
    assert!(matches_any_prefix(
        &p_norm,
        "https://bucket.example.com/a.tif"
    ));
    assert!(matches_any_prefix(
        &p_norm,
        "https://port.example.com:443/public/a.tif"
    ));
    assert!(matches_any_prefix(
        &p_norm,
        "https://port.example.com/public/a.tif"
    ));
    assert!(matches_any_prefix(
        &p_norm,
        "http://plain.example.com:80/data/a.tif"
    ));
    assert!(!matches_any_prefix(
        &p_norm,
        "https://bucket.example.com.evil.test/a.tif"
    ));
    assert!(!matches_any_prefix(
        &p_norm,
        "http://plain.example.com/data2/a.tif"
    ));
    assert!(!matches_any_prefix(
        &p_norm,
        "HTTPS://bucket.example.com/a.tif"
    ));
}

#[test]
fn rejects_parent_directory_segments() {
    let p = list(&["/data/", "https://bucket.example.com/"]);
    assert!(matches_any_prefix(&p, "/data/dem.tif"));
    assert!(!matches_any_prefix(&p, "/data/../etc/passwd"));
    assert!(!matches_any_prefix(
        &p,
        "https://bucket.example.com/a/../../b.tif"
    ));
    assert!(!matches_any_prefix(
        &p,
        "https://bucket.example.com/a/%2e%2e/b.tif"
    ));
    assert!(!matches_any_prefix(
        &p,
        "https://bucket.example.com/a/..%2fb.tif"
    ));
    assert!(!matches_any_prefix(
        &p,
        "https://bucket.example.com/a/%252e%252e/b.tif"
    ));
    assert!(!matches_any_prefix(
        &p,
        "https://bucket.example.com/public/..?x=1"
    ));
    assert!(!matches_any_prefix(
        &p,
        "https://bucket.example.com/public/..#frag"
    ));
    assert!(matches_any_prefix(
        &p,
        "https://bucket.example.com/a..b.tif"
    ));
    // Presigned S3 URLs (`%2F` in X-Amz-Credential) and Azure SAS URLs (`%2F` in base64 sig)
    // must be allowed while `%2F` in the path remains rejected.
    assert!(matches_any_prefix(
        &p,
        "https://bucket.example.com/scene.tif?X-Amz-Credential=AKIA%2F20261124%2Fus-west-2%2Fs3%2Faws4_request"
    ));
    assert!(matches_any_prefix(
        &p,
        "https://bucket.example.com/scene.tif?sig=abc%2Fdef%2B123%3D"
    ));
    // Cloud object URIs treat `?`/`#` as literal key bytes, so `?/../..` must be rejected!
    let cloud_p = list(&[
        "gs://allowed/public/",
        "az://acct/public/",
        "s3://allowed/public/",
    ]);
    assert!(!matches_any_prefix(
        &cloud_p,
        "gs://allowed/public/?/../../../secret-bucket/key.tif"
    ));
    assert!(!matches_any_prefix(
        &cloud_p,
        "az://acct/public/?/../../../private/blob.tif"
    ));
    assert!(!matches_any_prefix(
        &cloud_p,
        "s3://allowed/public/#/../../secret/key.tif"
    ));
    assert!(matches_any_prefix(
        &cloud_p,
        "gs://allowed/public/scene.tif"
    ));

    // WHATWG URL parser strips ASCII `\t`/`\r`/`\n` before dot-segment resolution:
    // both raw control chars and percent-encoded `%09`/`%0a`/`%0d` must be rejected.
    let gcs_http = list(&["https://storage.googleapis.com/public-bucket/"]);
    assert!(!matches_any_prefix(
        &gcs_http,
        "https://storage.googleapis.com/public-bucket/.\t./private-bucket/secret.tif"
    ));
    assert!(!matches_any_prefix(
        &gcs_http,
        "https://storage.googleapis.com/public-bucket/.\r./private-bucket/secret.tif"
    ));
    assert!(!matches_any_prefix(
        &gcs_http,
        "https://storage.googleapis.com/public-bucket/.\n./private-bucket/secret.tif"
    ));
    assert!(!matches_any_prefix(
        &gcs_http,
        "https://storage.googleapis.com/public-bucket/.%09./private-bucket/secret.tif"
    ));
    assert!(!matches_any_prefix(
        &gcs_http,
        "https://storage.googleapis.com/public-bucket/%2%09e%2%09e/private-bucket/secret.tif"
    ));
    assert!(matches_any_prefix(
        &gcs_http,
        "https://storage.googleapis.com/public-bucket/scene.tif"
    ));

    // GDAL `/vsicurl/http(s)://...` prefix unwrapping and traversal protection.
    assert!(matches_any_prefix(
        &gcs_http,
        "/vsicurl/https://storage.googleapis.com/public-bucket/scene.tif"
    ));
    assert!(!matches_any_prefix(
        &gcs_http,
        "/vsicurl/https://storage.googleapis.com/public-bucket/../private/secret.tif"
    ));
    assert!(!matches_any_prefix(
        &list(&["/vsicurl/"]),
        "/vsicurl/file:///etc/passwd"
    ));
}

#[test]
fn normalizes_file_uri_and_rejects_remote_file_hosts() {
    let p = list(&["/allowed/dir"]);
    assert!(matches_any_prefix(&p, "/allowed/dir/a.tif"));
    assert!(matches_any_prefix(&p, "file:///allowed/dir/a.tif"));
    assert!(matches_any_prefix(&p, "file://localhost/allowed/dir/a.tif"));
    assert!(!matches_any_prefix(&p, "file:///allowed/dir2/a.tif"));
    assert!(!matches_any_prefix(&p, "file:///other/a.tif"));
    assert!(!matches_any_prefix(&p, "file:///allowed/dir/../etc/passwd"));
    assert!(!matches_any_prefix(
        &p,
        "file://localhost/allowed/dir/../etc/passwd"
    ));
    assert!(!matches_any_prefix(&p, "file://evil/allowed/dir/a.tif"));

    // Configured `file://` prefix also matches bare local paths and `file://localhost`.
    let p_file = list(&["file:///allowed/dir/"]);
    assert!(matches_any_prefix(&p_file, "/allowed/dir/a.tif"));
    assert!(matches_any_prefix(&p_file, "file:///allowed/dir/a.tif"));
    assert!(matches_any_prefix(
        &p_file,
        "file://localhost/allowed/dir/a.tif"
    ));
    assert!(!matches_any_prefix(&p_file, "/allowed/other/a.tif"));

    // `file://` URIs must never match remote HTTP or GDAL VSI prefixes (parser differential).
    let p_remote = list(&["https://allowed.example/", "/vsis3/bucket/"]);
    assert!(!matches_any_prefix(
        &p_remote,
        "file:///vsicurl/https://allowed.example/a.tif"
    ));
    assert!(!matches_any_prefix(
        &p_remote,
        "file://localhost/vsicurl/https://allowed.example/a.tif"
    ));
    assert!(!matches_any_prefix(&p_remote, "file:///vsis3/bucket/a.tif"));
}

#[cfg(unix)]
#[test]
fn opt_in_symlink_resolution_blocks_escape() {
    use std::os::unix::fs::symlink;

    let base = std::env::temp_dir().join(format!(
        "cogzilla-allowlist-symlink-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let allowed = base.join("allowed");
    let outside = base.join("outside");
    std::fs::create_dir_all(&allowed).unwrap();
    std::fs::create_dir_all(&outside).unwrap();

    let ok_file = allowed.join("ok.tif");
    let secret_file = outside.join("secret.tif");
    std::fs::write(&ok_file, b"ok").unwrap();
    std::fs::write(&secret_file, b"secret").unwrap();

    let escape_link = allowed.join("escape.tif");
    symlink(&secret_file, &escape_link).unwrap();

    let prefixes = vec![allowed.to_string_lossy().into_owned()];
    let ok_str = ok_file.to_string_lossy();
    let link_str = escape_link.to_string_lossy();
    let link_file_uri = format!("file://{link_str}");

    // Default (resolve_symlinks = false): lexical match allows both.
    assert!(matches_any_prefix_with_opts(&prefixes, &ok_str, false));
    assert!(matches_any_prefix_with_opts(&prefixes, &link_str, false));

    // Opt-in (resolve_symlinks = true): regular file allowed, escaping symlink refused.
    assert!(matches_any_prefix_with_opts(&prefixes, &ok_str, true));
    assert!(!matches_any_prefix_with_opts(&prefixes, &link_str, true));
    assert!(!matches_any_prefix_with_opts(
        &prefixes,
        &link_file_uri,
        true
    ));

    // Non-existent file under allowed prefix falls through to normal 404.
    let missing = allowed.join("missing.tif");
    assert!(matches_any_prefix_with_opts(
        &prefixes,
        &missing.to_string_lossy(),
        true
    ));

    // Symlinked parent dir pointing outside: both existing and missing leaves are refused (403),
    // preventing a 403-vs-404 existence oracle.
    let dir_link = allowed.join("dir_link");
    symlink(&outside, &dir_link).unwrap();
    assert!(!matches_any_prefix_with_opts(
        &prefixes,
        &dir_link.join("secret.tif").to_string_lossy(),
        true
    ));
    assert!(!matches_any_prefix_with_opts(
        &prefixes,
        &dir_link.join("does_not_exist.tif").to_string_lossy(),
        true
    ));

    // Dangling symlink pointing outside is refused (403).
    let dangling = allowed.join("dangling.tif");
    symlink(outside.join("nonexistent.tif"), &dangling).unwrap();
    assert!(!matches_any_prefix_with_opts(
        &prefixes,
        &dangling.to_string_lossy(),
        true
    ));

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn local_root_prefix_rejects_vsi_remote_ssrf_and_vsicurl_prefix_allows_redirect() {
    // Audit #66 #6: local `/` or `file:///` must never allow GDAL VSI remote URIs.
    for local_root in [vec!["/".to_string()], vec!["file:///".to_string()]] {
        assert!(matches_any_prefix(&local_root, "/data/ok.tif"));
        assert!(matches_any_prefix(&local_root, "file:///data/ok.tif"));
        assert!(!matches_any_prefix(
            &local_root,
            "/vsicurl/http://169.254.169.254/latest/meta-data/"
        ));
        assert!(!matches_any_prefix(
            &local_root,
            "/vsis3/private-bucket/secret.tif"
        ));
        assert!(!matches_any_prefix(
            &local_root,
            "/vsigs/private-bucket/secret.tif"
        ));
        assert!(!matches_any_prefix(
            &local_root,
            "/vsiaz/private-container/secret.tif"
        ));
    }

    // Audit #66 #9: `/vsicurl/https://...` prefix must allow same-prefix HTTP redirects.
    let vsicurl_prefixes = vec!["/vsicurl/https://allowed.example/public/".to_string()];
    assert!(matches_any_prefix(
        &vsicurl_prefixes,
        "/vsicurl/https://allowed.example/public/a.tif"
    ));
    assert!(matches_any_prefix(
        &vsicurl_prefixes,
        "https://allowed.example/public/v2/a.tif"
    ));
    assert!(!matches_any_prefix(
        &vsicurl_prefixes,
        "https://evil.example/public/a.tif"
    ));
}

#[test]
fn distinct_url_allowlist_instances_enforce_independent_policies_without_env() {
    let policy_a = UrlAllowlist::new(vec!["https://tenant-a.example/data/".to_string()], false);
    let policy_b = UrlAllowlist::new(vec!["s3://tenant-b-bucket/public/".to_string()], true);
    let open_policy = UrlAllowlist::allow_all();

    assert!(policy_a.is_enabled());
    assert!(policy_b.is_enabled());
    assert!(!open_policy.is_enabled());

    // Policy A allows tenant-a HTTPS and rejects tenant-b S3.
    assert!(
        policy_a
            .check_url("https://tenant-a.example/data/dem.tif")
            .is_ok()
    );
    assert!(matches!(
        policy_a.check_url("s3://tenant-b-bucket/public/dem.tif"),
        Err(IoError::Forbidden(_))
    ));

    // Policy B allows tenant-b S3 and rejects tenant-a HTTPS.
    assert!(
        policy_b
            .check_url("s3://tenant-b-bucket/public/dem.tif")
            .is_ok()
    );
    assert!(matches!(
        policy_b.check_url("https://tenant-a.example/data/dem.tif"),
        Err(IoError::Forbidden(_))
    ));

    // Open policy allows both.
    assert!(
        open_policy
            .check_url("https://tenant-a.example/data/dem.tif")
            .is_ok()
    );
    assert!(
        open_policy
            .check_url("s3://tenant-b-bucket/public/dem.tif")
            .is_ok()
    );

    // Two CogStore instances with independent UrlAllowlists enforce their own policies.
    let store_a = crate::CogStore::new(1024 * 1024).with_allowlist(policy_a);
    let store_b = crate::CogStore::new(1024 * 1024).with_allowlist(policy_b);

    assert!(
        store_a
            .open_source("https://tenant-a.example/data/dem.tif")
            .is_ok()
    );
    assert!(matches!(
        store_a.open_source("s3://tenant-b-bucket/public/dem.tif"),
        Err(IoError::Forbidden(_))
    ));
    assert!(matches!(
        store_b.open_source("https://tenant-a.example/data/dem.tif"),
        Err(IoError::Forbidden(_))
    ));
}

#[test]
fn strip_file_uri_and_remote_uri_classification() {
    assert_eq!(
        strip_file_uri_prefix("file:///data/a.tif"),
        Ok(Some("/data/a.tif"))
    );
    assert_eq!(
        strip_file_uri_prefix("file://localhost/data/a.tif"),
        Ok(Some("/data/a.tif"))
    );
    assert_eq!(strip_file_uri_prefix("file://localhost"), Ok(Some("/")));
    assert_eq!(
        strip_file_uri_prefix("file://otherhost/data/a.tif"),
        Err(NonLocalFileUriError)
    );
    assert_eq!(strip_file_uri_prefix("file://"), Err(NonLocalFileUriError));
    assert_eq!(
        NonLocalFileUriError.to_string(),
        "non-local file:// URI host is not allowed"
    );
    let boxed: Result<Option<&str>, Box<dyn std::error::Error>> =
        (|| Ok(strip_file_uri_prefix("file://otherhost/data/a.tif")?))();
    assert_eq!(
        boxed.unwrap_err().to_string(),
        "non-local file:// URI host is not allowed"
    );
    assert_eq!(strip_file_uri_prefix("/data/a.tif"), Ok(None));
    assert_eq!(strip_file_uri_prefix("https://example.com/a.tif"), Ok(None));

    for remote in [
        "http://example.com/a.tif",
        "https://example.com/a.tif",
        "  https://example.com/a.tif  ",
        "s3://bucket/a.tif",
        "gs://bucket/a.tif",
        "az://acct/cont/a.tif",
        "abfs://cont@acct/a.tif",
        "abfss://cont@acct/a.tif",
        "/vsicurl/http://example.com/a.tif",
        "/vsicurl/https://example.com/a.tif",
        "/vsis3/bucket/a.tif",
        "/vsigs/bucket/a.tif",
        "/vsiaz/cont/a.tif",
    ] {
        assert!(is_remote_uri(remote), "expected remote: {remote}");
        assert!(
            !is_local_or_non_remote_uri(remote),
            "expected not local: {remote}"
        );
    }

    for local in [
        "/etc/passwd",
        "relative/a.tif",
        "file:///etc/passwd",
        "/vsicurl/file:///etc/passwd",
        "ftp://example.com/a.tif",
        "",
    ] {
        assert!(!is_remote_uri(local), "expected not remote: {local}");
        assert!(
            is_local_or_non_remote_uri(local),
            "expected local/non-remote: {local}"
        );
    }
}

#[test]
fn check_child_uri_blocks_remote_to_local_even_when_allow_all() {
    let open = UrlAllowlist::allow_all();
    // Remote parent referencing local child is always forbidden regardless of allowlist.
    for child in [
        "/etc/passwd",
        "file:///etc/passwd",
        "relative.tif",
        "/vsicurl/file:///etc/passwd",
    ] {
        let err = open
            .check_child_uri_allowed("https://stac.example/item.json", child, "STAC item")
            .unwrap_err();
        assert!(
            matches!(err, IoError::Forbidden(_)),
            "expected Forbidden for {child}"
        );
        assert!(err.to_string().contains("STAC item"));
    }

    // Local parent -> local child allowed when allow_all, enforced when allowlist active.
    assert!(
        open.check_child_uri_allowed("/data/item.json", "/data/asset.tif", "STAC item")
            .is_ok()
    );
    let strict = UrlAllowlist::new(vec!["  /data/public/ ".into(), " ".into()], false)
        .with_resolve_symlinks(true);
    assert_eq!(strict.allowed_prefixes, vec!["/data/public/"]);
    assert!(strict.resolve_symlinks);
    assert!(
        strict
            .check_child_uri_allowed("/data/item.json", "/data/private/secret.tif", "STAC item")
            .is_err()
    );

    // Remote parent -> remote child enforces allowlist and redacts credentials in error.
    let remote_only = UrlAllowlist::new(vec!["https://allowed.example/".into()], false);
    assert!(
        remote_only
            .check_child_uri_allowed(
                "https://allowed.example/item.json",
                "https://allowed.example/cog.tif",
                "STAC item"
            )
            .is_ok()
    );
    let err = remote_only
        .check_child_uri_allowed(
            "https://allowed.example/item.json",
            "https://user:secret@evil.example/cog.tif?token=TOPSECRET",
            "STAC item",
        )
        .unwrap_err();
    let msg = err.to_string();
    assert!(!msg.contains("secret"), "error leaked password: {msg}");
    assert!(
        !msg.contains("TOPSECRET"),
        "error leaked query token: {msg}"
    );
}

#[test]
fn rejects_backslash_del_nul_and_triple_encoded_traversal() {
    let p = list(&["https://bucket.example.com/public/", "/data/public/"]);
    for bad in [
        "https://bucket.example.com/public/a\\..\\b.tif",
        "https://bucket.example.com/public/a%5cb.tif",
        "https://bucket.example.com/public/a%2fb.tif",
        "https://bucket.example.com/public/%25252e%25252e/secret.tif",
        "https://bucket.example.com/public/a\x7fb.tif",
        "https://bucket.example.com/public/a\0b.tif",
        "https://bucket.example.com/public/a%00b.tif",
        "/data/public/..\\secret.tif",
    ] {
        assert!(
            !matches_any_prefix(&p, bad),
            "expected rejection for {bad:?}"
        );
    }
    // Malformed HTTP URL that passes prefix check is still rejected by Url::parse.
    let malformed_p = list(&["http://127.0.0.1:99999/"]);
    assert!(!matches_any_prefix(
        &malformed_p,
        "http://127.0.0.1:99999/a.tif"
    ));
}
