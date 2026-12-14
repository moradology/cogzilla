use super::*;

#[test]
fn reexports_expose_core_types_and_helpers() {
    let engine = TileEngine::new(4 * 1024 * 1024);
    assert_eq!(
        engine
            .stats
            .tiles_served
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );

    let overrides = CliOverrides::default();
    let (cfg, warnings) = Config::from_lookup(&|_| None);
    assert!(warnings.is_empty());
    let effective = cfg.with_cli_overrides(&overrides);
    assert_eq!(effective.cache_mb, config::DEFAULT_CACHE_MB);

    assert_eq!(tile_to_quadkey(1, 0, 0), "0");
    assert!(is_binary_content_type("image/png"));
    assert!(!is_binary_content_type("application/json"));

    // Verify both top-level and `http::` re-export paths resolve to the same helpers.
    let _fn_top: fn(std::sync::Arc<TileEngine>, std::net::SocketAddr) -> _ = serve;
    let _fn_http: fn(std::sync::Arc<TileEngine>, std::net::SocketAddr) -> _ = http::serve;
}
