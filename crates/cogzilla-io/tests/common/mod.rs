use std::path::PathBuf;

/// Path of a generated fixture, or `None` when it is absent outside CI.
pub fn require_fixture(rel: &str) -> Option<PathBuf> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benches/fixtures")
        .join(rel);
    if path.exists() {
        return Some(path);
    }
    let is_ci = matches!(
        std::env::var("CI").ok().as_deref(),
        Some("true" | "1" | "TRUE")
    );
    let allow_missing = matches!(
        std::env::var("COGZILLA_ALLOW_MISSING_FIXTURES")
            .ok()
            .as_deref(),
        Some("true" | "1" | "TRUE")
    );
    if is_ci && !allow_missing {
        panic!(
            "CI is set, but required fixture {} is missing (generate with benches/generate_*_fixtures.py)",
            path.display()
        );
    }
    eprintln!("skipping: fixture {} not generated", path.display());
    None
}
