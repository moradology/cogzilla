use std::{env, process::Command};

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn main() {
    for name in [
        "HEAD",
        &git(&["symbolic-ref", "-q", "HEAD"]).unwrap_or_default(),
        "packed-refs",
    ] {
        if !name.is_empty()
            && let Some(path) = git(&["rev-parse", "--git-path", name])
            && std::path::Path::new(&path).exists()
        {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!(
        "cargo:rustc-env=BENCH_COMMIT={}",
        git(&["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".into())
    );
    println!(
        "cargo:rustc-env=BENCH_FLAGS=profile={} opt-level={} {}",
        env::var("PROFILE").unwrap(),
        env::var("OPT_LEVEL").unwrap(),
        env::var("CARGO_ENCODED_RUSTFLAGS")
            .unwrap_or_default()
            .replace('\x1f', " ")
    );
}
