use std::{env, process::Command};

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn main() {
    // An untracked file anywhere in the worktree can change the stamp, so refresh
    // it on every cogmark build without recursively watching the target directory.
    println!("cargo:rerun-if-changed=cogmark-provenance-always-rerun");
    let commit = git(&["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".into());
    let dirty = git(&["status", "--porcelain"]).is_some_and(|status| !status.is_empty());
    let suffix = if dirty { "-dirty" } else { "" };
    println!("cargo:rustc-env=BENCH_COMMIT={commit}{suffix}");
    println!(
        "cargo:rustc-env=BENCH_FLAGS=profile={} opt-level={} {}",
        env::var("PROFILE").unwrap(),
        env::var("OPT_LEVEL").unwrap(),
        env::var("CARGO_ENCODED_RUSTFLAGS")
            .unwrap_or_default()
            .replace('\x1f', " ")
    );
}
