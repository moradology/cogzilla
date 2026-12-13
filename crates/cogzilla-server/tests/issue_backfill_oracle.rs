//! Ignored differential oracle cases surfacing #2826 (`cogzilla-server`).

use std::process::Command;

#[test]
#[ignore = "tracks #2826: --print-config omits active HTTP ServerLimits env vars"]
fn print_config_includes_server_limits_2826() {
    let output = Command::new(env!("CARGO_BIN_EXE_cogzilla-server"))
        .arg("--print-config")
        .output()
        .expect("cogzilla-server --print-config must execute");
    assert!(
        output.status.success(),
        "--print-config exited with {}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("COGZILLA_MAX_CONNECTIONS")
            && stdout.contains("COGZILLA_RESPONSE_WRITE_TIMEOUT_SECS"),
        "--print-config output must report active ServerLimits (COGZILLA_MAX_CONNECTIONS, COGZILLA_RESPONSE_WRITE_TIMEOUT_SECS)"
    );
}
