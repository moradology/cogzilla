//! Shared environment-variable parsing helpers used across `cogzilla-io` and downstream crates.
//!
//! Unifies boolean parsing (`1`/`true`/`yes`/`on` vs `0`/`false`/`no`/`off`, case-insensitive,
//! trimmed) so every backend and configuration reader agrees on truthy and falsy spellings.

/// Parse a boolean environment variable value.
///
/// Accepts `1`, `true`, `yes`, `on` as `Some(true)` and `0`, `false`, `no`, `off` as
/// `Some(false)` (case-insensitive, surrounding ASCII whitespace trimmed). Returns `None` for
/// empty or unrecognized strings.
pub fn parse_bool_str(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Read `key` from the process environment and return `true` iff it parses as a truthy boolean
/// (`1`, `true`, `yes`, `on`, case-insensitive, trimmed).
pub fn env_truthy(key: &str) -> bool {
    std::env::var(key)
        .ok()
        .and_then(|v| parse_bool_str(&v))
        .unwrap_or(false)
}

/// Read `key` from the process environment and return `true` iff it parses as a falsy boolean
/// (`0`, `false`, `no`, `off`, case-insensitive, trimmed).
pub fn env_falsy(key: &str) -> bool {
    std::env::var(key)
        .ok()
        .and_then(|v| parse_bool_str(&v))
        == Some(false)
}

#[cfg(test)]
mod tests;
