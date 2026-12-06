//! Shared environment-variable parsing helpers used across `cogzilla-io` and downstream crates.
//!
//! Unifies boolean parsing (`1`/`true`/`yes`/`on` vs `0`/`false`/`no`/`off`, case-insensitive,
//! trimmed) so every backend and configuration reader agrees on truthy and falsy spellings.

pub use cogzilla_raster::env_parse::{env_truthy, parse_bool_str};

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
