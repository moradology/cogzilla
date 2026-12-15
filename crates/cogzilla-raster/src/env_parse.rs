//! Shared boolean environment-variable parsing.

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

/// Return `Ok(None)` for an unset variable, or its value according to [`parse_bool_str`].
/// Empty, unrecognized and non-Unicode values are errors.
pub fn env_bool_checked(key: &str) -> Result<Option<bool>, crate::ParseEnumError> {
    std::env::var_os(key)
        .map(|value| {
            value
                .to_str()
                .and_then(parse_bool_str)
                .ok_or_else(|| crate::ParseEnumError(format!("expected a boolean value for {key}")))
        })
        .transpose()
}

/// Convenience check for a truthy variable. Missing and malformed values both
/// return `false`. Use [`env_bool_checked`] when configuration errors matter.
pub fn env_truthy(key: &str) -> bool {
    matches!(env_bool_checked(key), Ok(Some(true)))
}
