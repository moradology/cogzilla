//! Canonical user CRS-string parsing and WKT EPSG extraction.

use crate::crs::{CrsModel, ProjError};

impl CrsModel {
    /// Parse a user CRS string (`EPSG:32610`, `EPSG:900913`, `CRS84`, `http://.../EPSG/0/32610`,
    /// `urn:ogc:def:crs:EPSG::32610`, common PROJ4 fragments, etc.) into `(CrsModel, epsg_code)`
    /// using the built-in 3,260+ EPSG table.
    pub fn from_user_str(raw: &str) -> Result<(Self, u16), ProjError> {
        let invalid = |reason: String| ProjError::InvalidCrsString {
            input: raw.to_string(),
            reason,
        };
        let raw_trimmed = raw.trim();
        let trimmed = raw_trimmed
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(raw_trimmed)
            .trim();
        let lower = trimmed.to_ascii_lowercase();
        if lower == "crs84"
            || lower == "crs:84"
            || lower.ends_with(":crs84")
            || lower.ends_with("/crs84")
        {
            return Ok((Self::Geographic, 4326));
        }
        if lower == "esri:102100" || lower == "esri:102113" {
            return Ok((Self::Epsg3857, 3857));
        }
        // Common PROJ4 strings (both `%2Bproj=...` and raw `+proj=...` where `+` was decoded as space)
        if lower.contains("proj=") || lower.contains("init=epsg:") {
            let tokens: Vec<&str> = lower
                .split_whitespace()
                .map(|t| t.trim_start_matches('+'))
                .collect();
            if let Some(digits) = tokens.iter().find_map(|tok| tok.strip_prefix("init=epsg:")) {
                if digits == "900913" {
                    return Ok((Self::Epsg3857, 3857));
                }
                if let Ok(code) = digits.parse::<u16>() {
                    let model = Self::from_epsg(code).map_err(|e| invalid(e.to_string()))?;
                    return Ok((model, code));
                }
            }
            let proj_name = tokens
                .iter()
                .find_map(|tok| tok.strip_prefix("proj="))
                .unwrap_or("");
            match proj_name {
                "longlat" | "latlong" => return Ok((Self::Geographic, 4326)),
                "merc" => return Ok((Self::Epsg3857, 3857)),
                "utm" => {
                    if let Some(zone) = tokens
                        .iter()
                        .find_map(|tok| tok.strip_prefix("zone="))
                        .and_then(|z| z.parse::<u16>().ok())
                        .filter(|&z| (1..=60).contains(&z))
                    {
                        let is_south = tokens.contains(&"south");
                        let code = if is_south { 32700 + zone } else { 32600 + zone };
                        let model = Self::from_epsg(code).map_err(|e| invalid(e.to_string()))?;
                        return Ok((model, code));
                    }
                }
                _ => {}
            }
        }
        let digits = if let Some(rest) = lower.strip_prefix("epsg:") {
            rest.trim()
        } else if let Some(pos) = lower.find("epsg:") {
            // e.g. urn:ogc:def:crs:epsg::32610 or urn:ogc:def:crs:epsg:6.3:32610
            lower[pos + 5..].rsplit(':').next().unwrap_or("").trim()
        } else if let Some(pos) = lower.find("/epsg/") {
            // e.g. http://www.opengis.net/def/crs/EPSG/0/32610
            lower[pos + 6..].rsplit('/').next().unwrap_or("").trim()
        } else {
            return Err(invalid(
                "expected EPSG:<code>, CRS84, or PROJ string".into(),
            ));
        };
        if digits == "900913" {
            return Ok((Self::Epsg3857, 3857));
        }
        if digits == "4979" {
            return Ok((Self::Geographic, 4979));
        }
        let Ok(code) = digits.parse::<u16>() else {
            return Err(invalid("expected EPSG:<code> or CRS84".into()));
        };
        let model = Self::from_epsg(code).map_err(|e| invalid(e.to_string()))?;
        Ok((model, code))
    }
}

/// Parse a user CRS string (`EPSG:32610`, `CRS84`, URN, OGC URL, PROJ4 fragment, etc.) into
/// `(CrsModel, epsg_code)`, returning a human-readable error message on failure.
pub fn parse_coord_crs_with_epsg(raw: &str) -> Result<(CrsModel, u16), String> {
    CrsModel::from_user_str(raw).map_err(|e| e.to_string())
}

/// Extract the top-level EPSG code from a WKT1 (`AUTHORITY["EPSG","<code>"]`) or WKT2
/// (`ID["EPSG",<code>]`) CRS string.
///
/// Tracks bracket nesting depth outside double-quoted strings so only top-level (depth 1)
/// `AUTHORITY` / `ID` clauses belonging to the outer CRS node are matched. Inner datum,
/// ellipsoid, prime-meridian, base-CRS, and unit authorities (such as `9001` for metre) are
/// ignored, even when they appear after the outer CRS authority or when the outer CRS has no
/// authority clause of its own.
pub fn extract_epsg_from_wkt(wkt: &str) -> Option<u16> {
    let bytes = wkt.as_bytes();
    let mut depth: usize = 0;
    let mut in_quotes = false;
    let mut last_top_level: Option<u16> = None;
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_quotes = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => {
                in_quotes = true;
                i += 1;
            }
            b'[' | b'(' => {
                depth += 1;
                i += 1;
            }
            b']' | b')' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            _ => {
                if depth == 1
                    && is_wkt_ident_boundary(bytes, i)
                    && let Some((code, next_i)) = try_parse_epsg_clause(wkt, i)
                {
                    if !is_inner_epsg_component(code) {
                        last_top_level = Some(code);
                    }
                    i = next_i;
                    continue;
                }
                i += 1;
            }
        }
    }

    last_top_level
}

fn is_wkt_ident_boundary(bytes: &[u8], pos: usize) -> bool {
    pos == 0 || {
        let prev = bytes[pos - 1];
        !prev.is_ascii_alphanumeric() && prev != b'_'
    }
}

fn is_inner_epsg_component(code: u16) -> bool {
    // Reject inner-only unit/ellipsoid/datum/prime-meridian codes if passed as a bare fragment
    // (6326=WGS84 datum, 7030=WGS84 ellip, 8901=Greenwich, 9001=metre, 9002=foot,
    // 9003=US survey foot, 9102=degree, 9122=degree).
    matches!(code, 6326 | 7030 | 8901 | 9001 | 9002 | 9003 | 9102 | 9122)
}

fn strip_ascii_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let n = prefix.len();
    if s.len() >= n && s.is_char_boundary(n) && s[..n].eq_ignore_ascii_case(prefix) {
        Some(&s[n..])
    } else {
        None
    }
}

/// Try to parse `AUTHORITY["EPSG", "<code>"]` or `ID["EPSG", <code>]` starting at `pos`.
/// Returns `(code, next_byte_index_after_keyword)` so the caller's main loop naturally tracks
/// bracket depth across the clause.
fn try_parse_epsg_clause(wkt: &str, pos: usize) -> Option<(u16, usize)> {
    let rest = &wkt[pos..];
    let after_kw = strip_ascii_prefix_ignore_case(rest, "AUTHORITY")
        .or_else(|| strip_ascii_prefix_ignore_case(rest, "ID"))?;
    let after_ws = after_kw.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let after_open = after_ws
        .strip_prefix('[')
        .or_else(|| after_ws.strip_prefix('('))?;
    let after_open_ws = after_open.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let after_quote1 = after_open_ws.strip_prefix('"')?;
    let after_epsg = strip_ascii_prefix_ignore_case(after_quote1, "EPSG")?;
    let after_quote2 = after_epsg.strip_prefix('"')?;
    let after_comma = after_quote2
        .trim_start_matches(|c: char| c.is_ascii_whitespace())
        .strip_prefix(',')?;
    let after_code_ws = after_comma.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let (digits_str, quoted) = match after_code_ws.strip_prefix('"') {
        Some(s) => (s, true),
        None => (after_code_ws, false),
    };
    let digits_len = digits_str
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .count();
    if digits_len == 0 {
        return None;
    }
    let code = digits_str[..digits_len].parse::<u16>().ok()?;
    let after_digits = &digits_str[digits_len..];
    let after_code = if quoted {
        after_digits.strip_prefix('"')?
    } else {
        after_digits
    };
    let after_code_tail = after_code.trim_start_matches(|c: char| c.is_ascii_whitespace());
    if !after_code_tail.starts_with([',', ']', ')']) {
        return None;
    }
    Some((code, pos + (rest.len() - after_kw.len())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_user_crs_strings() {
        assert_eq!(
            CrsModel::from_user_str("EPSG:3857").unwrap(),
            (CrsModel::Epsg3857, 3857)
        );
        assert_eq!(
            CrsModel::from_user_str("CRS:84").unwrap(),
            (CrsModel::Geographic, 4326)
        );
        assert_eq!(
            CrsModel::from_user_str("urn:ogc:def:crs:EPSG::32610")
                .unwrap()
                .1,
            32610
        );
        assert_eq!(
            CrsModel::from_user_str("http://www.opengis.net/def/crs/EPSG/0/32610")
                .unwrap()
                .1,
            32610
        );
        assert_eq!(
            CrsModel::from_user_str("+proj=utm +zone=10 +south")
                .unwrap()
                .1,
            32710
        );
        assert_eq!(
            CrsModel::from_user_str("EPSG:900913").unwrap(),
            (CrsModel::Epsg3857, 3857)
        );
        assert!(CrsModel::from_user_str("not-a-crs").is_err());
    }

    #[test]
    fn extracts_epsg_from_wkt1_and_wkt2() {
        let wkt1 = r#"PROJCS["WGS 84 / Pseudo-Mercator",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AUTHORITY["EPSG","3857"]]"#;
        assert_eq!(extract_epsg_from_wkt(wkt1), Some(3857));

        let wkt2 = r#"PROJCRS["WGS 84 / UTM zone 10N",BASEGEOGCRS["WGS 84",ID["EPSG",4326]],CS[Cartesian,2],AXIS["(E)",east,LENGTHUNIT["metre",1,ID["EPSG",9001]]],ID["EPSG",32610]]"#;
        assert_eq!(extract_epsg_from_wkt(wkt2), Some(32610));

        // Case-insensitive and whitespace-tolerant
        let lower = r#"projcs["WGS 84 / Pseudo-Mercator", authority[ "epsg" , "3857" ]]"#;
        assert_eq!(extract_epsg_from_wkt(lower), Some(3857));

        // Quoted brackets inside CRS name must not corrupt depth tracking
        let quoted_brackets = r#"PROJCS["Custom [Zone 10] (m)",AUTHORITY["EPSG","32610"]]"#;
        assert_eq!(extract_epsg_from_wkt(quoted_brackets), Some(32610));
    }

    #[test]
    fn wkt_ending_with_unit_9001_never_returns_9001() {
        // Regression for #874: when the last AUTHORITY["EPSG", ...] in the WKT is the
        // metre unit (9001) after a top-level CRS authority, return the CRS EPSG code
        // and NEVER 9001.
        let crs_then_unit = r#"PROJCS["WGS 84 / UTM zone 10N",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],AUTHORITY["EPSG","32610"],UNIT["metre",1,AUTHORITY["EPSG","9001"]]]"#;
        assert_eq!(extract_epsg_from_wkt(crs_then_unit), Some(32610));

        // WKT2 with top-level ID followed by LENGTHUNIT["metre",1,ID["EPSG",9001]]
        let wkt2_crs_then_unit = r#"PROJCRS["WGS 84 / UTM zone 10N",ID["EPSG",32610],CS[Cartesian,2],AXIS["(E)",east,LENGTHUNIT["metre",1,ID["EPSG",9001]]]]"#;
        assert_eq!(extract_epsg_from_wkt(wkt2_crs_then_unit), Some(32610));

        // Custom PROJCS with NO outer CRS authority where the last AUTHORITY is 9001 (metre):
        // must return None (never 9001, and never the inner GEOGCS 4326).
        let no_outer_with_geogcs = r#"PROJCS["Custom",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],UNIT["metre",1,AUTHORITY["EPSG","9001"]]]"#;
        assert_eq!(extract_epsg_from_wkt(no_outer_with_geogcs), None);

        let no_outer_unit_only = r#"PROJCS["Custom",UNIT["metre",1,AUTHORITY["EPSG","9001"]]]"#;
        assert_eq!(extract_epsg_from_wkt(no_outer_unit_only), None);

        // Bare unit or datum fragment must also be rejected
        let bare_unit = r#"UNIT["metre",1,AUTHORITY["EPSG","9001"]]"#;
        assert_eq!(extract_epsg_from_wkt(bare_unit), None);
        let bare_datum = r#"DATUM["WGS_1984",AUTHORITY["EPSG","6326"]]"#;
        assert_eq!(extract_epsg_from_wkt(bare_datum), None);
    }
}
