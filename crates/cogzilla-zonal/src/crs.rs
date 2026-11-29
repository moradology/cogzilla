//! Pure `cogzilla-proj` CRS string parser shared by GeoJSON/zonal geometry parsing and HTTP routes.

/// Parse a TiTiler CRS string (`EPSG:32610`, `EPSG:900913`, `CRS84`, `http://.../EPSG/0/32610`,
/// `urn:ogc:def:crs:EPSG::32610`, etc.) into `(CrsModel, epsg_code)` using our 3,260+ EPSG table.
pub fn parse_coord_crs_with_epsg(raw: &str) -> Result<(cogzilla_proj::CrsModel, u16), String> {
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
        return Ok((cogzilla_proj::CrsModel::Geographic, 4326));
    }
    if lower == "esri:102100" || lower == "esri:102113" {
        return Ok((cogzilla_proj::CrsModel::Epsg3857, 3857));
    }
    // Common PROJ4 strings (both `%2Bproj=...` and raw `+proj=...` where `+` was decoded as space)
    if lower.contains("proj=") || lower.contains("init=epsg:") {
        let tokens: Vec<&str> = lower
            .split_whitespace()
            .map(|t| t.trim_start_matches('+'))
            .collect();
        if let Some(digits) = tokens.iter().find_map(|tok| tok.strip_prefix("init=epsg:")) {
            if digits == "900913" {
                return Ok((cogzilla_proj::CrsModel::Epsg3857, 3857));
            }
            if let Ok(code) = digits.parse::<u16>() {
                let model = cogzilla_proj::CrsModel::from_epsg(code)
                    .map_err(|e| format!("unsupported CRS '{raw}': {e}"))?;
                return Ok((model, code));
            }
        }
        let proj_name = tokens
            .iter()
            .find_map(|tok| tok.strip_prefix("proj="))
            .unwrap_or("");
        match proj_name {
            "longlat" | "latlong" => return Ok((cogzilla_proj::CrsModel::Geographic, 4326)),
            "merc" => return Ok((cogzilla_proj::CrsModel::Epsg3857, 3857)),
            "utm" => {
                if let Some(zone) = tokens
                    .iter()
                    .find_map(|tok| tok.strip_prefix("zone="))
                    .and_then(|z| z.parse::<u16>().ok())
                    .filter(|&z| (1..=60).contains(&z))
                {
                    let is_south = tokens.contains(&"south");
                    let code = if is_south { 32700 + zone } else { 32600 + zone };
                    let model = cogzilla_proj::CrsModel::from_epsg(code)
                        .map_err(|e| format!("unsupported CRS '{raw}': {e}"))?;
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
        return Err(format!(
            "unsupported CRS '{raw}' (expected EPSG:<code>, CRS84, or PROJ string)"
        ));
    };
    if digits == "900913" {
        return Ok((cogzilla_proj::CrsModel::Epsg3857, 3857));
    }
    if digits == "4979" {
        return Ok((cogzilla_proj::CrsModel::Geographic, 4979));
    }
    let Ok(code) = digits.parse::<u16>() else {
        return Err(format!("unsupported CRS '{raw}' (expected EPSG:<code> or CRS84)"));
    };
    let model = cogzilla_proj::CrsModel::from_epsg(code)
        .map_err(|e| format!("unsupported CRS '{raw}': {e}"))?;
    Ok((model, code))
}
