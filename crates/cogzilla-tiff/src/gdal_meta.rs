//! Zero-dependency extractors for TIFF tag 42112 (`GDAL_METADATA`) XML payloads.
//!
//! Handles band scale/offset/description/metadata items in the default domain as well as
//! `domain="RPC"` rational polynomial coefficient items and `RPC_PIXEL_IS_AREA`.

use std::borrow::Cow;

/// Decode a single XML entity reference (the substring between `&` and `;`).
fn decode_xml_entity(entity: &str) -> Option<char> {
    match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        _ => {
            let num = entity.strip_prefix('#')?;
            let code = if let Some(hex) = num.strip_prefix(['x', 'X']) {
                if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return None;
                }
                u32::from_str_radix(hex, 16).ok()?
            } else {
                if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                num.parse::<u32>().ok()?
            };
            // Reject NUL (`&#0;`), which is invalid in XML 1.0; `char::from_u32` also rejects surrogates.
            if code == 0 {
                return None;
            }
            char::from_u32(code)
        }
    }
}

/// Unescape XML 1.0 predefined and numeric character entities once.
///
/// Unknown, malformed, or incomplete entity references are passed through verbatim.
fn unescape_xml_once(input: &str) -> Cow<'_, str> {
    const MAX_ENTITY_BODY_BYTES: usize = 16;
    if !input.contains('&') {
        return Cow::Borrowed(input);
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after_amp = &rest[amp + 1..];
        let search_len = after_amp.len().min(MAX_ENTITY_BODY_BYTES + 1);
        let decoded = after_amp.as_bytes()[..search_len]
            .iter()
            .position(|&b| b == b';')
            .and_then(|semi| {
                // `semi` is at an ASCII `;` byte, so `&after_amp[..semi]` is always valid UTF-8.
                decode_xml_entity(&after_amp[..semi]).map(|ch| (ch, semi))
            });
        if let Some((ch, semi)) = decoded {
            out.push(ch);
            rest = &after_amp[semi + 1..];
        } else {
            out.push('&');
            rest = after_amp;
        }
    }
    out.push_str(rest);
    Cow::Owned(out)
}

/// Unescape a `GDAL_METADATA` `<Item>` element value the way GDAL reads it.
///
/// GDAL's GeoTIFF writer escapes item text with `CPLEscapeString(..., CPLES_XML)` before
/// `CPLSerializeXMLTree` serializes the XML document, producing double-escaped entities
/// (e.g. `&` -> `&amp;amp;`, `<` -> `&amp;lt;`). On read, `CPLParseXMLString` unescapes
/// once and `GTiffDataset::ReadMetadata` calls `CPLUnescapeString` a second time.
/// Applying `unescape_xml_once` twice matches GDAL's exact behavior for both GDAL-written
/// double-escaped values and single-escaped values while passing malformed `&` through safely.
fn unescape_gdal_item_value(input: &str) -> Cow<'_, str> {
    let first = unescape_xml_once(input);
    if !first.contains('&') {
        return first;
    }
    Cow::Owned(unescape_xml_once(&first).into_owned())
}

/// Extract a quoted attribute value (`key="..."` or `key='...'`) from raw tag attributes.
fn extract_attr<'a>(attrs: &'a str, key: &str) -> Option<&'a str> {
    let bytes = attrs.as_bytes();
    let mut offset = 0;
    while let Some(pos) = attrs[offset..].find(key) {
        let start = offset + pos;
        let boundary_ok = start == 0 || bytes[start - 1].is_ascii_whitespace();
        let after_key = start + key.len();
        if boundary_ok && after_key + 1 < attrs.len() && bytes[after_key] == b'=' {
            let quote = bytes[after_key + 1];
            if quote == b'"' || quote == b'\'' {
                let val_start = after_key + 2;
                let rest = &attrs[val_start..];
                return rest.find(quote as char).map(|end| &rest[..end]);
            }
        }
        offset = after_key;
    }
    None
}

/// Advance `rest` to the next non-self-closing `<Item ...>...</Item>` element,
/// returning `(raw_attrs, trimmed_value)`.
fn next_item<'a>(rest: &mut &'a str) -> Option<(&'a str, &'a str)> {
    while let Some(pos) = rest.find("<Item ") {
        *rest = &rest[pos + 6..];
        let tag_end = rest.find('>')?;
        let attrs = &rest[..tag_end];
        *rest = &rest[tag_end + 1..];
        // Self-closing `<Item .../>` has no body; do not swallow up to a later `</Item>`!
        if attrs.trim_end().ends_with('/') {
            continue;
        }
        let val_end = rest.find("</Item>")?;
        let val_str = rest[..val_end].trim();
        *rest = &rest[val_end + 7..];
        return Some((attrs, val_str));
    }
    None
}

/// Extract `<Item name="..." domain="RPC">...</Item>` entries and any `RPC_PIXEL_IS_AREA` flag
/// from TIFF tag 42112 (`GDAL_METADATA`).
pub(crate) fn extract_gdal_rpc_items(xml: &str) -> (Vec<(String, String)>, bool) {
    const MAX_RPC_ITEMS: usize = 64;
    const MAX_RPC_VALUE_BYTES: usize = 4096;
    let mut items = Vec::new();
    let mut pixel_is_area = false;
    let mut rest = xml;
    while let Some((attrs, val_str)) = next_item(&mut rest) {
        let dom = extract_attr(attrs, "domain")
            .map(unescape_xml_once)
            .unwrap_or(Cow::Borrowed(""));
        let Some(raw_name) = extract_attr(attrs, "name").filter(|s| !s.is_empty()) else {
            continue;
        };
        if raw_name.len() > MAX_RPC_VALUE_BYTES || val_str.len() > MAX_RPC_VALUE_BYTES {
            continue;
        }
        let name = unescape_xml_once(raw_name);
        let val = unescape_gdal_item_value(val_str);
        if name.eq_ignore_ascii_case("RPC_PIXEL_IS_AREA")
            && (dom.is_empty() || dom.eq_ignore_ascii_case("RPC"))
        {
            pixel_is_area = crate::rpc::parse_bool_flag(&val);
        }
        if dom.eq_ignore_ascii_case("RPC") && items.len() < MAX_RPC_ITEMS {
            items.push((name.into_owned(), val.into_owned()));
        }
    }
    (items, pixel_is_area)
}

/// Lightweight zero-dep extractor for `<Item name="..." sample="0">...</Item>`
/// inside TIFF tag 42112 (`GDAL_METADATA`).
pub(crate) fn parse_gdal_metadata(
    xml: &str,
    scales: &mut [f64],
    offsets: &mut [f64],
    band_metadata: &mut [Vec<(String, String)>],
    band_descriptions: &mut [String],
) {
    const MAX_META_ITEMS: usize = 256;
    const MAX_META_VALUE_BYTES: usize = 4096;
    let mut stored_items = 0usize;
    let mut rest = xml;
    while let Some((attrs, val_str)) = next_item(&mut rest) {
        // Ignore items belonging to a non-default GDAL metadata domain (e.g. domain="xml:ESRI").
        if let Some(dom) = extract_attr(attrs, "domain")
            && !dom.is_empty()
        {
            continue;
        }

        let Some(raw_name) = extract_attr(attrs, "name").filter(|s| !s.is_empty()) else {
            continue;
        };

        let sample_idx = extract_attr(attrs, "sample").and_then(|s| s.parse::<usize>().ok());

        let is_scale = raw_name.eq_ignore_ascii_case("SCALE");
        let is_offset = raw_name.eq_ignore_ascii_case("OFFSET");
        if is_scale || is_offset {
            if let Ok(v) = val_str.parse::<f64>()
                && v.is_finite()
                && (!is_scale || v != 0.0)
            {
                match sample_idx {
                    Some(idx) if idx < scales.len() => {
                        if is_scale {
                            scales[idx] = v;
                        } else {
                            offsets[idx] = v;
                        }
                    }
                    None => {
                        if is_scale {
                            scales.fill(v);
                        } else {
                            offsets.fill(v);
                        }
                    }
                    _ => {}
                }
            }
            continue;
        }

        if raw_name.len() > MAX_META_VALUE_BYTES
            || val_str.len() > MAX_META_VALUE_BYTES
            || stored_items >= MAX_META_ITEMS
        {
            continue;
        }

        // GDAL unescapes XML attributes once (`CPLParseXMLString`) and element text twice
        // (`CPLParseXMLString` + `CPLUnescapeString(..., CPLES_XML)`).
        let name = unescape_xml_once(raw_name);
        let val = unescape_gdal_item_value(val_str);

        if name.eq_ignore_ascii_case("DESCRIPTION") {
            match sample_idx {
                Some(idx) if idx < band_descriptions.len() => {
                    band_descriptions[idx] = val.into_owned();
                }
                None => {
                    const MAX_BROADCAST_DESC_BYTES: usize = 256 * 1024;
                    let mut budget = MAX_BROADCAST_DESC_BYTES;
                    for d in band_descriptions.iter_mut() {
                        if d.is_empty() && budget >= val.len() {
                            *d = val.to_string();
                            budget -= val.len();
                        }
                    }
                }
                _ => {}
            }
            stored_items += 1;
        } else if let Some(idx) = sample_idx
            && idx < band_metadata.len()
        {
            band_metadata[idx].push((name.into_owned(), val.into_owned()));
            stored_items += 1;
        }
    }
}

#[cfg(test)]
mod tests;
