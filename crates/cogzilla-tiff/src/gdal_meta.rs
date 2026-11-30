//! Zero-dependency extractors for TIFF tag 42112 (`GDAL_METADATA`) XML payloads.
//!
//! Handles band scale/offset/description/metadata items in the default domain as well as
//! `domain="RPC"` rational polynomial coefficient items and `RPC_PIXEL_IS_AREA`.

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
        let dom = attrs
            .find("domain=\"")
            .and_then(|dp| attrs[dp + 8..].split('"').next())
            .or_else(|| {
                attrs
                    .find("domain='")
                    .and_then(|dp| attrs[dp + 8..].split('\'').next())
            })
            .unwrap_or("");
        let Some(name) = attrs
            .find("name=\"")
            .and_then(|np| attrs[np + 6..].split('"').next())
            .or_else(|| {
                attrs
                    .find("name='")
                    .and_then(|np| attrs[np + 6..].split('\'').next())
            })
            .filter(|s| !s.is_empty())
        else {
            continue;
        };

        if val_str.len() > MAX_RPC_VALUE_BYTES {
            continue;
        }
        if name.eq_ignore_ascii_case("RPC_PIXEL_IS_AREA")
            && (dom.is_empty() || dom.eq_ignore_ascii_case("RPC"))
        {
            pixel_is_area = crate::rpc::parse_bool_flag(val_str);
        }
        if dom.eq_ignore_ascii_case("RPC") && items.len() < MAX_RPC_ITEMS {
            items.push((name.to_string(), val_str.to_string()));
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
        if let Some(dp) = attrs.find("domain=\"") {
            let dval = &attrs[dp + 8..];
            if let Some(dom) = dval.split('"').next()
                && !dom.is_empty()
            {
                continue;
            }
        }

        let Some(name) = attrs
            .find("name=\"")
            .and_then(|np| attrs[np + 6..].split('"').next())
            .filter(|s| !s.is_empty())
        else {
            continue;
        };

        let sample_idx = attrs.find("sample=\"").and_then(|sp| {
            let s = &attrs[sp + 8..];
            s.split('"').next()?.parse::<usize>().ok()
        });

        let is_scale = name.eq_ignore_ascii_case("SCALE");
        let is_offset = name.eq_ignore_ascii_case("OFFSET");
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

        if name.len() > MAX_META_VALUE_BYTES
            || val_str.len() > MAX_META_VALUE_BYTES
            || stored_items >= MAX_META_ITEMS
        {
            continue;
        }
        if name.eq_ignore_ascii_case("DESCRIPTION") {
            match sample_idx {
                Some(idx) if idx < band_descriptions.len() => {
                    band_descriptions[idx] = val_str.to_string();
                }
                None => {
                    const MAX_BROADCAST_DESC_BYTES: usize = 256 * 1024;
                    let mut budget = MAX_BROADCAST_DESC_BYTES;
                    for d in band_descriptions.iter_mut() {
                        if d.is_empty() && budget >= val_str.len() {
                            *d = val_str.to_string();
                            budget -= val_str.len();
                        }
                    }
                }
                _ => {}
            }
            stored_items += 1;
        } else if let Some(idx) = sample_idx
            && idx < band_metadata.len()
        {
            band_metadata[idx].push((name.to_string(), val_str.to_string()));
            stored_items += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_gdal_scale_offset(xml: &str, scales: &mut [f64], offsets: &mut [f64]) {
        let mut meta = vec![Vec::new(); scales.len()];
        let mut desc = vec![String::new(); scales.len()];
        parse_gdal_metadata(xml, scales, offsets, &mut meta, &mut desc);
    }

    #[test]
    fn gdal_metadata_handles_self_closing_items_and_non_default_domains() {
        let xml = r#"<GDALMetadata>
            <Item name="DESCRIPTION" sample="0"/>
            <Item name="SCALE" sample="0">0.0001</Item>
            <Item name="OFFSET" sample="0">-0.2</Item>
            <Item name="SCALE" sample="0" domain="xml:ESRI">999.0</Item>
            <Item name="SCALE" sample="1">0.0</Item>
        </GDALMetadata>"#;
        let mut scales = [1.0f64; 2];
        let mut offsets = [0.0f64; 2];
        parse_gdal_scale_offset(xml, &mut scales, &mut offsets);
        assert!((scales[0] - 0.0001).abs() < 1e-7);
        assert!((offsets[0] + 0.2).abs() < 1e-6);
        // Zero scale on band 1 must be ignored (keep default 1.0)
        assert_eq!(scales[1], 1.0);
    }

    #[test]
    fn oversized_gdal_metadata_name_is_skipped() {
        let huge_name = "K".repeat(8192);
        let xml = format!(
            r#"<GDALMetadata><Item name="{huge_name}" sample="0">x</Item><Item name="ok" sample="0">y</Item></GDALMetadata>"#
        );
        let mut scales = [1.0f64];
        let mut offsets = [0.0f64];
        let mut meta = vec![Vec::new(); 1];
        let mut desc = vec![String::new(); 1];
        parse_gdal_metadata(&xml, &mut scales, &mut offsets, &mut meta, &mut desc);
        assert_eq!(meta[0], vec![("ok".to_string(), "y".to_string())]);
    }
}
