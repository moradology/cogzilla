#![no_main]
//! Parsers that take strings from requests or store attributes: `sel=`, CF time units and
//! calendars, dtype strings, Kerchunk target URIs, Icechunk refs and WKT CRS.
//!
//! Input: one selector byte, then UTF-8 text.
use cogzilla_zarr::*;
use libfuzzer_sys::fuzz_target;
fuzz_target!(|data: &[u8]| {
    if data.is_empty() { return; }
    let Ok(s) = std::str::from_utf8(&data[1..]) else { return; };
    match data[0] % 8 {
        0 => {
            let params: Vec<String> = s.split('\n').map(str::to_string).collect();
            let _ = sel::parse_sel_params(&params);
        }
        1 => {
            // CF time units: "units\ncalendar\niso\nvalue"
            let mut it = s.split('\n');
            let units = it.next().unwrap_or("");
            let cal = it.next();
            let iso = it.next().unwrap_or("2020-01-01");
            let val: f64 = it.next().and_then(|v| v.parse().ok()).unwrap_or(1.0);
            let mut attrs = serde_json::Map::new();
            attrs.insert("units".into(), units.into());
            if let Some(c) = cal { attrs.insert("calendar".into(), c.into()); }
            let za = br#"{"zarr_format":2,"shape":[4],"chunks":[4],"dtype":"<f8","compressor":null,"fill_value":null,"order":"C","filters":null}"#;
            let zattrs = serde_json::to_vec(&serde_json::Value::Object(attrs)).unwrap();
            if let Ok(meta) = ArrayMeta::from_v2(za, Some(&zattrs)) {
                if let Ok(Some(tu)) = sel::CfTimeUnits::from_meta(&meta) {
                    let _ = tu.encode_iso(iso);
                    let _ = tu.decode_to_iso(val);
                    let _ = tu.decode_to_iso(-val * 1e9);
                    let _ = tu.decode_to_iso(val * 1e300);
                }
            }
            let _ = sel::CfCalendar::parse(Some(units));
        }
        2 => { let _ = temporal::parse_temporal_op(s); }
        3 => { let _ = parse_v2_dtype(s); let _ = parse_v3_dtype(s); let _ = parse_codec_dtype(s); }
        4 => { let _ = kerchunk::resolve_target_uri("https://h/a/refs.json", s); let _ = kerchunk::resolve_target_uri(s, "x/y"); let _ = is_kerchunk_json_path(s); }
        5 => { let _ = IcechunkRef::from_parts(Some(s), None, None); let _ = IcechunkRef::from_parts(None, Some(s), None); let _ = IcechunkRef::from_parts(None, None, Some(s)); }
        6 => { let _ = cogzilla_zarr::crs::extract_epsg_from_wkt(s); }
        _ => {
            // sel resolution against a small numeric / time coordinate
            let params: Vec<String> = s.split('\n').map(str::to_string).collect();
            if let Ok(specs) = sel::parse_sel_params(&params) { let _ = specs.len(); }
        }
    }
});
