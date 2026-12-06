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

#[test]
fn gdal_metadata_unescapes_gdal_double_escaped_values() {
    // Exact tag 42112 payload written by GDAL 3.12 / rasterio 1.5 for:
    //   dst.set_band_description(1, "Reflectance & Emissivity")
    //   dst.update_tags(1, note="T < 0", quote='a "b" \'c\' > d', num="A & B", lit_amp="&amp;", amp_lt="&lt;")
    //   dst.set_band_unit(1, "W/m² & K")
    let xml = r#"<GDALMetadata>
  <Item name="amp_lt" sample="0">&amp;amp;lt;</Item>
  <Item name="lit_amp" sample="0">&amp;amp;amp;</Item>
  <Item name="note" sample="0">T &amp;lt; 0</Item>
  <Item name="num" sample="0">A &amp;amp; B</Item>
  <Item name="quote" sample="0">a &amp;quot;b&amp;quot; 'c' &amp;gt; d</Item>
  <Item name="UNITTYPE" sample="0" role="unittype">W/m² &amp;amp; K</Item>
  <Item name="DESCRIPTION" sample="0" role="description">Reflectance &amp;amp; Emissivity</Item>
</GDALMetadata>"#;
    let mut scales = [1.0f64];
    let mut offsets = [0.0f64];
    let mut meta = vec![Vec::new(); 1];
    let mut desc = vec![String::new(); 1];
    parse_gdal_metadata(xml, &mut scales, &mut offsets, &mut meta, &mut desc);

    assert_eq!(desc[0], "Reflectance & Emissivity");
    assert_eq!(
        meta[0],
        vec![
            ("amp_lt".to_string(), "&lt;".to_string()),
            ("lit_amp".to_string(), "&amp;".to_string()),
            ("note".to_string(), "T < 0".to_string()),
            ("num".to_string(), "A & B".to_string()),
            ("quote".to_string(), "a \"b\" 'c' > d".to_string()),
            ("UNITTYPE".to_string(), "W/m² & K".to_string()),
        ]
    );
}

#[test]
fn gdal_metadata_unescapes_single_escaped_numeric_and_attribute_entities() {
    let xml = r#"<GDALMetadata>
  <Item name="k&amp;1" sample="0">T &lt; 0 &amp; x &gt; 1</Item>
  <Item name="k&amp;amp;2" sample="0">&apos;a&apos; &quot;b&quot;</Item>
  <Item name="num_single" sample="0">&#65; &#x3C; &#x00B2; &#X3e;</Item>
  <Item name="num_double" sample="0">&amp;#65; &amp;#x3C; &amp;#x00B2;</Item>
  <Item name="apos_double" sample="0">a &amp;apos;b&amp;apos;</Item>
</GDALMetadata>"#;
    let mut scales = [1.0f64];
    let mut offsets = [0.0f64];
    let mut meta = vec![Vec::new(); 1];
    let mut desc = vec![String::new(); 1];
    parse_gdal_metadata(xml, &mut scales, &mut offsets, &mut meta, &mut desc);

    assert_eq!(
        meta[0],
        vec![
            ("k&1".to_string(), "T < 0 & x > 1".to_string()),
            ("k&amp;2".to_string(), "'a' \"b\"".to_string()),
            ("num_single".to_string(), "A < ² >".to_string()),
            ("num_double".to_string(), "A < ²".to_string()),
            ("apos_double".to_string(), "a 'b'".to_string()),
        ]
    );
}

#[test]
fn gdal_metadata_malformed_entities_pass_through_safely() {
    let xml = r#"<GDALMetadata>
  <Item name="bad" sample="0">a & b &unknown; &#; &#x; &#999999999999; &#xD800; &#0; &amp</Item>
  <Item name="mixed" sample="0">a & b &lt; c &amp;amp; d &</Item>
</GDALMetadata>"#;
    let mut scales = [1.0f64];
    let mut offsets = [0.0f64];
    let mut meta = vec![Vec::new(); 1];
    let mut desc = vec![String::new(); 1];
    parse_gdal_metadata(xml, &mut scales, &mut offsets, &mut meta, &mut desc);

    assert_eq!(
        meta[0],
        vec![
            (
                "bad".to_string(),
                "a & b &unknown; &#; &#x; &#999999999999; &#xD800; &#0; &amp".to_string()
            ),
            ("mixed".to_string(), "a & b < c & d &".to_string()),
        ]
    );
}
