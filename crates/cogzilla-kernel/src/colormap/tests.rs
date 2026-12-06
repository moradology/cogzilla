use super::*;

#[test]
fn sparse_classes_are_exact_and_last_matching_interval_wins() {
    let palette = CustomColormap::from_json_str(r##"{"255":"#f00"}"##, true).unwrap();
    assert_eq!(palette.lookup(7.0, 0.0, 255.0 / 7.0), [255, 0, 0, 255]);
    let map = CustomColormap::from_json_str(r##"{"1":"#f00"}"##, false).unwrap();
    assert_eq!(map.lookup(0.75, 0.0, 1.0), [0; 4]);
    let intervals = CustomColormap::from_json_str(r##"[[[0,10],"#f00"],[[5,15],"#00f"]]"##, false).unwrap();
    assert_eq!(intervals.lookup(7.0, 0.0, 1.0), [0, 0, 255, 255]);
}

#[test]
fn a_band_with_no_colour_map_is_drawn_as_its_own_byte() {
    let lut = ColormapName::Grayscale.lut();
    for level in 0..=255u8 {
        assert_eq!(lut.rgb[usize::from(level)], [level; 3], "grey {level}");
        assert_eq!(lut.rgba_u32[usize::from(level)], u32::from_le_bytes([level, level, level, 255]), "grey {level}");
    }
    // The colour map TiTiler calls `gray` is another table, matplotlib's, and stays so.
    let named = ColormapName::from_str_opt("gray").expect("a colour map called gray");
    assert_ne!(named, ColormapName::Grayscale);
    assert_eq!(named.lut().rgb[33], [32; 3]);
}

#[test]
fn named_constants_and_aliases_resolve_to_single_catalog_table() {
    for (name, constant) in [
        ("viridis", ColormapName::Viridis),
        ("magma", ColormapName::Magma),
        ("plasma", ColormapName::Plasma),
        ("inferno", ColormapName::Inferno),
        ("turbo", ColormapName::Turbo),
        ("terrain", ColormapName::Terrain),
        ("coolwarm", ColormapName::Coolwarm),
        ("rdylgn", ColormapName::Ndvi),
        ("ndvi", ColormapName::Ndvi),
    ] {
        let parsed = ColormapName::from_str_opt(name).expect(name);
        assert_eq!(parsed, constant, "{name} should resolve to identical Catalog variant");
        assert_eq!(parsed.lut().rgb, constant.lut().rgb, "{name} LUT bytes");
    }
    // gray, grey, and grayscale are all aliases for matplotlib's `gray` in the catalog.
    let gray = ColormapName::from_str_opt("gray").unwrap();
    assert_eq!(ColormapName::from_str_opt("grey").unwrap(), gray);
    assert_eq!(ColormapName::from_str_opt("grayscale").unwrap(), gray);
    assert_eq!(ColormapName::from_str_opt("GRAYSCALE").unwrap(), gray);
}

#[test]
fn custom_colormap_discrete_direct_and_extra_keys_work_without_rescaling() {
    let json = r##"{"-1":[1,2,3,255],"10":[0,100,0,255],"80":[0,100,200,255],"300":"#ff880080"}"##;
    // Without explicit `?rescale=`, Uint16 rescale (0, 65535) must NOT crush classes into idx 0.
    let cmap = CustomColormap::from_json_str(json, false).unwrap();
    assert!(cmap.uses_direct_lookup());
    let inv_u16 = 255.0 / 65535.0;
    assert_eq!(cmap.lookup(-1.0, 0.0, inv_u16), [1, 2, 3, 255]);
    assert_eq!(cmap.lookup(10.0, 0.0, inv_u16), [0, 100, 0, 255]);
    assert_eq!(cmap.lookup(80.0, 0.0, inv_u16), [0, 100, 200, 255]);
    assert_eq!(cmap.lookup(300.0, 0.0, inv_u16), [255, 136, 0, 128]);
    assert_eq!(cmap.lookup(99.0, 0.0, inv_u16), [0, 0, 0, 0]);

    // With explicit `?rescale=0,1000`, lookup rescales into 0..=255.
    let rescaled = CustomColormap::from_json_str(r#"{"0":[10,20,30,255],"255":[200,210,220,255]}"#, true).unwrap();
    assert!(!rescaled.uses_direct_lookup());
    assert_eq!(rescaled.lookup(0.0, 0.0, 255.0 / 1000.0), [10, 20, 30, 255]);
    assert_eq!(rescaled.lookup(1000.0, 0.0, 255.0 / 1000.0), [200, 210, 220, 255]);
}

#[test]
fn custom_colormap_intervals_match_half_open_bounds() {
    let json = r##"[[[0,100],[0,0,255,255]],[[100,500],"#00ff00"]]"##;
    let cmap = CustomColormap::from_json_str(json, false).unwrap();
    assert!(cmap.uses_direct_lookup());
    assert_eq!(cmap.lookup(-0.1, 0.0, 1.0), [0, 0, 0, 0]);
    assert_eq!(cmap.lookup(0.0, 0.0, 1.0), [0, 0, 255, 255]);
    assert_eq!(cmap.lookup(99.9, 0.0, 1.0), [0, 0, 255, 255]);
    assert_eq!(cmap.lookup(100.0, 0.0, 1.0), [0, 255, 0, 255]);
    assert_eq!(cmap.lookup(499.9, 0.0, 1.0), [0, 255, 0, 255]);
    assert_eq!(cmap.lookup(500.0, 0.0, 1.0), [0, 0, 0, 0]);

    // With explicit `?rescale=0,1000`, interval bounds apply to the rescaled 0..=255 value.
    let json_rescaled = r#"[[[0,128],[0,0,255,255]],[[128,256],[255,0,0,255]]]"#;
    let rcmap = CustomColormap::from_json_str(json_rescaled, true).unwrap();
    assert!(!rcmap.uses_direct_lookup());
    let inv = 255.0 / 1000.0;
    assert_eq!(rcmap.lookup(200.0, 0.0, inv), [0, 0, 255, 255]); // 51 -> [0, 128)
    assert_eq!(rcmap.lookup(800.0, 0.0, inv), [255, 0, 0, 255]); // 204 -> [128, 256)
}

#[test]
fn custom_colormap_linear_interpolates_stops() {
    let json = r##"{"0":"#0000ff","255":"#ff0000"}"##;
    let cmap = CustomColormap::from_json_str_with_type(json, false, true).unwrap();
    assert_eq!(cmap.lookup(0.0, 0.0, 1.0), [0, 0, 255, 255]);
    assert_eq!(cmap.lookup(255.0, 0.0, 1.0), [255, 0, 0, 255]);
    let mid = cmap.lookup(127.5, 0.0, 1.0);
    assert!((mid[0] as i32 - 128).abs() <= 1);
    assert_eq!(mid[1], 0);
    assert!((mid[2] as i32 - 128).abs() <= 1);
    assert_eq!(mid[3], 255);
}

#[test]
fn custom_colormap_empty_is_none_in_parse_opt_and_malformed_is_rejected() {
    // Empty discrete, linear, and interval colormaps return Ok(None) via parse_opt (TiTiler parity).
    assert!(CustomColormap::parse_opt("{}", false, false).unwrap().is_none());
    assert!(CustomColormap::parse_opt("{ }", false, true).unwrap().is_none());
    assert!(CustomColormap::parse_opt("[]", false, false).unwrap().is_none());

    // Non-optional from_json_str* still rejects empty inputs.
    let err = CustomColormap::from_json_str("{}", false).unwrap_err();
    assert!(err.contains("at least one"), "unexpected error: {err}");
    let err = CustomColormap::from_json_str_with_type("{}", false, true).unwrap_err();
    assert!(err.contains("at least one"), "unexpected error: {err}");
    let err = CustomColormap::from_json_str("[]", false).unwrap_err();
    assert!(err.contains("at least one"), "unexpected error: {err}");

    // Invalid keys, colors, channels, hex signs, and top-level types must error in both modes.
    for bad in [
        r#"{"a":"zz"}"#,
        r##"{"0":"#0000ff","a":"#ff0000"}"##,
        r#"{"0":"zz"}"#,
        r#"{"0":null}"#,
        r##"{"0":"#ff0000zz"}"##,
        r##"{"0":"#+f+f+f"}"##,
        r##"{"0":"#+f+f+f+f"}"##,
        r##"{"0":"#12345"}"##,
        r#"{"0":["a","b","c"]}"#,
        r#"{"0":[1,2]}"#,
        r#"{"0":[1,2,3,4,5]}"#,
        r#"{"0":[-1,0,0]}"#,
        r#"{"0":[-1.0,0,0]}"#,
        r#"{"0":[256,0,0]}"#,
        r#"{"0":[256.0,0,0]}"#,
        r#"{"0":[127.5,0,0]}"#,
        "42",
        "null",
        r#""viridis""#,
    ] {
        assert!(
            CustomColormap::parse_opt(bad, false, false).is_err(),
            "discrete should reject {bad}"
        );
        assert!(
            CustomColormap::parse_opt(bad, false, true).is_err(),
            "linear should reject {bad}"
        );
    }

    // Linear mode also rejects non-finite stop keys.
    for bad in [r##"{"NaN":"#ff0000"}"##, r##"{"inf":"#ff0000"}"##] {
        assert!(
            CustomColormap::parse_opt(bad, false, true).is_err(),
            "linear should reject {bad}"
        );
    }

    // Valid 3/4-channel RGB(A) arrays (including integral floats) and 3/4/6/8-digit hex parse cleanly.
    let discrete = CustomColormap::parse_opt(
        r##"{"1":[10,20,30],"2":"#112233","3":"#11223344","4":"#f0a","5":"#f0a8","6":"0f8","7":[255.0,0.0,128.0],"8":[10.0,20,30.0,255.0]}"##,
        false,
        false,
    )
    .unwrap()
    .unwrap();
    assert_eq!(discrete.lookup(1.0, 0.0, 1.0), [10, 20, 30, 255]);
    assert_eq!(discrete.lookup(2.0, 0.0, 1.0), [0x11, 0x22, 0x33, 255]);
    assert_eq!(discrete.lookup(3.0, 0.0, 1.0), [0x11, 0x22, 0x33, 0x44]);
    assert_eq!(discrete.lookup(4.0, 0.0, 1.0), [0xff, 0x00, 0xaa, 255]);
    assert_eq!(discrete.lookup(5.0, 0.0, 1.0), [0xff, 0x00, 0xaa, 0x88]);
    assert_eq!(discrete.lookup(6.0, 0.0, 1.0), [0x00, 0xff, 0x88, 255]);
    assert_eq!(discrete.lookup(7.0, 0.0, 1.0), [255, 0, 128, 255]);
    assert_eq!(discrete.lookup(8.0, 0.0, 1.0), [10, 20, 30, 255]);

    // Interval colormaps support 3/4/6/8-digit hex and float64 sentinel bounds that overflow f32 to ±inf.
    let interval = CustomColormap::parse_opt(
        r##"[[[-1e308,0],"#00f"],[[0,10],[10.0,20.0,30.0]],[[10,1.7976931348623157e308],"#f008"]]"##,
        false,
        false,
    )
    .unwrap()
    .unwrap();
    assert_eq!(interval.lookup(f32::MIN, 0.0, 1.0), [0, 0, 255, 255]);
    assert_eq!(interval.lookup(-1e30, 0.0, 1.0), [0, 0, 255, 255]);
    assert_eq!(interval.lookup(5.0, 0.0, 1.0), [10, 20, 30, 255]);
    assert_eq!(interval.lookup(1e30, 0.0, 1.0), [255, 0, 0, 0x88]);
    assert_eq!(interval.lookup(f32::MAX, 0.0, 1.0), [255, 0, 0, 0x88]);
}
