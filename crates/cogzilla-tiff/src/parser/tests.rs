use super::*;

#[test]
fn hostile_bigtiff_num_entries_overflow_is_rejected_cleanly() {
    // 32-byte BigTIFF header pointing to IFD at offset 16 with num_entries = 1 << 62
    // (formerly wrapped `num_entries * 20 == 0` in release and aborted in Vec::with_capacity).
    let mut buf = Vec::with_capacity(32);
    buf.extend_from_slice(b"II"); // little-endian
    buf.extend_from_slice(&43u16.to_le_bytes()); // BigTIFF
    buf.extend_from_slice(&8u16.to_le_bytes()); // offset byte size
    buf.extend_from_slice(&0u16.to_le_bytes()); // reserved
    buf.extend_from_slice(&16u64.to_le_bytes()); // first IFD offset
    buf.extend_from_slice(&(1u64 << 62).to_le_bytes()); // overflowing num_entries
    buf.extend_from_slice(&0u64.to_le_bytes()); // next IFD
    let err = parse_cog(&buf).unwrap_err();
    assert!(matches!(err, TiffError::Corrupt(_)), "got {err:?}");
}

#[test]
fn hostile_integer_array_type_and_amplification_are_rejected_before_alloc() {
    // Classic TIFF with a single IFD entry: TAG_TILE_OFFSETS (324) with ty=TYPE_BYTE (1)
    // and count=33_554_432 (formerly allocated 256 MiB before rejecting TYPE_BYTE).
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // 1 entry
    buf.extend_from_slice(&TAG_TILE_OFFSETS.to_le_bytes());
    buf.extend_from_slice(&TYPE_BYTE.to_le_bytes());
    buf.extend_from_slice(&33_554_432u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD
    let err = parse_cog(&buf).unwrap_err();
    assert!(matches!(err, TiffError::Corrupt(_)), "got {err:?}");

    // Same header with ty=TYPE_SHORT (3) and count=8_000_000: wire=16 MiB, output u64=64 MiB
    // (> 32 MiB cap), must be rejected before reading or allocating.
    buf[12..14].copy_from_slice(&TYPE_SHORT.to_le_bytes());
    buf[14..18].copy_from_slice(&8_000_000u32.to_le_bytes());
    let err2 = parse_cog(&buf).unwrap_err();
    assert!(matches!(err2, TiffError::Corrupt(_)), "got {err2:?}");
}

#[test]
fn hostile_duplicate_ifd_tags_are_rejected_immediately() {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes()); // 2 duplicate TAG_TILE_OFFSETS entries
    for _ in 0..2 {
        buf.extend_from_slice(&TAG_TILE_OFFSETS.to_le_bytes());
        buf.extend_from_slice(&TYPE_LONG.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
    }
    buf.extend_from_slice(&0u32.to_le_bytes());
    let err = parse_cog(&buf).unwrap_err();
    assert!(
        matches!(err, TiffError::Corrupt("duplicate TIFF tag in IFD")),
        "got {err:?}"
    );
}

#[test]
fn unknown_field_type_on_ascii_tag_is_rejected_without_range_fetch() {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // 1 entry
    buf.extend_from_slice(&TAG_GDAL_NODATA.to_le_bytes());
    buf.extend_from_slice(&99u16.to_le_bytes()); // unknown TIFF field type
    buf.extend_from_slice(&33_554_432u32.to_le_bytes()); // 32 MiB count
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    let err = parse_cog(&buf).unwrap_err();
    assert!(
        matches!(
            err,
            TiffError::Corrupt("unexpected TIFF field type for ASCII tag")
        ),
        "expected Corrupt(unexpected TIFF field type for ASCII tag), got {err:?}"
    );
}

#[test]
fn duplicate_lerc_parameters_rejected() {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    for _ in 0..2 {
        buf.extend_from_slice(&TAG_LERC_PARAMETERS.to_le_bytes());
        buf.extend_from_slice(&TYPE_LONG.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
    }
    buf.extend_from_slice(&0u32.to_le_bytes());
    let err = parse_cog(&buf).unwrap_err();
    assert!(
        matches!(err, TiffError::Corrupt("duplicate TIFF tag in IFD")),
        "got {err:?}"
    );
}

#[test]
fn miniswhite_synthesizes_inverted_grayscale_palette() {
    let buf = crate::fixture::RawTiffBuilder::new(4, 4)
        .photometric(0)
        .pixels_bytes(vec![0u8; 16])
        .build();
    let cog = parse_cog(&buf).expect("parse MinIsWhite TIFF");
    let pal = cog
        .color_map
        .expect("MinIsWhite should synthesize inverted palette");
    assert_eq!(pal.len(), 256);
    assert_eq!(pal[0], [255, 255, 255, 255]);
    assert_eq!(pal[1], [254, 254, 254, 255]);
    assert_eq!(pal[255], [0, 0, 0, 255]);
}

#[test]
fn miniswhite_uint16_preserves_photometric_without_synthesizing_palette() {
    let buf = crate::fixture::RawTiffBuilder::new(2, 2)
        .bps(16)
        .photometric(0)
        .pixels_bytes(vec![0u8; 8])
        .build();
    let cog = parse_cog(&buf).expect("parse 16-bit MinIsWhite TIFF");
    assert_eq!(cog.full_res().photometric, 0);
    assert_eq!(cog.full_res().sample_type, SampleType::Uint16);
    assert!(
        cog.color_map.is_none(),
        "16-bit MinIsWhite must not synthesize a 65,536-entry ColorMap"
    );
}

#[test]
fn jxl_compression_tags_map_to_jxl_and_50000_stays_zstd() {
    for (code, expected) in [
        (50000u16, Compression::Zstd),
        (50001u16, Compression::Webp),
        (50002u16, Compression::Jxl),
        (52546u16, Compression::Jxl),
    ] {
        let buf = crate::fixture::RawTiffBuilder::new(4, 4)
            .compression(code)
            .pixels_bytes(vec![0u8; 16])
            .build();
        let cog = parse_cog(&buf).expect("parse compression TIFF");
        assert_eq!(cog.full_res().compression, expected, "code={code}");
    }
}

#[test]
fn parses_rpc_tag_50844_and_gdal_metadata_rpc_domain() {
    use crate::fixture::RawTiffBuilder;
    let mut rpc_vals = [0.0f64; 92];
    rpc_vals[2] = 32.0; // LINE_OFF
    rpc_vals[3] = 32.0; // SAMP_OFF
    rpc_vals[4] = 37.75; // LAT_OFF
    rpc_vals[5] = -122.25; // LONG_OFF
    rpc_vals[6] = 100.0; // HEIGHT_OFF
    rpc_vals[7] = 32.0; // LINE_SCALE
    rpc_vals[8] = 32.0; // SAMP_SCALE
    rpc_vals[9] = 0.01; // LAT_SCALE
    rpc_vals[10] = 0.01; // LONG_SCALE
    rpc_vals[11] = 100.0; // HEIGHT_SCALE
    rpc_vals[12 + 2] = -1.0; // LINE_NUM_COEFF[2] = -P
    rpc_vals[32] = 1.0; // LINE_DEN_COEFF[0] = 1
    rpc_vals[52 + 1] = 1.0; // SAMP_NUM_COEFF[1] = +L
    rpc_vals[72] = 1.0; // SAMP_DEN_COEFF[0] = 1
    let buf = RawTiffBuilder::new(64, 64)
        .rpc(rpc_vals.to_vec())
        .pixels_bytes(vec![1u8; 64 * 64])
        .build();
    let cog = parse_cog(&buf).expect("parse RPC tag 50844 TIFF");
    assert!(cog.is_georeferenced());
    assert!(!cog.has_geo_transform());
    assert_eq!(cog.georef(), crate::Georef::RpcOnly);
    assert!(cog.rpc.is_some());
    let (rx, ry) = cog.full_res().pixel_resolution();
    assert!((rx - 0.01 / 32.0).abs() < 1e-10);
    assert!((ry - 0.01 / 32.0).abs() < 1e-10);

    // Now test Tag 42112 GDAL_METADATA domain="RPC" without Tag 50844
    let xml = concat!(
        "<GDALMetadata>",
        "<Item name=\"LINE_OFF\" domain=\"RPC\">32</Item>",
        "<Item name=\"SAMP_OFF\" domain=\"RPC\">32</Item>",
        "<Item name=\"LAT_OFF\" domain=\"RPC\">37.75</Item>",
        "<Item name=\"LONG_OFF\" domain=\"RPC\">-122.25</Item>",
        "<Item name=\"HEIGHT_OFF\" domain=\"RPC\">100</Item>",
        "<Item name=\"LINE_SCALE\" domain=\"RPC\">32</Item>",
        "<Item name=\"SAMP_SCALE\" domain=\"RPC\">32</Item>",
        "<Item name=\"LAT_SCALE\" domain=\"RPC\">0.01</Item>",
        "<Item name=\"LONG_SCALE\" domain=\"RPC\">0.01</Item>",
        "<Item name=\"HEIGHT_SCALE\" domain=\"RPC\">100</Item>",
        "<Item name=\"LINE_NUM_COEFF\" domain=\"RPC\">0 0 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0</Item>",
        "<Item name=\"LINE_DEN_COEFF\" domain=\"RPC\">1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0</Item>",
        "<Item name=\"SAMP_NUM_COEFF\" domain=\"RPC\">0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0</Item>",
        "<Item name=\"SAMP_DEN_COEFF\" domain=\"RPC\">1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0</Item>",
        "</GDALMetadata>"
    );
    let buf2 = RawTiffBuilder::new(64, 64)
        .gdal_metadata(xml)
        .pixels_bytes(vec![1u8; 64 * 64])
        .build();
    let cog2 = parse_cog(&buf2).expect("parse GDAL_METADATA RPC TIFF");
    assert!(cog2.is_georeferenced());
    let rpc = *cog2.rpc.expect("parsed GDAL RPC");
    rpc_vals[53] = 0.0; // Remove the sample derivative, making the tangent singular.
    let buf = RawTiffBuilder::new(64, 64)
        .rpc(rpc_vals.to_vec())
        .pixels_bytes(vec![1u8; 64 * 64])
        .build();
    let mut index = parse_cog(&buf).expect("parse TIFF with singular RPC");
    assert!(index.has_unusable_rpc());
    assert!(index.rpc.is_none());

    let mut singular = rpc.clone();
    singular.samp_num_coeff[1] = 0.0;
    index.attach_rpc(rpc);
    assert_eq!(index.georef(), crate::Georef::RpcOnly);
    let tangent_res = index.full_res().pixel_resolution();
    index.attach_rpc(singular);
    assert_eq!(index.georef(), crate::Georef::RpcOnly);
    assert!(index.rpc.is_some());
    assert_eq!(index.full_res().pixel_resolution(), tangent_res);
}

#[test]
fn parse_geo_keys_extracts_omerc_double_params() {
    let raw_keys: [u16; 4 + 4 * 4] = [
        1, 1, 0, 4, // header, 4 keys
        3075, 0, 1, 3, // CT_ObliqueMercator
        3093, TAG_GEO_DOUBLE_PARAMS, 1, 0, // scale_at_center
        3094, TAG_GEO_DOUBLE_PARAMS, 1, 1, // azimuth_angle
        3096, TAG_GEO_DOUBLE_PARAMS, 1, 2, // rectified_grid_angle
    ];
    let doubles = [0.99984, 323.025_796_466_666_66, 323.130_102_361_111_1];
    let gk = parse_geo_keys(&raw_keys, &doubles, None);
    assert_eq!(gk.proj_coord_trans, Some(3));
    assert_eq!(gk.scale_at_center, Some(0.99984));
    assert_eq!(gk.azimuth_angle, Some(323.025_796_466_666_66));
    assert_eq!(gk.rectified_grid_angle, Some(323.130_102_361_111_1));
}

#[test]
fn parse_geo_keys_extracts_gdal_esri_54009_pe_string() {
    // Exact GeoKeyDirectory, GeoDoubleParams, and GeoAsciiParams written by GDAL for ESRI:54009.
    let ascii = concat!(
        "World_Mollweide|",
        "GCS Name = WGS 84|Primem = Greenwich||",
        r#"ESRI PE String = PROJCS["World_Mollweide",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Mollweide"],PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",0.0],UNIT["Meter",1.0]]|"#,
        "\0"
    );
    let raw_keys: [u16; 4 + 12 * 4] = [
        1, 1, 0, 12,
        1024, 0, 1, 32767,
        1025, 0, 1, 1,
        1026, TAG_GEO_ASCII_PARAMS, 16, 0,
        2048, 0, 1, 32767,
        2049, TAG_GEO_ASCII_PARAMS, 38, 16,
        2050, 0, 1, 6326,
        2054, 0, 1, 9102,
        2057, TAG_GEO_DOUBLE_PARAMS, 1, 1,
        2059, TAG_GEO_DOUBLE_PARAMS, 1, 0,
        2061, TAG_GEO_DOUBLE_PARAMS, 1, 2,
        3073, TAG_GEO_ASCII_PARAMS, 328, 54,
        3076, 0, 1, 9001,
    ];
    let doubles = [298.257_223_563, 6_378_137.0, 0.0];
    let gk = parse_geo_keys(&raw_keys, &doubles, Some(ascii.as_bytes()));
    assert_eq!(gk.model_type, Some(32767));
    assert_eq!(gk.gt_citation.as_deref(), Some("World_Mollweide"));
    assert_eq!(gk.projected_cs_type, None);
    assert_eq!(gk.proj_coord_trans, None);
    assert_eq!(gk.proj_linear_units, Some(9001));
    let pcs = gk.pcs_citation.as_deref().expect("PCSCitationGeoKey missing");
    assert!(pcs.starts_with(r#"ESRI PE String = PROJCS["World_Mollweide""#));
    assert!(pcs.ends_with(r#"UNIT["Meter",1.0]]"#));
}

#[test]
fn parse_geo_keys_extracts_gdal_geostationary_goes_and_meteosat_pe_strings() {
    for (label, pe) in [
        (
            "GOES-16",
            r#"ESRI PE String = PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",-75],PARAMETER["satellite_height",35786023],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1],EXTENSION["PROJ4","+proj=geos +h=35786023 +lon_0=-75 +sweep=x +datum=WGS84 +units=m +no_defs"]]"#,
        ),
        (
            "Meteosat",
            r#"ESRI PE String = PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",0],PARAMETER["satellite_height",35785831],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1],EXTENSION["PROJ4","+proj=geos +h=35785831 +lon_0=0 +sweep=y +datum=WGS84 +units=m +no_defs"]]"#,
        ),
    ] {
        let ascii = format!("{pe}|\0");
        let raw_keys: [u16; 4 + 5 * 4] = [
            1, 1, 0, 5,
            1024, 0, 1, 32767,
            1025, 0, 1, 1,
            2048, 0, 1, 4326,
            3073, TAG_GEO_ASCII_PARAMS, (pe.len() + 1) as u16, 0,
            3076, 0, 1, 9001,
        ];
        let gk = parse_geo_keys(&raw_keys, &[], Some(ascii.as_bytes()));
        assert_eq!(gk.model_type, Some(32767), "{label}");
        assert_eq!(gk.projected_cs_type, None, "{label}");
        assert_eq!(gk.proj_coord_trans, None, "{label}");
        assert_eq!(gk.proj_linear_units, Some(9001), "{label}");
        assert_eq!(gk.pcs_citation.as_deref(), Some(pe), "{label}");
    }
}

#[test]
fn parse_cog_reads_gdal_esri_54009_geo_ascii_params_tag() {
    let ascii = concat!(
        "World_Mollweide|",
        "GCS Name = WGS 84|Primem = Greenwich||",
        r#"ESRI PE String = PROJCS["World_Mollweide",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Mollweide"],PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",0.0],UNIT["Meter",1.0]]|"#,
        "\0"
    );
    let raw_keys: [u16; 4 + 12 * 4] = [
        1, 1, 0, 12,
        1024, 0, 1, 32767,
        1025, 0, 1, 1,
        1026, TAG_GEO_ASCII_PARAMS, 16, 0,
        2048, 0, 1, 32767,
        2049, TAG_GEO_ASCII_PARAMS, 38, 16,
        2050, 0, 1, 6326,
        2054, 0, 1, 9102,
        2057, TAG_GEO_DOUBLE_PARAMS, 1, 1,
        2059, TAG_GEO_DOUBLE_PARAMS, 1, 0,
        2061, TAG_GEO_DOUBLE_PARAMS, 1, 2,
        3073, TAG_GEO_ASCII_PARAMS, 328, 54,
        3076, 0, 1, 9001,
    ];
    let doubles = [298.257_223_563_f64, 6_378_137.0, 0.0];
    let pixel_scale = [500_000.0_f64, 500_000.0, 0.0];
    let tiepoint = [0.0_f64, 0.0, 0.0, -1_000_000.0, 1_000_000.0, 0.0];

    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());

    let n_entries: u16 = 16;
    let ifd_end = 8 + 2 + (n_entries as usize) * 12 + 4;
    let mut extra = Vec::new();

    let tile_off = (ifd_end + extra.len()) as u32;
    extra.extend(std::iter::repeat_n(0u8, 16));

    let ps_off = (ifd_end + extra.len()) as u32;
    for v in pixel_scale {
        extra.extend_from_slice(&v.to_le_bytes());
    }
    let tp_off = (ifd_end + extra.len()) as u32;
    for v in tiepoint {
        extra.extend_from_slice(&v.to_le_bytes());
    }
    let gk_off = (ifd_end + extra.len()) as u32;
    for v in raw_keys {
        extra.extend_from_slice(&v.to_le_bytes());
    }
    let gd_off = (ifd_end + extra.len()) as u32;
    for v in doubles {
        extra.extend_from_slice(&v.to_le_bytes());
    }
    let ga_off = (ifd_end + extra.len()) as u32;
    extra.extend_from_slice(ascii.as_bytes());

    let mut entries: Vec<(u16, u16, u32, u32)> = vec![
        (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4),
        (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 4),
        (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 8),
        (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
        (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
        (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
        (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
        (TAG_TILE_WIDTH, TYPE_LONG, 1, 4),
        (TAG_TILE_LENGTH, TYPE_LONG, 1, 4),
        (TAG_TILE_OFFSETS, TYPE_LONG, 1, tile_off),
        (TAG_TILE_BYTE_COUNTS, TYPE_LONG, 1, 16),
        (TAG_MODEL_PIXEL_SCALE, TYPE_DOUBLE, 3, ps_off),
        (TAG_MODEL_TIEPOINT, TYPE_DOUBLE, 6, tp_off),
        (TAG_GEO_KEY_DIRECTORY, TYPE_SHORT, raw_keys.len() as u32, gk_off),
        (TAG_GEO_DOUBLE_PARAMS, TYPE_DOUBLE, doubles.len() as u32, gd_off),
        (TAG_GEO_ASCII_PARAMS, TYPE_ASCII, ascii.len() as u32, ga_off),
    ];
    entries.sort_by_key(|e| e.0);
    assert_eq!(entries.len(), n_entries as usize);

    buf.extend_from_slice(&n_entries.to_le_bytes());
    for (tag, ty, cnt, val) in entries {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&cnt.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&extra);

    let cog = parse_cog(&buf).expect("GDAL ESRI:54009 GeoTIFF should parse");
    assert_eq!(cog.epsg(), None);
    assert_eq!(cog.geo_keys.gt_citation.as_deref(), Some("World_Mollweide"));
    let pcs = cog
        .geo_keys
        .pcs_citation
        .as_deref()
        .expect("PCSCitationGeoKey should be extracted from GeoAsciiParamsTag");
    assert!(pcs.contains(r#"PROJECTION["Mollweide"]"#));

    // Interior NUL must truncate the GeoKey slice before any trailing payload.
    let nul_ascii = b"World\0|ESRI PE String = PROJCS[...]|";
    let nul_keys: [u16; 4 + 4] = [
        1, 1, 0, 1,
        3073, TAG_GEO_ASCII_PARAMS, nul_ascii.len() as u16, 0,
    ];
    let gk_nul = parse_geo_keys(&nul_keys, &[], Some(nul_ascii));
    assert_eq!(gk_nul.pcs_citation.as_deref(), Some("World"));

    // Non-ASCII field type (TYPE_BYTE) on GeoAsciiParamsTag (34737) must be rejected.
    let mut bad_buf = buf.clone();
    // Locate TAG_GEO_ASCII_PARAMS (34737 = 0x87B1) in the IFD and mutate its type to TYPE_BYTE (1).
    for chunk in bad_buf[10..10 + (n_entries as usize) * 12].chunks_exact_mut(12) {
        if u16::from_le_bytes([chunk[0], chunk[1]]) == TAG_GEO_ASCII_PARAMS {
            chunk[2..4].copy_from_slice(&TYPE_BYTE.to_le_bytes());
        }
    }
    assert!(parse_cog(&bad_buf).is_err());
}

#[test]
fn read_typed_vec_handles_le_be_and_width_conversions() {
    // Test LE & BE for u16, u32 (from SHORT/LONG/LONG8), u64 (from SHORT/LONG/LONG8), and f64
    for bo in [ByteOrder::Little, ByteOrder::Big] {
        let mut raw = Vec::new();
        let push_u16 = |b: &mut Vec<u8>, v: u16| match bo {
            ByteOrder::Little => b.extend_from_slice(&v.to_le_bytes()),
            ByteOrder::Big => b.extend_from_slice(&v.to_be_bytes()),
        };
        let push_u32 = |b: &mut Vec<u8>, v: u32| match bo {
            ByteOrder::Little => b.extend_from_slice(&v.to_le_bytes()),
            ByteOrder::Big => b.extend_from_slice(&v.to_be_bytes()),
        };
        let push_u64 = |b: &mut Vec<u8>, v: u64| match bo {
            ByteOrder::Little => b.extend_from_slice(&v.to_le_bytes()),
            ByteOrder::Big => b.extend_from_slice(&v.to_be_bytes()),
        };
        let push_f64 = |b: &mut Vec<u8>, v: f64| match bo {
            ByteOrder::Little => b.extend_from_slice(&v.to_le_bytes()),
            ByteOrder::Big => b.extend_from_slice(&v.to_be_bytes()),
        };

        let off_u16 = raw.len() as u64;
        push_u16(&mut raw, 7);
        push_u16(&mut raw, 42);

        let off_u32 = raw.len() as u64;
        push_u32(&mut raw, 100_000);
        push_u32(&mut raw, 200_000);

        let off_u64 = raw.len() as u64;
        push_u64(&mut raw, 500);
        push_u64(&mut raw, u32::MAX as u64 + 1);

        let off_f64 = raw.len() as u64;
        push_f64(&mut raw, 1.5);
        push_f64(&mut raw, -2.25);

        let r = Reader {
            backing: Backing::Contiguous(&raw),
            bo,
        };

        let e_u16 = TagEntry {
            tag: TAG_BITS_PER_SAMPLE,
            ty: TYPE_SHORT,
            count: 2,
            value_offset: off_u16,
        };
        assert_eq!(e_u16.read_typed_vec::<u16>(&r).unwrap(), vec![7, 42]);
        assert_eq!(e_u16.read_typed_vec::<u32>(&r).unwrap(), vec![7, 42]);
        assert_eq!(e_u16.read_typed_vec::<u64>(&r).unwrap(), vec![7, 42]);

        let e_u32 = TagEntry {
            tag: TAG_TILE_OFFSETS,
            ty: TYPE_LONG,
            count: 2,
            value_offset: off_u32,
        };
        assert_eq!(
            e_u32.read_typed_vec::<u32>(&r).unwrap(),
            vec![100_000, 200_000]
        );
        assert_eq!(
            e_u32.read_typed_vec::<u64>(&r).unwrap(),
            vec![100_000, 200_000]
        );

        let e_u64 = TagEntry {
            tag: TAG_TILE_BYTE_COUNTS,
            ty: TYPE_LONG8,
            count: 2,
            value_offset: off_u64,
        };
        assert_eq!(
            e_u64.read_typed_vec::<u64>(&r).unwrap(),
            vec![500, u32::MAX as u64 + 1]
        );
        assert!(matches!(
            e_u64.read_typed_vec::<u32>(&r),
            Err(TiffError::Corrupt("tile byte count exceeds u32"))
        ));

        let e_f64 = TagEntry {
            tag: TAG_MODEL_PIXEL_SCALE,
            ty: TYPE_DOUBLE,
            count: 2,
            value_offset: off_f64,
        };
        assert_eq!(e_f64.read_typed_vec::<f64>(&r).unwrap(), vec![1.5, -2.25]);
    }
}

#[test]
fn parse_gdal_nodata_matches_gdal_atof_semantics() {
    // Leading numeric prefixes (including decimal comma and hex-like 0x07)
    assert_eq!(parse_gdal_nodata("7,0"), Some(7.0));
    assert_eq!(parse_gdal_nodata("0x07"), Some(0.0));
    assert_eq!(parse_gdal_nodata("7 "), Some(7.0));
    assert_eq!(parse_gdal_nodata("  7"), Some(7.0));
    assert_eq!(parse_gdal_nodata("7e0"), Some(7.0));
    assert_eq!(parse_gdal_nodata("+7"), Some(7.0));
    assert_eq!(parse_gdal_nodata("-9999"), Some(-9999.0));
    assert_eq!(parse_gdal_nodata(".5"), Some(0.5));
    assert_eq!(parse_gdal_nodata("7."), Some(7.0));
    assert_eq!(parse_gdal_nodata("7e"), Some(7.0));
    assert_eq!(parse_gdal_nodata("7e+"), Some(7.0));
    assert_eq!(parse_gdal_nodata("7e+2px"), Some(700.0));
    assert_eq!(parse_gdal_nodata("7\0garbage"), Some(7.0));
    assert_eq!(parse_gdal_nodata("  -3.5,extra"), Some(-3.5));

    // NaN and Inf forms (case-insensitive)
    assert!(parse_gdal_nodata("nan").unwrap().is_nan());
    assert!(parse_gdal_nodata("NaN").unwrap().is_nan());
    assert!(parse_gdal_nodata("-nan").unwrap().is_nan());
    assert!(parse_gdal_nodata("+NaN").unwrap().is_nan());
    assert!(parse_gdal_nodata("nan(0)").unwrap().is_nan());
    assert_eq!(parse_gdal_nodata("inf"), Some(f64::INFINITY));
    assert_eq!(parse_gdal_nodata("+inf"), Some(f64::INFINITY));
    assert_eq!(parse_gdal_nodata("-inf"), Some(f64::NEG_INFINITY));
    assert_eq!(parse_gdal_nodata("Infinity"), Some(f64::INFINITY));
    assert_eq!(parse_gdal_nodata("-INFINITY"), Some(f64::NEG_INFINITY));

    // No numeric prefix -> None (including non-ASCII UTF-8 safety)
    assert_eq!(parse_gdal_nodata("none"), None);
    assert_eq!(parse_gdal_nodata("invalid"), None);
    assert_eq!(parse_gdal_nodata("info"), None);
    assert_eq!(parse_gdal_nodata("nanny"), None);
    assert_eq!(parse_gdal_nodata(""), None);
    assert_eq!(parse_gdal_nodata("   "), None);
    assert_eq!(parse_gdal_nodata("+"), None);
    assert_eq!(parse_gdal_nodata("-"), None);
    assert_eq!(parse_gdal_nodata("."), None);
    assert_eq!(parse_gdal_nodata("aaé"), None);
    assert_eq!(parse_gdal_nodata("ééé"), None);
}

fn build_minimal_tiff_with_tags(photometric: u16, gdal_nodata: Option<&str>) -> Vec<u8> {
    let spp: u16 = if matches!(photometric, 2 | 6 | 8..=10) { 3 } else { 1 };
    let mut b = crate::fixture::RawTiffBuilder::new(4, 4)
        .bands(spp)
        .photometric(photometric)
        .sample_format(1)
        .tiled(4, 4)
        .pixels_bytes(vec![0u8; 4 * 4 * usize::from(spp)]);
    if photometric == 6 {
        b = b.extra_tag(TAG_YCBCR_SUBSAMPLING, TYPE_SHORT, 2, [1u16, 1].iter().flat_map(|v| v.to_le_bytes()).collect());
    }
    if let Some(nd) = gdal_nodata {
        b = b.nodata(nd);
    }
    b.build()
}

#[test]
fn parse_cog_gdal_nodata_variants_and_unparseable_raw() {
    let idx_comma = parse_cog(&build_minimal_tiff_with_tags(1, Some("7,0"))).unwrap();
    assert_eq!(idx_comma.nodata_f64, Some(7.0));
    assert_eq!(idx_comma.nodata_raw, None);

    let idx_hex = parse_cog(&build_minimal_tiff_with_tags(1, Some("0x07"))).unwrap();
    assert_eq!(idx_hex.nodata_f64, Some(0.0));
    assert_eq!(idx_hex.nodata_raw, None);

    let idx_sci = parse_cog(&build_minimal_tiff_with_tags(1, Some("7e0"))).unwrap();
    assert_eq!(idx_sci.nodata_f64, Some(7.0));
    assert_eq!(idx_sci.nodata_raw, None);

    let idx_nan = parse_cog(&build_minimal_tiff_with_tags(1, Some("-NaN"))).unwrap();
    assert!(idx_nan.nodata_f64.unwrap().is_nan());
    assert_eq!(idx_nan.nodata_raw, None);

    let idx_inf = parse_cog(&build_minimal_tiff_with_tags(1, Some("-inf"))).unwrap();
    assert_eq!(idx_inf.nodata_f64, Some(f64::NEG_INFINITY));
    assert_eq!(idx_inf.nodata_raw, None);

    let idx_none = parse_cog(&build_minimal_tiff_with_tags(1, Some("none"))).unwrap();
    assert_eq!(idx_none.nodata_f64, None);
    assert_eq!(idx_none.nodata, None);
    assert_eq!(idx_none.nodata_raw.as_deref(), Some("none"));

    let idx_empty = parse_cog(&build_minimal_tiff_with_tags(1, Some(""))).unwrap();
    assert_eq!(idx_empty.nodata_f64, None);
    assert_eq!(idx_empty.nodata_raw, None);

    let idx_u64 = parse_cog(&build_minimal_tiff_with_tags(1, Some("9007199254740993"))).unwrap();
    assert_eq!(idx_u64.nodata_i64, Some(9_007_199_254_740_993));
    assert_eq!(idx_u64.nodata_u64, Some(9_007_199_254_740_993));

    let idx_neg_i64 = parse_cog(&build_minimal_tiff_with_tags(1, Some("-9007199254740993"))).unwrap();
    assert_eq!(idx_neg_i64.nodata_i64, Some(-9_007_199_254_740_993));
    assert_eq!(idx_neg_i64.nodata_u64, None);

    let idx_u64_max = parse_cog(&build_minimal_tiff_with_tags(1, Some("18446744073709551614"))).unwrap();
    assert_eq!(idx_u64_max.nodata_i64, None);
    assert_eq!(idx_u64_max.nodata_u64, Some(u64::MAX - 1));
}

#[test]
fn parse_cog_rejects_unsupported_photometric_interpretations() {
    for (code, expected_name) in [
        (4, "TransparencyMask"),
        (5, "CMYK"),
        (8, "CIELab"),
        (9, "ICCLab"),
        (10, "ITULab"),
        (32803, "CFA"),
        (32844, "LogL"),
        (32845, "LogLuv"),
        (999, "Unknown"),
    ] {
        let tiff = build_minimal_tiff_with_tags(code, None);
        let err = parse_cog(&tiff).unwrap_err();
        match err {
            TiffError::UnsupportedPhotometric {
                code: got_code,
                name,
            } => {
                assert_eq!(got_code, code);
                assert_eq!(name, expected_name);
                assert!(err.to_string().contains(expected_name));
            }
            other => panic!("expected UnsupportedPhotometric for {code}, got {other:?}"),
        }
    }

    // Supported photometric interpretations continue to parse cleanly.
    for code in [0u16, 1, 2, 3, 6] {
        let tiff = build_minimal_tiff_with_tags(code, None);
        let idx = parse_cog(&tiff).unwrap_or_else(|e| {
            panic!("expected supported photometric {code} to parse, got {e:?}")
        });
        assert_eq!(idx.full_res().photometric, code);
    }
}

struct TestPageSpec {
    width: u32,
    height: u32,
    subfile_type: Option<u32>,
    spp: u16,
    bps: u16,
    sample_format: u16,
    photometric: u16,
    fill_byte: u8,
}

fn build_multipage_tiff(pages: &[TestPageSpec]) -> Vec<u8> {
    use crate::fixture::RawTiffBuilder;
    let to_builder = |p: &TestPageSpec| {
        let n = (p.width as usize) * (p.height as usize) * usize::from(p.spp) * usize::from(p.bps / 8);
        let mut b = RawTiffBuilder::new(p.width, p.height)
            .bands(p.spp)
            .bps(p.bps)
            .photometric(p.photometric)
            .sample_format(p.sample_format)
            .tiled(p.width, p.height)
            .pixels_bytes(vec![p.fill_byte; n]);
        if let Some(st) = p.subfile_type {
            b = b.new_subfile_type(st);
        }
        b
    };
    let mut iter = pages.iter().map(to_builder);
    let mut root = iter.next().expect("at least one page");
    for p in iter {
        root = root.page(p);
    }
    root.build()
}

fn u8_page(width: u32, height: u32, subfile_type: Option<u32>, fill_byte: u8) -> TestPageSpec {
    TestPageSpec {
        width,
        height,
        subfile_type,
        spp: 1,
        bps: 8,
        sample_format: 1,
        photometric: 1,
        fill_byte,
    }
}

#[test]
fn multipage_tiff_ignores_non_overview_pages_and_keeps_ifd0_pinned() {
    // 1. Explicit NewSubfileType = 0 on smaller second page -> 0 overviews.
    let tiff_explicit_zero = build_multipage_tiff(&[
        u8_page(256, 256, Some(0), 100),
        u8_page(64, 64, Some(0), 200),
    ]);
    let idx = parse_cog(&tiff_explicit_zero).unwrap();
    assert_eq!(idx.ifds.len(), 1);
    assert_eq!((idx.full_res().width, idx.full_res().height), (256, 256));

    // 2. Omitted NewSubfileType (default 0, e.g. GDAL APPEND_SUBDATASET=YES / tifffile)
    //    on a smaller second page -> 0 overviews.
    let tiff_absent_smaller = build_multipage_tiff(&[
        u8_page(256, 256, None, 100),
        u8_page(64, 64, None, 200),
    ]);
    let idx = parse_cog(&tiff_absent_smaller).unwrap();
    assert_eq!(idx.ifds.len(), 1);
    assert_eq!((idx.full_res().width, idx.full_res().height), (256, 256));

    // 3. Larger second page (omitted NewSubfileType) must never replace IFD 0.
    let tiff_absent_larger = build_multipage_tiff(&[
        u8_page(256, 256, None, 100),
        u8_page(512, 512, None, 200),
    ]);
    let idx = parse_cog(&tiff_absent_larger).unwrap();
    assert_eq!(idx.ifds.len(), 1);
    assert_eq!((idx.full_res().width, idx.full_res().height), (256, 256));

    // 4. Page bit (NewSubfileType = 2) and mismatched band count / sample type / aspect ratio
    //    without reduced-resolution bit -> all ignored.
    let tiff_misc_pages = build_multipage_tiff(&[
        u8_page(256, 256, None, 100),
        u8_page(64, 64, Some(2), 200),
        TestPageSpec {
            width: 64,
            height: 64,
            subfile_type: None,
            spp: 3,
            bps: 8,
            sample_format: 1,
            photometric: 2,
            fill_byte: 200,
        },
        TestPageSpec {
            width: 64,
            height: 64,
            subfile_type: None,
            spp: 1,
            bps: 16,
            sample_format: 1,
            photometric: 1,
            fill_byte: 200,
        },
        u8_page(128, 32, None, 200),
    ]);
    let idx = parse_cog(&tiff_misc_pages).unwrap();
    assert_eq!(idx.ifds.len(), 1);
    assert_eq!((idx.full_res().width, idx.full_res().height), (256, 256));
}

#[test]
fn multipage_tiff_accepts_valid_reduced_resolution_overviews_and_masks() {
    // Positive control: true reduced-resolution overviews (NewSubfileType = 1) are accepted
    // and sorted coarsest-last, while unrelated pages (NewSubfileType = 0) are ignored, and
    // both full-res (NewSubfileType = 4) and overview (NewSubfileType = 5) masks attach.
    let tiff = build_multipage_tiff(&[
        u8_page(256, 256, None, 100),
        TestPageSpec {
            width: 256,
            height: 256,
            subfile_type: Some(4),
            spp: 1,
            bps: 8,
            sample_format: 1,
            photometric: 4,
            fill_byte: 255,
        },
        u8_page(64, 64, Some(0), 200), // separate page -> ignored
        u8_page(64, 64, Some(1), 175), // coarser overview
        u8_page(128, 128, Some(1), 150), // finer overview (out of order -> sorted after IFD 0)
        TestPageSpec {
            width: 128,
            height: 128,
            subfile_type: Some(5),
            spp: 1,
            bps: 8,
            sample_format: 1,
            photometric: 4,
            fill_byte: 255,
        },
    ]);
    let idx = parse_cog(&tiff).unwrap();
    assert_eq!(idx.ifds.len(), 3);
    assert_eq!((idx.ifds[0].width, idx.ifds[0].height), (256, 256));
    assert_eq!((idx.ifds[1].width, idx.ifds[1].height), (128, 128));
    assert_eq!((idx.ifds[2].width, idx.ifds[2].height), (64, 64));
    assert!(idx.ifds[0].mask_ifd.is_some());
    assert!(idx.ifds[1].mask_ifd.is_some());
    assert!(idx.ifds[2].mask_ifd.is_none());

    // Malformed NewSubfileType = 1 IFDs (larger/equal dims, mismatched bands or sample type)
    // are ignored and never replace IFD 0.
    let tiff_bad_ovrs = build_multipage_tiff(&[
        u8_page(256, 256, None, 100),
        u8_page(512, 512, Some(1), 200),
        u8_page(256, 256, Some(1), 200),
        TestPageSpec {
            width: 64,
            height: 64,
            subfile_type: Some(1),
            spp: 3,
            bps: 8,
            sample_format: 1,
            photometric: 2,
            fill_byte: 200,
        },
        TestPageSpec {
            width: 64,
            height: 64,
            subfile_type: Some(1),
            spp: 1,
            bps: 16,
            sample_format: 1,
            photometric: 1,
            fill_byte: 200,
        },
    ]);
    let idx = parse_cog(&tiff_bad_ovrs).unwrap();
    assert_eq!(idx.ifds.len(), 1);
    assert_eq!((idx.full_res().width, idx.full_res().height), (256, 256));
}

fn build_minimal_predictor_tiff(
    bps: u16,
    sample_format: u16,
    predictor: u16,
    subfile_type: Option<u32>,
) -> Vec<u8> {
    let mut b = crate::fixture::RawTiffBuilder::new(16, 16)
        .bps(bps)
        .compression(8) // Deflate
        .predictor(predictor)
        .sample_format(sample_format)
        .tiled(16, 16)
        .scale_tiepoint([1.0, 1.0, 0.0], vec![0.0, 0.0, 0.0, 0.0, 16.0, 0.0])
        .pixels_bytes(vec![0u8; 64]);
    if let Some(st) = subfile_type {
        b = b.new_subfile_type(st);
    }
    b.build()
}

#[test]
fn parse_cog_rejects_unsupported_predictor_for_sample_type() {
    // Unknown predictor codes fail with UnsupportedPredictor.
    for bad_pred in [0u16, 4, 99] {
        let tiff = build_minimal_predictor_tiff(8, 1, bad_pred, None);
        assert!(
            matches!(parse_cog(&tiff), Err(TiffError::UnsupportedPredictor(c)) if c == bad_pred),
            "expected UnsupportedPredictor({bad_pred})"
        );
    }

    // Predictor 3 (floating-point) on integer & complex-int sample types is rejected on open.
    for (bps, fmt, expected_type) in [
        (1u16, 1u16, "uint1"),
        (4, 1, "uint4"),
        (8, 1, "uint8"),
        (8, 2, "int8"),
        (12, 1, "uint12"),
        (16, 1, "uint16"),
        (16, 2, "int16"),
        (32, 1, "uint32"),
        (32, 2, "int32"),
        (64, 1, "uint64"),
        (64, 2, "int64"),
        (32, 5, "cint16"),
        (64, 5, "cint32"),
    ] {
        let tiff = build_minimal_predictor_tiff(bps, fmt, 3, None);
        let err = parse_cog(&tiff).unwrap_err();
        match &err {
            TiffError::UnsupportedPredictorForSampleType {
                predictor,
                sample_type,
                ..
            } => {
                assert_eq!(*predictor, 3);
                assert!(
                    sample_type.contains(expected_type),
                    "expected {expected_type} in {sample_type}"
                );
            }
            other => panic!(
                "expected UnsupportedPredictorForSampleType for pred=3 bps={bps} fmt={fmt}, got {other:?}"
            ),
        }
        let msg = err.to_string();
        assert!(
            msg.contains("predictor 3") && msg.contains(expected_type),
            "error message must name both predictor and sample type: {msg}"
        );
    }

    // Predictor 2 (horizontal differencing) on 1-, 4-, and 12-bit samples is rejected on open.
    for (bps, expected_bits) in [(1u16, "1-bit"), (4, "4-bit"), (12, "12-bit")] {
        let tiff = build_minimal_predictor_tiff(bps, 1, 2, None);
        let err = parse_cog(&tiff).unwrap_err();
        match &err {
            TiffError::UnsupportedPredictorForSampleType {
                predictor,
                sample_type,
                ..
            } => {
                assert_eq!(*predictor, 2);
                assert!(
                    sample_type.contains(expected_bits),
                    "expected {expected_bits} in {sample_type}"
                );
            }
            other => panic!(
                "expected UnsupportedPredictorForSampleType for pred=2 bps={bps}, got {other:?}"
            ),
        }
        let msg = err.to_string();
        assert!(
            msg.contains("predictor 2") && msg.contains(expected_bits),
            "error message must name both predictor and bit depth: {msg}"
        );
    }

    // Mask IFDs also validate predictor against 1-bit / 8-bit sample types.
    for (mask_bps, pred, expected_bits) in [
        (1u16, 2u16, "1-bit"),
        (1, 3, "1-bit"),
        (8, 3, "uint8"),
    ] {
        let tiff = build_minimal_predictor_tiff(mask_bps, 1, pred, Some(4));
        let err = parse_cog(&tiff).unwrap_err();
        assert!(
            matches!(
                err,
                TiffError::UnsupportedPredictorForSampleType { predictor, .. }
                    if predictor == pred
            ) && err.to_string().contains(expected_bits),
            "expected mask IFD pred={pred} bps={mask_bps} rejection, got {err:?}"
        );
    }

    // Valid combinations continue to parse cleanly.
    for (bps, fmt, pred) in [
        (1u16, 1u16, 1u16),
        (4, 1, 1),
        (12, 1, 1),
        (8, 1, 2),
        (16, 1, 2),
        (32, 2, 2),
        (64, 2, 2),
        (16, 3, 2),
        (16, 3, 3),
        (32, 3, 2),
        (32, 3, 3),
        (64, 3, 2),
        (64, 3, 3),
        (64, 6, 3),
        (128, 6, 3),
    ] {
        let tiff = build_minimal_predictor_tiff(bps, fmt, pred, None);
        let idx = parse_cog(&tiff).unwrap_or_else(|e| {
            panic!("expected valid pred={pred} bps={bps} fmt={fmt} to parse, got {e:?}")
        });
        assert_eq!(idx.full_res().predictor.tiff_code(), pred);
    }
}

#[test]
fn parse_cog_rejects_truncated_header_invalid_magic_and_unsupported_compression() {
    // Truncated headers -> NeedMoreBytes
    for truncated in [
        &[][..],
        b"II",
        b"II\x2a\x00",
        b"II\x2a\x00\x08\x00\x00",
        b"II\x2b\x00\x08\x00\x00\x00\x10\x00", // truncated BigTIFF (10 < 16 bytes)
    ] {
        let err = parse_cog(truncated).unwrap_err();
        assert!(
            matches!(err, TiffError::NeedMoreBytes { .. }),
            "expected NeedMoreBytes for len={}, got {err:?}",
            truncated.len()
        );
    }

    // Invalid byte order, magic, or BigTIFF header fields -> InvalidHeader
    let bad_headers: &[&[u8]] = &[
        b"XX\x2a\x00\x08\x00\x00\x00",                                       // bad byte order
        b"II\x63\x00\x08\x00\x00\x00",                                       // bad LE magic (99)
        b"MM\x00\x2c\x00\x00\x00\x08",                                       // bad BE magic (44)
        b"II\x2b\x00\x04\x00\x00\x00\x10\x00\x00\x00\x00\x00\x00\x00",       // BigTIFF offset_size != 8
        b"II\x2b\x00\x08\x00\x01\x00\x10\x00\x00\x00\x00\x00\x00\x00",       // BigTIFF reserved != 0
    ];
    for hdr in bad_headers {
        let err = parse_cog(hdr).unwrap_err();
        assert!(
            matches!(err, TiffError::InvalidHeader),
            "expected InvalidHeader for {hdr:?}, got {err:?}"
        );
    }

    // Unsupported compression codes -> UnsupportedCompression(code)
    for bad_comp in [6u16, 32771, 999] {
        let buf = crate::fixture::RawTiffBuilder::new(4, 4)
            .compression(bad_comp)
            .pixels_bytes(vec![0u8; 16])
            .build();
        let err = parse_cog(&buf).unwrap_err();
        assert!(
            matches!(err, TiffError::UnsupportedCompression(c) if c == bad_comp),
            "expected UnsupportedCompression({bad_comp}), got {err:?}"
        );
    }
}

#[test]
fn parse_cog_big_endian_classic_and_bigtiff_decode_blocks() {
    use cogzilla_raster::{BandIndex, SampleValue};

    // 1. Classic Big-Endian ("MM") 4x2 Uint16 stripped TIFF with GDAL_NODATA = "0"
    let u16_pixels: [u16; 8] = [100, 0, 300, 400, 500, 600, 700, 0];
    let mut be_classic = Vec::new();
    be_classic.extend_from_slice(b"MM");
    be_classic.extend_from_slice(&42u16.to_be_bytes());
    be_classic.extend_from_slice(&8u32.to_be_bytes());
    let num_entries: u16 = 11;
    let pixel_off = (8 + 2 + usize::from(num_entries) * 12 + 4) as u32;
    let nodata_inline = u32::from_be_bytes([b'0', 0, 0, 0]);
    let entries: &[(u16, u16, u32, u32)] = &[
        (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4),
        (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 2),
        (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 16 << 16),
        (TAG_COMPRESSION, TYPE_SHORT, 1, 1 << 16),
        (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1 << 16),
        (TAG_STRIP_OFFSETS, TYPE_LONG, 1, pixel_off),
        (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1 << 16),
        (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 2),
        (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, (u16_pixels.len() * 2) as u32),
        (TAG_SAMPLE_FORMAT, TYPE_SHORT, 1, 1 << 16),
        (TAG_GDAL_NODATA, TYPE_ASCII, 2, nodata_inline),
    ];
    be_classic.extend_from_slice(&num_entries.to_be_bytes());
    for &(tag, typ, cnt, val) in entries {
        be_classic.extend_from_slice(&tag.to_be_bytes());
        be_classic.extend_from_slice(&typ.to_be_bytes());
        be_classic.extend_from_slice(&cnt.to_be_bytes());
        be_classic.extend_from_slice(&val.to_be_bytes());
    }
    be_classic.extend_from_slice(&0u32.to_be_bytes()); // next IFD = 0
    for px in u16_pixels {
        be_classic.extend_from_slice(&px.to_be_bytes());
    }

    let idx = parse_cog(&be_classic).expect("parse BE classic TIFF");
    assert_eq!(idx.byte_order, ByteOrder::Big);
    assert!(!idx.is_bigtiff);
    assert_eq!(idx.typed_nodata(SampleType::Uint16), Some(SampleValue::U16(0)));
    let blk = idx
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .expect("populated strip");
    let band = blk.decode_from_slice(&be_classic).unwrap();
    assert_eq!(band.len(), 8);
    for (i, &want) in u16_pixels.iter().enumerate() {
        let s = band.sample(i).unwrap();
        assert_eq!(s.value, SampleValue::U16(want));
        assert_eq!(s.valid, want != 0);
    }

    // 2. Big-Endian ("MM") BigTIFF (magic=43) 4x2 Float32 stripped TIFF with GDAL_NODATA = "-9999"
    let f32_pixels: [f32; 8] = [1.5, -9999.0, 2.25, -0.5, 42.0, 0.0, -9999.0, 100.75];
    let mut be_big = Vec::new();
    be_big.extend_from_slice(b"MM");
    be_big.extend_from_slice(&43u16.to_be_bytes());
    be_big.extend_from_slice(&8u16.to_be_bytes()); // offset byte size
    be_big.extend_from_slice(&0u16.to_be_bytes()); // reserved
    be_big.extend_from_slice(&16u64.to_be_bytes()); // first IFD offset
    let big_entries_count: u64 = 11;
    let big_pixel_off = 16 + 8 + big_entries_count * 20 + 8;
    let nodata_big = u64::from_be_bytes([b'-', b'9', b'9', b'9', b'9', 0, 0, 0]);
    let big_entries: &[(u16, u16, u64, u64)] = &[
        (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4u64 << 32),
        (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 2u64 << 32),
        (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 32u64 << 48),
        (TAG_COMPRESSION, TYPE_SHORT, 1, 1u64 << 48),
        (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1u64 << 48),
        (TAG_STRIP_OFFSETS, TYPE_LONG8, 1, big_pixel_off),
        (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1u64 << 48),
        (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 2u64 << 32),
        (TAG_STRIP_BYTE_COUNTS, TYPE_LONG8, 1, (f32_pixels.len() * 4) as u64),
        (TAG_SAMPLE_FORMAT, TYPE_SHORT, 1, 3u64 << 48),
        (TAG_GDAL_NODATA, TYPE_ASCII, 6, nodata_big),
    ];
    be_big.extend_from_slice(&big_entries_count.to_be_bytes());
    for &(tag, typ, cnt, val) in big_entries {
        be_big.extend_from_slice(&tag.to_be_bytes());
        be_big.extend_from_slice(&typ.to_be_bytes());
        be_big.extend_from_slice(&cnt.to_be_bytes());
        be_big.extend_from_slice(&val.to_be_bytes());
    }
    be_big.extend_from_slice(&0u64.to_be_bytes()); // next IFD = 0
    for px in f32_pixels {
        be_big.extend_from_slice(&px.to_be_bytes());
    }

    let big_idx = parse_cog(&be_big).expect("parse BE BigTIFF");
    assert_eq!(big_idx.byte_order, ByteOrder::Big);
    assert!(big_idx.is_bigtiff);
    assert_eq!(
        big_idx.typed_nodata(SampleType::Float32),
        Some(SampleValue::F32(-9999.0))
    );
    let big_blk = big_idx
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .expect("populated BigTIFF strip");
    let big_band = big_blk.decode_from_slice(&be_big).unwrap();
    assert_eq!(big_band.sample_type(), SampleType::Float32);
    for (i, &want) in f32_pixels.iter().enumerate() {
        let s = big_band.sample(i).unwrap();
        assert_eq!(s.value, SampleValue::F32(want));
        assert_eq!(s.valid, want != -9999.0);
    }
}

#[test]
fn uncompressed_ycbcr_1x1_decodes_bt601_and_rejects_unsupported_subsampling_1698() {
    use cogzilla_raster::{BandIndex, SampleValue};

    fn build_ycbcr_tiff(
        compression: u16,
        subsampling: Option<[u16; 2]>,
        pixels: &[u8],
    ) -> Vec<u8> {
        let mut b = crate::fixture::RawTiffBuilder::new(2, 1)
            .bands(3)
            .compression(compression)
            .photometric(6)
            .sample_format(1)
            .tiled(2, 1)
            .pixels_bytes(pixels.to_vec());
        if let Some(sub) = subsampling {
            b = b.extra_tag(
                TAG_YCBCR_SUBSAMPLING,
                TYPE_SHORT,
                2,
                sub.iter().flat_map(|v| v.to_le_bytes()).collect(),
            );
        }
        b.build()
    }

    // 1. 1x1 uncompressed YCbCr:
    //    Pixel 0: neutral chroma Y=100, Cb=128, Cr=128 -> R=100, G=100, B=100
    //    Pixel 1: red-ish Y=76, Cb=85, Cr=255 -> R=254, G=0, B=0 (ITU-R BT.601 / libtiff)
    let ycbcr_pixels = [100u8, 128, 128, 76, 85, 255];
    let tiff_1x1 = build_ycbcr_tiff(1, Some([1, 1]), &ycbcr_pixels);
    let idx = parse_cog(&tiff_1x1).expect("1x1 uncompressed YCbCr must parse");
    assert_eq!(idx.full_res().photometric, 6);

    let r = idx
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&tiff_1x1)
        .unwrap();
    let g = idx
        .block(0, (0, 0), BandIndex::new(2).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&tiff_1x1)
        .unwrap();
    let b = idx
        .block(0, (0, 0), BandIndex::new(3).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&tiff_1x1)
        .unwrap();

    // Neutral chroma pixel 0 -> R=G=B=Y=100 (NOT raw [100, 128, 128]!)
    assert_eq!(r.sample(0).unwrap().value, SampleValue::U8(100));
    assert_eq!(g.sample(0).unwrap().value, SampleValue::U8(100));
    assert_eq!(b.sample(0).unwrap().value, SampleValue::U8(100));

    // Chromatic pixel 1 -> R=254, G=0, B=0
    assert_eq!(r.sample(1).unwrap().value, SampleValue::U8(254));
    assert_eq!(g.sample(1).unwrap().value, SampleValue::U8(0));
    assert_eq!(b.sample(1).unwrap().value, SampleValue::U8(0));

    // 2. Uncompressed YCbCr with explicit 2x2 subsampling OR omitted tag (default [2, 2]) is rejected.
    let tiff_2x2 = build_ycbcr_tiff(1, Some([2, 2]), &ycbcr_pixels);
    assert!(matches!(
        parse_cog(&tiff_2x2),
        Err(TiffError::UnsupportedPhotometric { code: 6, .. })
    ));
    let tiff_default = build_ycbcr_tiff(1, None, &ycbcr_pixels);
    assert!(matches!(
        parse_cog(&tiff_default),
        Err(TiffError::UnsupportedPhotometric { code: 6, .. })
    ));

    // 3. JPEG YCbCr with omitted/2x2 subsampling continues to parse cleanly.
    let tiff_jpeg = build_ycbcr_tiff(7, Some([2, 2]), &ycbcr_pixels);
    let idx_jpeg = parse_cog(&tiff_jpeg).expect("JPEG YCbCr with 2x2 subsampling must parse");
    assert_eq!(idx_jpeg.full_res().compression, Compression::Jpeg);
    assert_eq!(idx_jpeg.full_res().photometric, 6);
}

#[test]
fn uncompressed_ycbcr_1x1_respects_reference_black_white_and_coefficients_1698() {
    use cogzilla_raster::{BandIndex, SampleValue};

    fn build_ycbcr_with_tags(
        pixels: &[u8],
        coeffs: Option<[(u32, u32); 3]>,
        rbw: Option<[(u32, u32); 6]>,
    ) -> Vec<u8> {
        let rat_bytes = |pairs: &[(u32, u32)]| -> Vec<u8> {
            pairs.iter().flat_map(|&(n, d)| [n.to_le_bytes(), d.to_le_bytes()]).flatten().collect()
        };
        let mut b = crate::fixture::RawTiffBuilder::new(2, 1)
            .bands(3)
            .photometric(6)
            .sample_format(1)
            .tiled(2, 1)
            .pixels_bytes(pixels.to_vec())
            .extra_tag(TAG_YCBCR_SUBSAMPLING, TYPE_SHORT, 2, [1u16, 1].iter().flat_map(|v| v.to_le_bytes()).collect());
        if let Some(c) = coeffs {
            b = b.extra_tag(TAG_YCBCR_COEFFICIENTS, TYPE_RATIONAL, 3, rat_bytes(&c));
        }
        if let Some(r) = rbw {
            b = b.extra_tag(TAG_REFERENCE_BLACK_WHITE, TYPE_RATIONAL, 6, rat_bytes(&r));
        }
        b.build()
    }

    // Studio-swing ReferenceBlackWhite = [16, 235, 128, 240, 128, 240]:
    // Pixel 0: [16, 128, 128] -> RGB [0, 0, 0]
    // Pixel 1: [235, 128, 128] -> RGB [255, 255, 255]
    let studio_rbw = [(16, 1), (235, 1), (128, 1), (240, 1), (128, 1), (240, 1)];
    let tiff = build_ycbcr_with_tags(&[16, 128, 128, 235, 128, 128], None, Some(studio_rbw));
    let idx = parse_cog(&tiff).expect("parse studio-swing YCbCr");
    let r = idx
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&tiff)
        .unwrap();
    let g = idx
        .block(0, (0, 0), BandIndex::new(2).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&tiff)
        .unwrap();
    let b = idx
        .block(0, (0, 0), BandIndex::new(3).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&tiff)
        .unwrap();
    assert_eq!(r.sample(0).unwrap().value, SampleValue::U8(0));
    assert_eq!(g.sample(0).unwrap().value, SampleValue::U8(0));
    assert_eq!(b.sample(0).unwrap().value, SampleValue::U8(0));
    assert_eq!(r.sample(1).unwrap().value, SampleValue::U8(255));
    assert_eq!(g.sample(1).unwrap().value, SampleValue::U8(255));
    assert_eq!(b.sample(1).unwrap().value, SampleValue::U8(255));

    // Degenerate ReferenceBlackWhite (refWhite <= refBlack) is cleanly rejected.
    let bad_rbw = [(16, 1), (16, 1), (128, 1), (240, 1), (128, 1), (240, 1)];
    let bad_tiff = build_ycbcr_with_tags(&[16, 128, 128, 235, 128, 128], None, Some(bad_rbw));
    assert!(matches!(
        parse_cog(&bad_tiff),
        Err(TiffError::UnsupportedPhotometric { code: 6, .. })
    ));
}

#[test]
fn abbreviated_jpeg_tables_retained_bytes_match_metadata_budget_accounting_1698() {
    let fake_tables = vec![0xABu8; 4096];
    let buf = crate::fixture::RawTiffBuilder::new(16, 16)
        .bands(4)
        .compression(7) // JPEG
        .photometric(2) // RGB
        .extra_samples(2)
        .tiled(16, 16)
        .extra_tag(TAG_JPEG_TABLES, TYPE_UNDEFINED, fake_tables.len() as u32, fake_tables.clone())
        .pixels_bytes(vec![0xFF, 0xD8, 0xFF, 0xD9])
        .build();

    let idx = parse_cog(&buf).expect("parse abbreviated JPEG TIFF");
    let ifd = idx.full_res();
    let expected_retained = std::mem::size_of::<u64>() // 1 tile offset
        + std::mem::size_of::<u32>() // 1 tile byte count
        + 2 * std::mem::size_of::<u16>() // extra_samples in IfdMeta + BlockLayout
        + 2 * fake_tables.len(); // jpeg_tables in IfdMeta + BlockLayout
    assert_eq!(ifd.retained_meta_bytes(), expected_retained);
    assert_eq!(ifd.jpeg_tables.as_deref(), Some(fake_tables.as_slice()));
    assert_eq!(ifd.layout.jpeg_tables.as_deref(), Some(fake_tables.as_slice()));

    // Seed CogParseState's metadata budget so one JPEG-table copy would fit, but retaining the
    // second copy in BlockLayout crosses MAX_COG_METADATA_BYTES and fails cleanly.
    let reader = Reader {
        backing: Backing::Contiguous(&buf),
        bo: ByteOrder::Little,
    };
    let (parsed_entries, _next_ifd) =
        parse_ifd_entries(&reader, 8, false).expect("parse IFD entries");
    let mut exact_state = CogParseState::new();
    exact_state.total_meta_bytes = MAX_COG_METADATA_BYTES - expected_retained;
    parse_single_ifd(&reader, 8, &parsed_entries, &mut exact_state)
        .expect("exact retained_meta_bytes budget should succeed");

    let mut over_state = CogParseState::new();
    over_state.total_meta_bytes =
        MAX_COG_METADATA_BYTES - (expected_retained - fake_tables.len());
    let err = parse_single_ifd(&reader, 8, &parsed_entries, &mut over_state)
        .expect_err("retaining the second JPEG-table copy must cross the metadata budget");
    assert!(
        matches!(err, TiffError::Corrupt(msg) if msg.contains("64 MiB limit")),
        "expected metadata-budget error, got {err:?}"
    );
}

fn parse_single_ifd(
    r: &Reader<'_>,
    current_ifd_offset: u64,
    entries: &[TagEntry],
    state: &mut CogParseState,
) -> Result<(), TiffError> {
    let raw = decode_ifd_tags(r, entries, state, state.ifds.is_empty(), None)?;
    finalize_single_ifd(r.bo, current_ifd_offset, raw, state)
}
