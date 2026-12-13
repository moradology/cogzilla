//! Cross-surface canonical option parity integration tests (Part of #973).
//!
//! Verifies that:
//! 1. Every canonical variant of `ResampleMode`, `ColormapName`, `OutputFormat`,
//!    `TilerOutputFormat`, and `Selection` round-trips cleanly through
//!    `Display` / `as_str()` -> `FromStr`.
//! 2. `cogzilla-api`'s HTTP query parser accepts every canonical name and
//!    documented TiTiler-compatible alias across `resampling`/`resample`/`reproject`,
//!    `colormap`/`colormap_name`, `format`/`f`/`tile_format`, and `pixel_selection`,
//!    and rejects unknown/blank values cleanly with 4xx (no silent fallback).
//! 3. Case-insensitivity and whitespace trimming behave consistently between
//!    canonical Rust `FromStr` parsers and HTTP query parameters.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_api::api::parsing::parse_pixel_selection;
use cogzilla_api::{Api, InMemoryCatalog, SceneEntry, TileEngine, wgs84_bbox_to_3857};
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode, parse_catalog_name};
use cogzilla_tiff::geotiff::{GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f64};
use cogzilla_tiler::COLORMAP_CATALOG_NAMES;
use cogzilla_tiler::SampleType;
use cogzilla_tiler::Selection;
use cogzilla_tiler::plan::TilerOutputFormat;
use http_body_util::{BodyExt, Empty};
use hyper::header::CONTENT_TYPE;
use hyper::{Request, StatusCode};

static FIXTURE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Minimal RAII GeoTIFF fixture written to the OS temp directory and removed on drop.
struct TempGeoTiff {
    path: PathBuf,
}

impl TempGeoTiff {
    fn create_uint8_wgs84() -> Self {
        let width = 16u32;
        let height = 16u32;
        let mut pixels = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                pixels.push(((x * 16 + y) % 250 + 5) as f64);
            }
        }
        let tif_bytes = write_geotiff_typed_f64(
            &pixels,
            1,
            SampleType::Uint8,
            GeoTiffGridSpec::uncompressed(width, height, [-10.0, 40.0, -9.0, 41.0], 4326, false),
        );
        let id = FIXTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cogzilla_options_parity_973_{}_{}.tif",
            std::process::id(),
            id
        ));
        std::fs::write(&path, tif_bytes.as_ref()).expect("write temp GeoTIFF fixture");
        Self { path }
    }

    fn create_constant_uint8_wgs84(value: u8) -> Self {
        let width = 16u32;
        let height = 16u32;
        let pixels = vec![f64::from(value); (width * height) as usize];
        let tif_bytes = write_geotiff_typed_f64(
            &pixels,
            1,
            SampleType::Uint8,
            GeoTiffGridSpec::uncompressed(width, height, [-10.0, 40.0, -9.0, 41.0], 4326, false),
        );
        let id = FIXTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cogzilla_options_parity_973_{}_{}.tif",
            std::process::id(),
            id
        ));
        std::fs::write(&path, tif_bytes.as_ref()).expect("write temp GeoTIFF fixture");
        Self { path }
    }

    fn url(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }
}

impl Drop for TempGeoTiff {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn test_api_with_mosaic(cog_url: &str) -> Api {
    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
    let catalog = InMemoryCatalog::new(vec![SceneEntry {
        uri: cog_url.to_string(),
        bbox_3857: wgs84_bbox_to_3857([-10.0, 40.0, -9.0, 41.0]),
        priority: 1,
    }]);
    engine.register_catalog("parity", Arc::new(catalog));
    Api::new(engine)
}

async fn get_status_ct_and_body(api: &Api, uri: &str) -> (StatusCode, String, Bytes) {
    let req = Request::builder()
        .uri(uri)
        .body(Empty::<Bytes>::new())
        .unwrap_or_else(|e| panic!("build request for '{uri}': {e}"));
    let resp = api.handle(req).await;
    let status = resp.status();
    let ct = resp
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let body = resp
        .into_body()
        .collect()
        .await
        .expect("collect response body")
        .to_bytes();
    (status, ct, body)
}

async fn get_status_and_ct(api: &Api, uri: &str) -> (StatusCode, String) {
    let (status, ct, _) = get_status_ct_and_body(api, uri).await;
    (status, ct)
}

fn assert_client_error(status: StatusCode, context: &str) {
    assert!(
        status == StatusCode::BAD_REQUEST || status == StatusCode::UNPROCESSABLE_ENTITY,
        "expected 400 or 422 for {context}, got {status}"
    );
}

// ============================================================================
// 1. Canonical enum enumeration + Display / as_str() -> FromStr round-trips
// ============================================================================

const ALL_RESAMPLE_MODES: &[ResampleMode] = &[
    ResampleMode::Nearest,
    ResampleMode::Bilinear,
    ResampleMode::Cubic,
    ResampleMode::CubicSpline,
    ResampleMode::Lanczos,
    ResampleMode::Average,
    ResampleMode::Mode,
    ResampleMode::Gauss,
    ResampleMode::Rms,
    ResampleMode::Min,
    ResampleMode::Max,
    ResampleMode::Med,
    ResampleMode::Q1,
    ResampleMode::Q3,
    ResampleMode::Sum,
];

#[test]
fn canonical_resample_mode_roundtrip_aliases_case_whitespace_and_rejections() {
    // Exhaustive compile-time guard: fails to compile if a new ResampleMode variant is added.
    for &mode in ALL_RESAMPLE_MODES {
        let expected_canonical = match mode {
            ResampleMode::Nearest => "nearest",
            ResampleMode::Bilinear => "bilinear",
            ResampleMode::Cubic => "cubic",
            ResampleMode::CubicSpline => "cubic_spline",
            ResampleMode::Lanczos => "lanczos",
            ResampleMode::Average => "average",
            ResampleMode::Mode => "mode",
            ResampleMode::Gauss => "gauss",
            ResampleMode::Rms => "rms",
            ResampleMode::Min => "min",
            ResampleMode::Max => "max",
            ResampleMode::Med => "med",
            ResampleMode::Q1 => "q1",
            ResampleMode::Q3 => "q3",
            ResampleMode::Sum => "sum",
        };
        assert_eq!(mode.as_str(), expected_canonical);
        assert_eq!(mode.to_string(), expected_canonical);
        assert_eq!(
            expected_canonical.parse::<ResampleMode>().ok(),
            Some(mode),
            "canonical round-trip failed for {expected_canonical}"
        );

        // Case-insensitivity and whitespace trimming.
        let upper = expected_canonical.to_ascii_uppercase();
        assert_eq!(
            upper.parse::<ResampleMode>().ok(),
            Some(mode),
            "uppercase '{upper}'"
        );
        let padded = format!("  \t{expected_canonical}\n ");
        assert_eq!(
            padded.parse::<ResampleMode>().ok(),
            Some(mode),
            "trimmed '{padded}'"
        );
    }

    // Documented FromStr aliases.
    for (alias, expected) in [
        ("near", ResampleMode::Nearest),
        ("NEAR", ResampleMode::Nearest),
        (" linear ", ResampleMode::Bilinear),
        ("cubicspline", ResampleMode::CubicSpline),
        ("CubicSpline", ResampleMode::CubicSpline),
        ("avg", ResampleMode::Average),
        ("median", ResampleMode::Med),
    ] {
        assert_eq!(
            alias.parse::<ResampleMode>().ok(),
            Some(expected),
            "alias '{alias}'"
        );
    }

    // Reject unknown and blank values cleanly.
    for invalid in [
        "",
        "   ",
        "\t\n",
        "bogus",
        "bicubic",
        "nearest_neighbor",
        "mean",
    ] {
        assert!(
            invalid.parse::<ResampleMode>().is_err(),
            "expected ResampleMode::from_str to reject '{invalid}'"
        );
    }
}

#[test]
fn canonical_colormap_name_roundtrip_aliases_case_whitespace_and_rejections() {
    assert!(!COLORMAP_CATALOG_NAMES.is_empty());

    // Every catalog entry round-trips identically through FromStr, as_str(), and Display.
    for &canonical in COLORMAP_CATALOG_NAMES {
        let cm: ColormapName = canonical
            .parse()
            .unwrap_or_else(|e| panic!("canonical catalog parse '{canonical}': {e}"));
        assert_eq!(cm.as_str(), canonical);
        assert_eq!(cm.to_string(), canonical);
        assert_eq!(
            canonical.parse::<ColormapName>().ok(),
            Some(cm),
            "canonical catalog round-trip '{canonical}'"
        );
    }

    assert_eq!(ColormapName::Grayscale.as_str(), "grayscale");
    assert_eq!(ColormapName::Viridis.as_str(), "viridis");

    // Named constants + documented aliases (FromStr round-trips "grayscale" to the identity ramp).
    let gray_catalog = "gray".parse::<ColormapName>().expect("gray catalog entry");
    for (name, expected) in [
        ("viridis", ColormapName::Viridis),
        ("magma", ColormapName::Magma),
        ("plasma", ColormapName::Plasma),
        ("inferno", ColormapName::Inferno),
        ("turbo", ColormapName::Turbo),
        ("terrain", ColormapName::Terrain),
        ("coolwarm", ColormapName::Coolwarm),
        ("rdylgn", ColormapName::Ndvi),
        ("ndvi", ColormapName::Ndvi),
        ("gray", gray_catalog),
        ("grey", gray_catalog),
        ("grayscale", ColormapName::Grayscale),
    ] {
        assert_eq!(
            name.parse::<ColormapName>().ok(),
            Some(expected),
            "name '{name}'"
        );
        assert_eq!(
            format!("  {} \t", name.to_ascii_uppercase())
                .parse::<ColormapName>()
                .ok(),
            Some(expected),
            "case+whitespace '{name}'"
        );
    }

    // TiTiler catalog lookup maps "grayscale" and "grey" to the catalog `gray` entry and
    // rejects surrounding whitespace.
    for (name, expected) in [
        ("gray", gray_catalog),
        ("grey", gray_catalog),
        ("grayscale", gray_catalog),
        ("Grayscale", gray_catalog),
        ("GREY", gray_catalog),
        ("ndvi", ColormapName::Ndvi),
    ] {
        assert_eq!(
            parse_catalog_name(name),
            Some(expected),
            "catalog name '{name}'"
        );
    }
    assert_eq!(parse_catalog_name(" grayscale"), None);
    assert_eq!(parse_catalog_name("viridis "), None);

    // Reject unknown and blank values cleanly.
    for invalid in ["", "   ", "\n", "not_a_colormap", "viridis_extra", "rgb"] {
        assert!(
            invalid.parse::<ColormapName>().is_err(),
            "expected ColormapName::from_str to reject '{invalid}'"
        );
    }
}

#[test]
fn canonical_output_format_and_tiler_output_format_roundtrip_and_rejections() {
    let all_output_formats: &[OutputFormat] = &[
        OutputFormat::Png,
        OutputFormat::Webp {
            quality: Some(82.0),
        },
        OutputFormat::Jpeg { quality: 85 },
        #[cfg(feature = "avif-encode")]
        OutputFormat::Avif {
            quality: 65,
            speed: 8,
        },
        #[cfg(all(feature = "jxl-encode", not(target_arch = "wasm32")))]
        OutputFormat::jxl(None, true),
        OutputFormat::RawF32,
        OutputFormat::RawF64,
        OutputFormat::Npy,
        OutputFormat::NpyF64,
        OutputFormat::RawRgba,
    ];

    for &fmt in all_output_formats {
        let expected_canonical = match fmt {
            OutputFormat::Png => "png",
            OutputFormat::Webp { .. } => "webp",
            OutputFormat::Jpeg { .. } => "jpeg",
            OutputFormat::Avif { .. } => "avif",
            OutputFormat::Jxl { .. } => "jxl",
            OutputFormat::RawF32 => "raw_f32",
            OutputFormat::RawF64 => "raw_f64",
            OutputFormat::Npy => "npy",
            OutputFormat::NpyF64 => "npy_f64",
            OutputFormat::RawRgba => "raw_rgba",
        };
        assert_eq!(fmt.as_str(), expected_canonical);
        assert_eq!(fmt.to_string(), expected_canonical);

        let parsed = expected_canonical
            .parse::<OutputFormat>()
            .unwrap_or_else(|e| {
                panic!("OutputFormat::from_str('{expected_canonical}') failed: {e}")
            });
        assert_eq!(parsed.as_str(), expected_canonical);

        let padded_upper = format!("  {} \n", expected_canonical.to_ascii_uppercase());
        let parsed_padded = padded_upper
            .parse::<OutputFormat>()
            .unwrap_or_else(|e| panic!("OutputFormat::from_str('{padded_upper}') failed: {e}"));
        assert_eq!(parsed_padded.as_str(), expected_canonical);
    }

    // Documented OutputFormat alias.
    assert_eq!(
        "  JPG "
            .parse::<OutputFormat>()
            .map(OutputFormat::as_str)
            .ok(),
        Some("jpeg")
    );

    // Exhaustive TilerOutputFormat enumeration.
    let mut all_tiler_formats = vec![
        TilerOutputFormat::Auto,
        TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
        TilerOutputFormat::GeoJson,
        TilerOutputFormat::Mvt,
    ];
    for &fmt in all_output_formats {
        all_tiler_formats.push(TilerOutputFormat::Raster(fmt));
    }

    for tfmt in &all_tiler_formats {
        let expected_canonical = match tfmt {
            TilerOutputFormat::Auto => "auto",
            TilerOutputFormat::Raster(inner) => inner.as_str(),
            TilerOutputFormat::GeoTiff(_) => "geotiff",
            TilerOutputFormat::GeoJson => "geojson",
            TilerOutputFormat::Mvt => "mvt",
        };
        assert_eq!(tfmt.as_str(), expected_canonical);
        assert_eq!(tfmt.to_string(), expected_canonical);

        let parsed = expected_canonical
            .parse::<TilerOutputFormat>()
            .unwrap_or_else(|e| {
                panic!("TilerOutputFormat::from_str('{expected_canonical}') failed: {e}")
            });
        assert_eq!(parsed.as_str(), expected_canonical);

        let padded_upper = format!("\t {}  ", expected_canonical.to_ascii_uppercase());
        let parsed_padded = padded_upper
            .parse::<TilerOutputFormat>()
            .unwrap_or_else(|e| {
                panic!("TilerOutputFormat::from_str('{padded_upper}') failed: {e}")
            });
        assert_eq!(parsed_padded.as_str(), expected_canonical);
    }

    // Documented TilerOutputFormat aliases.
    for (alias, expected) in [
        ("jpg", "jpeg"),
        ("tif", "geotiff"),
        ("tiff", "geotiff"),
        ("TIF", "geotiff"),
        (" pbf ", "mvt"),
    ] {
        let parsed = alias
            .parse::<TilerOutputFormat>()
            .unwrap_or_else(|e| panic!("TilerOutputFormat alias '{alias}' failed: {e}"));
        assert_eq!(parsed.as_str(), expected, "alias '{alias}'");
    }

    // Reject unknown and blank values cleanly.
    for invalid in ["", "   ", "\t", "gif", "bmp", "jp2", "svg", "bogus"] {
        assert!(
            invalid.parse::<OutputFormat>().is_err(),
            "expected OutputFormat::from_str to reject '{invalid}'"
        );
        assert!(
            invalid.parse::<TilerOutputFormat>().is_err(),
            "expected TilerOutputFormat::from_str to reject '{invalid}'"
        );
    }
}

const ALL_NAMED_SELECTIONS: &[Selection] = &[
    Selection::First,
    Selection::Highest,
    Selection::Lowest,
    Selection::Mean,
    Selection::Median,
    Selection::Stdev,
    Selection::Count,
    Selection::LastBandLow,
    Selection::LastBandHigh,
    Selection::Iqr,
    Selection::Medoid,
    Selection::QualityHigh,
    Selection::QualityLow,
];

#[test]
fn canonical_selection_roundtrip_aliases_case_whitespace_and_rejections() {
    // Exhaustive compile-time guard covering every Selection variant including Percentile.
    for &sel in ALL_NAMED_SELECTIONS {
        let expected_canonical = match sel {
            Selection::First => "first",
            Selection::Highest => "highest",
            Selection::Lowest => "lowest",
            Selection::Mean => "mean",
            Selection::Median => "median",
            Selection::Stdev => "stdev",
            Selection::Count => "count",
            Selection::LastBandLow => "lastbandlow",
            Selection::LastBandHigh => "lastbandhigh",
            Selection::Iqr => "iqr",
            Selection::Medoid => "medoid",
            Selection::QualityHigh => "quality_high",
            Selection::QualityLow => "quality_low",
            Selection::Percentile(_) => unreachable!("percentiles tested below"),
        };
        assert_eq!(sel.name().as_ref(), expected_canonical);
        assert_eq!(sel.to_string(), expected_canonical);
        assert_eq!(expected_canonical.parse::<Selection>().ok(), Some(sel));
        assert_eq!(parse_pixel_selection(expected_canonical), Some(sel));

        let padded_upper = format!("  {}\t", expected_canonical.to_ascii_uppercase());
        assert_eq!(padded_upper.parse::<Selection>().ok(), Some(sel));
        assert_eq!(parse_pixel_selection(&padded_upper), Some(sel));
    }

    // Every valid percentile 1..=99 (p50 / percentile_50 canonicalizes to Selection::Median).
    for p in 1u8..=99 {
        let expected = if p == 50 {
            Selection::Median
        } else {
            Selection::Percentile(p)
        };
        let short = format!("p{p}");
        let long = format!("percentile_{p}");
        assert_eq!(Selection::Percentile(p).to_string(), short);
        assert_eq!(short.parse::<Selection>().ok(), Some(expected), "{short}");
        assert_eq!(long.parse::<Selection>().ok(), Some(expected), "{long}");
        assert_eq!(parse_pixel_selection(&short), Some(expected));
        assert_eq!(parse_pixel_selection(&long), Some(expected));
    }

    // Documented aliases.
    for (alias, expected) in [
        ("std", Selection::Stdev),
        (" STD ", Selection::Stdev),
        ("qualityhigh", Selection::QualityHigh),
        ("QUALITYLOW", Selection::QualityLow),
        ("PERCENTILE_25", Selection::Percentile(25)),
        ("  P50  ", Selection::Median),
    ] {
        assert_eq!(
            alias.parse::<Selection>().ok(),
            Some(expected),
            "alias '{alias}'"
        );
        assert_eq!(
            parse_pixel_selection(alias),
            Some(expected),
            "parse_pixel_selection '{alias}'"
        );
    }

    // Reject unknown, blank, and out-of-range values cleanly.
    for invalid in [
        "",
        "   ",
        "\t",
        "stddev",
        "sum",
        "bogus",
        "p0",
        "p100",
        "p255",
        "p-1",
        "percentile_0",
        "percentile_100",
        "percentile_",
        "p",
    ] {
        assert!(
            invalid.parse::<Selection>().is_err(),
            "expected Selection::from_str to reject '{invalid}'"
        );
        assert_eq!(
            parse_pixel_selection(invalid),
            None,
            "expected parse_pixel_selection to reject '{invalid}'"
        );
    }
}

// ============================================================================
// 2. HTTP query parsing parity via Api::handle (no live sockets)
// ============================================================================

#[tokio::test]
async fn http_resampling_accepts_all_canonical_names_and_aliases_and_rejects_invalid() {
    let fixture = TempGeoTiff::create_uint8_wgs84();
    let url = fixture.url();
    let api = test_api_with_mosaic(&url);

    // Every canonical ResampleMode accepted across all three query keys: resampling, resample, reproject.
    for &mode in ALL_RESAMPLE_MODES {
        let name = mode.as_str();
        for key in ["resampling", "resample", "reproject"] {
            let uri = format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&{key}={name}");
            let (status, _) = get_status_and_ct(&api, &uri).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "canonical {key}={name} should succeed"
            );
        }
    }

    // TiTiler alias + case-insensitivity + whitespace trimming.
    for (key, raw) in [
        ("resampling", "cubicspline"),
        ("resample", "CubicSpline"),
        ("reproject", "CUBICSPLINE"),
        ("resampling", "BILINEAR"),
        ("resample", "Cubic_Spline"),
        ("reproject", "LANCZOS"),
        ("resampling", "%20bilinear%20"),
        ("resample", "+cubic+"),
        ("reproject", "%09nearest%09"),
    ] {
        let uri = format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&{key}={raw}");
        let (status, _) = get_status_and_ct(&api, &uri).await;
        assert_eq!(status, StatusCode::OK, "expected 200 for {key}={raw}");
    }

    // Reject unknown and blank values cleanly (no silent fallback to Nearest).
    for key in ["resampling", "resample", "reproject"] {
        for invalid in ["", "%20%20", "bogus", "bicubic"] {
            let uri = format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&{key}={invalid}");
            let (status, _) = get_status_and_ct(&api, &uri).await;
            assert_client_error(status, &format!("{key}={invalid}"));
        }
    }
}

#[tokio::test]
async fn http_colormap_accepts_all_canonical_names_and_aliases_and_rejects_invalid() {
    let fixture = TempGeoTiff::create_uint8_wgs84();
    let url = fixture.url();
    let api = test_api_with_mosaic(&url);

    // Every single one of the 211 canonical catalog colormaps is accepted by HTTP query parsing.
    for &name in COLORMAP_CATALOG_NAMES {
        let uri = format!("/cog/WebMercatorQuad/tilejson.json?url={url}&colormap_name={name}");
        let (status, _) = get_status_and_ct(&api, &uri).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "catalog colormap_name={name} should succeed"
        );
    }

    // Representative canonical names, aliases, case-insensitivity, and whitespace trimming
    // through both `colormap_name=` and `colormap=` on tile rendering.
    for key in ["colormap_name", "colormap"] {
        for raw in [
            "viridis",
            "magma",
            "plasma",
            "inferno",
            "turbo",
            "terrain",
            "coolwarm",
            "rdylgn",
            "ndvi",
            "gray",
            "grey",
            "grayscale",
            "VIRIDIS",
            "RdYlGn",
            "GRAYSCALE",
            "%20viridis%20",
            "+magma+",
            "%09terrain%09",
        ] {
            let uri = format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&{key}={raw}");
            let (status, _) = get_status_and_ct(&api, &uri).await;
            assert_eq!(status, StatusCode::OK, "expected 200 for {key}={raw}");
        }
    }

    // Reject unknown and blank values cleanly.
    for key in ["colormap_name", "colormap"] {
        for invalid in ["", "%20%20", "not_a_colormap", "bogus"] {
            let uri = format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&{key}={invalid}");
            let (status, _) = get_status_and_ct(&api, &uri).await;
            assert_client_error(status, &format!("{key}={invalid}"));
        }
    }
}

#[tokio::test]
async fn http_format_accepts_canonical_names_and_aliases_and_rejects_invalid() {
    let fixture = TempGeoTiff::create_uint8_wgs84();
    let url = fixture.url();
    let api = test_api_with_mosaic(&url);

    // Raster tile formats via both `format=` and `f=` (canonical + TiTiler aliases + case/whitespace).
    let raster_cases: &[(&str, &str)] = &[
        ("png", "image/png"),
        ("pngraw", "image/png"),
        ("webp", "image/webp"),
        ("jpeg", "image/jpeg"),
        ("jpg", "image/jpeg"),
        ("raw_f32", "application/octet-stream"),
        ("f32", "application/octet-stream"),
        ("bin", "application/octet-stream"),
        ("raw", "application/octet-stream"),
        ("npy", "application/x-binary"),
        ("geotiff", "image/tiff"),
        ("tif", "image/tiff"),
        ("tiff", "image/tiff"),
        ("PNG", "image/png"),
        ("WEBP", "image/webp"),
        ("JPEG", "image/jpeg"),
        ("GeoTIFF", "image/tiff"),
        ("RAW_F32", "application/octet-stream"),
        ("%20png%20", "image/png"),
        ("+webp+", "image/webp"),
        ("%20geotiff%20", "image/tiff"),
        ("%09npy%09", "application/x-binary"),
    ];

    for key in ["format", "f"] {
        for &(raw, expected_ct_prefix) in raster_cases {
            let uri = format!("/cog/tiles/WebMercatorQuad/0/0/0?url={url}&{key}={raw}");
            let (status, ct) = get_status_and_ct(&api, &uri).await;
            assert_eq!(status, StatusCode::OK, "expected 200 for {key}={raw}");
            assert!(
                ct.starts_with(expected_ct_prefix),
                "expected Content-Type starting with '{expected_ct_prefix}' for {key}={raw}, got '{ct}'"
            );
        }
    }

    // Vector formats via `format=` and `f=` on `/cog/contours`.
    for key in ["format", "f"] {
        for (raw, expected_ct_prefix) in [
            ("geojson", "application/geo+json"),
            ("GEOJSON", "application/geo+json"),
            ("%20geojson%20", "application/geo+json"),
            ("mvt", "application/vnd.mapbox-vector-tile"),
            ("pbf", "application/vnd.mapbox-vector-tile"),
            ("%20MVT%20", "application/vnd.mapbox-vector-tile"),
        ] {
            let uri = format!("/cog/contours?url={url}&bidx=1&increment=25&{key}={raw}");
            let (status, ct) = get_status_and_ct(&api, &uri).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "expected 200 for contours {key}={raw}"
            );
            assert!(
                ct.starts_with(expected_ct_prefix),
                "expected Content-Type starting with '{expected_ct_prefix}' for contours {key}={raw}, got '{ct}'"
            );
        }
    }

    // `tile_format=` on TileJSON accepts canonical names, aliases, case, and whitespace.
    for raw in [
        "png",
        "pngraw",
        "webp",
        "jpeg",
        "jpg",
        "raw_f32",
        "f32",
        "npy",
        "geotiff",
        "tif",
        "tiff",
        "geojson",
        "mvt",
        "pbf",
        "%20WEBP%20",
        "%20GeoTIFF%20",
    ] {
        let uri = format!("/cog/WebMercatorQuad/tilejson.json?url={url}&tile_format={raw}");
        let (status, _) = get_status_and_ct(&api, &uri).await;
        assert_eq!(status, StatusCode::OK, "expected 200 for tile_format={raw}");
    }

    // Reject unknown and blank values cleanly (no silent fallback to PNG).
    for key in ["format", "f"] {
        for invalid in ["", "%20%20", "gif", "bmp", "jp2", "bogus"] {
            let uri = format!("/cog/tiles/WebMercatorQuad/0/0/0?url={url}&{key}={invalid}");
            let (status, _) = get_status_and_ct(&api, &uri).await;
            assert_client_error(status, &format!("{key}={invalid}"));
        }
    }
    for invalid in ["", "%20%20", "gif", "bmp", "bogus"] {
        let uri = format!("/cog/WebMercatorQuad/tilejson.json?url={url}&tile_format={invalid}");
        let (status, _) = get_status_and_ct(&api, &uri).await;
        assert_client_error(status, &format!("tile_format={invalid}"));
    }

    // WMS GetCapabilities must not be broken by a blank/whitespace `format=%20` query param,
    // even while raster tile endpoints reject `format=` cleanly with 4xx above.
    let wms_uri = format!("/cog/wms?SERVICE=WMS&REQUEST=GetCapabilities&url={url}&format=%20");
    let (wms_status, wms_ct) = get_status_and_ct(&api, &wms_uri).await;
    assert_eq!(
        wms_status,
        StatusCode::OK,
        "WMS GetCapabilities with blank format=%20 should still return 200 XML"
    );
    assert!(
        wms_ct.contains("xml"),
        "expected XML Content-Type for WMS GetCapabilities, got '{wms_ct}'"
    );
}

#[tokio::test]
async fn http_pixel_selection_accepts_all_canonical_names_and_aliases_and_rejects_invalid() {
    let fixture = TempGeoTiff::create_uint8_wgs84();
    let url = fixture.url();
    let api = test_api_with_mosaic(&url);

    // Every canonical named Selection accepted on mosaic tilejson.
    for &sel in ALL_NAMED_SELECTIONS {
        let name = sel.name();
        let extra = if sel.requires_quality_expr() {
            "&quality_expr=b1"
        } else {
            ""
        };
        let uri =
            format!("/mosaic/parity/WebMercatorQuad/tilejson.json?pixel_selection={name}{extra}");
        let (status, _) = get_status_and_ct(&api, &uri).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "canonical pixel_selection={name} should succeed"
        );
    }

    // Percentiles (short + long), aliases, case-insensitivity, and whitespace trimming.
    for (raw, extra) in [
        ("p1", ""),
        ("p25", ""),
        ("p50", ""),
        ("p99", ""),
        ("percentile_1", ""),
        ("percentile_25", ""),
        ("percentile_50", ""),
        ("percentile_99", ""),
        ("std", ""),
        ("STD", ""),
        ("qualityhigh", "&quality_expr=b1"),
        ("qualitylow", "&quality_expr=b1"),
        ("MEDIAN", ""),
        ("StDev", ""),
        ("LastBandLow", ""),
        ("LASTBANDHIGH", ""),
        ("QUALITY_HIGH", "&quality_expr=b1"),
        ("PERCENTILE_75", ""),
        ("%20mean%20", ""),
        ("+std+", ""),
        ("%09median%09", ""),
    ] {
        let uri =
            format!("/mosaic/parity/WebMercatorQuad/tilejson.json?pixel_selection={raw}{extra}");
        let (status, _) = get_status_and_ct(&api, &uri).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "expected 200 for pixel_selection={raw}"
        );
    }

    // Verify end-to-end mosaic tile rendering also accepts canonical + padded values.
    for raw in ["first", "mean", "median", "std", "%20MEAN%20", "p50"] {
        let uri = format!("/mosaic/parity/tiles/WebMercatorQuad/0/0/0.png?pixel_selection={raw}");
        let (status, _) = get_status_and_ct(&api, &uri).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "expected 200 on mosaic tile for pixel_selection={raw}"
        );
    }

    // Prove padded `pixel_selection=%20MEAN%20` actually executes `Selection::Mean` (and does
    // not silently fall back to `Selection::First`): two overlapping constant scenes with pixel
    // values 10 and 30 must yield 20.0 under `%20MEAN%20` vs 10.0 (or 30.0) under `first`.
    let scene_10 = TempGeoTiff::create_constant_uint8_wgs84(10);
    let scene_30 = TempGeoTiff::create_constant_uint8_wgs84(30);
    let mean_engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
    let bbox_3857 = wgs84_bbox_to_3857([-10.0, 40.0, -9.0, 41.0]);
    mean_engine.register_catalog(
        "parity_mean",
        Arc::new(InMemoryCatalog::new(vec![
            SceneEntry {
                uri: scene_10.url(),
                bbox_3857,
                priority: 10,
            },
            SceneEntry {
                uri: scene_30.url(),
                bbox_3857,
                priority: 1,
            },
        ])),
    );
    let mean_api = Api::new(mean_engine);

    let decode_finite_f32s = |body: &Bytes| -> Vec<f32> {
        assert_eq!(
            body.len() % 4,
            0,
            "raw f32 tile length must be a multiple of 4"
        );
        body.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect()
    };

    let (first_status, _, first_body) = get_status_ct_and_body(
        &mean_api,
        "/mosaic/parity_mean/tiles/WebMercatorQuad/8/121/96.f32?pixel_selection=first",
    )
    .await;
    assert_eq!(
        first_status,
        StatusCode::OK,
        "first tile failed: {}",
        String::from_utf8_lossy(&first_body)
    );
    let first_vals = decode_finite_f32s(&first_body);
    assert!(
        !first_vals.is_empty(),
        "expected non-empty pixels for first"
    );
    assert!(
        first_vals
            .iter()
            .all(|&v| (v - 10.0).abs() < 1e-3 || (v - 30.0).abs() < 1e-3),
        "expected Selection::First to pick a single scene (10 or 30), got {:?}",
        &first_vals[..first_vals.len().min(8)]
    );

    let (mean_status, _, mean_body) = get_status_ct_and_body(
        &mean_api,
        "/mosaic/parity_mean/tiles/WebMercatorQuad/8/121/96.f32?pixel_selection=%20MEAN%20",
    )
    .await;
    assert_eq!(
        mean_status,
        StatusCode::OK,
        "mean tile failed: {}",
        String::from_utf8_lossy(&mean_body)
    );
    let mean_vals = decode_finite_f32s(&mean_body);
    assert!(
        !mean_vals.is_empty(),
        "expected non-empty pixels for padded MEAN"
    );
    assert!(
        mean_vals.iter().all(|&v| (v - 20.0).abs() < 1e-3),
        "expected padded pixel_selection=%20MEAN%20 to average 10 and 30 to 20.0, got {:?}",
        &mean_vals[..mean_vals.len().min(8)]
    );

    // Percent-encoded/padded temporal override `pixel_selection_a` is accepted and invalid values rejected.
    for raw in ["%20MEAN%20", "+std+", "%09p25%09"] {
        let uri = format!("/mosaic/parity/WebMercatorQuad/tilejson.json?pixel_selection_a={raw}");
        let (status, _) = get_status_and_ct(&api, &uri).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "expected 200 for pixel_selection_a={raw}"
        );
    }
    for invalid in ["", "%20%20", "bogus"] {
        let uri =
            format!("/mosaic/parity/WebMercatorQuad/tilejson.json?pixel_selection_a={invalid}");
        let (status, _) = get_status_and_ct(&api, &uri).await;
        assert_client_error(status, &format!("pixel_selection_a={invalid}"));
    }

    // Reject unknown, blank, and out-of-range values cleanly (no silent fallback to First).
    for invalid in [
        "",
        "%20%20",
        "bogus",
        "stddev",
        "sum",
        "p0",
        "p100",
        "percentile_0",
        "percentile_100",
    ] {
        let uri =
            format!("/mosaic/parity/tiles/WebMercatorQuad/0/0/0.png?pixel_selection={invalid}");
        let (status, _) = get_status_and_ct(&api, &uri).await;
        assert_client_error(status, &format!("pixel_selection={invalid}"));
    }
}

// ============================================================================
// 3. Per-surface canonical option-name parity table (#973)
// ============================================================================

#[tokio::test]
async fn http_canonical_option_names_table_parity_973() {
    use cogzilla_tiler::CANONICAL_OPTION_NAMES;
    use std::collections::HashSet;

    assert!(
        !CANONICAL_OPTION_NAMES.is_empty(),
        "CANONICAL_OPTION_NAMES must not be empty"
    );
    let mut seen_concepts = HashSet::new();
    let mut seen_canonicals = HashSet::new();
    for spec in CANONICAL_OPTION_NAMES {
        assert!(
            seen_concepts.insert(spec.concept),
            "duplicate concept '{}' in CANONICAL_OPTION_NAMES",
            spec.concept
        );
        assert!(
            seen_canonicals.insert(spec.canonical),
            "duplicate canonical name '{}' in CANONICAL_OPTION_NAMES",
            spec.canonical
        );
    }

    let fixture = TempGeoTiff::create_uint8_wgs84();
    let url = fixture.url();
    let api = test_api_with_mosaic(&url);

    for spec in CANONICAL_OPTION_NAMES {
        match spec.concept {
            "bands" => {
                assert_eq!(spec.canonical, "bidx");
                for key in [spec.canonical, "indexes"] {
                    let uri = format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&{key}=1");
                    let (status, _) = get_status_and_ct(&api, &uri).await;
                    assert_eq!(status, StatusCode::OK, "HTTP bands key '{key}' failed");
                }
            }
            "resampling" => {
                assert_eq!(spec.canonical, "resampling");
                for key in [spec.canonical, "resample"] {
                    let uri =
                        format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&{key}=bilinear");
                    let (status, _) = get_status_and_ct(&api, &uri).await;
                    assert_eq!(status, StatusCode::OK, "HTTP resampling key '{key}' failed");
                }
                // HTTP distinguishes read/overview `resampling` from warp-stage `reproject`,
                // so both may be supplied together with different values without conflict.
                let combined_uri = format!(
                    "/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&{}=bilinear&reproject=cubic",
                    spec.canonical
                );
                let (status, _) = get_status_and_ct(&api, &combined_uri).await;
                assert_eq!(
                    status,
                    StatusCode::OK,
                    "HTTP should accept distinct resampling and reproject values together"
                );
            }
            "colormap" => {
                assert_eq!(spec.canonical, "colormap_name");
                for key in [spec.canonical, "colormap"] {
                    let uri =
                        format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&{key}=viridis");
                    let (status, _) = get_status_and_ct(&api, &uri).await;
                    assert_eq!(status, StatusCode::OK, "HTTP colormap key '{key}' failed");
                }
            }
            "rescale" => {
                assert_eq!(spec.canonical, "rescale");
                let uri = format!(
                    "/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&{}=0,255",
                    spec.canonical
                );
                let (status, _) = get_status_and_ct(&api, &uri).await;
                assert_eq!(status, StatusCode::OK, "HTTP rescale key failed");
            }
            "nodata" => {
                assert_eq!(spec.canonical, "nodata");
                let uri = format!(
                    "/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&{}=0",
                    spec.canonical
                );
                let (status, _) = get_status_and_ct(&api, &uri).await;
                assert_eq!(status, StatusCode::OK, "HTTP nodata key failed");
            }
            "return_mask" => {
                assert_eq!(spec.canonical, "return_mask");
                let uri = format!(
                    "/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&{}=false",
                    spec.canonical
                );
                let (status, _) = get_status_and_ct(&api, &uri).await;
                assert_eq!(status, StatusCode::OK, "HTTP return_mask key failed");
            }
            "scan_limit" => {
                assert_eq!(spec.canonical, "scan_limit");
                let uri = format!(
                    "/mosaic/parity/tiles/WebMercatorQuad/0/0/0.png?{}=10",
                    spec.canonical
                );
                let (status, _) = get_status_and_ct(&api, &uri).await;
                assert_eq!(status, StatusCode::OK, "HTTP scan_limit key failed");
            }
            other => panic!("unhandled concept '{other}' in HTTP parity test"),
        }
    }
}
