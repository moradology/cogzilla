use super::{GridSources, ShiftGridRegistry};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use super::{GtgHeader, RemoteGtg};
use crate::TilerError;
use crate::geo::reproject_wgs84_bounds;
use cogzilla_proj::grids::{DatumCode, ShiftGrid};
use cogzilla_proj::{CrsModel, GeoKeys};

/// Test fixtures are NAD27 → WGS84 grids, the datum the registry registers them under.
fn load_gtg_horizontal_grid(bytes: &[u8]) -> Result<ShiftGrid, TilerError> {
    super::load_gtg_horizontal_grid(bytes, Some(DatumCode::NAD27))
}
use cogzilla_tiff::fixture::RawTiffBuilder;
use std::sync::Arc;

const W: u32 = 4;
const H: u32 = 3;

/// 4×3 2-band f32 GTG at 0.25° from (-100 W, 40 N); band 0 is latitude, band 1 longitude.
/// Arc-second offsets: lat = 36·(col+1), lon = -72·(row+1).
fn gtg(raster_type: u16, units: [&str; 2], descs: [&str; 2], page: bool) -> Vec<u8> {
    gtg_with(raster_type, "UNIT", units, descs, "", None, page)
}

/// [`gtg`] with the unit metadata key, extra dataset-level items, and a `GDAL_NODATA` value.
fn gtg_with(
    raster_type: u16,
    unit_key: &str,
    units: [&str; 2],
    descs: [&str; 2],
    extra: &str,
    nodata: Option<&str>,
    page: bool,
) -> Vec<u8> {
    let xml = format!(
        "<GDALMetadata><Item name=\"TYPE\">HORIZONTAL_OFFSET</Item>{extra}\
         <Item name=\"DESCRIPTION\" sample=\"0\" role=\"description\">{}</Item>\
         <Item name=\"{unit_key}\" sample=\"0\">{}</Item>\
         <Item name=\"DESCRIPTION\" sample=\"1\" role=\"description\">{}</Item>\
         <Item name=\"{unit_key}\" sample=\"1\">{}</Item></GDALMetadata>",
        descs[0], units[0], descs[1], units[1]
    );
    let mut px: Vec<f32> = (0..H)
        .flat_map(|r| (0..W).flat_map(move |c| [36.0 * (c + 1) as f32, -72.0 * (r + 1) as f32]))
        .collect();
    if nodata.is_some() {
        px[2 * (W as usize + 1)] = -9999.0; // latitude band at (col 1, row 1)
    }
    let keys: Vec<u8> = [
        1,
        1,
        0,
        3,
        1024,
        0,
        1,
        2,
        1025,
        0,
        1,
        raster_type,
        2048,
        0,
        1,
        4267,
    ]
    .iter()
    .flat_map(|v: &u16| v.to_le_bytes())
    .collect();
    let build = || {
        let b = RawTiffBuilder::new(W, H);
        let b = match nodata {
            Some(nd) => b.nodata(nd),
            None => b,
        };
        b.bands(2)
            .bps(32)
            .sample_format(3)
            .scale_tiepoint([0.25, 0.25, 0.0], vec![0.0, 0.0, 0.0, -100.0, 40.0, 0.0])
            .extra_tag(34735, 3, 16, keys.clone())
            .gdal_metadata(xml.clone())
            .pixels_f32(&px)
    };
    let tiff = build();
    if page {
        tiff.page(build()).build()
    } else {
        tiff.build()
    }
}

const LAT_LON: [&str; 2] = ["latitude_offset", "longitude_offset"];
const ARCSEC: [&str; 2] = ["arc-seconds", "arc-seconds"];

fn assert_shift(got: (f64, f64), want: (f64, f64)) {
    assert!(
        (got.0 - want.0).abs() < 1e-12 && (got.1 - want.1).abs() < 1e-12,
        "{got:?} != {want:?}"
    );
}

#[test]
fn loads_bands_by_description_not_position() {
    let area = load_gtg_horizontal_grid(&gtg(1, ARCSEC, LAT_LON, false)).unwrap();
    let al = area.lattice();
    assert!(!al.pixel_is_point());
    assert_eq!(
        (al.west_deg(), al.north_deg(), al.width(), al.height()),
        (-100.0, 40.0, 4, 3)
    );
    // Centre of pixel (col 1, row 2): lat +72", lon -216".
    let (lon, lat) = (-100.0 + 1.5 * 0.25, 40.0 - 2.5 * 0.25);
    assert_shift(
        area.sample(lon, lat).unwrap(),
        (-216.0 / 3600.0, 72.0 / 3600.0),
    );
    assert_shift(area.forward(lon, lat).unwrap(), (lon - 0.06, lat + 0.02));

    // PixelIsPoint: the tiepoint is pixel (0, 0)'s centre.
    let point = load_gtg_horizontal_grid(&gtg(2, ARCSEC, LAT_LON, false)).unwrap();
    assert!(point.lattice().pixel_is_point());
    assert_shift(
        point.sample(-100.0, 40.0).unwrap(),
        (-72.0 / 3600.0, 36.0 / 3600.0),
    );

    let deg =
        load_gtg_horizontal_grid(&gtg(1, ["degrees", "arc-seconds"], LAT_LON, false)).unwrap();
    assert_shift(deg.sample(lon, lat).unwrap(), (-216.0 / 3600.0, 72.0));
}

#[test]
fn reads_proj_unittype_key() {
    let (lon, lat) = (-100.0 + 1.5 * 0.25, 40.0 - 2.5 * 0.25);
    let g = load_gtg_horizontal_grid(&gtg_with(
        1,
        "UNITTYPE",
        ["degree", "arc-second"],
        LAT_LON,
        "",
        None,
        false,
    ))
    .unwrap();
    assert_shift(g.sample(lon, lat).unwrap(), (-216.0 / 3600.0, 72.0));
}

#[test]
fn masks_gdal_nodata_before_scaling() {
    let g = load_gtg_horizontal_grid(&gtg_with(
        1,
        "UNIT",
        ARCSEC,
        LAT_LON,
        "",
        Some("-9999"),
        false,
    ))
    .unwrap();
    // Pixel (1, 1) centre and a point interpolating from it.
    assert!(g.sample(-100.0 + 1.5 * 0.25, 40.0 - 1.5 * 0.25).is_none());
    assert!(g.sample(-100.0 + 1.75 * 0.25, 40.0 - 1.25 * 0.25).is_none());
    assert!(g.sample(-100.0 + 3.5 * 0.25, 40.0 - 2.5 * 0.25).is_some());
}

#[test]
fn checks_target_crs() {
    let load = |extra: &str| {
        load_gtg_horizontal_grid(&gtg_with(1, "UNIT", ARCSEC, LAT_LON, extra, None, false))
    };
    let item = |k: &str, v: &str| format!("<Item name=\"{k}\">{v}</Item>");
    for ok in ["4326", "4979", "4269", "4258", "7844"] {
        assert!(load(&item("target_crs_epsg_code", ok)).is_ok(), "{ok}");
    }
    assert!(load(&item("target_crs_wkt", "GEOGCRS[&quot;WGS 84&quot;]")).is_ok());
    for bad in [
        item("target_crs_epsg_code", "4267"),
        item("target_crs_wkt", "GEOGCRS[&quot;NAD27&quot;]"),
    ] {
        match load(&bad) {
            Err(TilerError::BadRequest(m)) => assert!(m.contains("target_crs"), "{m}"),
            other => panic!("expected BadRequest for {bad}, got {other:?}"),
        }
    }
}

#[test]
fn rejects_unsupported_grids() {
    let err = |bytes: Vec<u8>| match load_gtg_horizontal_grid(&bytes) {
        Err(TilerError::BadRequest(m)) => m,
        other => panic!("expected BadRequest, got {other:?}"),
    };
    assert!(err(gtg(1, ["metre", "metre"], LAT_LON, false)).contains("unit 'metre'"));
    assert!(err(gtg(1, ARCSEC, ["geoid_undulation", "x"], false)).contains("horizontal"));
    // Chained grids are siblings now, not an error.
    assert!(load_gtg_horizontal_grid(&gtg(1, ARCSEC, LAT_LON, true)).is_ok());
}

#[test]
fn registry_attaches_by_epsg_and_keeps_tm_pole_clamp() {
    let grid = Arc::new(load_gtg_horizontal_grid(&gtg(1, ARCSEC, LAT_LON, false)).unwrap());
    let mut reg = ShiftGridRegistry::default();
    reg.insert(4267, Arc::clone(&grid));
    reg.insert(32631, grid);

    let nad27 = CrsModel::from_epsg(4267).unwrap();
    let gk = {
        let mut gk = GeoKeys::default();
        gk.geographic_type = Some(4267);
        gk
    };
    assert!(reg.attach(nad27.clone(), &gk).shift_grid().is_some());
    assert!(
        reg.attach(nad27.clone(), &GeoKeys::default())
            .shift_grid()
            .is_some()
    );
    let wgs = {
        let mut gk = GeoKeys::default();
        gk.geographic_type = Some(4326);
        gk
    };
    assert!(reg.attach(CrsModel::WGS84, &wgs).shift_grid().is_none());

    let utm = CrsModel::from_epsg(32631).unwrap();
    let utm_g = reg.attach(utm.clone(), &GeoKeys::default());
    assert!(utm_g.shift_grid().is_some());
    let global = [-180.0, -90.0, 180.0, 90.0];
    assert_eq!(
        reproject_wgs84_bounds(global, &utm_g).unwrap(),
        reproject_wgs84_bounds(global, &utm).unwrap()
    );
    assert!(matches!(
        reproject_wgs84_bounds([0.0, 89.5, 10.0, 90.0], &utm_g),
        Err(TilerError::BadRequest(_))
    ));
}

#[test]
fn registry_load_reports_missing_files() {
    let (reg, errs) = ShiftGridRegistry::load(
        Some(std::path::Path::new("/nonexistent")),
        &[(4267, "x.tif".into())],
    );
    assert!(reg.is_empty());
    assert!(errs[0].contains("/nonexistent/x.tif"), "{errs:?}");
}

pub(super) mod multi_grid {
    use super::*;
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    use cogzilla_io::ProjGridStore;
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};
    use cogzilla_tiff::fixture_gtg::{GtgGridSpec, build_gtg};
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    use std::sync::Mutex;

    fn parent_arcsec(k: usize, lon: f64, lat: f64) -> f64 {
        match k {
            0 => 0.3 + 0.01 * (lon + 100.0) + 0.02 * (lat - 37.0),
            _ => -1.2 + 0.03 * (lon + 100.0) - 0.01 * (lat - 37.0),
        }
    }

    fn child_metres(k: usize, lon: f64, lat: f64) -> f64 {
        match k {
            0 => 2.0 + 0.5 * (lon + 98.0),
            _ => -1.0 + 0.25 * (43.0 - lat),
        }
    }

    /// NAD27-style GTG: a 0.25° arc-second parent over 100–84 W, 37–45 N (PixelIsArea) with a
    /// 1/32° metre child patch (PixelIsPoint) as its SubIFD over 98–97 W, 42–43 N.
    pub(crate) fn fixture() -> Vec<u8> {
        let child = GtgGridSpec::from_fn(
            33,
            33,
            -98.0,
            43.0,
            1.0 / 32.0,
            true,
            &[("easting_offset", "metre"), ("northing_offset", "metre")],
            child_metres,
        );
        let parent = GtgGridSpec::from_fn(
            64,
            32,
            -100.0,
            45.0,
            0.25,
            false,
            &[
                ("latitude_offset", "arc-second"),
                ("longitude_offset", "arc-second"),
            ],
            parent_arcsec,
        )
        .epsg(4267)
        .item("TYPE", "HORIZONTAL_OFFSET")
        .item("target_crs_epsg_code", "4326")
        .child(child);
        build_gtg(&[parent])
    }

    /// Metres between two lon/lat points (local equirectangular, ample below 1 m).
    fn metres(a: (f64, f64), b: (f64, f64)) -> f64 {
        let lat = a.1.to_radians();
        let dx = (a.0 - b.0).to_radians() * 6_378_137.0 * lat.cos();
        let dy = (a.1 - b.1).to_radians() * 6_356_752.0;
        dx.hypot(dy)
    }

    /// [`fixture`]'s next generation: same layout, a constant 7.2" shift (0.002 deg).
    pub(crate) fn fixture_v2() -> Vec<u8> {
        let child = GtgGridSpec::from_fn(
            33,
            33,
            -98.0,
            43.0,
            1.0 / 32.0,
            true,
            &[("easting_offset", "metre"), ("northing_offset", "metre")],
            |_, _, _| 0.0,
        );
        let new = build_gtg(&[GtgGridSpec::from_fn(
            64,
            32,
            -100.0,
            45.0,
            0.25,
            false,
            &[
                ("latitude_offset", "arc-second"),
                ("longitude_offset", "arc-second"),
            ],
            |_, _, _| 7.2,
        )
        .epsg(4267)
        .item("TYPE", "HORIZONTAL_OFFSET")
        .item("target_crs_epsg_code", "4326")
        .child(child)]);
        assert_eq!(fixture().len(), new.len());
        new
    }

    pub(crate) fn check_analytic(g: &cogzilla_proj::grids::ShiftGrid) {
        // Parent only: linear offsets, so bilinear sampling is exact.
        let p = (-98.1, 41.8);
        let want = (
            p.0 + parent_arcsec(1, p.0, p.1) / 3600.0,
            p.1 + parent_arcsec(0, p.0, p.1) / 3600.0,
        );
        assert!(metres(g.forward(p.0, p.1).unwrap(), want) < 1e-4);
        // Child node: metre offsets converted on GRS80.
        let c = (-97.5, 42.5);
        let (dlon, dlat) = cogzilla_proj::grids::metres_to_degrees(
            c.1,
            child_metres(0, c.0, c.1),
            child_metres(1, c.0, c.1),
        );
        assert!(metres(g.forward(c.0, c.1).unwrap(), (c.0 + dlon, c.1 + dlat)) < 1e-4);
        // Fixed-point inverse to 1e-12 rad in both grids.
        for q in [p, c, (-97.77, 42.21)] {
            let (x, y) = g.forward(q.0, q.1).unwrap();
            let (bl, bt) = g.inverse(x, y).unwrap();
            assert!(
                (bl - q.0).to_radians().abs() < 1e-12 && (bt - q.1).to_radians().abs() < 1e-12,
                "{q:?}"
            );
        }
    }

    #[test]
    fn subifd_child_wins_over_parent() {
        let g = load_gtg_horizontal_grid(&fixture()).unwrap();
        assert_eq!(g.subgrid_count(), 1);
        check_analytic(&g);
    }

    #[test]
    fn proj_data_supplies_default_datum_grid() {
        let dir = std::env::temp_dir().join(format!("cgz_proj_data_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("us_noaa_conus.tif"), fixture()).unwrap();
        let (reg, errs) = ShiftGridRegistry::load(Some(&dir), &[]);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(errs.is_empty(), "{errs:?}");
        let gk = {
            let mut gk = GeoKeys::default();
            gk.geographic_type = Some(4267);
            gk
        };
        let m = reg
            .attach_for(CrsModel::from_epsg(4267).unwrap(), &gk, None, None)
            .unwrap();
        check_analytic(m.shift_grid().unwrap());
        // A NAD27 UTM zone finds the NAD27 grid too.
        let utm = {
            let mut gk = GeoKeys::default();
            gk.projected_cs_type = Some(26715);
            gk
        };
        assert!(
            reg.attach_for(CrsModel::from_epsg(26715).unwrap(), &utm, None, None)
                .unwrap()
                .shift_grid()
                .is_some()
        );
    }

    #[test]
    fn strict_mode_refuses_helmert_fallback() {
        let gk = {
            let mut gk = GeoKeys::default();
            gk.geographic_type = Some(4267);
            gk
        };
        let nad27 = CrsModel::from_epsg(4267).unwrap();
        let lax = ShiftGridRegistry::default();
        assert_eq!(
            lax.attach_for(nad27.clone(), &gk, None, None).unwrap(),
            nad27
        );
        let (strict, _) = ShiftGridRegistry::load_with(
            GridSources {
                strict: true,
                ..GridSources::default()
            },
            &[],
        );
        let err = strict.attach_for(nad27, &gk, None, None).unwrap_err();
        assert!(matches!(
            err,
            cogzilla_proj::CrsError::UnsupportedEpsg { .. }
                | cogzilla_proj::CrsError::Unsupported { .. }
        ));
        assert_eq!(
            crate::TilerError::from(err).kind(),
            cogzilla_proj::ErrorKind::Unsupported
        );
        // Datums with no Helmert approximation are unaffected.
        let wgs = {
            let mut gk = GeoKeys::default();
            gk.geographic_type = Some(4326);
            gk
        };
        assert!(strict.attach_for(CrsModel::WGS84, &wgs, None, None).is_ok());
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    /// Serve `data` with HTTP ranges, recording each requested `(start, end_inclusive)`.
    pub(crate) async fn range_server(
        data: Vec<u8>,
    ) -> (MockHttpServer, Arc<Mutex<Vec<(usize, usize)>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let srv = MockHttpServer::spawn(move |req| {
            if let Some(span) = req.range_span(data.len()) {
                log.lock().unwrap().push(span);
            }
            MockResponse::range_bytes(&req, &data)
        })
        .await;
        (srv, seen)
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn network_fetches_header_and_touched_blocks_only() {
        let bytes = fixture();
        let (srv, seen) = range_server(bytes.clone()).await;
        let remote = RemoteGtg::new(ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap());
        let bbox = [-98.2, 41.6, -97.4, 42.6];
        let g = remote
            .horizontal("us_noaa_conus.tif", bbox)
            .await
            .unwrap()
            .unwrap();
        check_analytic(&g);

        let header = GtgHeader::parse_whole(&bytes).unwrap();
        let touched = header.blocks_for(Some(bbox));
        let all = header.blocks_for(None);
        assert!(
            touched.len() < all.len() / 2,
            "{} of {}",
            touched.len(),
            all.len()
        );
        let seen = seen.lock().unwrap().clone();
        assert_eq!(seen[0].0, 0, "header first");
        let fetched: usize = seen[1..].iter().map(|(a, b)| b - a + 1).sum();
        assert_eq!(fetched as u64, touched.iter().map(|(_, l)| l).sum::<u64>());
        for &(a, b) in &seen[1..] {
            assert!(
                touched.iter().any(|&(o, _)| o as usize == a),
                "request {a}..={b} starts at a touched block"
            );
        }
        // Cached: a second window over the same blocks issues no requests.
        let n = remote.store().request_count();
        remote.horizontal("us_noaa_conus.tif", bbox).await.unwrap();
        assert_eq!(remote.store().request_count(), n);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn context_fetches_grid_for_dataset_footprint() {
        use crate::TilerContext;
        use cogzilla_io::MemoryByteStore;
        let (srv, seen) = range_server(fixture()).await;
        let net = Arc::new(RemoteGtg::new(
            ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap(),
        ));
        let sources = GridSources {
            network: Some(Arc::clone(&net)),
            ..GridSources::default()
        };
        let (reg, errs) = ShiftGridRegistry::load_with(sources, &[]);
        assert!(errs.is_empty());

        let store = MemoryByteStore::new();
        let keys: Vec<u8> = [1u16, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4267]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let cog = RawTiffBuilder::new(8, 8)
            .scale_tiepoint([0.1, 0.125, 0.0], vec![0.0, 0.0, 0.0, -98.2, 42.6, 0.0])
            .extra_tag(34735, 3, 12, keys)
            .pixels_u8(&[1; 64])
            .build();
        store.insert("mem://nad27.tif", cog);
        let ctx = TilerContext::new(store, 1 << 20).with_shift_grids(Arc::new(reg));
        let cog = ctx.open_cog("mem://nad27.tif").await.unwrap();
        let crs = ctx.get_or_build_crs_arc(&cog).unwrap();
        check_analytic(crs.shift_grid().unwrap());
        assert!(seen.lock().unwrap().len() >= 2);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn no_requests_when_network_is_off() {
        let (srv, seen) = range_server(fixture()).await;
        let _unused = ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap();
        let (reg, errs) = ShiftGridRegistry::load_with(
            GridSources::default(),
            &[(4267, "us_noaa_conus.tif".into())],
        );
        assert!(errs[0].contains("not found"), "{errs:?}");
        let gk = {
            let mut gk = GeoKeys::default();
            gk.geographic_type = Some(4267);
            gk
        };
        let m = reg
            .attach_for(CrsModel::from_epsg(4267).unwrap(), &gk, Some(1), None)
            .unwrap();
        assert!(m.shift_grid().is_none());
        assert!(
            reg.geoid_undulations(crate::VerticalDatum::Egm2008, &[(0.5, 0.5)])
                .await
                .is_err()
        );
        assert!(seen.lock().unwrap().is_empty());
    }
}

mod review_fixes {
    use super::multi_grid::{check_analytic, fixture, fixture_v2};
    use super::*;
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    use cogzilla_io::ProjGridStore;
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};
    use cogzilla_tiff::fixture_gtg::{GtgGridSpec, build_gtg};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn proj_data_with_conus() -> (ShiftGridRegistry, ShiftGridRegistry) {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "cgz_review_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("us_noaa_conus.tif"), fixture()).unwrap();
        let lax = ShiftGridRegistry::load(Some(&dir), &[]).0;
        let strict = ShiftGridRegistry::load_with(
            GridSources {
                proj_data: Some(dir.clone()),
                strict: true,
                ..GridSources::default()
            },
            &[],
        )
        .0;
        std::fs::remove_dir_all(&dir).unwrap();
        (lax, strict)
    }

    #[test]
    fn datum_comes_from_the_epsg_definition() {
        let (reg, _) = proj_data_with_conus();
        // NAD83 / New York Long Island: never a NAD27 grid.
        let ny = {
            let mut gk = GeoKeys::default();
            gk.projected_cs_type = Some(32118);
            gk
        };
        if let Ok(m) = CrsModel::from_epsg(32118) {
            assert!(
                reg.attach_for(m, &ny, None, None)
                    .unwrap()
                    .shift_grid()
                    .is_none()
            );
        }
        // NAD27 / UTM 22N is NAD27 (EPSG:26701..=26722; zone 23 does not exist in NAD27).
        let z22 = {
            let mut gk = GeoKeys::default();
            gk.projected_cs_type = Some(26722);
            gk
        };
        assert!(
            reg.attach_for(CrsModel::from_epsg(26722).unwrap(), &z22, None, None)
                .unwrap()
                .shift_grid()
                .is_some()
        );
    }

    #[test]
    fn strict_mode_needs_full_coverage_and_has_no_fallback() {
        let (lax, strict) = proj_data_with_conus();
        let gk = {
            let mut gk = GeoKeys::default();
            gk.geographic_type = Some(4267);
            gk
        };
        let nad27 = CrsModel::from_epsg(4267).unwrap();
        let inside = Some([-97.9, 42.1, -97.4, 42.6]);
        let outside = Some([-120.0, 42.1, -97.4, 42.6]);
        assert!(lax.attach_for(nad27.clone(), &gk, None, outside).is_ok());
        assert!(
            strict
                .attach_for(nad27.clone(), &gk, None, outside)
                .is_err()
        );
        let m = strict.attach_for(nad27, &gk, None, inside).unwrap();
        check_analytic(m.shift_grid().unwrap());
        let (lon, _) = m.to_lonlat_deg_raw(-120.0, 40.0);
        assert!(
            lon.is_nan(),
            "no Helmert fallback outside the grid in strict mode"
        );
    }

    #[test]
    fn child_band_positions_are_checked_against_its_samples() {
        let child = GtgGridSpec::from_fn(
            16,
            16,
            -98.0,
            43.0,
            1.0 / 16.0,
            true,
            &[("", "arc-second")],
            |_, _, _| 0.0,
        );
        let parent = GtgGridSpec::from_fn(
            32,
            16,
            -100.0,
            45.0,
            0.5,
            false,
            &[
                ("latitude_offset", "arc-second"),
                ("longitude_offset", "arc-second"),
            ],
            |_, _, _| 1.0,
        )
        .child(child);
        match load_gtg_horizontal_grid(&build_gtg(&[parent])) {
            Err(TilerError::BadRequest(m)) => assert!(m.contains("band"), "{m}"),
            other => panic!("expected a format error, got {other:?}"),
        }
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn nad27_cog() -> Vec<u8> {
        let keys: Vec<u8> = [1u16, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4267]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        RawTiffBuilder::new(8, 8)
            .scale_tiepoint([0.1, 0.125, 0.0], vec![0.0, 0.0, 0.0, -98.2, 42.6, 0.0])
            .extra_tag(34735, 3, 12, keys)
            .pixels_u8(&[1; 64])
            .build()
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn transient_fetch_failure_is_retried_not_pinned() {
        let data = fixture();
        let hits = Arc::new(AtomicUsize::new(0));
        let h = Arc::clone(&hits);
        let srv = MockHttpServer::spawn(move |req| {
            if h.fetch_add(1, Ordering::SeqCst) == 0 {
                MockResponse::status(503, [])
            } else {
                MockResponse::range_bytes(&req, &data)
            }
        })
        .await;
        let net = Arc::new(RemoteGtg::new(
            ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap(),
        ));
        let (reg, _) = ShiftGridRegistry::load_with(
            GridSources {
                network: Some(net),
                strict: true,
                ..GridSources::default()
            },
            &[],
        );
        let store = cogzilla_io::MemoryByteStore::new();
        store.insert("mem://nad27.tif", nad27_cog());
        let ctx = crate::TilerContext::new(store, 1 << 20).with_shift_grids(Arc::new(reg));
        let cog = ctx.open_cog("mem://nad27.tif").await.unwrap();
        // The outage leaves no grid: strict mode refuses, and nothing is cached.
        assert!(ctx.get_or_build_crs_arc(&cog).is_err());
        // Once the mirror is back, the next open fetches it (retry wait is zero in tests).
        let cog = ctx.open_cog("mem://nad27.tif").await.unwrap();
        check_analytic(
            ctx.get_or_build_crs_arc(&cog)
                .unwrap()
                .shift_grid()
                .unwrap(),
        );
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn a_changed_grid_file_is_never_mixed_with_its_old_blocks() {
        let (old, new) = (fixture(), fixture_v2());
        let swapped = Arc::new(AtomicUsize::new(0));
        let sw = Arc::clone(&swapped);
        let srv = MockHttpServer::spawn(move |req| {
            let v = sw.load(Ordering::SeqCst);
            let body = if v == 0 { &old } else { &new };
            MockResponse::range_bytes(&req, body).header("ETag", format!("\"g{v}\""))
        })
        .await;
        let net = RemoteGtg::new(ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap());
        let a = [-97.9, 42.1, -97.4, 42.6];
        check_analytic(&net.horizontal("g.tif", a).await.unwrap().unwrap());
        assert_eq!(net.generation(), 0);
        swapped.store(1, Ordering::SeqCst);
        // A window needing new blocks sees the new ETag: the old header is dropped and the
        // whole window is re-read from the new file.
        let g = net
            .horizontal("g.tif", [-90.0, 38.0, -89.0, 39.0])
            .await
            .unwrap()
            .unwrap();
        assert_eq!(net.generation(), 1);
        let (dlon, dlat) = g.sample(-89.5, 38.5).unwrap();
        assert!(
            (dlon - 0.002).abs() < 1e-9 && (dlat - 0.002).abs() < 1e-9,
            "{dlon} {dlat}"
        );
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    mod prepared_windows {
        use super::super::super::{GridWindow, MAX_PREPARED};
        use super::*;
        use std::time::Duration;

        const BBOX: [f64; 4] = [-97.9, 42.1, -97.4, 42.6];
        /// A window outside [`fixture`]'s child patch: reading it after a swap sees the new file.
        const FAR: [f64; 4] = [-90.0, 38.0, -89.0, 39.0];

        /// A grid server that answers only while `gate` is open, counting requests and header
        /// reads (ranges starting at 0).
        async fn gated(
            data: Vec<u8>,
        ) -> (
            MockHttpServer,
            tokio::sync::watch::Sender<bool>,
            Arc<AtomicUsize>,
            Arc<AtomicUsize>,
        ) {
            let (gate, rx) = tokio::sync::watch::channel(false);
            let (hits, headers) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
            let (h, hd) = (Arc::clone(&hits), Arc::clone(&headers));
            let data = Arc::new(data);
            let srv = MockHttpServer::spawn_async(move |req| {
                let (mut rx, data, h, hd) = (
                    rx.clone(),
                    Arc::clone(&data),
                    Arc::clone(&h),
                    Arc::clone(&hd),
                );
                async move {
                    h.fetch_add(1, Ordering::SeqCst);
                    if req.range_span(data.len()).is_some_and(|(a, _)| a == 0) {
                        hd.fetch_add(1, Ordering::SeqCst);
                    }
                    let _ = rx.wait_for(|o| *o).await;
                    MockResponse::range_bytes(&req, &data)
                }
            })
            .await;
            (srv, gate, hits, headers)
        }

        /// Serves [`fixture`] until `swapped` is set, then [`fixture_v2`], with matching ETags.
        async fn swappable() -> (MockHttpServer, Arc<AtomicUsize>) {
            let (old, new) = (fixture(), fixture_v2());
            let swapped = Arc::new(AtomicUsize::new(0));
            let sw = Arc::clone(&swapped);
            let srv = MockHttpServer::spawn(move |req| {
                let v = sw.load(Ordering::SeqCst);
                MockResponse::range_bytes(&req, if v == 0 { &old } else { &new })
                    .header("ETag", format!("\"g{v}\""))
            })
            .await;
            (srv, swapped)
        }

        fn registry(srv: &MockHttpServer) -> (Arc<ShiftGridRegistry>, Arc<RemoteGtg>) {
            let net = Arc::new(RemoteGtg::new(
                ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap(),
            ));
            let sources = GridSources {
                network: Some(Arc::clone(&net)),
                ..GridSources::default()
            };
            (
                Arc::new(ShiftGridRegistry::load_with(sources, &[(4267, "g.tif".into())]).0),
                net,
            )
        }

        fn spawn_prepare(
            reg: &Arc<ShiftGridRegistry>,
            net: &Arc<RemoteGtg>,
            id: u64,
        ) -> tokio::task::JoinHandle<()> {
            let (reg, net) = (Arc::clone(reg), Arc::clone(net));
            tokio::spawn(async move { reg.prepare_window(&net, id, "g.tif", || Some(BBOX)).await })
        }

        async fn until(f: impl Fn() -> bool) {
            tokio::time::timeout(Duration::from_secs(5), async {
                while !f() {
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            })
            .await
            .expect("condition never held");
        }

        /// Opens subscribed to dataset `id`'s in-flight fetch.
        fn waiting(reg: &ShiftGridRegistry, id: u64) -> usize {
            match reg.lock_prepared().windows.get(&id) {
                Some(GridWindow::Fetching { tx, .. }) => tx.receiver_count(),
                _ => 0,
            }
        }

        fn ready_generation(reg: &ShiftGridRegistry, id: u64) -> Option<u64> {
            match reg.lock_prepared().windows.get(&id) {
                Some(GridWindow::Ready {
                    generation,
                    grid: Some(_),
                }) => Some(*generation),
                _ => None,
            }
        }

        fn nad27() -> (CrsModel, GeoKeys) {
            (CrsModel::from_epsg(4267).unwrap(), {
                let mut gk = GeoKeys::default();
                gk.geographic_type = Some(4267);
                gk
            })
        }

        /// `(dlon, dlat)` of the grid attached for dataset `id`, and whether it may be cached.
        fn attached(reg: &ShiftGridRegistry, id: u64, lon: f64, lat: f64) -> ((f64, f64), bool) {
            let (model, gk) = nad27();
            let (m, cache) = reg.attach_prepared(model, &gk, id, None).unwrap();
            (
                m.shift_grid().unwrap().sample(lon, lat).unwrap(),
                cache.is_some(),
            )
        }

        #[tokio::test]
        async fn stale_generation_is_refetched() {
            let (srv, swapped) = swappable().await;
            let (reg, net) = registry(&srv);
            let (model, gk) = nad27();
            assert_eq!(
                reg.attach_prepared(model, &gk, 1, None).unwrap().1,
                None,
                "awaiting before the fetch"
            );
            reg.prepare_window(&net, 1, "g.tif", || Some(BBOX)).await;
            let (model, gk) = nad27();
            check_analytic(
                reg.attach_for(model, &gk, Some(1), None)
                    .unwrap()
                    .shift_grid()
                    .unwrap(),
            );

            swapped.store(1, Ordering::SeqCst);
            net.horizontal("g.tif", FAR).await.unwrap();
            assert_eq!(net.generation(), 1);
            let (model, gk) = nad27();
            let (m, cache) = reg.attach_prepared(model, &gk, 1, None).unwrap();
            assert!(
                m.shift_grid().is_none() && cache.is_none(),
                "a window from an older generation is stale"
            );
            reg.prepare_window(&net, 1, "g.tif", || Some(BBOX)).await;
            // v2's child patch (which covers this window) carries no offset.
            assert_eq!(attached(&reg, 1, -97.6, 42.3), ((0.0, 0.0), true));
        }

        #[tokio::test]
        async fn the_fetch_that_finds_a_change_is_stamped_with_the_new_generation() {
            let (srv, swapped) = swappable().await;
            let (reg, net) = registry(&srv);
            reg.prepare_window(&net, 1, "g.tif", || Some(BBOX)).await;
            swapped.store(1, Ordering::SeqCst);
            // Dataset 2's window needs new blocks: its fetch discovers the new file.
            reg.prepare_window(&net, 2, "g.tif", || Some(FAR)).await;
            assert_eq!(net.generation(), 1);
            assert_eq!(ready_generation(&reg, 2), Some(1));
            let ((dlon, dlat), cache) = attached(&reg, 2, -89.5, 38.5);
            assert!(
                cache && (dlon - 0.002).abs() < 1e-9 && (dlat - 0.002).abs() < 1e-9,
                "{dlon} {dlat}"
            );
        }

        #[tokio::test]
        async fn context_rebuilds_a_cached_crs_after_a_grid_change() {
            let (srv, swapped) = swappable().await;
            let (reg, net) = registry(&srv);
            let store = cogzilla_io::MemoryByteStore::new();
            store.insert("mem://nad27.tif", nad27_cog());
            let ctx = crate::TilerContext::new(store, 1 << 20).with_shift_grids(reg);
            let cog = ctx.open_cog("mem://nad27.tif").await.unwrap();
            check_analytic(
                ctx.get_or_build_crs_arc(&cog)
                    .unwrap()
                    .shift_grid()
                    .unwrap(),
            );
            assert!(Arc::ptr_eq(
                &ctx.get_or_build_crs_arc(&cog).unwrap(),
                &ctx.get_or_build_crs_arc(&cog).unwrap()
            ));

            swapped.store(1, Ordering::SeqCst);
            net.horizontal("g.tif", FAR).await.unwrap();
            assert_eq!(net.generation(), 1);
            let cog = ctx.open_cog("mem://nad27.tif").await.unwrap();
            let crs = ctx.get_or_build_crs_arc(&cog).unwrap();
            assert_eq!(
                crs.shift_grid().unwrap().sample(-97.6, 42.3),
                Some((0.0, 0.0)),
                "generation-1 grid"
            );
        }

        #[tokio::test]
        async fn forget_during_fetch_sticks_and_releases_its_waiters() {
            let (srv, gate, hits, _) = gated(fixture()).await;
            let (reg, net) = registry(&srv);
            let leader = spawn_prepare(&reg, &net, 7);
            until(|| hits.load(Ordering::SeqCst) > 0).await;
            let waiter = spawn_prepare(&reg, &net, 7);
            until(|| waiting(&reg, 7) == 1).await;
            reg.forget(7);
            tokio::time::timeout(Duration::from_secs(5), waiter)
                .await
                .expect("waiter tied to a forgotten fetch")
                .unwrap();
            gate.send_replace(true);
            leader.await.unwrap();
            assert!(!reg.lock_prepared().windows.contains_key(&7));
        }

        #[tokio::test]
        async fn concurrent_opens_share_one_fetch_and_a_waiter_takes_over_from_a_cancelled_leader()
        {
            let (srv, gate, hits, headers) = gated(fixture()).await;
            let (reg, net) = registry(&srv);
            let leader = spawn_prepare(&reg, &net, 3);
            until(|| hits.load(Ordering::SeqCst) > 0).await;
            let waiters: Vec<_> = (0..8).map(|_| spawn_prepare(&reg, &net, 3)).collect();
            until(|| waiting(&reg, 3) == 8).await;
            assert_eq!(hits.load(Ordering::SeqCst), 1, "waiters must not fetch");
            leader.abort();
            // One waiter re-reads the header; the other seven wait on it.
            until(|| headers.load(Ordering::SeqCst) == 2 && waiting(&reg, 3) == 7).await;
            gate.send_replace(true);
            for w in waiters {
                tokio::time::timeout(Duration::from_secs(5), w)
                    .await
                    .expect("waiter hung")
                    .unwrap();
            }
            assert_eq!(ready_generation(&reg, 3), Some(0));
            assert_eq!(
                headers.load(Ordering::SeqCst),
                2,
                "the cancelled read and one shared read"
            );
        }

        #[tokio::test]
        async fn a_burst_of_new_datasets_stays_bounded() {
            let (srv, gate, _, _) = gated(fixture()).await;
            let (reg, net) = registry(&srv);
            let tasks: Vec<_> = (0..(MAX_PREPARED as u64 + 4))
                .map(|id| spawn_prepare(&reg, &net, id))
                .collect();
            until(|| tasks.iter().filter(|t| t.is_finished()).count() == 4).await;
            assert_eq!(reg.lock_prepared().windows.len(), MAX_PREPARED);
            gate.send_replace(true);
            for t in tasks {
                t.await.unwrap();
            }
            let p = reg.lock_prepared();
            assert_eq!(p.windows.len(), MAX_PREPARED);
            assert!(
                p.windows
                    .values()
                    .all(|w| matches!(w, GridWindow::Ready { grid: Some(_), .. }))
            );
        }

        #[tokio::test]
        async fn failed_windows_stay_bounded() {
            let srv = MockHttpServer::spawn(|_| MockResponse::status(503, [])).await;
            let (reg, net) = registry(&srv);
            for id in 0..(3 * MAX_PREPARED as u64) {
                reg.prepare_window(&net, id, "g.tif", || Some(BBOX)).await;
                let p = reg.lock_prepared();
                assert!(p.windows.len() <= MAX_PREPARED, "{}", p.windows.len());
                assert!(matches!(
                    p.windows.get(&id),
                    Some(GridWindow::Failed { .. })
                ));
            }
        }
    }
}
