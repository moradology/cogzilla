use super::{GridSources, GtgHeader, RemoteGtg, ShiftGridRegistry, load_gtg_horizontal_grid};
use crate::TilerError;
use crate::geo::reproject_wgs84_bounds;
use cogzilla_proj::{CrsModel, GeoKeys};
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
    let keys: Vec<u8> = [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, raster_type, 2048, 0, 1, 4267]
        .iter()
        .flat_map(|v: &u16| v.to_le_bytes())
        .collect();
    let build = || {
        let b = RawTiffBuilder::new(W, H);
        let b = match nodata { Some(nd) => b.nodata(nd), None => b };
        b
            .bands(2)
            .bps(32)
            .sample_format(3)
            .scale_tiepoint([0.25, 0.25, 0.0], vec![0.0, 0.0, 0.0, -100.0, 40.0, 0.0])
            .extra_tag(34735, 3, 16, keys.clone())
            .gdal_metadata(xml.clone())
            .pixels_f32(&px)
    };
    let tiff = build();
    if page { tiff.page(build()).build() } else { tiff.build() }
}

const LAT_LON: [&str; 2] = ["latitude_offset", "longitude_offset"];
const ARCSEC: [&str; 2] = ["arc-seconds", "arc-seconds"];

fn assert_shift(got: (f64, f64), want: (f64, f64)) {
    assert!((got.0 - want.0).abs() < 1e-12 && (got.1 - want.1).abs() < 1e-12, "{got:?} != {want:?}");
}

#[test]
fn loads_bands_by_description_not_position() {
    let area = load_gtg_horizontal_grid(&gtg(1, ARCSEC, LAT_LON, false)).unwrap();
    assert!(!area.pixel_is_point());
    assert_eq!((area.west_deg(), area.north_deg(), area.width(), area.height()), (-100.0, 40.0, 4, 3));
    // Centre of pixel (col 1, row 2): lat +72", lon -216".
    let (lon, lat) = (-100.0 + 1.5 * 0.25, 40.0 - 2.5 * 0.25);
    assert_shift(area.sample(lon, lat).unwrap(), (-216.0 / 3600.0, 72.0 / 3600.0));
    assert_shift(area.forward(lon, lat).unwrap(), (lon - 0.06, lat + 0.02));

    // PixelIsPoint: the tiepoint is pixel (0, 0)'s centre.
    let point = load_gtg_horizontal_grid(&gtg(2, ARCSEC, LAT_LON, false)).unwrap();
    assert!(point.pixel_is_point());
    assert_shift(point.sample(-100.0, 40.0).unwrap(), (-72.0 / 3600.0, 36.0 / 3600.0));

    let deg = load_gtg_horizontal_grid(&gtg(1, ["degrees", "arc-seconds"], LAT_LON, false)).unwrap();
    assert_shift(deg.sample(lon, lat).unwrap(), (-216.0 / 3600.0, 72.0));
}

#[test]
fn reads_proj_unittype_key() {
    let (lon, lat) = (-100.0 + 1.5 * 0.25, 40.0 - 2.5 * 0.25);
    let g = load_gtg_horizontal_grid(&gtg_with(1, "UNITTYPE", ["degree", "arc-second"], LAT_LON, "", None, false))
        .unwrap();
    assert_shift(g.sample(lon, lat).unwrap(), (-216.0 / 3600.0, 72.0));
}

#[test]
fn masks_gdal_nodata_before_scaling() {
    let g = load_gtg_horizontal_grid(&gtg_with(1, "UNIT", ARCSEC, LAT_LON, "", Some("-9999"), false)).unwrap();
    // Pixel (1, 1) centre and a point interpolating from it.
    assert!(g.sample(-100.0 + 1.5 * 0.25, 40.0 - 1.5 * 0.25).is_none());
    assert!(g.sample(-100.0 + 1.75 * 0.25, 40.0 - 1.25 * 0.25).is_none());
    assert!(g.sample(-100.0 + 3.5 * 0.25, 40.0 - 2.5 * 0.25).is_some());
}

#[test]
fn checks_target_crs() {
    let load = |extra: &str| load_gtg_horizontal_grid(&gtg_with(1, "UNIT", ARCSEC, LAT_LON, extra, None, false));
    let item = |k: &str, v: &str| format!("<Item name=\"{k}\">{v}</Item>");
    for ok in ["4326", "4979", "4269", "4258", "7844"] {
        assert!(load(&item("target_crs_epsg_code", ok)).is_ok(), "{ok}");
    }
    assert!(load(&item("target_crs_wkt", "GEOGCRS[&quot;WGS 84&quot;]")).is_ok());
    for bad in [item("target_crs_epsg_code", "4267"), item("target_crs_wkt", "GEOGCRS[&quot;NAD27&quot;]")] {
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
    let gk = GeoKeys { geographic_type: Some(4267), ..GeoKeys::default() };
    assert!(reg.attach(nad27.clone(), &gk).shift_grid().is_some());
    assert!(reg.attach(nad27.clone(), &GeoKeys::default()).shift_grid().is_some());
    let wgs = GeoKeys { geographic_type: Some(4326), ..GeoKeys::default() };
    assert!(reg.attach(CrsModel::Geographic, &wgs).shift_grid().is_none());

    let utm = CrsModel::from_epsg(32631).unwrap();
    let utm_g = reg.attach(utm.clone(), &GeoKeys::default());
    assert!(utm_g.shift_grid().is_some());
    let global = [-180.0, -90.0, 180.0, 90.0];
    assert_eq!(reproject_wgs84_bounds(global, &utm_g).unwrap(), reproject_wgs84_bounds(global, &utm).unwrap());
    assert!(matches!(reproject_wgs84_bounds([0.0, 89.5, 10.0, 90.0], &utm_g), Err(TilerError::BadRequest(_))));
}

#[test]
fn registry_load_reports_missing_files() {
    let (reg, errs) = ShiftGridRegistry::load(Some(std::path::Path::new("/nonexistent")), &[(4267, "x.tif".into())]);
    assert!(reg.is_empty());
    assert!(errs[0].contains("/nonexistent/x.tif"), "{errs:?}");
}

mod multi_grid {
    use super::*;
    use cogzilla_io::ProjGridStore;
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};
    use cogzilla_tiff::fixture_gtg::{GtgGridSpec, build_gtg};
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
        let child = GtgGridSpec::from_fn(33, 33, -98.0, 43.0, 1.0 / 32.0, true, &[("easting_offset", "metre"), ("northing_offset", "metre")], child_metres);
        let parent = GtgGridSpec::from_fn(64, 32, -100.0, 45.0, 0.25, false, &[("latitude_offset", "arc-second"), ("longitude_offset", "arc-second")], parent_arcsec)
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

    pub(crate) fn check_analytic(g: &cogzilla_proj::ShiftGrid) {
        // Parent only: linear offsets, so bilinear sampling is exact.
        let p = (-98.1, 41.8);
        let want = (p.0 + parent_arcsec(1, p.0, p.1) / 3600.0, p.1 + parent_arcsec(0, p.0, p.1) / 3600.0);
        assert!(metres(g.forward(p.0, p.1).unwrap(), want) < 1e-4);
        // Child node: metre offsets converted on GRS80.
        let c = (-97.5, 42.5);
        let (dlon, dlat) = cogzilla_proj::metres_to_degrees(c.1, child_metres(0, c.0, c.1), child_metres(1, c.0, c.1));
        assert!(metres(g.forward(c.0, c.1).unwrap(), (c.0 + dlon, c.1 + dlat)) < 1e-4);
        // Fixed-point inverse to 1e-12 rad in both grids.
        for q in [p, c, (-97.77, 42.21)] {
            let (x, y) = g.forward(q.0, q.1).unwrap();
            let (bl, bt) = g.inverse(x, y).unwrap();
            assert!((bl - q.0).to_radians().abs() < 1e-12 && (bt - q.1).to_radians().abs() < 1e-12, "{q:?}");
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
        let gk = GeoKeys { geographic_type: Some(4267), ..GeoKeys::default() };
        let m = reg.attach_for(CrsModel::from_epsg(4267).unwrap(), &gk, None).unwrap();
        check_analytic(m.shift_grid().unwrap());
        // A NAD27 UTM zone finds the NAD27 grid too.
        let utm = GeoKeys { projected_cs_type: Some(26715), ..GeoKeys::default() };
        assert!(reg.attach_for(CrsModel::from_epsg(26715).unwrap(), &utm, None).unwrap().shift_grid().is_some());
    }

    #[test]
    fn strict_mode_refuses_helmert_fallback() {
        let gk = GeoKeys { geographic_type: Some(4267), ..GeoKeys::default() };
        let nad27 = CrsModel::from_epsg(4267).unwrap();
        let lax = ShiftGridRegistry::default();
        assert_eq!(lax.attach_for(nad27.clone(), &gk, None).unwrap(), nad27);
        let (strict, _) = ShiftGridRegistry::load_with(GridSources { strict: true, ..GridSources::default() }, &[]);
        let err = strict.attach_for(nad27, &gk, None).unwrap_err();
        assert!(matches!(err, cogzilla_proj::ProjError::UnsupportedCrs { .. }));
        assert_eq!(crate::TilerError::from(err).kind(), cogzilla_proj::ErrorKind::Unsupported);
        // Datums with no Helmert approximation are unaffected.
        let wgs = GeoKeys { geographic_type: Some(4326), ..GeoKeys::default() };
        assert!(strict.attach_for(CrsModel::Geographic, &wgs, None).is_ok());
    }

    /// Serve `data` with HTTP ranges, recording each requested `(start, end_inclusive)`.
    pub(crate) async fn range_server(data: Vec<u8>) -> (MockHttpServer, Arc<Mutex<Vec<(usize, usize)>>>) {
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

    #[tokio::test]
    async fn network_fetches_header_and_touched_blocks_only() {
        let bytes = fixture();
        let (srv, seen) = range_server(bytes.clone()).await;
        let remote = RemoteGtg::new(ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap());
        let bbox = [-98.2, 41.6, -97.4, 42.6];
        let g = remote.horizontal("us_noaa_conus.tif", bbox).await.unwrap().unwrap();
        check_analytic(&g);

        let header = GtgHeader::parse_whole(&bytes).unwrap();
        let touched = header.blocks_for(Some(bbox));
        let all = header.blocks_for(None);
        assert!(touched.len() < all.len() / 2, "{} of {}", touched.len(), all.len());
        let seen = seen.lock().unwrap().clone();
        assert_eq!(seen[0].0, 0, "header first");
        let fetched: usize = seen[1..].iter().map(|(a, b)| b - a + 1).sum();
        assert_eq!(fetched as u64, touched.iter().map(|(_, l)| l).sum::<u64>());
        for &(a, b) in &seen[1..] {
            assert!(touched.iter().any(|&(o, _)| o as usize == a), "request {a}..={b} starts at a touched block");
        }
        // Cached: a second window over the same blocks issues no requests.
        let n = remote.store().request_count();
        remote.horizontal("us_noaa_conus.tif", bbox).await.unwrap();
        assert_eq!(remote.store().request_count(), n);
    }

    #[tokio::test]
    async fn context_fetches_grid_for_dataset_footprint() {
        use crate::TilerContext;
        use cogzilla_io::MemoryByteStore;
        let (srv, seen) = range_server(fixture()).await;
        let net = Arc::new(RemoteGtg::new(ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap()));
        let sources = GridSources { network: Some(Arc::clone(&net)), ..GridSources::default() };
        let (reg, errs) = ShiftGridRegistry::load_with(sources, &[]);
        assert!(errs.is_empty());

        let store = MemoryByteStore::new();
        let keys: Vec<u8> = [1u16, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4267].iter().flat_map(|v| v.to_le_bytes()).collect();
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

    #[tokio::test]
    async fn no_requests_when_network_is_off() {
        let (srv, seen) = range_server(fixture()).await;
        let _unused = ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap();
        let (reg, errs) = ShiftGridRegistry::load_with(GridSources::default(), &[(4267, "us_noaa_conus.tif".into())]);
        assert!(errs[0].contains("not found"), "{errs:?}");
        let gk = GeoKeys { geographic_type: Some(4267), ..GeoKeys::default() };
        let m = reg.attach_for(CrsModel::from_epsg(4267).unwrap(), &gk, Some(1)).unwrap();
        assert!(m.shift_grid().is_none());
        assert!(reg.geoid(cogzilla_proj::VerticalDatum::Egm2008, [0.0, 0.0, 1.0, 1.0]).await.is_err());
        assert!(seen.lock().unwrap().is_empty());
    }
}
