use super::{ShiftGridRegistry, load_gtg_horizontal_grid};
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
    assert!(err(gtg(1, ARCSEC, LAT_LON, true)).contains("subgrids"));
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
