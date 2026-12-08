use super::{ElevationOutput, dataset_vertical_datum, shift_elevation_output};
use crate::shift_grid::{GridSources, RemoteGtg, ShiftGridRegistry, load_gtg_geoid_grid};
use bytes::Bytes;
use cogzilla_io::ProjGridStore;
use cogzilla_io::test_http::{MockHttpServer, MockResponse};
use cogzilla_proj::{GeoKeys, VerticalDatum};
use cogzilla_tiff::fixture_gtg::{GtgGridSpec, build_gtg};
use std::sync::Arc;

/// Linear-in-node undulation on a 0..360 periodic 2° grid (PixelIsPoint, 60 N..60 S).
fn n_at(lon360: f64, lat: f64) -> f64 {
    20.0 + 0.5 * lat + 0.01 * lon360
}

fn geoid_fixture() -> Vec<u8> {
    let g = GtgGridSpec::from_fn(180, 61, 0.0, 60.0, 2.0, true, &[("geoid_undulation", "metre")], |_, lon, lat| n_at(lon, lat))
        .item("TYPE", "VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL");
    build_gtg(&[g])
}

#[test]
fn geoid_grid_is_bilinear_and_wraps_longitude() {
    let g = load_gtg_geoid_grid(&geoid_fixture()).unwrap();
    // Interior, given as -180..180 longitude: exact for a field linear inside a cell.
    let (lon, lat) = (-120.3, 33.3); // 239.7 E
    assert!((g.undulation(lon, lat).unwrap() - n_at(lon + 360.0, lat)).abs() < 1e-4);
    // Across the seam: halfway between the 358 E and 0 E columns.
    let want = 0.5 * (n_at(358.0, 10.0) + n_at(0.0, 10.0));
    assert!((g.undulation(-1.0, 10.0).unwrap() - want).abs() < 1e-4);
    assert!(g.undulation(0.0, 70.0).is_none());
}

#[tokio::test]
async fn geoid_from_proj_data_or_network() {
    let bytes = geoid_fixture();
    let dir = std::env::temp_dir().join(format!("cgz_geoid_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("us_nga_egm08_25.tif"), &bytes).unwrap();
    let (local, _) = ShiftGridRegistry::load_with(GridSources { proj_data: Some(dir.clone()), ..GridSources::default() }, &[]);
    let bbox = [10.0, 40.0, 11.0, 41.0];
    let shift = local.vertical_shift(VerticalDatum::Ellipsoid, VerticalDatum::Egm2008, bbox).await.unwrap().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    // H = h - N
    assert!((shift.delta(10.5, 40.5).unwrap() + n_at(10.5, 40.5)).abs() < 1e-4);
    assert!(local.vertical_shift(VerticalDatum::Egm2008, VerticalDatum::Egm2008, bbox).await.unwrap().is_none());
    assert!(local.geoid(VerticalDatum::Egm96, bbox).await.is_err());

    let data = bytes.clone();
    let srv = MockHttpServer::spawn(move |req| MockResponse::range_bytes(&req, &data)).await;
    let net = Arc::new(RemoteGtg::new(ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap()));
    let (remote, _) = ShiftGridRegistry::load_with(GridSources { network: Some(Arc::clone(&net)), ..GridSources::default() }, &[]);
    let g = remote.geoid(VerticalDatum::Egm2008, [-1.5, 9.5, 0.5, 10.5]).await.unwrap();
    let want = 0.5 * (n_at(358.0, 10.0) + n_at(0.0, 10.0));
    assert!((g.undulation(-1.0, 10.0).unwrap() - want).abs() < 1e-4);
    // Header plus the seam's blocks at both ends of the grid, not the whole file.
    let header = crate::shift_grid::GtgHeader::parse_whole(&bytes).unwrap();
    assert!(net.store().request_count() <= 3, "{}", net.store().request_count());
    assert!(header.blocks_for(Some([-1.5, 9.5, 0.5, 10.5])).len() < header.blocks_for(None).len() / 4);
}

#[test]
fn dataset_datum_from_vertical_geokey() {
    let gk = |v| GeoKeys { vertical_type: v, ..GeoKeys::default() };
    assert_eq!(dataset_vertical_datum(&gk(Some(3855))), VerticalDatum::Egm2008);
    assert_eq!(dataset_vertical_datum(&gk(Some(5703))), VerticalDatum::Geoid18);
    assert_eq!(dataset_vertical_datum(&gk(None)), VerticalDatum::Ellipsoid);
}

#[test]
fn shifts_terrain_png_and_float_outputs() {
    let delta = |c: usize, r: usize| (c != 1 || r != 1).then_some(10.0 + c as f64);
    // Terrarium RGBA: (0,0) 100 m, (1,0) transparent, (0,1) 200 m, (1,1) no delta.
    let px: Vec<u8> = [100.0f32, 0.0, 200.0, 300.0]
        .iter()
        .enumerate()
        .flat_map(|(i, &h)| {
            let [r, g, b] = cogzilla_kernel::encode_terrarium_rgb(h);
            [r, g, b, if i == 1 { 0 } else { 255 }]
        })
        .collect();
    let filtered: Vec<u8> = px.chunks(8).flat_map(|row| std::iter::once(0).chain(row.iter().copied())).collect();
    let png = cogzilla_kernel::png_fast::encode_filtered_png(2, 2, 6, &filtered);
    let out = shift_elevation_output(png, ElevationOutput::Terrarium, 2, 2, None, &delta).unwrap();
    let img = cogzilla_codec::decode_png_image(&out).unwrap();
    let h = |i: usize| {
        let p = &img.pixels[i * 4..i * 4 + 4];
        (f64::from(p[0]) * 256.0 + f64::from(p[1]) + f64::from(p[2]) / 256.0 - 32768.0, p[3])
    };
    assert_eq!(h(0), (110.0, 255));
    assert_eq!(h(1).1, 0);
    assert_eq!(h(2), (210.0, 255));
    assert_eq!(h(3).1, 0, "no geoid value -> masked");

    let raw: Vec<u8> = [1.0f32, -9999.0, f32::NAN, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = shift_elevation_output(Bytes::from(raw), ElevationOutput::RawF32, 2, 2, Some(-9999.0), &delta).unwrap();
    let v: Vec<f32> = out.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(v[0], 11.0);
    assert_eq!(v[1], -9999.0);
    assert!(v[2].is_nan() && v[3].is_nan());

    let header = "{'descr': '<f8', 'fortran_order': False, 'shape': (1, 2, 2), }";
    let mut npy = b"\x93NUMPY\x01\x00".to_vec();
    npy.extend_from_slice(&(header.len() as u16).to_le_bytes());
    npy.extend_from_slice(header.as_bytes());
    for v in [1.0f64, 2.0, 3.0, 4.0] {
        npy.extend_from_slice(&v.to_le_bytes());
    }
    let start = npy.len() - 32;
    let out = shift_elevation_output(Bytes::from(npy), ElevationOutput::Npy, 2, 2, None, &delta).unwrap();
    let v: Vec<f64> = out[start..].chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(&v[..3], &[11.0, 13.0, 13.0]);
    assert!(v[3].is_nan());
}
