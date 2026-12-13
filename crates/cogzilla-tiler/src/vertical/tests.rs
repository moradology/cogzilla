use super::{
    ElevationOutput, EllipsoidFrame, ShiftOptions, SourceHeights, VerticalDatum, dataset_heights,
    shift_elevation_output,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::shift_grid::RemoteGtg;
use crate::shift_grid::{GridSources, GtgHeader, ShiftGridRegistry, load_gtg_geoid_grid};
use bytes::Bytes;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_io::ProjGridStore;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_io::test_http::{MockHttpServer, MockResponse};
use cogzilla_proj::GeoKeys;
use cogzilla_tiff::fixture_gtg::{GtgGridSpec, build_gtg};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::sync::Arc;

/// Linear-in-node undulation on a 0..360 periodic 2° grid (PixelIsPoint, 60 N..60 S).
fn n_at(lon360: f64, lat: f64) -> f64 {
    20.0 + 0.5 * lat + 0.01 * lon360
}

fn geoid_fixture() -> Vec<u8> {
    let g = GtgGridSpec::from_fn(
        180,
        61,
        0.0,
        60.0,
        2.0,
        true,
        &[("geoid_undulation", "metre")],
        |_, lon, lat| n_at(lon, lat),
    )
    .item("TYPE", "VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL");
    build_gtg(&[g])
}

const WGS84_ELLIPSOID: SourceHeights = SourceHeights {
    datum: VerticalDatum::Ellipsoid,
    frame: EllipsoidFrame::Wgs84,
    unit_m: 1.0,
};

#[test]
fn geoid_grid_is_bilinear_and_wraps_longitude() {
    let g = load_gtg_geoid_grid(&geoid_fixture()).unwrap();
    let (lon, lat) = (-120.3, 33.3); // 239.7 E
    assert!((g.undulation(lon, lat).unwrap() - n_at(lon + 360.0, lat)).abs() < 1e-4);
    let want = 0.5 * (n_at(358.0, 10.0) + n_at(0.0, 10.0));
    assert!((g.undulation(-1.0, 10.0).unwrap() - want).abs() < 1e-4);
    assert!(g.undulation(0.0, 70.0).is_none());
}

#[test]
fn point_sampling_matches_the_grid_with_bounded_state() {
    let bytes = geoid_fixture();
    let header = GtgHeader::parse_whole(&bytes).unwrap();
    let grid = load_gtg_geoid_grid(&bytes).unwrap();
    // A world-spanning 64×64 lattice, as a low-zoom tile would ask for.
    let points: Vec<(f64, f64)> = (0..64 * 64)
        .map(|i| {
            (
                -180.0 + 5.6 * f64::from(i % 64),
                -59.0 + 1.85 * f64::from(i / 64),
            )
        })
        .collect();
    let mut plan = header.geoid_plan(&points).unwrap();
    assert!(plan.node_count() <= 4 * points.len());
    let whole = crate::shift_grid::Blocks::Whole(&bytes);
    for (off, len) in plan.blocks() {
        plan.absorb(&header, off, whole.get(off, len).unwrap())
            .unwrap();
    }
    for (got, &(lon, lat)) in plan.finish().into_iter().zip(&points) {
        let want = grid.undulation(lon, lat);
        assert!(
            match (got, want) {
                (Some(a), Some(b)) => (a - b).abs() < 1e-9,
                (a, b) => a == b,
            },
            "{lon},{lat}"
        );
    }
}

#[tokio::test]
async fn geoid_from_proj_data_or_network() {
    let bytes = geoid_fixture();
    let dir = std::env::temp_dir().join(format!("cgz_geoid_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("us_nga_egm08_25.tif"), &bytes).unwrap();
    let (local, _) = ShiftGridRegistry::load_with(
        GridSources {
            proj_data: Some(dir.clone()),
            ..GridSources::default()
        },
        &[],
    );
    let d = local
        .vertical_shift(WGS84_ELLIPSOID, VerticalDatum::Egm2008, &[(10.5, 40.5)])
        .await
        .unwrap()
        .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    // H = h - N
    assert!((d[0].unwrap() + n_at(10.5, 40.5)).abs() < 1e-4);
    let egm = SourceHeights {
        datum: VerticalDatum::Egm2008,
        ..WGS84_ELLIPSOID
    };
    assert!(
        local
            .vertical_shift(egm, VerticalDatum::Egm2008, &[(10.5, 40.5)])
            .await
            .unwrap()
            .is_none()
    );
    assert!(
        local
            .vertical_shift(egm, VerticalDatum::Egm96, &[(10.5, 40.5)])
            .await
            .is_err()
    );

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    {
        let data = bytes.clone();
        let srv = MockHttpServer::spawn(move |req| MockResponse::range_bytes(&req, &data)).await;
        let net = Arc::new(RemoteGtg::new(
            ProjGridStore::with_base(&format!("{}/", srv.url())).unwrap(),
        ));
        let (remote, _) = ShiftGridRegistry::load_with(
            GridSources {
                network: Some(Arc::clone(&net)),
                ..GridSources::default()
            },
            &[],
        );
        let n = remote
            .geoid_undulations(VerticalDatum::Egm2008, &[(-1.0, 10.0)])
            .await
            .unwrap();
        let want = 0.5 * (n_at(358.0, 10.0) + n_at(0.0, 10.0));
        assert!((n[0].unwrap() - want).abs() < 1e-4);
        // Header plus the seam's two blocks, not the whole file.
        assert!(
            net.store().request_count() <= 3,
            "{}",
            net.store().request_count()
        );
    }
}

#[tokio::test]
async fn geoid18_never_mixes_ellipsoidal_frames() {
    let reg = ShiftGridRegistry::default();
    let p = [(-100.0, 40.0)];
    for (from, to) in [
        (WGS84_ELLIPSOID, VerticalDatum::Geoid18),
        (
            SourceHeights {
                datum: VerticalDatum::Egm2008,
                ..WGS84_ELLIPSOID
            },
            VerticalDatum::Geoid18,
        ),
        (
            SourceHeights {
                datum: VerticalDatum::Geoid18,
                ..WGS84_ELLIPSOID
            },
            VerticalDatum::Egm96,
        ),
    ] {
        match reg.vertical_shift(from, to, &p).await {
            Err(crate::TilerError::BadRequest(m)) => assert!(m.contains("NAD83(2011)"), "{m}"),
            other => panic!("{from:?} -> {to}: {other:?}"),
        }
    }
    // NAD83(2011) ellipsoidal ↔ GEOID18 is one frame: it only needs the grid.
    let nad = SourceHeights {
        frame: EllipsoidFrame::Nad83_2011,
        ..WGS84_ELLIPSOID
    };
    match reg.vertical_shift(nad, VerticalDatum::Geoid18, &p).await {
        Err(crate::TilerError::BadRequest(m)) => assert!(m.contains("us_noaa_g2018u0.tif"), "{m}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn dataset_heights_from_geokeys() {
    let gk = |v, u| {
        let mut gk = GeoKeys::default();
        gk.vertical_type = v;
        gk.vertical_units = u;
        gk
    };
    assert_eq!(
        dataset_heights(&gk(Some(3855), None)).unwrap().datum,
        VerticalDatum::Egm2008
    );
    assert_eq!(
        dataset_heights(&gk(Some(5703), None)).unwrap().datum,
        VerticalDatum::Geoid18
    );
    assert_eq!(
        dataset_heights(&gk(None, None)).unwrap().datum,
        VerticalDatum::Ellipsoid
    );
    assert_eq!(
        dataset_heights(&gk(Some(3855), Some(9002))).unwrap().unit_m,
        0.3048
    );
    // An explicit vertical CRS we do not know is refused, never assumed ellipsoidal.
    assert!(dataset_heights(&gk(Some(5714), None)).is_err());
    assert!(dataset_heights(&gk(None, Some(9036))).is_err());
    let nad = {
        let mut gk = GeoKeys::default();
        gk.geographic_type = Some(6318);
        gk
    };
    assert_eq!(
        dataset_heights(&nad).unwrap().frame,
        EllipsoidFrame::Nad83_2011
    );
}

#[cfg(feature = "deflate")]
fn terrarium_png(heights: &[f32], alpha: Option<&[u8]>) -> Bytes {
    let ch = if alpha.is_some() { 4 } else { 3 };
    let px: Vec<u8> = heights
        .iter()
        .enumerate()
        .flat_map(|(i, &h)| {
            let [r, g, b] = cogzilla_kernel::encode_terrarium_rgb(h);
            let mut p = vec![r, g, b];
            if let Some(a) = alpha {
                p.push(a[i]);
            }
            p
        })
        .collect();
    let filtered: Vec<u8> = px
        .chunks(2 * ch)
        .flat_map(|row| std::iter::once(0).chain(row.iter().copied()))
        .collect();
    cogzilla_kernel::png_fast::encode_filtered_png(2, 2, if ch == 4 { 6 } else { 2 }, &filtered)
}

#[cfg(feature = "deflate")]
fn terrarium_at(png: &[u8], i: usize) -> (f64, u8) {
    let img = cogzilla_codec::decode_png_image(png).unwrap();
    let ch = usize::from(img.channels);
    let p = &img.pixels[i * ch..i * ch + ch];
    (
        f64::from(p[0]) * 256.0 + f64::from(p[1]) + f64::from(p[2]) / 256.0 - 32768.0,
        if ch == 4 { p[3] } else { 255 },
    )
}

#[cfg(feature = "deflate")]
#[test]
fn shifts_terrain_png_and_keeps_validity_consistent() {
    let delta = |c: usize, r: usize| (c != 1 || r != 1).then_some(10.0 + c as f64);
    // RGBA: (1,0) transparent stays, (1,1) without a delta becomes transparent.
    let out = shift_elevation_output(
        terrarium_png(&[100.0, 0.0, 200.0, 300.0], Some(&[255, 0, 255, 255])),
        ElevationOutput::Terrarium,
        2,
        2,
        ShiftOptions::default(),
        &delta,
    )
    .unwrap();
    assert_eq!(terrarium_at(&out, 0), (110.0, 255));
    assert_eq!(terrarium_at(&out, 1).1, 0);
    assert_eq!(terrarium_at(&out, 2), (210.0, 255));
    assert_eq!(terrarium_at(&out, 3).1, 0);
    // Opaque RGB with nodata_height = -1: that encoding is nodata (never shifted) and is what
    // a pixel without a delta becomes.
    let opts = ShiftOptions {
        terrain_nodata: Some(-1.0),
        ..ShiftOptions::default()
    };
    let out = shift_elevation_output(
        terrarium_png(&[100.0, -1.0, 200.0, 300.0], None),
        ElevationOutput::Terrarium,
        2,
        2,
        opts,
        &delta,
    )
    .unwrap();
    assert_eq!(terrarium_at(&out, 0).0, 110.0);
    assert_eq!(terrarium_at(&out, 1).0, -1.0);
    assert_eq!(terrarium_at(&out, 3).0, -1.0);
    // Opaque RGB without a nodata encoding cannot express a missing correction.
    assert!(
        shift_elevation_output(
            terrarium_png(&[1.0; 4], None),
            ElevationOutput::Terrarium,
            2,
            2,
            ShiftOptions::default(),
            &delta
        )
        .is_err()
    );
}

#[test]
fn shifts_float_outputs_with_nodata_and_mask() {
    let delta = |c: usize, r: usize| (c != 1 || r != 1).then_some(10.0 + c as f64);
    let raw: Vec<u8> = [1.0f32, -9999.0, f32::NAN, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let opts = ShiftOptions {
        nodata: Some(-9999.0),
        ..ShiftOptions::default()
    };
    let out = shift_elevation_output(
        Bytes::from(raw),
        ElevationOutput::RawF32,
        2,
        2,
        opts,
        &delta,
    )
    .unwrap();
    let v: Vec<f32> = out
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        (v[0], v[1], v[3]),
        (11.0, -9999.0, -9999.0),
        "missing correction writes the declared nodata"
    );
    assert!(v[2].is_nan());

    // f64 nodata compares at f64 precision: 1000.00001 is a valid height.
    let raw: Vec<u8> = [1000.00001f64, 1000.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let opts = ShiftOptions {
        nodata: Some(1000.0),
        ..ShiftOptions::default()
    };
    let out = shift_elevation_output(
        Bytes::from(raw),
        ElevationOutput::RawF64,
        2,
        2,
        opts,
        &delta,
    )
    .unwrap();
    let v: Vec<f64> = out
        .chunks(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!((v[0], v[1]), (1000.00001 + 10.0, 1000.0));

    // NPY (elevation, mask): a pixel without a delta is NaN and masked out.
    let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 2, 2), }";
    let mut npy = b"\x93NUMPY\x01\x00".to_vec();
    npy.extend_from_slice(&(header.len() as u16).to_le_bytes());
    npy.extend_from_slice(header.as_bytes());
    let start = npy.len();
    for v in [1.0f32, 2.0, 3.0, 4.0, 255.0, 255.0, 255.0, 255.0] {
        npy.extend_from_slice(&v.to_le_bytes());
    }
    let opts = ShiftOptions {
        mask_plane: true,
        ..ShiftOptions::default()
    };
    let out =
        shift_elevation_output(Bytes::from(npy), ElevationOutput::Npy, 2, 2, opts, &delta).unwrap();
    let v: Vec<f32> = out[start..]
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(&v[..3], &[11.0, 13.0, 13.0]);
    assert!(v[3].is_nan());
    assert_eq!(&v[4..], &[255.0, 255.0, 255.0, 0.0]);
}
