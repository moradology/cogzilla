use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use cogzilla_io::{MemoryByteStore, OpenedCog};
use cogzilla_raster::Affine2D;

use super::*;

#[test]
fn seam_contact_and_shifted_web_mercator_bounds() {
    assert!(wgs84_bboxes_intersect(
        [170.0, 0.0, 180.0, 1.0],
        [-180.0, 0.0, -170.0, 1.0]
    ));
    let merc = CrsModel::WEB_MERCATOR;
    let bounds = reproject_wgs84_bounds([200.0, 0.0, 210.0, 1.0], &merc).unwrap();
    assert_eq!(bounds[0], merc.from_lonlat_deg_raw(-160.0, 0.0).0);
    assert_eq!(bounds[2], merc.from_lonlat_deg_raw(-150.0, 1.0).0);
    let crossing = reproject_wgs84_bounds([170.0, 0.0, -170.0, 1.0], &merc).unwrap();
    assert_eq!(
        [crossing[0], crossing[2]],
        [-cogzilla_proj::ORIGIN_SHIFT, cogzilla_proj::ORIGIN_SHIFT]
    );
}

#[test]
fn multi_turn_render_bbox_keeps_the_requested_west() {
    let geo = CrsModel::WGS84;
    assert_eq!(
        normalize_render_bbox([530.0, 0.0, -170.0, 1.0], &geo).unwrap(),
        [530.0, 0.0, 550.0, 1.0]
    );
    assert!(normalize_render_bbox([180.0, 0.0, -180.0, 1.0], &geo).is_err());
}

#[test]
fn polar_bounds_include_closest_point_to_pole() {
    let polar = CrsModel::from_epsg(3413).unwrap();
    let bounds = unproject_bbox_to_wgs84([-1e6, -2e6, 2e6, -1e6], &polar).unwrap();
    assert!(bounds[3] >= 80.78, "{bounds:?}");
}

#[test]
fn polar_bounds_include_the_cardinal_meridian_between_edge_samples() {
    let polar = CrsModel::from_epsg(3413).unwrap();
    let bb = [-87.0, 70.0, 90.0, 75.0];
    let projected = CrsModel::WGS84
        .transformer_to(&polar)
        .bounds(cogzilla_proj::Bounds::from_array(bb))
        .ok()
        .map(cogzilla_proj::Bounds::to_array)
        .unwrap();
    assert!((projected[2] - 2_187_927.649).abs() < 0.001);
    assert_eq!(reproject_wgs84_bounds(bb, &polar).unwrap(), projected);
}

fn synthetic_utm_cog(id: u64) -> OpenedCog {
    let pixel_to_crs = Affine2D {
        a: 10.0,
        b: 0.0,
        c: 500_000.0,
        d: 0.0,
        e: -10.0,
        f: 4_500_000.0,
    };
    let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(256, 256)
        .bands(3)
        .pixel_to_crs(pixel_to_crs)
        .offsets_and_counts(vec![0u64], vec![256 * 256 * 3])
        .build();
    let index = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd)
        .epsg(32618)
        .build();
    OpenedCog::from_index(id, "mem://utm.tif", index)
}

#[test]
fn cached_wgs84_bounds_computes_once_and_crs_arc_is_shared() {
    let cog = synthetic_utm_cog(42);
    let calls = AtomicUsize::new(0);
    let b1 = cog.cached_wgs84_bounds(|| {
        calls.fetch_add(1, Ordering::Relaxed);
        [-75.0, 40.0, -74.9, 40.1]
    });
    let b2 = cog.cached_wgs84_bounds(|| {
        calls.fetch_add(1, Ordering::Relaxed);
        [0.0, 0.0, 0.0, 0.0]
    });
    assert_eq!(b1, [-75.0, 40.0, -74.9, 40.1]);
    assert_eq!(b2, b1);
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    let cog2 = synthetic_utm_cog(43);
    let tiler = TilerContext::new(MemoryByteStore::new(), 1024 * 1024);
    let crs1 = tiler.get_or_build_crs_arc(&cog2).unwrap();
    let crs2 = tiler.get_or_build_crs_arc(&cog2).unwrap();
    assert!(Arc::ptr_eq(&crs1, &crs2));

    let full = cog2.index.full_res();
    let expected = crs1
        .wgs84_bounds(&full.pixel_to_crs, None, full.width, full.height)
        .to_unwrapped_bounds()
        .to_array();
    assert_eq!(tiler.cached_wgs84_bounds(&cog2).unwrap(), expected);
    // Second call returns the exact cached bounds from OpenedCog's OnceLock.
    assert_eq!(tiler.cached_wgs84_bounds(&cog2).unwrap(), expected);
}

#[test]
fn rotated_native_dimensions_follow_destination_axes() {
    let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(100, 50)
        .pixel_to_crs(Affine2D {
            a: 0.0,
            b: 0.02,
            c: 0.0,
            d: 0.01,
            e: 0.0,
            f: 0.0,
        })
        .build();
    let bbox = [0.0, 0.0, 1.0, 1.0];
    for crs in [CrsModel::WGS84, CrsModel::WEB_MERCATOR] {
        assert_eq!(
            native_bbox_dims_in_crs(&ifd, &crs, &crs, bbox, bbox),
            (50, 100)
        );
    }
}

#[test]
fn oblique_footprint_quartiles_select_source_values() {
    use cogzilla_kernel::{BandData, BandSource, BlockStats, DecodedBand, ResampleMode};

    let band = DecodedBand {
        width: 2,
        height: 2,
        data: BandData::F64(Box::new([77.0, 63.0, 72.0, 69.0])),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 63.0,
            max: 77.0,
        },
    };
    let blocks = [Some(&band)];
    let src = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &blocks);
    // A diamond straddling all four cells, with unequal areas.
    let footprint = PixelFootprint {
        col: (1.0, 1.0),
        row: (-1.0, 1.0),
    };
    let ranks = [ResampleMode::Q1, ResampleMode::Med, ResampleMode::Q3]
        .map(|mode| footprint.sample(&src, 0.25, 0.5, mode));
    assert_eq!(ranks, [63.0, 69.0, 72.0]);
}

#[test]
fn cross_utm_map_bounds_do_not_enclose_a_geographic_envelope() {
    let src = CrsModel::from_epsg(32614).unwrap();
    let dst = CrsModel::from_epsg(32613).unwrap();
    let bounds = map_output_bbox([100000., 4200000., 300000., 4600000.], Some(&src), &dst).unwrap();
    for (actual, expected) in
        bounds
            .into_iter()
            .zip([601206.1876, 4191245.1708, 827385.6818, 4603495.5724])
    {
        assert!((actual - expected).abs() < 0.01, "{bounds:?}");
    }
}
