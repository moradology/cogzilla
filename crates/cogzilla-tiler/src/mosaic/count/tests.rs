use super::*;
use cogzilla_kernel::{ColormapName, DemAlgorithm};

const SLOPE: DemAlgorithm = DemAlgorithm::Slope { z_factor: 1.0 };

fn dem(algorithm: DemAlgorithm) -> CountAlgorithm {
    CountAlgorithm::Style(RenderStyle::Dem {
        band_1based: 1,
        algorithm,
        rescale: (0.0, 90.0),
        colormap: ColormapName::Grayscale,
        math: None,
    })
}

/// A UTM grid of 1 m pixels, whose spacing needs no ground scale.
fn grid(width: u32, height: u32) -> (CountGrid, CrsModel) {
    let (x, y) = (500_000.0, 4_000_000.0);
    (
        CountGrid {
            bbox: [x, y, x + f64::from(width), y + f64::from(height)],
            width,
            height,
        },
        CrsModel::from_epsg(32633).unwrap(),
    )
}

#[test]
fn read_grid_is_wider_by_the_halo() {
    let (out, crs) = grid(4, 2);
    let read = dem(SLOPE).read_grid(out, &crs);
    assert_eq!((read.width, read.height), (6, 4));
    let [x0, y0, x1, y1] = out.bbox;
    assert_eq!(read.bbox, [x0 - 1., y0 - 1., x1 + 1., y1 + 1.]);
    assert_eq!(dem(SLOPE).halo_bbox(out.bbox, &crs, 4, 2), Some(read.bbox));

    let terrarium = CountAlgorithm::Style(RenderStyle::Terrain {
        band_1based: 1,
        algorithm: DemAlgorithm::Terrarium {
            nodata_height: None,
        },
        math: None,
    });
    assert_eq!(terrarium.halo_bbox(out.bbox, &crs, 4, 2), None);
}

#[test]
fn slope_of_a_step_and_its_polygon() {
    let (out, crs) = grid(4, 1);
    // Counts 1 1 | 2 2 with the halo repeating them, so the step is under the middle columns.
    let row = [1., 1., 1., 2., 2., 2.];
    let count = row.repeat(3);
    let slope = 0.5_f32.atan().to_degrees();
    let got = dem(SLOPE)
        .apply(count.clone(), out, &crs, None, None, true)
        .unwrap()
        .selected;
    assert_eq!(got.bands, 1);
    for (g, w) in got.values.iter().zip([0., slope, slope, 0.]) {
        assert!((g - w).abs() < 1e-4, "{:?}", got.values);
    }
    // The polygon takes pixels away and leaves the slope of the others alone.
    let kept = [false, true, true, false];
    let cut = dem(SLOPE)
        .apply(count, out, &crs, None, Some(&kept), true)
        .unwrap()
        .selected;
    assert!(cut.values[0].is_nan() && cut.values[3].is_nan());
    assert_eq!(cut.values[1..3], got.values[1..3]);
}

/// The largest outputs keep their halo: it is read in parts, and the fold has room for it.
#[test]
fn largest_outputs_keep_their_halo() {
    let (out, crs) = grid(4096, 4096);
    let read = dem(SLOPE).read_grid(out, &crs);
    assert_eq!((read.width, read.height), (4098, 4098));
    assert_eq!(
        dem(SLOPE).halo_bbox(out.bbox, &crs, 4096, 4096),
        Some(read.bbox)
    );
    assert_eq!(read.parts(&crs).len(), 4);
    assert_eq!(out.parts(&crs).len(), 1);
    assert_eq!(out.parts(&crs)[0].grid.bbox, out.bbox);

    let limit = read.fold_limit(out, 4);
    assert!(read.pixels() * 4 > MAX_MEDIAN_BUFFER_BYTES && read.pixels() * 4 <= limit);
    assert_eq!(out.fold_limit(out, 4), MAX_MEDIAN_BUFFER_BYTES);
}

/// Every pixel is in one part, at its own place.
#[test]
fn parts_cover_the_grid_once() {
    let edge = cogzilla_proj::ORIGIN_SHIFT;
    let (utm, utm_crs) = grid(4098, 5);
    let tall = CountGrid {
        bbox: [edge - 2., 0., edge + 1., 4098.],
        width: 3,
        height: 4098,
    };
    for (grid, crs, count) in [(utm, utm_crs, 2), (tall, CrsModel::WEB_MERCATOR, 4)] {
        let parts = grid.parts(&crs);
        assert_eq!(parts.len(), count);
        let size = (grid.width, grid.height);
        let mut whole = vec![0u8; 2 * grid.pixels()];
        for part in &parts {
            assert!(part.grid.width.max(part.grid.height) <= MAX_READ_DIM);
            let past = f64::from(part.col) + grid.bbox[0] >= edge && count == 4;
            let x = grid.bbox[0] + f64::from(part.col) - if past { 2. * edge } else { 0. };
            assert!((part.grid.bbox[0] - x).abs() < 1e-6, "{part:?}");
            assert!((grid.bbox[3] - part.grid.bbox[3] - f64::from(part.row)).abs() < 1e-6);
            let at = |i: usize| {
                let (row, col) = (i as u32 / part.grid.width, i as u32 % part.grid.width);
                ((row + part.row) * 7 + col + part.col) as u8
            };
            let mut planes: Vec<u8> = (0..part.grid.pixels()).map(at).collect();
            planes.extend(planes.clone().iter().map(|v| v ^ 255));
            part.copy(&planes, &mut whole, size, 1);
        }
        for (i, &v) in whole[..grid.pixels()].iter().enumerate() {
            let want = (i as u32 / grid.width * 7 + i as u32 % grid.width) as u8;
            assert_eq!((v, whole[grid.pixels() + i]), (want, want ^ 255), "{i}");
        }
    }
}

#[test]
fn terrain_height_for_missing_pixels_fills_outside_the_polygon() {
    let (out, crs) = grid(2, 1);
    let terrarium = CountAlgorithm::Style(RenderStyle::Terrain {
        band_1based: 1,
        algorithm: DemAlgorithm::Terrarium {
            nodata_height: Some(42.0),
        },
        math: None,
    });
    let got = terrarium
        .apply(vec![2., 2.], out, &crs, None, Some(&[true, false]), true)
        .unwrap()
        .selected;
    assert_eq!(got.bands, 3);
    assert_eq!(got.values, [128., 128., 2., 42., 0., 0.]);

    // A picture gets the height when it is painted, after any `color_formula`.
    let count = terrarium
        .apply(vec![2., 2.], out, &crs, None, Some(&[true, false]), false)
        .unwrap()
        .selected;
    assert_eq!((count.bands, count.values[0]), (1, 2.));
    assert!(count.values[1].is_nan());
}

/// A Web Mercator grid ends at the 180th meridian. Its halo goes on at the other side.
#[test]
fn columns_past_the_world_come_from_the_other_side() {
    let edge = cogzilla_proj::ORIGIN_SHIFT;
    let parts = |x: f64, width: u32, crs: &CrsModel| {
        CountGrid {
            bbox: [x, 0., x + f64::from(width), 2.],
            width,
            height: 2,
        }
        .parts(crs)
    };
    let crs = CrsModel::WEB_MERCATOR;
    assert_eq!(parts(0., 4, &crs).len(), 1);
    assert_eq!(parts(edge - 4., 4, &crs).len(), 1);
    assert_eq!(parts(179., 2, &CrsModel::WGS84).len(), 1);

    let [_, east] = parts(edge - 2., 3, &crs)[..] else {
        panic!()
    };
    assert_eq!((east.col, east.grid.width, east.grid.height), (2, 1, 2));
    assert!((east.grid.bbox[0] + edge).abs() < 1e-6);

    let [west, _] = parts(-edge - 1., 3, &crs)[..] else {
        panic!()
    };
    assert_eq!((west.col, west.grid.width), (0, 1));
    assert!((west.grid.bbox[2] - edge).abs() < 1e-6);
}
