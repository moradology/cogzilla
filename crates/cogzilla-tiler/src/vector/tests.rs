use super::*;

#[test]
fn resolve_levels_clamps_before_256_check_and_rejects_tiny_increment() {
    let spec_ok = ContourExtractSpec::from_opts(Some(10.0), None, None).unwrap();
    let lvls = resolve_contour_levels(1005.0, 1055.0, &spec_ok).unwrap();
    assert_eq!(lvls, vec![1010.0, 1020.0, 1030.0, 1040.0, 1050.0]);

    // Unclamped default minz=-12000..maxz=8000 wouldn't cause false 400 when data spans 1005..1055!
    let lvls_clamped = resolve_contour_levels(
        1005.0,
        1055.0,
        &ContourExtractSpec::from_opts(Some(1.0), Some(-12000.0), Some(8000.0)).unwrap(),
    )
    .unwrap();
    assert_eq!(lvls_clamped.len(), 51);

    // Truly excessive (>256 active levels) MUST fail fast with clear error naming range & increment
    let err = resolve_contour_levels(
        0.0,
        500.0,
        &ContourExtractSpec::from_opts(Some(1.0), None, None).unwrap(),
    )
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));
    assert!(err.to_string().contains("256"));
}

#[test]
fn unwrap_lon_continuously_handles_extreme_values_in_o1() {
    // Antimeridian continuity
    assert!((unwrap_lon_continuously(179.0, -179.0) - (-181.0)).abs() < 1e-12);
    assert!((unwrap_lon_continuously(-179.0, 179.0) - 181.0).abs() < 1e-12);
    // 0..360 domain
    assert!((unwrap_lon_continuously(359.0, 1.0) - (-1.0)).abs() < 1e-12);
    // Exact boundary +/-180
    assert_eq!(unwrap_lon_continuously(180.0, 0.0), 180.0);
    assert_eq!(unwrap_lon_continuously(-180.0, 0.0), -180.0);
    // Extreme magnitudes previously hung in an infinite while loop
    for huge in [1e30, -1e30, 1e100, -1e100, f64::MAX, f64::MIN] {
        let out = unwrap_lon_continuously(huge, 0.0);
        assert!(
            out.is_finite() && (-180.0..=180.0).contains(&out),
            "huge={huge} -> {out}"
        );
    }
    // Difference overflow (lon - prev_lon == inf)
    let diff_ovf = unwrap_lon_continuously(f64::MAX, -f64::MAX);
    assert!(diff_ovf.is_finite());
    // Non-finite inputs return immediately without hanging
    assert!(unwrap_lon_continuously(f64::NAN, 0.0).is_nan());
    assert!(unwrap_lon_continuously(f64::INFINITY, 0.0).is_infinite());
    assert_eq!(unwrap_lon_continuously(10.0, f64::NAN), 10.0);
}

#[test]
fn contour_extract_spec_rejects_non_finite_minz_maxz() {
    assert!(ContourExtractSpec::from_opts(Some(10.0), Some(f64::NAN), None).is_err());
    assert!(ContourExtractSpec::from_opts(Some(10.0), None, Some(f64::INFINITY)).is_err());
    assert!(
        ContourExtractSpec::from_opts(Some(10.0), Some(f64::NEG_INFINITY), Some(100.0)).is_err()
    );
    assert!(ContourExtractSpec::from_opts(Some(10.0), Some(100.0), Some(100.0)).is_ok());
}

#[test]
fn contour_extract_spec_enforces_custom_max_levels() {
    let spec = ContourExtractSpec {
        increment: 10.0,
        minz: None,
        maxz: None,
        max_levels: 3,
    };
    assert!(resolve_contour_levels(0.0, 20.0, &spec).is_ok());
    assert!(resolve_contour_levels(0.0, 50.0, &spec).is_err());
    assert!(resolve_isoband_breaks(0.0, 20.0, &spec).is_ok());
    assert!(resolve_isoband_breaks(0.0, 50.0, &spec).is_err());
}

#[test]
fn decimal_contours_keep_upper_endpoint_at_large_offset() {
    let spec = ContourExtractSpec::from_opts(Some(0.001), Some(8848.002), Some(8848.005)).unwrap();
    let levels = resolve_contour_levels(8848.0, 8849.0, &spec).unwrap();
    assert_eq!(levels, [8848.002, 8848.003, 8848.004, 8848.005]);
}

#[test]
fn decimal_isobands_avoid_lower_sliver_at_large_offset() {
    let spec = ContourExtractSpec::from_opts(Some(0.01), Some(101325.01), Some(101325.04)).unwrap();
    let breaks = resolve_isoband_breaks(101325.0, 101326.0, &spec).unwrap();
    assert_eq!(breaks, [101325.01, 101325.02, 101325.03, 101325.04]);
}

#[test]
fn narrow_isoband_range_at_large_elevation() {
    let spec = ContourExtractSpec::from_opts(Some(1e-6), None, None).unwrap();
    let breaks = resolve_isoband_breaks(1024.0, 1024.000010, &spec).unwrap();
    // The data maximum sits on a break, so one more band covers it.
    assert_eq!(breaks.len(), 12);
    assert_eq!(breaks[0], 1024.0);
    assert_eq!(breaks[10], 1024.000010);
    assert_eq!(breaks[11], 1024.000011);
    assert!(breaks.windows(2).all(|pair| pair[0] < pair[1]));
}

const BBOX: [f64; 4] = [-2., -2., 2., 2.];

fn ramp(high: f32) -> ContourGrid {
    ContourGrid::from_pixel_centers_values(BBOX, 2, 2, vec![0., high, 0., high]).unwrap()
}

fn features(
    grid: &ContourGrid,
    mode: VectorExtractMode,
    spec: &ContourExtractSpec,
) -> Vec<serde_json::Value> {
    let bytes =
        extract_vector_geojson(grid, &CrsModel::WGS84, &CrsModel::WGS84, mode, spec).unwrap();
    let fc: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    fc["features"].as_array().unwrap().clone()
}

fn check_band_geometry(grid: &ContourGrid, spec: &ContourExtractSpec, breaks: &[f64], xs: &[f64]) {
    let mode = VectorExtractMode::Isobands;
    let bands = features(grid, mode, spec);
    assert_eq!(bands.len(), breaks.len() - 1);
    for (i, band) in bands.iter().enumerate() {
        assert_eq!(band["properties"]["min_elevation"], breaks[i]);
        assert_eq!(band["properties"]["max_elevation"], breaks[i + 1]);
        let polygons: Vec<Vec<Vec<[f64; 2]>>> =
            serde_json::from_value(band["geometry"]["coordinates"].clone()).unwrap();
        let [polygon] = polygons.as_slice() else {
            panic!("expected one polygon")
        };
        let [ring] = polygon.as_slice() else {
            panic!("expected one ring")
        };
        assert_eq!(ring.first(), ring.last());
        for (axis, lo, hi) in [(0, xs[i], xs[i + 1]), (1, -1., 1.)] {
            let coords = ring.iter().map(|p| p[axis]);
            assert!((coords.clone().fold(f64::INFINITY, f64::min) - lo).abs() < 1e-6);
            assert!((coords.fold(f64::NEG_INFINITY, f64::max) - hi).abs() < 1e-6);
        }
        let area = ring
            .windows(2)
            .map(|p| p[0][0] * p[1][1] - p[1][0] * p[0][1])
            .sum::<f64>()
            .abs()
            / 2.;
        assert!((area - 2. * (xs[i + 1] - xs[i])).abs() < 1e-6);
    }

    // Compare the full tile against isoline given the reference breaks directly.
    let mut expected = MvtLayer::with_extent(mode.as_str(), mvt::DEFAULT_EXTENT, 0).unwrap();
    for (i, band) in grid
        .try_isobands(breaks, MAX_CONTOUR_VERTICES)
        .unwrap()
        .iter()
        .enumerate()
    {
        expected.push_polygons_in_bbox(
            Some(i as u64 + 1),
            &band.polygons,
            BBOX,
            [
                ("min_elevation", MvtValue::Double(breaks[i])),
                ("max_elevation", MvtValue::Double(breaks[i + 1])),
            ],
        );
    }
    assert_eq!(expected.len(), bands.len());
    assert_eq!(
        extract_vector_mvt(grid, BBOX, mode, spec, 0).unwrap(),
        mvt::encode_tile(&[expected]).unwrap()
    );
}

#[test]
fn partial_isobands_keep_requested_endpoints() {
    let spec = ContourExtractSpec::from_opts(Some(1.), Some(0.25), Some(0.5)).unwrap();
    check_band_geometry(&ramp(2.), &spec, &[0.25, 0.5], &[-0.75, -0.5]);
    for (min, max, expected) in [
        (None, None, vec![0., 1., 2., 3.]),
        (Some(0.25), None, vec![0.25, 1., 2., 3.]),
        (None, Some(1.75), vec![0., 1., 1.75]),
        (Some(0.25), Some(1.75), vec![0.25, 1., 1.75]),
        (Some(1.), Some(2.), vec![1., 2.]),
        (Some(1.), Some(1.), vec![]),
    ] {
        let spec = ContourExtractSpec::from_opts(Some(1.), min, max).unwrap();
        assert_eq!(resolve_isoband_breaks(0., 2.5, &spec).unwrap(), expected);
    }
}

#[test]
fn tiny_increments_keep_distinct_levels_and_two_bands() {
    for (inc, min) in [(1e-9, None), (1e-13, Some(0.)), (1e-16, None)] {
        let high = (1.5 * inc) as f32;
        let grid = ramp(high);
        let mut spec = ContourExtractSpec::from_opts(Some(inc), min, None).unwrap();
        spec.max_levels = 2;
        let breaks = [0., inc, 2. * inc];
        assert_eq!(
            resolve_isoband_breaks(0., high.into(), &spec).unwrap(),
            breaks
        );
        check_band_geometry(&grid, &spec, &breaks, &[-1., 1. / 3., 1.]);
        let lines = features(&grid, VectorExtractMode::Contours, &spec);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0]["properties"]["elevation"], inc);
        let coords: Vec<Vec<[f64; 2]>> =
            serde_json::from_value(lines[0]["geometry"]["coordinates"].clone()).unwrap();
        assert_eq!(coords.len(), 1);
        assert_eq!(coords[0].len(), 2);
        for (p, y) in coords[0].iter().zip([-1., 1.]) {
            assert!((p[0] - 1. / 3.).abs() < 1e-6);
            assert_eq!(p[1], y);
        }
        let mode = VectorExtractMode::Contours;
        let mut expected = MvtLayer::with_extent(mode.as_str(), mvt::DEFAULT_EXTENT, 0).unwrap();
        assert!(expected.push_lines_in_bbox(
            Some(1),
            &coords,
            BBOX,
            [("elevation", MvtValue::Double(inc))]
        ));
        assert_eq!(
            extract_vector_mvt(&grid, BBOX, mode, &spec, 0).unwrap(),
            mvt::encode_tile(&[expected]).unwrap()
        );
    }
}

#[test]
fn decimal_levels_match_for_lines_and_bands() {
    for (inc, end) in [(0.1, 0.3), (0.2, 0.6), (0.3, 0.9)] {
        let spec = ContourExtractSpec::from_opts(Some(inc), Some(-end), Some(end)).unwrap();
        let expected = [-end, -2. * inc, -inc, 0., inc, 2. * inc, end];
        assert_eq!(resolve_contour_levels(-1., 1., &spec).unwrap(), expected);
        assert_eq!(resolve_isoband_breaks(-1., 1., &spec).unwrap(), expected);
    }
}

#[test]
fn isoband_limit_counts_partial_bands_once() {
    let spec = ContourExtractSpec::from_opts(Some(1e-9), None, None).unwrap();
    assert_eq!(
        resolve_isoband_breaks(0., 255.5e-9, &spec).unwrap().len(),
        257
    );
    assert!(resolve_isoband_breaks(0., 256.5e-9, &spec).is_err());
}

#[test]
fn exact_vector_multiples_survive_decimal_cleanup() {
    for d in [1000.000000000001, 1.0000000000000003e-15] {
        let spec = ContourExtractSpec::from_opts(Some(d), Some(d), Some(d)).unwrap();
        assert_eq!(resolve_contour_levels(0., 2. * d, &spec).unwrap(), [d]);
        let top = 256. * d;
        let spec = ContourExtractSpec::from_opts(Some(d), Some(0.), Some(top)).unwrap();
        let breaks = resolve_isoband_breaks(0., top, &spec).unwrap();
        assert_eq!(
            breaks,
            (0..=256).map(|k| f64::from(k) * d).collect::<Vec<_>>()
        );
        assert!(
            resolve_isoband_breaks(
                0.,
                top.next_up(),
                &ContourExtractSpec::from_opts(Some(d), None, None).unwrap()
            )
            .is_err()
        );
    }
    let raw = 3. * 0.1;
    let spec = ContourExtractSpec::from_opts(Some(0.1), Some(raw), Some(raw)).unwrap();
    assert_eq!(resolve_contour_levels(0., 1., &spec).unwrap(), [raw]);
}

#[test]
fn contour_lattice_exact_products_at_large_offsets() {
    let a = 41_943_363. * 0.1;
    let base = 1e9;
    let step = 1. / 64.;
    let huge = (1u64 << 53) as f64;
    for (left, right, inc, expected) in [
        (a - 0.1, a + 0.1, 0.1, vec![a]),
        (-a - 0.1, -a + 0.1, 0.1, vec![-a]),
        (
            base,
            base + 0.125,
            step,
            (1..=7).map(|i| base + f64::from(i) * step).collect(),
        ),
        (huge, huge + 8., 1., vec![huge + 2., huge + 4., huge + 6.]),
    ] {
        let spec = ContourExtractSpec::from_opts(
            Some(inc),
            expected.first().copied(),
            expected.last().copied(),
        )
        .unwrap();
        assert_eq!(
            resolve_contour_levels(left, right, &spec).unwrap(),
            expected
        );
        if expected.len() > 1 {
            assert_eq!(
                resolve_isoband_breaks(left, right, &spec).unwrap(),
                expected
            );
        }
        let bbox = [0., 0., 2., 2.];
        let grid =
            ContourGrid::from_pixel_centers_values(bbox, 2, 2, vec![left, right, left, right])
                .unwrap();
        let lines = features(&grid, VectorExtractMode::Contours, &spec);
        assert_eq!(lines.len(), expected.len());
        for (line, level) in lines.iter().zip(expected) {
            assert_eq!(line["properties"]["elevation"], level);
            let x = 0.5 + (level - left) / (right - left);
            assert_eq!(
                line["geometry"]["coordinates"],
                serde_json::json!([[[x, 0.5], [x, 1.5]]])
            );
        }
    }
}

#[tokio::test]
async fn wide_contours_and_isobands_respect_source_masks() {
    use cogzilla_tiff::fixture::RawTiffBuilder;

    let base = RawTiffBuilder::new(2, 2)
        .geo_bbox(4326, BBOX)
        .tiled(2, 2)
        .gdal_metadata(
            r#"<GDALMetadata>
        <Item name="SCALE" role="scale" sample="0">2</Item>
        <Item name="OFFSET" role="offset" sample="0">1</Item>
        </GDALMetadata>"#,
        );
    let i32_grid = base.clone().pixels_i32(&[1, 9, 1, 9]);
    let i64_grid = base.clone().bps(64).sample_format(2).pixels_bytes(
        [1_i64, 9, 1, 9]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect(),
    );
    let mask = RawTiffBuilder::new(2, 2)
        .new_subfile_type(4)
        .photometric(4)
        .bps(1)
        .tiled(2, 2)
        .pixels_bytes(vec![0x80, 0x80]);
    for (name, image) in [
        ("i32", i32_grid.clone()),
        ("u32", i32_grid.sample_format(1)),
        ("f64", base.clone().pixels_f64(&[1., 9., 1., 9.])),
        ("i64", i64_grid.clone()),
        ("u64", i64_grid.sample_format(1)),
    ] {
        let store = cogzilla_io::MemoryByteStore::new();
        store.insert("mem://plain", image.clone().build());
        store.insert("mem://masked", image.page(mask.clone()).build());
        let mut cases = vec![("mem://plain", false), ("mem://masked", true)];
        if name == "i32" {
            store.insert(
                "mem://alpha",
                base.clone()
                    .bands(2)
                    .extra_samples(2)
                    .pixels_i32(&[1, 255, 9, 0, 1, 255, 9, 0])
                    .build(),
            );
            cases.push(("mem://alpha", true));
        }
        let ctx = TilerContext::new(store, 1024 * 1024);
        for (uri, masked) in cases {
            let cog = ctx.open_cog(uri).await.unwrap();
            assert_eq!(
                cog.index.full_res().mask_ifd.is_some(),
                uri == "mem://masked"
            );
            for plan in [
                RenderPlan::single_band(1),
                RenderPlan::expr_str("b1 + 0").unwrap(),
            ] {
                for unscale in [true, false] {
                    for resample in [
                        ResampleMode::Nearest,
                        ResampleMode::Bilinear,
                        ResampleMode::Average,
                    ] {
                        let values = sample_cog_scalar_grid_with_ortho(
                            &ctx,
                            std::slice::from_ref(&cog),
                            &CogScalarGridRequest {
                                render_bbox: BBOX,
                                grid_crs: &CrsModel::WGS84,
                                width: 2,
                                height: 2,
                                bands: &plan.style,
                                resample,
                                nodata_override: None,
                                unscale,
                                ortho: &crate::ortho::OrthoOptions::default(),
                            },
                        )
                        .await
                        .unwrap();
                        assert_wide_ramp(values, masked, unscale);
                    }
                }
            }
        }
    }
}

fn assert_wide_ramp(values: Vec<f64>, masked: bool, unscale: bool) {
    // Level 10 only crosses the scaled ramp. Level 5 catches a raw mask bypass.
    let (low, high, level) = if unscale {
        (3., 19., 10.)
    } else {
        (1., 9., 5.)
    };
    for row in values.chunks_exact(2) {
        assert_eq!(row[0], low);
        if masked {
            assert!(row[1].is_nan(), "{values:?}");
        } else {
            assert_eq!(row[1], high);
        }
    }
    let grid = ContourGrid::from_pixel_centers_values(BBOX, 2, 2, values).unwrap();
    if !unscale {
        assert!(
            grid.contours(&[10.], MAX_CONTOUR_VERTICES)
                .unwrap()
                .is_empty()
        );
    }
    let spec = ContourExtractSpec::from_opts(Some(level), None, None).unwrap();
    let lines = features(&grid, VectorExtractMode::Contours, &spec);
    assert_eq!(lines.len(), usize::from(!masked));
    if !masked {
        assert_eq!(lines[0]["properties"]["elevation"], level);
    }
    assert_eq!(
        features(&grid, VectorExtractMode::Isobands, &spec).is_empty(),
        masked
    );
}

/// Signed shoelace area, relative to the first vertex for precision at large offsets.
fn signed_area(ring: &[[f64; 2]]) -> f64 {
    let [x0, y0] = ring[0];
    ring.windows(2)
        .map(|p| (p[0][0] - x0) * (p[1][1] - y0) - (p[1][0] - x0) * (p[0][1] - y0))
        .sum::<f64>()
        / 2.
}

type MultiPolygon = Vec<Vec<Vec<[f64; 2]>>>;

fn multi_polygon(feature: &serde_json::Value) -> MultiPolygon {
    serde_json::from_value(feature["geometry"]["coordinates"].clone()).unwrap()
}

fn plateau() -> ContourGrid {
    let values = vec![1.0f32, 100., 100., 1., 100., 100.];
    ContourGrid::from_pixel_centers_values([0., 0., 3., 2.], 3, 2, values).unwrap()
}

#[test]
fn isobands_keep_maximum_plateau_on_a_break() {
    let grid = plateau();
    let mode = VectorExtractMode::Isobands;
    // The pixel-center lattice spans x = 0.5..2.5 and y = 0.5..1.5 (two cells).
    for (maxz, breaks) in [
        (None, vec![0., 100., 200.]),
        (Some(150.), vec![0., 100., 150.]),
        (Some(100.), vec![0., 100.]),
    ] {
        let spec = ContourExtractSpec::from_opts(Some(100.), None, maxz).unwrap();
        assert_eq!(resolve_isoband_breaks(1., 100., &spec).unwrap(), breaks);

        let bands = features(&grid, mode, &spec);
        assert_eq!(bands.len(), breaks.len() - 1, "maxz={maxz:?}");
        let mut areas = Vec::new();
        for (band, pair) in bands.iter().zip(breaks.windows(2)) {
            assert_eq!(band["properties"]["min_elevation"], pair[0]);
            assert_eq!(band["properties"]["max_elevation"], pair[1]);
            let area: f64 = multi_polygon(band)
                .iter()
                .flatten()
                .map(|ring| signed_area(ring))
                .sum();
            areas.push(area);
        }
        // `[0, 100)` is the left cell; the plateau band is the right cell.
        assert!(areas.iter().all(|a| (a - 1.).abs() < 1e-9), "{areas:?}");

        let mut expected = MvtLayer::with_extent(mode.as_str(), mvt::DEFAULT_EXTENT, 0).unwrap();
        for (i, band) in grid
            .try_isobands(&breaks, MAX_CONTOUR_VERTICES)
            .unwrap()
            .iter()
            .enumerate()
        {
            assert!(!band.polygons.is_empty());
            expected.push_polygons_in_bbox(
                Some(i as u64 + 1),
                &band.polygons,
                grid.bbox(),
                [
                    ("min_elevation", MvtValue::Double(breaks[i])),
                    ("max_elevation", MvtValue::Double(breaks[i + 1])),
                ],
            );
        }
        assert_eq!(expected.len(), breaks.len() - 1);
        assert_eq!(
            extract_vector_mvt(&grid, grid.bbox(), mode, &spec, 0).unwrap(),
            mvt::encode_tile(&[expected]).unwrap()
        );
    }
}

fn bounds(ring: &[[f64; 2]], axis: usize) -> (f64, f64) {
    ring.iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
            (lo.min(p[axis]), hi.max(p[axis]))
        })
}

/// Every hole lies strictly inside its shell, with RFC 7946 winding. Returns the hole count.
fn assert_holes_inside_shells(polygons: &MultiPolygon) -> usize {
    let mut holes = 0;
    for polygon in polygons {
        let (shell, rest) = polygon.split_first().unwrap();
        assert!(signed_area(shell) > 0., "exterior must be CCW: {shell:?}");
        for hole in rest {
            assert!(signed_area(hole) < 0., "hole must be CW: {hole:?}");
            for axis in [0, 1] {
                let (lo, hi) = bounds(shell, axis);
                assert!(
                    hole.iter().all(|p| lo < p[axis] && p[axis] < hi),
                    "hole {hole:?} escapes shell {shell:?} on axis {axis}"
                );
            }
            holes += 1;
        }
    }
    holes
}

/// A center peak (isobands) or a distinct center class (polygonize) cuts one hole.
fn assert_peak_hole(grid_crs: &CrsModel, bbox: [f64; 4]) {
    let values = vec![1.0f32, 1., 1., 1., 15., 1., 1., 1., 1.];
    let spec = ContourExtractSpec::from_opts(Some(10.), None, None).unwrap();
    for mode in [VectorExtractMode::Isobands, VectorExtractMode::Polygonize] {
        let grid = ContourGrid::from_pixel_centers_values(bbox, 3, 3, values.clone()).unwrap();
        let bytes = extract_vector_geojson(&grid, grid_crs, &CrsModel::WGS84, mode, &spec).unwrap();
        let fc: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let mut holes = 0;
        for feature in fc["features"].as_array().unwrap() {
            let polygons = multi_polygon(feature);
            // The whole grid is tiny, so no ring may span the globe.
            for ring in polygons.iter().flatten() {
                let (lo, hi) = bounds(ring, 0);
                assert!(hi - lo < 1., "{mode:?} {bbox:?}: {ring:?}");
            }
            holes += assert_holes_inside_shells(&polygons);
        }
        assert_eq!(holes, 1, "{mode:?} {bbox:?}");
    }
}

#[test]
fn antimeridian_holes_stay_in_geographic_shells() {
    // Shift the grid by fractions of a cell so rings start on either side of 180.
    for center in [180., -180.] {
        for offset in [-0.005, -0.002, 0., 0.002, 0.005] {
            let x = center + offset;
            assert_peak_hole(&CrsModel::WGS84, [x - 0.01, -0.01, x + 0.01, 0.01]);
        }
    }
}

#[test]
fn antimeridian_holes_stay_in_web_mercator_shells() {
    let (edge, _) = cogzilla_proj::lonlat_deg_to_mercator(180., 0.);
    for center in [edge, -edge] {
        for offset in [-500., -200., 0., 200., 500.] {
            let x = center + offset;
            assert_peak_hole(
                &CrsModel::WEB_MERCATOR,
                [x - 1000., -1000., x + 1000., 1000.],
            );
        }
    }
}

#[test]
fn antimeridian_holes_stay_in_nztm_shells() {
    // EPSG:2193 is the NZTM2000Quad grid CRS.
    let nztm = CrsModel::from_epsg(2193).unwrap();
    for lon in [180., -180.] {
        let (x, y) = nztm.from_lonlat_deg_raw(lon, -40.);
        for offset in [-500., -200., 0., 200., 500.] {
            let x = x + offset;
            assert_peak_hole(&nztm, [x - 1000., y - 1000., x + 1000., y + 1000.]);
        }
    }
}

#[test]
fn isoband_cap_counts_the_band_above_a_maximum_on_a_break() {
    let mut spec = ContourExtractSpec::from_opts(Some(10.), None, None).unwrap();
    spec.max_levels = 3;
    assert_eq!(
        resolve_isoband_breaks(0., 20., &spec).unwrap(),
        [0., 10., 20., 30.]
    );
    assert!(resolve_isoband_breaks(0., 30., &spec).is_err());
    spec.maxz = Some(30.);
    assert_eq!(resolve_isoband_breaks(0., 30., &spec).unwrap().len(), 4);
}

#[test]
fn wide_shell_holes_stay_inside_their_shell() {
    let rect =
        |x0: f64, x1: f64, y0: f64, y1: f64| vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]];
    // Shells wider than 180 degrees need intermediate vertices to unwrap continuously.
    for sign in [1., -1.] {
        let shell: Vec<[f64; 2]> = [
            [0., 0.],
            [150., 0.],
            [300., 0.],
            [300., 10.],
            [150., 10.],
            [0., 10.],
            [0., 0.],
        ]
        .into_iter()
        .map(|[x, y]| [sign * x, y])
        .collect();
        // Holes near both ends and the middle of the shell.
        let holes = [(5., 15.), (145., 155.), (280., 290.)].map(|(a, b): (f64, f64)| {
            rect((sign * a).min(sign * b), (sign * a).max(sign * b), 2., 8.)
        });
        let mut polygon = vec![shell];
        polygon.extend(holes.clone());
        let out =
            reproject_polygons_geojson(vec![polygon], &CrsModel::WGS84, &CrsModel::WGS84, true);
        assert_eq!(assert_holes_inside_shells(&out), 3);
        for (got, want) in out[0][1..].iter().zip(&holes) {
            assert_eq!(bounds(got, 0), bounds(want, 0));
        }
    }
}
