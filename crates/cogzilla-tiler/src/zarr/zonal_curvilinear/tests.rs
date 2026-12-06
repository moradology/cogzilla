use super::*;

#[test]
fn duplicate_half_cell_and_crossing_triangles_are_scale_invariant() {
    for (w, h) in [(1.0, 1.0), (1e-14, 1.0), (1e-16, 1e-12)] {
        let corners = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)];
        let polygon = |ring| PreparedPolygon {
            bounds: finite_points_bounds(&ring).unwrap(),
            rings: vec![ring],
            candidate_window: [0, 0, 1, 1],
        };
        let half = || polygon(vec![(0.0, 0.0), (w / 2.0, 0.0), (w / 2.0, h), (0.0, h)]);
        let a = polygon(vec![(0.0, 0.0), (w, 0.0), (0.0, h)]);
        let b = polygon(vec![(0.0, 0.0), (w, 0.0), (w, h)]);
        let mut scratch = ClipScratch::default();
        for (polygons, expected) in [([half(), half()], 0.5), ([a, b], 0.75)] {
            let frac =
                cell_quad_coverage(corners, false, &polygons, 0, 0, &mut scratch).unwrap();
            assert!(
                (frac - expected).abs() < 1e-12,
                "fraction {frac} for {w} x {h}"
            );
        }
    }
}

#[test]
fn slab_charges_crossing_events_before_growth() {
    use std::sync::Arc;

    // Same vertex count in both cases. Reversing the order on the right makes
    // every thin strip cross every other one inside the cell.
    let run = |crossing, limit| {
        let budget = Arc::new(WorkingMemoryBudget::new(limit));
        let mut lease = budget.try_acquire(1).unwrap();
        let mut scratch = ClipScratch {
            slab_budget: Some(SlabBudget {
                budget: &budget,
                lease: &mut lease,
                base: 1,
                max_vertices: 0,
            }),
            ..Default::default()
        };
        for i in 0..32 {
            let left = i as f64 / 32.0;
            let right = if crossing {
                (31 - i) as f64 / 32.0
            } else {
                left
            };
            scratch.active_parts.push(ActivePart {
                ext: vec![
                    (0.0, left),
                    (1.0, right),
                    (1.0, right + 0.01),
                    (0.0, left + 0.01),
                ],
                holes: Vec::new(),
            });
        }
        let result = slab_union_area(1.0, &mut scratch);
        (result, scratch.xs.capacity(), budget.peak_bytes())
    };
    let (parallel, initial, peak) = run(false, u64::MAX);
    assert!((parallel.unwrap() - 0.32).abs() < 1e-12);
    let (denied, capacity, limited_peak) = run(true, peak);
    assert!(matches!(
        denied,
        Err(ZarrError::Work(cogzilla_raster::WorkError::TooLarge { .. }))
    ));
    assert_eq!((capacity, limited_peak), (initial, peak));
    let (allowed, capacity, crossing_peak) = run(true, u64::MAX);
    assert!((0.0..0.32).contains(&allowed.unwrap()));
    assert!(capacity > initial && crossing_peak > peak);
}
