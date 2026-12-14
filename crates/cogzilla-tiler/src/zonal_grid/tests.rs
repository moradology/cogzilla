use super::*;
use serde_json::{Value, json};

fn grid(counts: &[u32], width: usize) -> Vec<String> {
    counts
        .chunks(width)
        .map(|row| row.iter().map(|c| if *c > 0 { '#' } else { '.' }).collect())
        .collect()
}

#[test]
fn all_touched_takes_centres_and_edges() {
    let square = vec![vec![
        (1.2, 1.2),
        (3.6, 1.2),
        (3.6, 3.6),
        (1.2, 3.6),
        (1.2, 1.2),
    ]];
    let mask = cover_counts(std::slice::from_ref(&square), 5, 5, 1).unwrap();
    assert_eq!(
        grid(&mask, 5),
        [".....", ".###.", ".###.", ".###.", "....."]
    );

    let sliver = vec![vec![
        (0.1, 0.1),
        (3.9, 2.2),
        (3.9, 2.3),
        (0.1, 0.2),
        (0.1, 0.1),
    ]];
    let mask = cover_counts(std::slice::from_ref(&sliver), 4, 3, 1).unwrap();
    assert_eq!(grid(&mask, 4), ["##..", ".###", "...#"]);

    let holed = vec![
        vec![(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0)],
        vec![(1.6, 1.6), (4.4, 1.6), (4.4, 4.4), (1.6, 4.4), (1.6, 1.6)],
    ];
    let mask = cover_counts(std::slice::from_ref(&holed), 6, 6, 1).unwrap();
    assert_eq!(
        grid(&mask, 6),
        ["######", "######", "##..##", "##..##", "######", "######"]
    );
}

#[test]
fn coverage_is_the_share_of_sub_cells() {
    let ring = vec![vec![
        (0.0, 0.0),
        (1.1, 0.0),
        (1.1, 1.0),
        (0.0, 1.0),
        (0.0, 0.0),
    ]];
    let counts = cover_counts(std::slice::from_ref(&ring), 2, 1, 10).unwrap();
    assert_eq!(counts[0], 100);
    assert_eq!(counts[1], 20);
    let huge = vec![vec![
        (-1.0e9, -1.0e9),
        (2.0e9, -1.0e9),
        (0.0, 2.0e9),
        (-1.0e9, -1.0e9),
    ]];
    assert_eq!(
        cover_counts(std::slice::from_ref(&huge), 2, 1, 10).unwrap(),
        [100, 100]
    );
    let far = vec![vec![(10.0, 10.0), (12.0, 10.0), (12.0, 12.0), (10.0, 10.0)]];
    assert!(
        cover_counts(std::slice::from_ref(&far), 2, 1, 10)
            .unwrap()
            .iter()
            .all(|c| *c == 0)
    );
    let comb: Vec<Ring> = (0..4096)
        .map(|i| {
            vec![
                (0.0, i as f64),
                (64.0, i as f64),
                (64.0, i as f64 + 0.5),
                (0.0, i as f64),
            ]
        })
        .collect();
    assert!(cover_counts(std::slice::from_ref(&comb), 64, 64, 1).is_ok());
    assert!(cover_counts(std::slice::from_ref(&comb), 64, 64, 1000).is_err());
}

#[test]
fn statistics_follow_rio_tiler() {
    let values: Vec<f64> = vec![1.0, 2.0, 2.0, 3.0, f64::NAN, 5.0, 6.0, 7.0, f64::NAN, 10.0];
    let coverage = vec![1f32; 10];
    let s = band_statistics(&values, &coverage, "red_b1", &StatsOptions::default());
    assert_eq!(s["min"], 1.0);
    assert_eq!(s["max"], 10.0);
    assert_eq!(s["mean"], 4.5);
    assert_eq!(s["count"], 8.0);
    assert_eq!(s["sum"], 36.0);
    assert_eq!(s["median"], 3.0);
    assert_eq!(s["majority"], 2.0);
    assert_eq!(s["minority"], 1.0);
    assert_eq!(s["unique"], 7.0);
    assert_eq!(s["valid_pixels"], 8.0);
    assert_eq!(s["masked_pixels"], 2.0);
    assert_eq!(s["valid_percent"], 80.0);
    assert_eq!(s["description"], "red_b1");
    assert_eq!(s["percentile_2"], 1.0);
    assert_eq!(s["percentile_98"], 10.0);
    assert_eq!(s["histogram"][0], json!([1, 2, 1, 0, 1, 1, 1, 0, 0, 1]));
    assert_eq!(s["histogram"][1][1], 1.9);
    assert_eq!(s["histogram"][1][10], 10.0);
    let std = s["std"].as_f64().unwrap();
    assert!((std - 8.25f64.sqrt()).abs() < 1e-12, "{std}");

    let s = band_statistics(&[1.0, 3.0], &[0.25, 0.75], "x", &StatsOptions::default());
    assert_eq!(s["mean"], 2.5);
    assert_eq!(s["count"], 1.0);
    assert_eq!(s["median"], 3.0);

    let opts = StatsOptions {
        categorical: true,
        categories: vec![2.0, 4.0],
        ..Default::default()
    };
    let s = band_statistics(&values, &coverage, "x", &opts);
    assert_eq!(s["histogram"], json!([[2, 0], [2, 4]]));
    let opts = StatsOptions {
        bins: Bins::Edges(vec![0.0, 2.0, 10.0]),
        ..Default::default()
    };
    assert_eq!(
        band_statistics(&values, &coverage, "x", &opts)["histogram"][0],
        json!([1, 7])
    );
    let opts = StatsOptions {
        bins: Bins::Count(2),
        range: Some((0.0, 4.0)),
        percentiles: vec![50],
        ..Default::default()
    };
    let s = band_statistics(&values, &coverage, "x", &opts);
    assert_eq!(s["histogram"], json!([[1, 3], [0.0, 2.0, 4.0]]));
    assert_eq!(s["percentile_50"], 3.0);
    assert!(s.get("percentile_2").is_none());

    let s = band_statistics(&[f64::NAN], &[1.0], "x", &StatsOptions::default());
    assert_eq!(s["min"], Value::Null);
    assert_eq!(s["valid_pixels"], 0.0);
    assert_eq!(s["histogram"][0], json!([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
}

#[test]
fn diagonal_burn_owns_interior_corners_and_excludes_terminal_corner() {
    for (a, expected) in [
        ((0.5, 0.5), ["#....", ".#...", ".....", ".....", "....."]),
        ((0.5, 3.5), [".....", ".....", ".#...", "##...", "....."]),
    ] {
        let b = (2.0, 2.0);
        for line in [vec![a, b], vec![b, a]] {
            let shape = GridShape {
                lines: vec![line],
                ..Default::default()
            };
            assert_eq!(
                grid(&shape_cover_counts(&shape, 5, 5, 1).unwrap(), 5),
                expected
            );
        }
    }
}

#[test]
fn short_lines_crossing_a_grid_edge_burn_both_cells() {
    for (a, b, w, h) in [
        ((0.998, 0.5), (1.002, 0.5), 2, 1),
        ((0.5, 0.998), (0.5, 1.002), 1, 2),
    ] {
        let shape = GridShape {
            lines: vec![vec![a, b]],
            ..Default::default()
        };
        assert_eq!(shape_cover_counts(&shape, w, h, 1).unwrap(), [1, 1]);
    }
}

#[test]
fn lines_and_points_burn_the_cells_they_touch() {
    let shape = GridShape {
        polygons: vec![vec![vec![
            (3.2, 0.2),
            (4.8, 0.2),
            (4.8, 1.8),
            (3.2, 1.8),
            (3.2, 0.2),
        ]]],
        lines: vec![vec![(0.2, 0.5), (2.8, 0.5)], vec![(3.5, 0.5), (4.5, 1.5)]],
        points: vec![(0.5, 2.5)],
    };
    let mask = shape_cover_counts(&shape, 5, 3, 1).unwrap();
    assert_eq!(grid(&mask, 5), ["#####", "...##", "#...."]);
    assert!(mask.iter().all(|c| *c <= 1));
    let counts = shape_cover_counts(
        &GridShape {
            lines: vec![vec![(0.0, 0.5), (1.95, 0.5)]],
            points: vec![(2.5, 0.5)],
            ..Default::default()
        },
        3,
        1,
        10,
    )
    .unwrap();
    assert_eq!(counts, [10, 10, 1]);
}

#[test]
fn polygons_that_overlap_are_counted_once() {
    let square = |x: f64| vec![(x, 0.0), (x + 2.0, 0.0), (x + 2.0, 2.0), (x, 2.0), (x, 0.0)];
    let both = [vec![square(0.5)], vec![square(1.5)]];
    let counts = cover_counts(&both, 5, 2, 2).unwrap();
    assert_eq!(counts, [2, 4, 4, 4, 0, 2, 4, 4, 4, 0]);
    let one = [vec![square(0.5), square(1.5)]];
    assert_ne!(cover_counts(&one, 5, 2, 2).unwrap(), counts);
}

#[test]
fn rejects_cover_scale_whose_square_overflows_u32() {
    let shape = GridShape::default();
    assert!(shape_cover_counts(&shape, 1, 1, 65_536).is_err());
}

fn cover_counts(
    polygons: &[Vec<Ring>],
    width: usize,
    height: usize,
    scale: usize,
) -> Result<Vec<u32>, String> {
    shape_cover_counts(
        &GridShape {
            polygons: polygons.to_vec(),
            ..Default::default()
        },
        width,
        height,
        scale,
    )
}
