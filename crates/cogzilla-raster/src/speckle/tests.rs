use super::*;

#[test]
fn window_clamping_odd_enforcing_and_halo_pixels() {
    let cases = [
        (0u8, 3u8, 1usize),
        (1, 3, 1),
        (2, 3, 1),
        (3, 3, 1),
        (4, 5, 2),
        (5, 5, 2),
        (6, 7, 3),
        (7, 7, 3),
        (14, 15, 7),
        (15, 15, 7),
        (16, 15, 7),
        (255, 15, 7),
    ];
    for (raw, expected_w, expected_halo) in cases {
        for alg in [
            SpeckleAlgorithm::Lee {
                window: raw,
                looks: 1.0,
                to_db: false,
            },
            SpeckleAlgorithm::GammaMap {
                window: raw,
                looks: 1.0,
                to_db: false,
            },
            SpeckleAlgorithm::RefinedLee {
                window: raw,
                looks: 1.0,
                to_db: false,
            },
        ] {
            assert_eq!(alg.window(), expected_w, "raw={raw}, alg={alg:?}");
            assert_eq!(alg.halo_pixels(), expected_halo, "raw={raw}, alg={alg:?}");
        }
    }
}

#[test]
fn looks_clamping_to_db_toggle_and_gpu_mode() {
    for (raw, expected) in [
        (-10.0f32, 0.25),
        (0.0, 0.25),
        (0.1, 0.25),
        (0.25, 0.25),
        (4.5, 4.5),
    ] {
        let lee = SpeckleAlgorithm::Lee {
            window: 7,
            looks: raw,
            to_db: false,
        };
        assert_eq!(lee.looks(), expected);
        let gm = SpeckleAlgorithm::GammaMap {
            window: 7,
            looks: raw,
            to_db: false,
        };
        assert_eq!(gm.looks(), expected);
        let rl = SpeckleAlgorithm::RefinedLee {
            window: 7,
            looks: raw,
            to_db: false,
        };
        assert_eq!(rl.looks(), expected);
    }

    let lee = SpeckleAlgorithm::Lee {
        window: 9,
        looks: 2.0,
        to_db: false,
    };
    assert!(!lee.to_db());
    assert_eq!(
        lee.with_to_db(true),
        SpeckleAlgorithm::Lee {
            window: 9,
            looks: 2.0,
            to_db: true
        }
    );
    assert!(lee.with_to_db(true).to_db());
    assert_eq!(lee.gpu_mode(), Some(0));

    let gm = SpeckleAlgorithm::GammaMap {
        window: 5,
        looks: 3.0,
        to_db: true,
    };
    assert!(gm.to_db());
    assert_eq!(
        gm.with_to_db(false),
        SpeckleAlgorithm::GammaMap {
            window: 5,
            looks: 3.0,
            to_db: false
        }
    );
    assert_eq!(gm.gpu_mode(), Some(1));

    let rl = SpeckleAlgorithm::RefinedLee {
        window: 11,
        looks: 4.0,
        to_db: false,
    };
    assert_eq!(
        rl.with_to_db(true),
        SpeckleAlgorithm::RefinedLee {
            window: 11,
            looks: 4.0,
            to_db: true
        }
    );
    assert_eq!(rl.gpu_mode(), None);
}

#[test]
fn from_str_aliases_whitespace_and_errors() {
    assert_eq!(
        "  LEE  ".parse::<SpeckleAlgorithm>().unwrap(),
        SpeckleAlgorithm::Lee {
            window: 7,
            looks: 1.0,
            to_db: false
        }
    );
    assert_eq!(
        "GammaMap".parse::<SpeckleAlgorithm>().unwrap(),
        SpeckleAlgorithm::GammaMap {
            window: 7,
            looks: 1.0,
            to_db: false
        }
    );
    assert_eq!(
        "gamma_map".parse::<SpeckleAlgorithm>().unwrap(),
        SpeckleAlgorithm::GammaMap {
            window: 7,
            looks: 1.0,
            to_db: false
        }
    );
    assert_eq!(
        "refinedlee".parse::<SpeckleAlgorithm>().unwrap(),
        SpeckleAlgorithm::RefinedLee {
            window: 7,
            looks: 1.0,
            to_db: false
        }
    );
    assert_eq!(
        "  REFINED_LEE\n".parse::<SpeckleAlgorithm>().unwrap(),
        SpeckleAlgorithm::RefinedLee {
            window: 7,
            looks: 1.0,
            to_db: false
        }
    );
    assert!("".parse::<SpeckleAlgorithm>().is_err());
    assert!("frost".parse::<SpeckleAlgorithm>().is_err());
}
