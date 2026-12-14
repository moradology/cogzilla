use super::*;

#[test]
fn table_and_supported_names_are_in_lockstep() {
    assert_eq!(SUPPORTED_ALGORITHMS.len(), ALGORITHMS.len());
    for (name, def) in SUPPORTED_ALGORITHMS.iter().zip(ALGORITHMS.iter()) {
        assert_eq!(*name, def.name);
        assert!(is_supported_algorithm(def.name));
        assert_eq!(lookup_algorithm(def.name).map(|d| d.id), Some(def.id));
        assert!(get_algorithm_json(def.name).is_ok());
        for alias in def.aliases {
            assert!(is_supported_algorithm(alias));
            assert_eq!(lookup_algorithm(alias).map(|d| d.id), Some(def.id));
        }
    }
    let hs = get_algorithm_json("hillshade").unwrap();
    assert_eq!(hs["title"], "Hillshade");
    assert_eq!(hs["outputs"]["dtype"], "uint8");
    assert_eq!(hs["parameters"]["azimuth"]["maximum"], 360);
    let aspect = get_algorithm_json("aspect").unwrap();
    assert_eq!(aspect["outputs"]["dtype"], "float32");
    assert_eq!(aspect["outputs"]["max"], json!([360.0]));
    assert_eq!(aspect["parameters"]["buffer"]["default"], 3);
    let contours = get_algorithm_json("contours").unwrap();
    assert_eq!(contours["outputs"]["nbands"], 3);
    assert_eq!(contours["parameters"]["increment"]["type"], "integer");
    let ni = get_algorithm_json("normalizedIndex").unwrap();
    assert_eq!(ni["title"], "Normalized Difference Index");
    assert_eq!(get_algorithm_json("normalizedindex").unwrap(), ni);
    let lee = get_algorithm_json("lee").unwrap();
    assert_eq!(lee["title"], "Lee Speckle Filter");
    assert_eq!(lee["outputs"]["dtype"], "float32");
    assert_eq!(lee["parameters"]["window"]["default"], 7);
    assert_eq!(lee["parameters"]["to_db"]["type"], "boolean");
    let curv = get_algorithm_json("curvature").unwrap();
    assert_eq!(curv["outputs"]["dtype"], "float32");
    assert_eq!(curv["parameters"]["kind"]["type"], "string");
    assert_eq!(curv["parameters"]["kind"]["default"], "mean");
    assert_eq!(
        curv["parameters"]["kind"]["enum"],
        json!(["mean", "profile", "planform", "tangential", "gaussian"])
    );
}
