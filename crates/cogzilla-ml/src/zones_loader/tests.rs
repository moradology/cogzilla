use super::*;

#[test]
fn parse_geojson_features_handles_empty_fc_geojsonseq_and_bbox_filter() {
    let (empty, crs) = parse_geojson_features("   \n\t ", None).unwrap();
    assert!(empty.is_empty());
    assert!(crs.is_geographic());

    // FeatureCollection with 2 polygons + 1 null geometry.
    let fc = r#"{
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"cls": 1},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
                    }
                },
                {
                    "type": "Feature",
                    "properties": {"cls": 2},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[10.0, 10.0], [11.0, 10.0], [11.0, 11.0], [10.0, 11.0], [10.0, 10.0]]]
                    }
                },
                {
                    "type": "Feature",
                    "properties": {"cls": 3},
                    "geometry": null
                }
            ]
        }"#;
    let (all, _) = parse_geojson_features(fc, None).unwrap();
    assert_eq!(all.len(), 2, "null geometry should be filtered out");

    let (filtered, _) = parse_geojson_features(fc, Some([-0.5, -0.5, 2.0, 2.0])).unwrap();
    assert_eq!(filtered.len(), 1);

    // GeoJSONSeq (newline-delimited features)
    let seq = concat!(
        r#"{"type":"Feature","properties":{"id":1},"geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}}"#,
        "\n",
        r#"{"type":"Feature","properties":{"id":2},"geometry":{"type":"Polygon","coordinates":[[[5,5],[6,5],[6,6],[5,6],[5,5]]]}}"#,
        "\n"
    );
    let (seq_feats, _) = parse_geojson_features(seq, Some([4.5, 4.5, 6.5, 6.5])).unwrap();
    assert_eq!(seq_feats.len(), 1);
}
