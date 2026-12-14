use super::*;

fn ts(secs: u64) -> Bound {
    Timestamp::Value(SystemTime::UNIX_EPOCH + Duration::from_secs(secs))
}

#[test]
fn deterministic_orderby_appends_missing_pk_tiebreakers() {
    assert_eq!(
        deterministic_orderby("datetime DESC, id DESC"),
        "datetime DESC, id DESC, collection ASC"
    );
    assert_eq!(
        deterministic_orderby("datetime ASC, collection DESC, id ASC"),
        "datetime ASC, collection DESC, id ASC"
    );
    assert_eq!(
        deterministic_orderby("datetime DESC"),
        "datetime DESC, collection ASC, id ASC"
    );
}

#[test]
fn set_hrefs_validates_length_presence_and_absoluteness() {
    let mut item = MosaicItem {
        id: "i1".into(),
        collection: Some("c".into()),
        bbox: None,
        assets: Default::default(),
        self_href: None,
    };
    let assets = vec!["visual".to_string(), "nir".to_string()];

    // Matching absolute URLs and root paths succeed.
    assert!(set_hrefs(
        &mut item,
        &assets,
        vec![
            Some("https://example.test/v.tif".into()),
            Some("/data/nir.tif".into()),
        ],
        None,
    ));
    assert_eq!(
        item.asset_href("visual").as_deref(),
        Some("https://example.test/v.tif")
    );
    assert_eq!(item.asset_href("nir").as_deref(), Some("/data/nir.tif"));

    // /vsi* paths also count as absolute.
    let mut vsi_item = MosaicItem {
        id: "i2".into(),
        collection: None,
        bbox: None,
        assets: Default::default(),
        self_href: None,
    };
    assert!(set_hrefs(
        &mut vsi_item,
        &["b1".to_string()],
        vec![Some("/vsis3/bucket/b1.tif".into())],
        None,
    ));

    // Length mismatch, missing href, and relative href without self_href all return false.
    assert!(!set_hrefs(
        &mut item,
        &assets,
        vec![Some("https://example.test/v.tif".into())],
        None,
    ));
    assert!(!set_hrefs(
        &mut item,
        &assets,
        vec![Some("https://example.test/v.tif".into()), None],
        None,
    ));
    assert!(!set_hrefs(
        &mut item,
        &assets,
        vec![
            Some("./relative.tif".into()),
            Some("https://example.test/n.tif".into())
        ],
        None,
    ));
    assert!(!set_hrefs(
        &mut item,
        &assets,
        vec![
            Some("relative.tif".into()),
            Some("https://example.test/n.tif".into())
        ],
        None,
    ));

    // Empty asset list with empty hrefs succeeds.
    assert!(set_hrefs(&mut item, &[], vec![], None));
}

#[test]
fn issue_1704_lean_item_with_root_relative_href_preserves_remote_self_href_and_ssrf_policy() {
    let mut item = MosaicItem {
        id: "remote-1".into(),
        collection: Some("col".into()),
        bbox: None,
        assets: Default::default(),
        self_href: None,
    };
    let assets = vec!["visual".to_string(), "local_evil".to_string()];
    assert!(set_hrefs(
        &mut item,
        &assets,
        vec![
            Some("/tiles/1.tif".into()),
            Some("file:///etc/passwd".into()),
        ],
        Some("https://remote.example/stac/col/items/remote-1.json".into()),
    ));

    // Remote self_href is preserved so root-relative href resolves to remote origin.
    assert_eq!(
        item.self_href.as_deref(),
        Some("https://remote.example/stac/col/items/remote-1.json")
    );
    let resolved = item.asset_href("visual").unwrap();
    assert_eq!(resolved, "https://remote.example/tiles/1.tif");
    assert!(item.check_asset_href_remote_policy(&resolved).is_ok());

    // Remote SSRF policy still blocks local file:// assets on the lean item.
    let evil = item.asset_href("local_evil").unwrap();
    assert_eq!(evil, "file:///etc/passwd");
    assert!(matches!(
        item.check_asset_href_remote_policy(&evil),
        Err(PgStacError::ForbiddenLocalAsset(_))
    ));
}

#[test]
fn issue_1704_w2_lean_malformed_remote_self_href_rejects_root_relative_asset() {
    let mut item = MosaicItem {
        id: "bad-remote".into(),
        collection: Some("col".into()),
        bbox: None,
        assets: Default::default(),
        self_href: None,
    };
    let assets = vec!["visual".to_string()];
    // Malformed remote self_href + root-relative asset must fail closed (return false),
    // NOT discard self_href as None and accept `/etc/passwd` as local.
    assert!(!set_hrefs(
        &mut item,
        &assets,
        vec![Some("/etc/passwd".into())],
        Some("https:///bad/item.json".into()),
    ));
    assert_eq!(item.self_href.as_deref(), Some("https:///bad/item.json"));
    assert!(matches!(
        item.check_asset_href_remote_policy("/etc/passwd"),
        Err(PgStacError::ForbiddenLocalAsset(_))
    ));

    // Mixed-case HTTP:// self_href enforces remote policy on lean items too.
    let mut mixed = MosaicItem {
        id: "mixed-remote".into(),
        collection: Some("col".into()),
        bbox: None,
        assets: Default::default(),
        self_href: None,
    };
    assert!(set_hrefs(
        &mut mixed,
        &["visual".to_string(), "evil".to_string()],
        vec![
            Some("/tiles/1.tif".into()),
            Some("file:///etc/passwd".into())
        ],
        Some("HTTP://example.com/stac/items/mixed.json".into()),
    ));
    assert_eq!(
        mixed.asset_href("visual").as_deref(),
        Some("HTTP://example.com/tiles/1.tif")
    );
    assert!(
        mixed
            .check_asset_href_remote_policy("HTTP://example.com/tiles/1.tif")
            .is_ok()
    );
    assert!(matches!(
        mixed.check_asset_href_remote_policy("file:///etc/passwd"),
        Err(PgStacError::ForbiddenLocalAsset(_))
    ));
}

#[test]
fn runs_groups_chunks_exponentially_folding_empty_chunks() {
    // Unbounded plan yields one run and then terminates.
    let unbounded = Plan {
        sql: String::new(),
        chunks: None,
        descending: false,
    };
    let mut runs = Runs {
        plan: &unbounded,
        next: 0,
        span: 1,
    };
    assert!(runs.more());
    assert!(runs.next().is_some());
    assert!(!runs.more());
    assert!(runs.next().is_none());

    // Ascending chunks: empty chunks do not count toward span (1, 2, 4).
    let asc = Plan {
        sql: String::new(),
        chunks: Some(vec![
            (ts(0), ts(10), false),  // empty before 1st non-empty
            (ts(10), ts(20), true),  // run 1 (span=1)
            (ts(20), ts(30), false), // trailing empty folded into run 1
            (ts(30), ts(40), true),  // run 2 (span=2)
            (ts(40), ts(50), true),  // run 2
            (ts(50), ts(60), true),  // run 3 (span=4)
        ]),
        descending: false,
    };
    let mut runs = Runs {
        plan: &asc,
        next: 0,
        span: 1,
    };
    assert_eq!(runs.next(), Some((&ts(0), &ts(30))));
    assert_eq!(runs.next(), Some((&ts(30), &ts(50))));
    assert_eq!(runs.next(), Some((&ts(50), &ts(60))));
    assert_eq!(runs.next(), None);

    // Descending chunks: run bounds are (last.0, first.1).
    let desc = Plan {
        sql: String::new(),
        chunks: Some(vec![
            (ts(50), ts(60), false),
            (ts(40), ts(50), true),
            (ts(30), ts(40), true),
            (ts(20), ts(30), true),
        ]),
        descending: true,
    };
    let mut runs = Runs {
        plan: &desc,
        next: 0,
        span: 1,
    };
    assert_eq!(runs.next(), Some((&ts(40), &ts(60))));
    assert_eq!(runs.next(), Some((&ts(20), &ts(40))));
    assert_eq!(runs.next(), None);
}

#[test]
fn issue_2827_non_positive_limits_select_nothing_in_both_lookups() {
    let with = |items_limit, scan_limit| SearchLimits {
        items_limit,
        scan_limit,
        ..SearchLimits::default()
    };
    for items_limit in [0, -1, i32::MIN] {
        assert!(selects_nothing(&with(items_limit, 10_000)), "{items_limit}");
    }
    for scan_limit in [0, -1, i32::MIN] {
        assert!(selects_nothing(&with(100, scan_limit)), "{scan_limit}");
    }
    assert!(!selects_nothing(&with(1, 1)));
    assert!(!selects_nothing(&SearchLimits::default()));
}
