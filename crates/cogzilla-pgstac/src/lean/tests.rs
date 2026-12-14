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
    let mut runs = Runs {
        chunks: UNBOUNDED,
        descending: false,
        next: 0,
        span: 1,
    };
    assert!(runs.more());
    assert!(runs.next().is_some());
    assert!(!runs.more());
    assert!(runs.next().is_none());

    // Ascending chunks: empty chunks do not count toward span (1, 2, 4).
    let asc = [
        (ts(0), ts(10), false),  // empty before 1st non-empty
        (ts(10), ts(20), true),  // run 1 (span=1)
        (ts(20), ts(30), false), // trailing empty folded into run 1
        (ts(30), ts(40), true),  // run 2 (span=2)
        (ts(40), ts(50), true),  // run 2
        (ts(50), ts(60), true),  // run 3 (span=4)
    ];
    let mut runs = Runs {
        chunks: &asc,
        descending: false,
        next: 0,
        span: 1,
    };
    assert_eq!(runs.next(), Some((&ts(0), &ts(30))));
    assert_eq!(runs.next(), Some((&ts(30), &ts(50))));
    assert_eq!(runs.next(), Some((&ts(50), &ts(60))));
    assert_eq!(runs.next(), None);

    // Descending chunks: run bounds are (last.0, first.1).
    let desc = [
        (ts(50), ts(60), false),
        (ts(40), ts(50), true),
        (ts(30), ts(40), true),
        (ts(20), ts(30), true),
    ];
    let mut runs = Runs {
        chunks: &desc,
        descending: true,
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

/// A client of a fake server that answers every query with the next of `answers`, each a
/// list of `chunker` rows (start and end in seconds since 2000, whether it has rows), and
/// counts the queries it was asked.
async fn chunker_server(
    answers: Vec<Vec<(i64, i64, bool)>>,
) -> (
    tokio_postgres::Client,
    std::sync::Arc<std::sync::atomic::AtomicUsize>,
) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    async fn send(socket: &mut tokio::net::TcpStream, tag: u8, body: &[u8]) {
        socket.write_u8(tag).await.unwrap();
        socket.write_u32(body.len() as u32 + 4).await.unwrap();
        socket.write_all(body).await.unwrap();
    }
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let asked = std::sync::Arc::new(AtomicUsize::new(0));
    let counter = asked.clone();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let len = socket.read_u32().await.unwrap();
        let mut startup = vec![0; len as usize - 4];
        socket.read_exact(&mut startup).await.unwrap();
        send(&mut socket, b'R', &0i32.to_be_bytes()).await;
        send(&mut socket, b'Z', b"I").await;
        let mut answers = answers.into_iter();
        let mut rows = Vec::new();
        loop {
            let Ok(tag) = socket.read_u8().await else {
                return;
            };
            let len = socket.read_u32().await.unwrap();
            let mut body = vec![0; len as usize - 4];
            socket.read_exact(&mut body).await.unwrap();
            match tag {
                b'P' => {
                    assert!(String::from_utf8_lossy(&body).contains("chunker($1::text)"));
                    counter.fetch_add(1, Ordering::SeqCst);
                    rows = answers.next().expect("no more answers");
                    send(&mut socket, b'1', &[]).await;
                }
                b'D' => {
                    // One text parameter; columns timestamptz, timestamptz, bool.
                    send(&mut socket, b't', &[0, 1, 0, 0, 0, 25]).await;
                    let mut desc = 3i16.to_be_bytes().to_vec();
                    for (name, oid, size) in [(b"s", 1184i32, 8i16), (b"e", 1184, 8), (b"x", 16, 1)]
                    {
                        desc.extend_from_slice(name);
                        desc.push(0);
                        desc.extend_from_slice(&[0; 6]);
                        desc.extend_from_slice(&oid.to_be_bytes());
                        desc.extend_from_slice(&size.to_be_bytes());
                        desc.extend_from_slice(&[0xff; 4]);
                        desc.extend_from_slice(&1i16.to_be_bytes());
                    }
                    send(&mut socket, b'T', &desc).await;
                }
                b'B' => send(&mut socket, b'2', &[]).await,
                b'E' => {
                    for &(s, e, x) in &rows {
                        let mut row = 3i16.to_be_bytes().to_vec();
                        for t in [s, e] {
                            row.extend_from_slice(&8i32.to_be_bytes());
                            row.extend_from_slice(&(t * 1_000_000).to_be_bytes());
                        }
                        row.extend_from_slice(&1i32.to_be_bytes());
                        row.push(u8::from(x));
                        send(&mut socket, b'D', &row).await;
                    }
                    send(
                        &mut socket,
                        b'C',
                        format!("SELECT {}\0", rows.len()).as_bytes(),
                    )
                    .await;
                }
                b'C' => send(&mut socket, b'3', &[]).await,
                b'S' => send(&mut socket, b'Z', b"I").await,
                b'X' => return,
                _ => {}
            }
        }
    });
    let config = format!("host=127.0.0.1 port={port} user=u sslmode=disable");
    let (client, connection) = tokio_postgres::connect(&config, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(connection);
    (client, asked)
}

#[tokio::test]
async fn issue_2955_a_cached_plan_lists_chunks_afresh_on_every_walk() {
    let at = |secs: i64| {
        Timestamp::Value(SystemTime::UNIX_EPOCH + Duration::from_secs((secs + 946_684_800) as u64))
    };
    let plan = Plan {
        sql: String::new(),
        chunker: Some("SELECT c.s, c.e, true FROM chunker($1::text) c ORDER BY 1 DESC".into()),
        where_clause: "TRUE".into(),
        descending: true,
    };
    let month = 30 * 86_400;
    let (mut client, asked) = chunker_server(vec![
        vec![(0, month, true)],
        // A newer month's partition has been created since.
        vec![(month, 2 * month, true), (0, month, true)],
        vec![],
        vec![],
    ])
    .await;
    assert_eq!(
        plan.chunks(&client).await.unwrap(),
        Some(vec![(at(0), at(month), true)])
    );
    assert_eq!(
        plan.chunks(&client).await.unwrap(),
        Some(vec![
            (at(month), at(2 * month), true),
            (at(0), at(month), true)
        ])
    );
    // Each walk of the one plan asks for the chunks again.
    let point = serde_json::json!({"type": "Point", "coordinates": [0.0, 0.0]});
    for _ in 0..2 {
        let outcome = plan
            .items(&mut client, &point, SearchLimits::default(), &[], None)
            .await
            .unwrap();
        assert!(matches!(outcome, Outcome::Items(items) if items.is_empty()));
    }
    assert_eq!(asked.load(std::sync::atomic::Ordering::SeqCst), 4);
}

#[test]
fn self_href_lookup_runs_for_file_and_local_vsi_hrefs() {
    // Only genuinely remote schemes skip the `self` link lookup; `file://` and `/vsimem/`
    // must reach the remote-item policy instead of leaving `self_href` NULL.
    assert!(!SELF_HREF_WHEN_RELATIVE.contains("file"));
    assert!(SELF_HREF_WHEN_RELATIVE.contains("'^/vsi(s3|gs|az|curl)/'"));
    assert!(!SELF_HREF_WHEN_RELATIVE.contains("'^/vsi'"));
}

#[test]
fn remote_item_rejects_lone_file_and_vsimem_assets() {
    let item = MosaicItem {
        id: "i".into(),
        collection: None,
        bbox: None,
        assets: Default::default(),
        self_href: Some("https://stac.test/c/items/i.json".into()),
    };
    for href in ["file:///etc/passwd", "/vsimem/x.tif"] {
        assert!(matches!(
            item.check_asset_href_remote_policy(href),
            Err(PgStacError::ForbiddenLocalAsset(_))
        ));
    }
}
