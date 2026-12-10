use super::*;

fn v2(xml: &str) -> ListingPage {
    parse_bucket_listing(xml, BucketListApi::V2, Some("")).unwrap()
}

#[test]
fn s3_continuation_tokens_are_opaque() {
    let aws = v2(include_str!("../../tests/fixtures/xml/s3-truncated.xml"));
    assert_eq!(aws.keys.len(), 2);
    assert_eq!(
        aws.next.as_deref(),
        Some(concat!(
            "1P4ARABa9zSpxs/A2IOX7dGmh7PBXTSj6BTSLQVWhZoU79Oz21JwakI9Xi6SrSa07Wi0cduK0vcbTDwqCvAQo4TO",
            "c51Xd+X6y0Aru25mnVMvHr9tnwMZ6mZ7hlGHfidVIxnTzMKkNjeSuFbQAqJZuF32odqP8+i1HOj3mNFztRSc="
        ))
    );
    let encoded = v2(include_str!("../../tests/fixtures/xml/s3-encoded.xml"));
    assert_eq!(encoded.next.as_deref(), Some("byte%2F+&tag="));
    let gcs = parse_bucket_listing(
        include_str!("../../tests/fixtures/xml/gcs.xml"),
        BucketListApi::V1,
        None,
    )
    .unwrap();
    assert_eq!(gcs.next.as_ref(), gcs.keys.last());
}

/// The shape AWS S3 returns for `encoding-type=url` (captured from a public bucket
/// whose prefix contains a space): a space arrives as `+`, a literal plus as `%2B`.
#[test]
fn s3_url_encoding_writes_space_as_plus() {
    let xml = concat!(
        r#"<?xml version="1.0" encoding="UTF-8"?>"#,
        r#"<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">"#,
        "<Prefix>tasks/ad+hoc/</Prefix><KeyCount>3</KeyCount><MaxKeys>3</MaxKeys>",
        "<EncodingType>url</EncodingType><IsTruncated>false</IsTruncated>",
        "<Contents><Key>tasks/ad+hoc/</Key></Contents>",
        "<Contents><Key>tasks/ad+hoc/scene+1.tif</Key></Contents>",
        "<Contents><Key>tasks/ad+hoc/a%2Bb.tif</Key></Contents>",
        "</ListBucketResult>"
    );
    let listing = v2(xml);
    assert_eq!(
        listing.keys,
        [
            "tasks/ad hoc/",
            "tasks/ad hoc/scene 1.tif",
            "tasks/ad hoc/a+b.tif"
        ]
    );
}

#[test]
fn plus_is_literal_without_url_encoding() {
    let xml = concat!(
        r#"<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">"#,
        "<IsTruncated>false</IsTruncated>",
        "<Contents><Key>a+b c.tif</Key></Contents>",
        "</ListBucketResult>"
    );
    assert_eq!(v2(xml).keys, ["a+b c.tif"]);
}

#[test]
fn bucket_listing_handles_v1_markers_implicit_encoding_entities_and_errors() {
    // V1 truncated with explicit NextMarker + URL encoding
    let v1_marker = concat!(
        "<ListBucketResult>",
        "<EncodingType>url</EncodingType>",
        "<IsTruncated>true</IsTruncated>",
        "<NextMarker>dir%2Fa+b.tif</NextMarker>",
        "<Contents><Key>dir%2Ffirst.tif</Key></Contents>",
        "</ListBucketResult>"
    );
    let page = bucket_listing_page(v1_marker.as_bytes(), BucketListApi::V1, None).unwrap();
    assert_eq!(page.keys, ["dir/first.tif"]);
    assert_eq!(page.next.as_deref(), Some("dir/a b.tif"));

    // Implicit URL encoding detected from echoed Prefix when EncodingType is omitted
    let implicit = concat!(
        "<ListBucketResult>",
        "<Prefix>my+prefix/</Prefix>",
        "<IsTruncated>false</IsTruncated>",
        "<Contents><Key>my+prefix/a+b.tif</Key></Contents>",
        "</ListBucketResult>"
    );
    let page =
        bucket_listing_page(implicit.as_bytes(), BucketListApi::V2, Some("my prefix/")).unwrap();
    assert_eq!(page.keys, ["my prefix/a b.tif"]);

    // Numeric char ref (including XML 1.0 control char &#x1;), XML entities, CDATA, comments
    let special = concat!(
        "<!-- comment --><ListBucketResult>",
        "<IsTruncated>false</IsTruncated>",
        "<Contents><Key>a&amp;b&#x1;<![CDATA[_c]]></Key></Contents>",
        "</ListBucketResult>"
    );
    let page = bucket_listing_page(special.as_bytes(), BucketListApi::V2, None).unwrap();
    assert_eq!(page.keys, ["a&b\u{1}_c"]);

    // Error cases: invalid UTF-8, wrong root, bad IsTruncated, truncated V2 without token,
    // truncated V1 with no keys and no NextMarker, control char ref in scalar tag.
    assert!(bucket_listing_page(&[0xff, 0xfe], BucketListApi::V2, None).is_err());
    assert!(bucket_listing_page(b"<WrongRoot/>", BucketListApi::V2, None).is_err());
    assert!(
        bucket_listing_page(
            b"<ListBucketResult><IsTruncated>maybe</IsTruncated></ListBucketResult>",
            BucketListApi::V2,
            None
        )
        .is_err()
    );
    assert!(
        bucket_listing_page(
            b"<ListBucketResult><IsTruncated>true</IsTruncated></ListBucketResult>",
            BucketListApi::V2,
            None
        )
        .is_err()
    );
    assert!(
        bucket_listing_page(
            b"<ListBucketResult><IsTruncated>true</IsTruncated></ListBucketResult>",
            BucketListApi::V1,
            None
        )
        .is_err()
    );
    assert!(
        bucket_listing_page(
            b"<ListBucketResult><IsTruncated>false&#x1;</IsTruncated></ListBucketResult>",
            BucketListApi::V2,
            None
        )
        .is_err()
    );
}

#[test]
fn azure_listing_page_parses_encoded_and_literal_names_and_rejects_bad_xml() {
    let xml = concat!(
        r#"<?xml version="1.0" encoding="utf-8"?>"#,
        "<EnumerationResults>",
        "<Blobs>",
        r#"<Blob><Name>plain+name.tif</Name><Properties/></Blob>"#,
        r#"<Blob><Name Encoded="true">a%20b+c%2Fd.tif</Name></Blob>"#,
        "</Blobs>",
        "<NextMarker>marker-2</NextMarker>",
        "</EnumerationResults>"
    );
    let page = azure_listing_page(xml.as_bytes()).unwrap();
    // Azure Encoded="true" percent-decodes WITHOUT turning `+` into space.
    assert_eq!(page.keys, ["plain+name.tif", "a b+c/d.tif"]);
    assert_eq!(page.next.as_deref(), Some("marker-2"));

    let empty_marker = "<EnumerationResults><Blobs/><NextMarker/></EnumerationResults>";
    let page2 = azure_listing_page(empty_marker.as_bytes()).unwrap();
    assert!(page2.keys.is_empty());
    assert_eq!(page2.next, None);

    assert!(azure_listing_page(b"<NotEnumerationResults/>").is_err());
    assert!(azure_listing_page(&[0xff]).is_err());
}

#[tokio::test]
async fn collect_listing_paginates_dedups_truncates_and_guards_loops() {
    // Multi-page pagination with duplicates, unsorted keys, and max_keys cap.
    let mut calls = 0usize;
    let keys = collect_listing(3, |cursor, limit| {
        calls += 1;
        let cur = cursor.clone();
        async move {
            match cur.as_deref() {
                None => {
                    assert_eq!(limit, 3);
                    Ok(ListingPage {
                        keys: vec!["c.tif".into(), "a.tif".into()],
                        next: Some("tok-1".into()),
                    })
                }
                Some("tok-1") => {
                    assert_eq!(limit, 1);
                    Ok(ListingPage {
                        keys: vec!["a.tif".into(), "b.tif".into(), "d.tif".into()],
                        next: Some("tok-2".into()),
                    })
                }
                other => panic!("unexpected cursor: {other:?}"),
            }
        }
    })
    .await
    .unwrap();
    assert_eq!(calls, 2);
    assert_eq!(keys, ["a.tif", "b.tif", "c.tif"]);

    // Repeated continuation cursor is rejected as a loop guard.
    let err = collect_listing(100, |_cursor, _limit| async {
        Ok(ListingPage {
            keys: vec!["x.tif".into()],
            next: Some("same-cursor".into()),
        })
    })
    .await
    .unwrap_err();
    assert!(err.to_string().contains("repeated continuation cursor"));

    // Exceeding MAX_LIST_PAGES with distinct cursors is rejected.
    let mut seq = 0usize;
    let err = collect_listing(100, |_cursor, _limit| {
        seq += 1;
        let tok = format!("tok-{seq}");
        async move {
            Ok(ListingPage {
                keys: Vec::new(),
                next: Some(tok),
            })
        }
    })
    .await
    .unwrap_err();
    assert!(err.to_string().contains("did not complete within"));
}

#[test]
fn sts_fields_trims_values_and_rejects_duplicates_or_wrong_root() {
    let ok_xml = concat!(
        "<AssumeRoleWithWebIdentityResponse>",
        "<AssumeRoleWithWebIdentityResult>",
        "<Credentials>",
        "<AccessKeyId>  ASIA123  </AccessKeyId>",
        "<SecretAccessKey>\nSEC456\t</SecretAccessKey>",
        "<SessionToken> TOK789 </SessionToken>",
        "<Expiration> 2026-12-31T00:00:00Z </Expiration>",
        "</Credentials>",
        "</AssumeRoleWithWebIdentityResult>",
        "</AssumeRoleWithWebIdentityResponse>"
    );
    let f = sts_fields(ok_xml).unwrap();
    assert_eq!(f.access_key.as_deref(), Some("ASIA123"));
    assert_eq!(f.secret_key.as_deref(), Some("SEC456"));
    assert_eq!(f.session_token.as_deref(), Some("TOK789"));
    assert_eq!(f.expiration.as_deref(), Some("2026-12-31T00:00:00Z"));

    // Duplicate field -> None
    let dup_field = concat!(
        "<AssumeRoleWithWebIdentityResponse><AssumeRoleWithWebIdentityResult><Credentials>",
        "<AccessKeyId>A</AccessKeyId><AccessKeyId>B</AccessKeyId>",
        "</Credentials></AssumeRoleWithWebIdentityResult></AssumeRoleWithWebIdentityResponse>"
    );
    assert!(sts_fields(dup_field).is_none());

    // Duplicate <Credentials> -> None
    let dup_creds = concat!(
        "<AssumeRoleWithWebIdentityResponse><AssumeRoleWithWebIdentityResult>",
        "<Credentials><AccessKeyId>A</AccessKeyId></Credentials>",
        "<Credentials><AccessKeyId>B</AccessKeyId></Credentials>",
        "</AssumeRoleWithWebIdentityResult></AssumeRoleWithWebIdentityResponse>"
    );
    assert!(sts_fields(dup_creds).is_none());

    // Missing <Credentials> or wrong root -> None
    assert!(sts_fields("<AssumeRoleWithWebIdentityResponse/>").is_none());
    assert!(sts_fields("<Other/>").is_none());
}
