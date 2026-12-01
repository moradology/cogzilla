//! Pull parsing for the XML responses consumed by the native cloud backends.

use cogzilla_raster::text::percent_decode_utf8;
use quick_xml::escape::resolve_xml_entity;
use quick_xml::events::{BytesStart, Event};
use quick_xml::{Reader, XmlVersion};

use crate::IoError;

pub(crate) const RESPONSE_CAP: usize = 4 * 1024 * 1024;

#[derive(Debug)]
struct InvalidXml;

impl From<quick_xml::Error> for InvalidXml {
    fn from(_: quick_xml::Error) -> Self {
        Self
    }
}

type PullReader<'a> = Reader<&'a [u8]>;
type ParseResult<T> = Result<T, InvalidXml>;

fn is_xml_whitespace(text: &str) -> bool {
    text.bytes()
        .all(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
}

fn is_xml_char(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r' | '\u{20}'..='\u{d7ff}' | '\u{e000}'..='\u{fffd}' | '\u{10000}'..='\u{10ffff}')
}

fn read_document(
    xml: &str,
    root: &str,
    mut visit: impl FnMut(&mut PullReader<'_>, BytesStart<'_>) -> ParseResult<()>,
) -> ParseResult<()> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().enable_all_checks(true);
    reader.config_mut().expand_empty_elements = true;
    let mut seen_root = false;
    let mut start_of_document = true;
    loop {
        match reader.read_event()? {
            Event::Decl(_) if start_of_document => {}
            Event::Start(start) if start.local_name().as_ref() == root && !seen_root => {
                seen_root = true;
                read_children(&mut reader, &mut visit)?;
            }
            Event::Text(text) if is_xml_whitespace(&text) => {}
            Event::Comment(_) | Event::PI(_) => {}
            Event::Eof if seen_root => return Ok(()),
            _ => return Err(InvalidXml),
        }
        start_of_document = false;
    }
}

// Read the direct children of an open container. The visitor consumes each child's end tag.
fn read_children<'a>(
    reader: &mut PullReader<'a>,
    mut visit: impl FnMut(&mut PullReader<'a>, BytesStart<'a>) -> ParseResult<()>,
) -> ParseResult<()> {
    loop {
        match reader.read_event()? {
            Event::Start(start) => visit(reader, start)?,
            Event::Text(text) if is_xml_whitespace(&text) => {}
            Event::Comment(_) | Event::PI(_) => {}
            Event::End(_) => return Ok(()),
            _ => return Err(InvalidXml),
        }
    }
}

fn skip_element(reader: &mut PullReader<'_>, element: BytesStart<'_>) -> ParseResult<()> {
    reader.read_to_end(element.name())?;
    Ok(())
}

fn read_scalar(reader: &mut PullReader<'_>) -> ParseResult<String> {
    read_text(reader, false)
}

/// Read an object name. S3 (without `encoding-type=url`) and MinIO write a character that XML
/// 1.0 cannot carry as a numeric character reference (`&#x1;`). That is not well-formed, but it
/// names the character exactly, so the entry is kept instead of failing the page. Literal text
/// is still held to the XML 1.0 character range.
fn read_key(reader: &mut PullReader<'_>) -> ParseResult<String> {
    read_text(reader, true)
}

fn read_text(reader: &mut PullReader<'_>, any_char_ref: bool) -> ParseResult<String> {
    let mut value = String::new();
    let push_literal = |value: &mut String, text: &str| {
        if !text.chars().all(is_xml_char) {
            return Err(InvalidXml);
        }
        value.push_str(text);
        Ok(())
    };
    loop {
        match reader.read_event()? {
            Event::Text(text) => push_literal(&mut value, &text.xml10_content())?,
            Event::CData(text) => push_literal(&mut value, &text.xml10_content())?,
            Event::GeneralRef(reference) => {
                if let Some(number) = reference.strip_prefix('#') {
                    let c = char_ref(number).ok_or(InvalidXml)?;
                    if !any_char_ref && !is_xml_char(c) {
                        return Err(InvalidXml);
                    }
                    value.push(c);
                } else {
                    value.push_str(resolve_xml_entity(&reference).ok_or(InvalidXml)?);
                }
            }
            Event::Comment(_) | Event::PI(_) => {}
            Event::End(_) => return Ok(value),
            _ => return Err(InvalidXml),
        }
    }
}

// `&#N;` or `&#xN;` naming any Unicode scalar value (a surrogate or out-of-range number is `None`).
fn char_ref(number: &str) -> Option<char> {
    let (digits, radix) = match number.strip_prefix('x') {
        Some(hex) => (hex, 16),
        None => (number, 10),
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    char::from_u32(u32::from_str_radix(digits, radix).ok()?)
}

/// Which listing protocol a `ListBucketResult` page answers.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum BucketListApi {
    /// S3 `ListObjectsV2`: the cursor is `NextContinuationToken`.
    V2,
    /// `ListObjects` version 1 (the GCS XML API default): the cursor is `NextMarker`, or the last
    /// key of the page when the store leaves it out.
    V1,
}

/// One page of a listing: its keys in store order and the cursor of the next page, if any.
#[derive(Debug)]
pub(crate) struct ListingPage {
    pub(crate) keys: Vec<String>,
    pub(crate) next: Option<String>,
}

/// `requested_prefix` is the prefix this client sent when it also sent `encoding-type=url`.
fn parse_bucket_listing(
    xml: &str,
    api: BucketListApi,
    requested_prefix: Option<&str>,
) -> ParseResult<ListingPage> {
    let mut keys = Vec::new();
    let mut encoding = None;
    let mut prefix = None;
    let mut truncated = false;
    let mut token = None;
    let mut marker = None;
    read_document(xml, "ListBucketResult", |reader, element| {
        match element.local_name().as_ref() {
            "Contents" => read_children(reader, |reader, element| {
                if element.local_name().as_ref() == "Key" {
                    keys.push(read_key(reader)?);
                    Ok(())
                } else {
                    skip_element(reader, element)
                }
            }),
            "EncodingType" => {
                encoding = Some(read_scalar(reader)?);
                Ok(())
            }
            "Prefix" => {
                prefix = Some(read_key(reader)?);
                Ok(())
            }
            "IsTruncated" => {
                truncated = match read_scalar(reader)?.trim() {
                    "true" => true,
                    "false" => false,
                    _ => return Err(InvalidXml),
                };
                Ok(())
            }
            "NextContinuationToken" => {
                token = Some(read_scalar(reader)?).filter(|value| !value.is_empty());
                Ok(())
            }
            "NextMarker" => {
                marker = Some(read_key(reader)?).filter(|value| !value.is_empty());
                Ok(())
            }
            _ => skip_element(reader, element),
        }
    })?;
    let url_encoded = match encoding.as_deref().map(str::trim) {
        Some("url") => true,
        Some(_) => false,
        // No `EncodingType`: the store ignored the request and the keys are literal, unless
        // the prefix it echoes shows it encoded the page without saying so.
        None => requested_prefix.is_some_and(|requested| {
            prefix.as_deref().is_some_and(|echoed| {
                echoed != requested && decode_key(echoed, true).is_ok_and(|d| d == requested)
            })
        }),
    };
    if url_encoded {
        // S3 writes a space as `+` and a literal plus as `%2B` under `encoding-type=url`
        // (as do MinIO and botocore's decoder), so `+` decodes to a space here. The names are
        // encoded; the continuation token is not.
        for key in keys.iter_mut().chain(marker.as_mut()) {
            *key = decode_key(key, true)?;
        }
    }
    let next = match (truncated, api) {
        (false, _) => None,
        (true, BucketListApi::V2) => Some(token.ok_or(InvalidXml)?),
        (true, BucketListApi::V1) => {
            Some(marker.or_else(|| keys.last().cloned()).ok_or(InvalidXml)?)
        }
    };
    Ok(ListingPage { keys, next })
}

fn parse_azure_listing(xml: &str) -> ParseResult<ListingPage> {
    let mut keys = Vec::new();
    let mut next = None;
    read_document(xml, "EnumerationResults", |reader, element| {
        if element.local_name().as_ref() == "NextMarker" {
            next = Some(read_scalar(reader)?).filter(|value| !value.is_empty());
            return Ok(());
        }
        if element.local_name().as_ref() != "Blobs" {
            return skip_element(reader, element);
        }
        read_children(reader, |reader, element| {
            if element.local_name().as_ref() != "Blob" {
                return skip_element(reader, element);
            }
            read_children(reader, |reader, element| {
                if element.local_name().as_ref() != "Name" {
                    return skip_element(reader, element);
                }
                let encoded = element
                    .try_get_attribute("Encoded")
                    .map_err(|_| InvalidXml)?
                    .map(|attribute| attribute.normalized_value(XmlVersion::Implicit1_0))
                    .transpose()?
                    .is_some_and(|value| value == "true");
                let key = read_key(reader)?;
                keys.push(if encoded { decode_key(&key, false)? } else { key });
                Ok(())
            })
        })
    })?;
    Ok(ListingPage { keys, next })
}

fn decode_key(key: &str, plus_as_space: bool) -> ParseResult<String> {
    percent_decode_utf8(key, plus_as_space).map_err(|_| InvalidXml)
}

pub(crate) fn bucket_listing_page(
    body: &[u8],
    api: BucketListApi,
    requested_prefix: Option<&str>,
) -> Result<ListingPage, IoError> {
    std::str::from_utf8(body)
        .map_err(|_| InvalidXml)
        .and_then(|xml| parse_bucket_listing(xml, api, requested_prefix))
        .map_err(|_| IoError::Transport("invalid S3 or GCS bucket listing XML".to_string()))
}

pub(crate) fn azure_listing_page(body: &[u8]) -> Result<ListingPage, IoError> {
    std::str::from_utf8(body)
        .map_err(|_| InvalidXml)
        .and_then(parse_azure_listing)
        .map_err(|_| IoError::Transport("invalid Azure blob listing XML".to_string()))
}

/// Most keys one prefix listing returns, however many the caller asks for.
pub(crate) const MAX_LIST_KEYS: usize = 100_000;
/// Most keys requested per page (the S3, GCS and Azure service maximum).
pub(crate) const LIST_PAGE_KEYS: usize = 1000;
/// Most pages one listing reads. Stores may return short or empty pages with a cursor, so this
/// is well above `MAX_LIST_KEYS / LIST_PAGE_KEYS`.
const MAX_LIST_PAGES: usize = 256;

/// Read pages until `max_keys` keys are collected or the store reports the listing complete.
/// `fetch_page` receives the cursor of the page to read and how many keys to ask for.
pub(crate) async fn collect_listing<F>(
    max_keys: usize,
    mut fetch_page: impl FnMut(Option<String>, usize) -> F,
) -> Result<Vec<String>, IoError>
where
    F: std::future::Future<Output = Result<ListingPage, IoError>>,
{
    let capped = max_keys.clamp(1, MAX_LIST_KEYS);
    let mut keys = Vec::new();
    let mut cursor = None;
    let mut seen_cursors = std::collections::HashSet::new();
    for _ in 0..MAX_LIST_PAGES {
        let page = fetch_page(cursor.take(), (capped - keys.len()).min(LIST_PAGE_KEYS)).await?;
        keys.extend(page.keys);
        match page.next {
            Some(next) if keys.len() < capped => {
                if !seen_cursors.insert(next.clone()) {
                    return Err(IoError::Transport(
                        "bucket listing repeated continuation cursor".to_string(),
                    ));
                }
                cursor = Some(next);
            }
            _ => {
                keys.sort();
                keys.dedup();
                keys.truncate(capped);
                return Ok(keys);
            }
        }
    }
    Err(IoError::Transport(format!(
        "bucket listing did not complete within {MAX_LIST_PAGES} pages"
    )))
}

#[derive(Default)]
pub(crate) struct StsFields {
    pub(crate) access_key: Option<String>,
    pub(crate) secret_key: Option<String>,
    pub(crate) session_token: Option<String>,
    pub(crate) expiration: Option<String>,
}

pub(crate) fn sts_fields(xml: &str) -> Option<StsFields> {
    let mut credentials = None;
    read_document(
        xml,
        "AssumeRoleWithWebIdentityResponse",
        |reader, element| {
            if element.local_name().as_ref() != "AssumeRoleWithWebIdentityResult" {
                return skip_element(reader, element);
            }
            read_children(reader, |reader, element| {
                if element.local_name().as_ref() != "Credentials" {
                    return skip_element(reader, element);
                }
                if credentials.is_some() {
                    return Err(InvalidXml);
                }
                let mut fields = StsFields::default();
                read_children(reader, |reader, element| {
                    let slot = match element.local_name().as_ref() {
                        "AccessKeyId" => &mut fields.access_key,
                        "SecretAccessKey" => &mut fields.secret_key,
                        "SessionToken" => &mut fields.session_token,
                        "Expiration" => &mut fields.expiration,
                        _ => return skip_element(reader, element),
                    };
                    let mut value = read_scalar(reader)?;
                    value.truncate(value.trim_end().len());
                    let leading = value.len() - value.trim_start().len();
                    value.drain(..leading);
                    if slot.replace(value).is_some() {
                        return Err(InvalidXml);
                    }
                    Ok(())
                })?;
                credentials = Some(fields);
                Ok(())
            })
        },
    )
    .ok()?;
    credentials
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v2(xml: &str) -> ListingPage {
        parse_bucket_listing(xml, BucketListApi::V2, Some("")).unwrap()
    }

    #[test]
    fn s3_continuation_tokens_are_opaque() {
        let aws = v2(include_str!("../tests/fixtures/xml/s3-truncated.xml"));
        assert_eq!(aws.keys.len(), 2);
        assert_eq!(
            aws.next.as_deref(),
            Some(concat!(
                "1P4ARABa9zSpxs/A2IOX7dGmh7PBXTSj6BTSLQVWhZoU79Oz21JwakI9Xi6SrSa07Wi0cduK0vcbTDwqCvAQo4TO",
                "c51Xd+X6y0Aru25mnVMvHr9tnwMZ6mZ7hlGHfidVIxnTzMKkNjeSuFbQAqJZuF32odqP8+i1HOj3mNFztRSc="
            ))
        );
        let encoded = v2(include_str!("../tests/fixtures/xml/s3-encoded.xml"));
        assert_eq!(encoded.next.as_deref(), Some("byte%2F+&tag="));
        let gcs = parse_bucket_listing(
            include_str!("../tests/fixtures/xml/gcs.xml"),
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
            ["tasks/ad hoc/", "tasks/ad hoc/scene 1.tif", "tasks/ad hoc/a+b.tif"]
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
}
