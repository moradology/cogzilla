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
    let mut value = String::new();
    loop {
        match reader.read_event()? {
            Event::Text(text) => value.push_str(&text.xml10_content()),
            Event::CData(text) => value.push_str(&text.xml10_content()),
            Event::GeneralRef(reference) => {
                if let Some(c) = reference.resolve_char_ref()? {
                    value.push(c);
                } else {
                    value.push_str(resolve_xml_entity(&reference).ok_or(InvalidXml)?);
                }
            }
            Event::Comment(_) | Event::PI(_) => {}
            Event::End(_) if value.chars().all(is_xml_char) => return Ok(value),
            _ => return Err(InvalidXml),
        }
    }
}

struct BucketListing {
    keys: Vec<String>,
    next_token: Option<String>,
}

fn parse_bucket_listing(xml: &str) -> ParseResult<BucketListing> {
    let mut keys = Vec::new();
    let mut url_encoded = false;
    let mut truncated = false;
    let mut next_token = None;
    read_document(xml, "ListBucketResult", |reader, element| {
        match element.local_name().as_ref() {
            "Contents" => read_children(reader, |reader, element| {
                if element.local_name().as_ref() == "Key" {
                    keys.push(read_scalar(reader)?);
                    Ok(())
                } else {
                    skip_element(reader, element)
                }
            }),
            "EncodingType" => {
                url_encoded = read_scalar(reader)?.trim() == "url";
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
            "NextContinuationToken" | "NextMarker" => {
                next_token = Some(read_scalar(reader)?).filter(|value| !value.is_empty());
                Ok(())
            }
            _ => skip_element(reader, element),
        }
    })?;
    if url_encoded {
        // S3 and MinIO write a space as `+` and a literal plus as `%2B` under
        // `encoding-type=url`, so `+` decodes to a space here.
        for key in &mut keys {
            *key = decode_key(key, true)?;
        }
    }
    Ok(BucketListing {
        keys,
        next_token: if truncated { next_token } else { None },
    })
}

fn parse_azure_listing(xml: &str) -> ParseResult<Vec<String>> {
    let mut keys = Vec::new();
    read_document(xml, "EnumerationResults", |reader, element| {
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
                let key = read_scalar(reader)?;
                keys.push(if encoded { decode_key(&key, false)? } else { key });
                Ok(())
            })
        })
    })?;
    Ok(keys)
}

fn decode_key(key: &str, plus_as_space: bool) -> ParseResult<String> {
    percent_decode_utf8(key, plus_as_space).map_err(|_| InvalidXml)
}

pub(crate) fn bucket_listing_keys(body: &[u8], capped: usize) -> Result<Vec<String>, IoError> {
    let parsed = std::str::from_utf8(body)
        .map_err(|_| InvalidXml)
        .and_then(parse_bucket_listing);
    // Prefix listings return a single bounded page. The cursor belongs to the response, even
    // though this caller only needs the keys.
    let BucketListing {
        keys,
        next_token: _next_token,
    } = parsed
        .map_err(|_| IoError::Transport("invalid S3 or GCS bucket listing XML".to_string()))?;
    Ok(bounded_keys(keys, capped))
}

pub(crate) fn azure_listing_keys(body: &[u8], capped: usize) -> Result<Vec<String>, IoError> {
    let keys = std::str::from_utf8(body)
        .map_err(|_| InvalidXml)
        .and_then(parse_azure_listing)
        .map_err(|_| IoError::Transport("invalid Azure blob listing XML".to_string()))?;
    Ok(bounded_keys(keys, capped))
}

fn bounded_keys(mut keys: Vec<String>, capped: usize) -> Vec<String> {
    keys.sort();
    keys.dedup();
    keys.truncate(capped);
    keys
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

    #[test]
    fn s3_continuation_tokens_are_opaque() {
        let aws =
            parse_bucket_listing(include_str!("../tests/fixtures/xml/s3-truncated.xml")).unwrap();
        assert_eq!(aws.keys.len(), 2);
        assert_eq!(
            aws.next_token.as_deref(),
            Some(concat!(
                "1P4ARABa9zSpxs/A2IOX7dGmh7PBXTSj6BTSLQVWhZoU79Oz21JwakI9Xi6SrSa07Wi0cduK0vcbTDwqCvAQo4TO",
                "c51Xd+X6y0Aru25mnVMvHr9tnwMZ6mZ7hlGHfidVIxnTzMKkNjeSuFbQAqJZuF32odqP8+i1HOj3mNFztRSc="
            ))
        );
        let encoded =
            parse_bucket_listing(include_str!("../tests/fixtures/xml/s3-encoded.xml")).unwrap();
        assert_eq!(encoded.next_token.as_deref(), Some("byte%2F+&tag="));
        let gcs = parse_bucket_listing(include_str!("../tests/fixtures/xml/gcs.xml")).unwrap();
        assert_eq!(gcs.next_token.as_ref(), gcs.keys.last());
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
        let listing = parse_bucket_listing(xml).unwrap();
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
        assert_eq!(parse_bucket_listing(xml).unwrap().keys, ["a+b c.tif"]);
    }
}
