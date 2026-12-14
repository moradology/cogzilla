use super::*;
use cogzilla_codec::CodecError;
use cogzilla_io::IoError;

#[test]
fn catalog_error_kind_classifies_every_variant() {
    assert_eq!(
        CatalogError::InvalidJson("unexpected eof".into()).kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        CatalogError::InvalidCql2("unknown op".into()).kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        CatalogError::BadRequest("missing bbox".into()).kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        CatalogError::NotFound("collection".into()).kind(),
        ErrorKind::NotFound
    );

    // CodecError variants
    assert_eq!(
        CatalogError::Codec(CodecError::Unsupported("lz4".into())).kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        CatalogError::Codec(CodecError::OutputLimitExceeded { limit: 1024 }).kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        CatalogError::Codec(CodecError::Deflate("corrupt".into())).kind(),
        ErrorKind::Corrupt
    );

    // Delegated IoError variants
    assert_eq!(
        CatalogError::Io(IoError::Forbidden("https://blocked".into())).kind(),
        ErrorKind::Forbidden
    );
    assert_eq!(
        CatalogError::Io(IoError::HttpStatus {
            status: 404,
            url: "https://ex/cat.parquet".into(),
        })
        .kind(),
        ErrorKind::NotFound
    );
    assert_eq!(
        CatalogError::Io(IoError::UpstreamTimeout("5s".into())).kind(),
        ErrorKind::Timeout
    );
    assert_eq!(
        CatalogError::Io(IoError::ResponseTooLarge {
            limit: 1024,
            actual: Some(2048),
        })
        .kind(),
        ErrorKind::LimitExceeded
    );
}

#[cfg(feature = "parquet")]
#[test]
fn parquet_bridge_preserves_source_and_kind() {
    use super::ErrorKind as K;
    use parqour::{MemoryError, ParquetError as E};
    let corrupt = |stage| {
        (
            E::Corrupt {
                stage,
                msg: "truncated".into(),
            },
            K::Corrupt,
        )
    };
    for (source, kind) in [
        corrupt(parqour::Stage::Footer),
        corrupt(parqour::Stage::PageHeader),
        corrupt(parqour::Stage::Codec),
        (
            E::Unsupported(parqour::Unsupported::Encoding("v2".into())),
            K::Unsupported,
        ),
        (
            E::Unsupported(parqour::Unsupported::EncryptedFooter),
            K::Unsupported,
        ),
        (E::InvalidInput("bad range".into()), K::InvalidInput),
        (E::LimitExceeded("page".into()), K::LimitExceeded),
        (
            E::UnknownColumn {
                path: vec!["url".into()],
            },
            K::InvalidInput,
        ),
        (E::Memory(MemoryError::too_large(8, 4)), K::LimitExceeded),
        (E::Memory(MemoryError::busy(3, 4)), K::LimitExceeded),
        (E::Cancelled, K::Cancelled),
    ] {
        let err = CatalogError::from(source.clone());
        assert_eq!(err.kind(), kind);
        assert!(matches!(err, CatalogError::Parquet(inner) if inner == source));
    }
}
