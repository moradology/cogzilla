use super::*;
use cogzilla_codec::CodecError;
use cogzilla_io::IoError;
#[cfg(feature = "parquet")]
use parqour::ParquetError;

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

    // ParquetError variants
    #[cfg(feature = "parquet")]
    assert_eq!(
        CatalogError::Parquet(ParquetError::Unsupported(parqour::Unsupported::Encoding(
            "v2".into()
        )))
        .kind(),
        ErrorKind::Unsupported
    );
    #[cfg(feature = "parquet")]
    assert_eq!(
        CatalogError::Parquet(ParquetError::UnknownColumn {
            path: vec!["assets".into()],
        })
        .kind(),
        ErrorKind::InvalidInput
    );
    #[cfg(feature = "parquet")]
    assert_eq!(
        CatalogError::Parquet(ParquetError::Corrupt {
            stage: parqour::Stage::Footer,
            msg: "bad magic".into()
        })
        .kind(),
        ErrorKind::Corrupt
    );
    #[cfg(feature = "parquet")]
    assert_eq!(
        CatalogError::Parquet(ParquetError::Corrupt {
            stage: parqour::Stage::PageHeader,
            msg: "truncated".into()
        })
        .kind(),
        ErrorKind::Corrupt
    );
    #[cfg(feature = "parquet")]
    assert_eq!(
        CatalogError::Parquet(ParquetError::Corrupt {
            stage: parqour::Stage::Codec,
            msg: "bad page".into()
        })
        .kind(),
        ErrorKind::Corrupt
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
