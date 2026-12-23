/// High-level cause classification for [`ZarrError`], aliased to [`cogzilla_rt::ErrorKind`].
pub type ZarrErrorKind = cogzilla_rt::ErrorKind;

/// Anything that can go wrong reading Zarr metadata, navigating a store, or decoding chunks.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ZarrError {
    #[error("metadata is not valid JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("metadata field {field} is missing")]
    MissingField { field: &'static str },
    #[error("metadata field {field} has an unexpected shape: {detail}")]
    BadField { field: &'static str, detail: String },
    #[error("unsupported zarr format version {0} (this build reads v2 and v3)")]
    UnsupportedVersion(u64),
    #[error("unsupported data type {0}")]
    UnsupportedSampleType(String),
    #[error("array has {0} dimensions; at least 2 dimensions are required")]
    UnsupportedRank(usize),
    #[error("prefix is not a Zarr store (looked for {searched})")]
    NotAZarrStore { searched: &'static str },
    #[error("group {path:?} not found in Zarr store")]
    GroupNotFound { path: String },
    #[error("store I/O error on key {key:?}: {message}")]
    Io { key: String, message: String },
    /// A store adapter failed to interpret its backing format (e.g. Kerchunk Parquet).
    #[error("store format error on key {key:?}: {message}")]
    StoreFormat {
        key: String,
        kind: ZarrErrorKind,
        message: String,
    },
    /// The metadata names a codec this build does not implement (HTTP 501), as opposed to
    /// malformed metadata ([`ZarrError::BadField`], HTTP 400).
    #[error(
        "metadata field {field} has an unsupported codec id {codec} (accepted ids: {supported})"
    )]
    UnsupportedCodecId {
        field: &'static str,
        codec: String,
        supported: String,
    },
    #[error("unsupported codec {codec:?} on chunk {chunk_key:?} (supported: {supported})")]
    UnsupportedCodec {
        codec: String,
        chunk_key: String,
        supported: &'static str,
    },
    #[error("codec {codec:?} failed on chunk {chunk_key:?}: {detail}")]
    Codec {
        codec: String,
        chunk_key: String,
        detail: String,
    },
    #[error("chunk {chunk_key:?} decoded size {bytes} exceeds cap {cap} bytes")]
    ChunkTooLarge {
        chunk_key: String,
        bytes: usize,
        cap: usize,
    },
    #[error("chunk {chunk_key:?} is missing and array has no fill value")]
    MissingChunk { chunk_key: String },
    #[error("invalid pixel or band selection: {detail}")]
    InvalidSelection { detail: String },
    #[error("unsupported CRS {crs:?}: {detail}")]
    UnsupportedCrs { crs: String, detail: String },
    #[error("irregular or curvilinear grid on dimension {dim:?} at index {index}: {detail}")]
    IrregularGrid {
        dim: String,
        index: usize,
        detail: String,
    },
    #[error("variable {requested:?} not found (available variables: {available:?})")]
    VariableNotFound {
        requested: String,
        available: Vec<String>,
    },
    #[error("variable parameter is required or ambiguous (available variables: {available:?})")]
    AmbiguousVariable { available: Vec<String> },
    #[error("invalid sel parameter: {detail}")]
    InvalidSel { detail: String },
    #[error(
        "sel value {requested:?} for dimension {dim:?} is outside available range [{min}, {max}]"
    )]
    SelOutOfRange {
        dim: String,
        requested: String,
        min: String,
        max: String,
    },
    #[error("unsupported CF calendar {calendar:?}: {detail}")]
    UnsupportedCalendar { calendar: String, detail: String },
    #[error("store or key {key:?} not found at origin")]
    NotFound { key: String },
    #[error("{detail}")]
    OutOfBounds { detail: String },
    #[error("unsupported store operation: {detail}")]
    UnsupportedOperation { detail: String },
    #[error("access forbidden: {0}")]
    Forbidden(String),
    #[error("origin refused access to {key:?} (HTTP {status})")]
    UpstreamRefused { key: String, status: u16 },
    #[error("origin timed out reading {key:?}: {detail}")]
    UpstreamTimeout { key: String, detail: String },
    #[error("origin error or truncated response reading {key:?}: {detail}")]
    UpstreamError { key: String, detail: String },
    #[error("source object {key:?} changed concurrently during read")]
    SourceChanged { key: String },
    #[error("request {kind} ({computed}) exceeds configured cap ({cap})")]
    CapExceeded {
        kind: &'static str,
        computed: usize,
        cap: usize,
    },
    #[error("{0}")]
    Work(#[from] cogzilla_rt::WorkError),
}

pub(crate) fn codec_err(codec: &str, chunk_key: &str, detail: impl Into<String>) -> ZarrError {
    ZarrError::Codec {
        codec: codec.to_string(),
        chunk_key: chunk_key.to_string(),
        detail: detail.into(),
    }
}

pub(crate) fn chunk_too_large(chunk_key: &str, bytes: usize, cap: usize) -> ZarrError {
    ZarrError::ChunkTooLarge {
        chunk_key: chunk_key.to_string(),
        bytes,
        cap,
    }
}

impl ZarrError {
    /// Classify this error into a high-level [`ZarrErrorKind`] cause.
    pub fn kind(&self) -> ZarrErrorKind {
        match self {
            Self::NotFound { .. }
            | Self::GroupNotFound { .. }
            | Self::VariableNotFound { .. }
            | Self::MissingChunk { .. } => ZarrErrorKind::NotFound,
            Self::OutOfBounds { .. } | Self::SelOutOfRange { .. } => ZarrErrorKind::OutOfBounds,
            Self::Forbidden(_) | Self::UpstreamRefused { .. } => ZarrErrorKind::Forbidden,
            Self::UpstreamTimeout { .. } => ZarrErrorKind::Timeout,
            Self::Work(cogzilla_rt::WorkError::Cancelled) => ZarrErrorKind::Cancelled,
            Self::CapExceeded { .. } | Self::ChunkTooLarge { .. } | Self::Work(_) => {
                ZarrErrorKind::LimitExceeded
            }
            Self::UnsupportedVersion(_)
            | Self::UnsupportedSampleType(_)
            | Self::UnsupportedRank(_)
            | Self::UnsupportedCodec { .. }
            | Self::UnsupportedCodecId { .. }
            | Self::UnsupportedCrs { .. }
            | Self::IrregularGrid { .. }
            | Self::UnsupportedCalendar { .. }
            | Self::UnsupportedOperation { .. } => ZarrErrorKind::Unsupported,
            Self::InvalidSelection { .. }
            | Self::InvalidSel { .. }
            | Self::AmbiguousVariable { .. }
            | Self::NotAZarrStore { .. } => ZarrErrorKind::InvalidInput,
            Self::Json(_)
            | Self::MissingField { .. }
            | Self::BadField { .. }
            | Self::Codec { .. } => ZarrErrorKind::Corrupt,
            Self::UpstreamError { .. } | Self::SourceChanged { .. } => ZarrErrorKind::Upstream,
            Self::StoreFormat { kind, .. } => *kind,
            Self::Io { .. } => ZarrErrorKind::Io,
        }
    }
}
