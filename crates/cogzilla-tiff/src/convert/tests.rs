use super::*;
use crate::ErrorKind as K;
use ch::{TiffError as E, Unsupported as U};

#[test]
fn header_bridge_preserves_variant_and_kind() {
    macro_rules! check {
        ($source:expr, $variant:pat, $kind:expr) => {{
            let err = tiff_error($source);
            assert_eq!(err.kind(), $kind);
            assert!(matches!(err, $variant), "{err:?}");
        }};
    }
    check!(
        E::Truncated {
            required: 10,
            available: 5
        },
        TiffError::NeedMoreBytes {
            required: 10,
            available: 5
        },
        K::Corrupt
    );
    check!(
        E::InvalidHeader { bytes: [0; 8] },
        TiffError::InvalidHeader,
        K::Corrupt
    );
    check!(
        E::Corrupt {
            what: "tag",
            tag: None,
            ifd_offset: None
        },
        TiffError::Corrupt("tag"),
        K::Corrupt
    );
    check!(
        E::InvalidRpc { reason: "bad" },
        TiffError::Corrupt("invalid RPC00B coefficients"),
        K::Corrupt
    );
    check!(
        E::LimitExceeded {
            limit: "tiles",
            actual: 123,
            max: 100
        },
        TiffError::LimitExceeded {
            limit: "tiles",
            actual: 123,
            max: 100
        },
        K::LimitExceeded
    );
    check!(
        E::TileOutOfRange {
            tx: 4,
            ty: 3,
            band: 2,
            tiles_across: 1,
            tiles_down: 2,
            bands: 1
        },
        TiffError::TileOutOfRange {
            tx: 4,
            ty: 3,
            band: 2,
            tiles_across: 1,
            tiles_down: 2,
            bands: 1
        },
        K::OutOfBounds
    );
    check!(
        E::Unsupported(U::SampleFormat { format: 4, bits: 7 }),
        TiffError::UnsupportedSampleFormat { format: 4, bits: 7 },
        K::Unsupported
    );
    check!(
        E::Unsupported(U::HeterogeneousBands),
        TiffError::Unsupported(_),
        K::Unsupported
    );
    check!(
        E::Unsupported(U::Predictor(7)),
        TiffError::UnsupportedPredictor(7),
        K::Unsupported
    );
    check!(
        E::Unsupported(U::PredictorForSampleType {
            predictor: ch::Predictor::FloatingPoint,
            sample_type: ch::SampleType::Uint8
        }),
        TiffError::UnsupportedPredictorForSampleType { predictor: 3, .. },
        K::Unsupported
    );
    check!(
        E::Unsupported(U::YCbCr {
            reason: "subsampling"
        }),
        TiffError::UnsupportedPhotometric {
            code: 6,
            name: "YCbCr"
        },
        K::Unsupported
    );
    check!(
        E::Unsupported(U::NotTiled),
        TiffError::NotTiled,
        K::Unsupported
    );
    check!(
        E::Unsupported(U::TooFewGcps(2)),
        TiffError::UnsupportedGcpGeoreferencing(2),
        K::Unsupported
    );
}
