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

/// GDAL reads `COLORINTERP` as the color interpretation only with `role="colorinterp"`. Without
/// the role it is a tag of the user, such as rasterio's `update_tags(4, COLORINTERP=...)`.
#[test]
fn only_the_colorinterp_role_changes_alpha_3330() {
    const ROLE: &str = " role=\"colorinterp\"";
    for (extra_samples, value, role, expected) in [
        (&[0][..], "Alpha", "", None),
        (&[], "Alpha", "", None),
        (&[2], "Undefined", "", Some(3)),
        (&[1], "Undefined", "", Some(3)),
        (&[0], "Alpha", ROLE, Some(3)),
        (&[], "Alpha", ROLE, Some(3)),
        (&[2], "Undefined", ROLE, None),
        (&[1], "Undefined", ROLE, None),
        (&[2], "Alpha", ROLE, Some(3)),
        (&[0], "Undefined", ROLE, None),
    ] {
        let bytes = crate::fixture::GeoTiffBuilder::new(1, 1)
            .raw_photometric(2)
            .extra_samples(extra_samples)
            .gdal_metadata(format!(
                "<GDALMetadata><Item name=\"COLORINTERP\" sample=\"3\"{role}>{value}</Item></GDALMetadata>"
            ))
            .build_raw_ifd(4, 8, 1, &[11, 22, 33, 0]);
        let index = crate::parse_cog(&bytes).unwrap();
        let context = format!("{extra_samples:?} {value}{role}");
        let alpha = index.full_res().alpha_channel().map(|(band, _)| band);
        assert_eq!(alpha, expected, "{context}");
        let layout = &index.full_res().layout;
        assert_eq!(
            cogzilla_codec::alpha_channel_index(4, &layout.extra_samples),
            expected,
            "{context}"
        );
        for (band, raw) in [11, 22, 33, 0].into_iter().enumerate() {
            let band_index = cr::BandIndex::new(band as u16 + 1).unwrap();
            let block = index.block(0, (0, 0), band_index).unwrap().unwrap();
            let sample = block.decode_from_slice(&bytes).unwrap().sample(0).unwrap();
            assert_eq!(sample.value, cr::SampleValue::U8(raw), "{context}");
            assert_eq!(sample.valid, expected.is_none() || band == 3, "{context}");
        }
    }
}
