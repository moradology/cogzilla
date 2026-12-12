use cogzilla_kernel::OutputFormat;

use super::ValidatedProduct;
use crate::plan::{ContourExtractSpec, RenderStyle, TilerOutputFormat, VectorExtractMode};

#[test]
fn product_rejects_illegal_style_format_pairs() {
    let single = RenderStyle::default();
    assert_eq!(
        ValidatedProduct::classify(&single, &TilerOutputFormat::Auto).unwrap(),
        ValidatedProduct::AutoVisual
    );
    assert_eq!(
        ValidatedProduct::classify(&single, &TilerOutputFormat::Raster(OutputFormat::Png))
            .unwrap(),
        ValidatedProduct::Visual(OutputFormat::Png)
    );
    assert_eq!(
        ValidatedProduct::classify(&single, &TilerOutputFormat::Raster(OutputFormat::Npy))
            .unwrap(),
        ValidatedProduct::Numeric(OutputFormat::Npy)
    );
    assert!(ValidatedProduct::classify(&single, &TilerOutputFormat::Mvt).is_err());
    assert!(ValidatedProduct::classify(&single, &TilerOutputFormat::GeoJson).is_err());

    let mb = RenderStyle::MultiBand {
        bands_1based: vec![1, 2, 3, 4],
    };
    assert!(ValidatedProduct::classify(&mb, &TilerOutputFormat::Auto).is_err());
    assert!(
        ValidatedProduct::classify(&mb, &TilerOutputFormat::Raster(OutputFormat::Png)).is_err()
    );
    assert!(
        ValidatedProduct::classify(&mb, &TilerOutputFormat::Raster(OutputFormat::Npy)).is_ok()
    );
    assert!(
        ValidatedProduct::classify(&mb, &TilerOutputFormat::GeoTiff(Default::default())).is_ok()
    );

    let vec_style = RenderStyle::Vector {
        band_1based: 1,
        math: None,
        mode: VectorExtractMode::Contours,
        spec: ContourExtractSpec::default(),
        mvt_extent: 4096,
        mvt_buffer: 64,
        corner_lattice: true,
    };
    assert_eq!(
        ValidatedProduct::classify(&vec_style, &TilerOutputFormat::Mvt).unwrap(),
        ValidatedProduct::VectorMvt
    );
    assert_eq!(
        ValidatedProduct::classify(&vec_style, &TilerOutputFormat::GeoJson).unwrap(),
        ValidatedProduct::VectorGeoJson
    );
    assert!(ValidatedProduct::classify(&vec_style, &TilerOutputFormat::Auto).is_err());
    assert!(
        ValidatedProduct::classify(&vec_style, &TilerOutputFormat::Raster(OutputFormat::Png))
            .is_err()
    );

    #[cfg(feature = "expr-vm")]
    {
        let const_dem = RenderStyle::Dem {
            band_1based: 1,
            algorithm: cogzilla_raster::DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: cogzilla_kernel::ColormapName::Terrain,
            math: Some(cogzilla_kernel::ExprProgram::compile("5").unwrap()),
        };
        let err = ValidatedProduct::classify(&const_dem, &TilerOutputFormat::Raster(OutputFormat::Png))
            .unwrap_err();
        assert!(
            matches!(&err, crate::error::TilerError::BadRequest(msg) if msg.contains("a terrain algorithm's expression must read a band")),
            "expected constant DEM expression BadRequest, got {err:?}"
        );
    }
}
