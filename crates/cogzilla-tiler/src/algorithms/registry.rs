//! Parameter definitions and authoritative algorithm registry table.

use cogzilla_raster::SampleType;

use super::{
    AlgorithmDef, AlgorithmId, AlgorithmKind, DEFAULT_ALTITUDE_DEG, DEFAULT_AMBIENT_SVF,
    DEFAULT_AZIMUTH_DEG, DEFAULT_BLEND_INTENSITY, DEFAULT_CAST_SHADOWS, DEFAULT_CONTOUR_INCREMENT,
    DEFAULT_CONTOUR_MAXZ, DEFAULT_CONTOUR_MINZ, DEFAULT_CONTOUR_THICKNESS, DEFAULT_DEM_BUFFER,
    DEFAULT_DEM_NORMALIZE, DEFAULT_DIRECTIONS, DEFAULT_HORIZON_RADIUS, DEFAULT_LUPTON_Q,
    DEFAULT_LUPTON_STRETCH, DEFAULT_MULTI_HILLSHADE_ALTITUDE_DEG, DEFAULT_MULTIDIRECTIONAL, DEFAULT_PENUMBRA_DEG,
    DEFAULT_SHADED_RELIEF_MAXZ, DEFAULT_SHADED_RELIEF_MINZ, DEFAULT_SHADOW_RADIUS,
    DEFAULT_SHADOWS_ALTITUDE_DEG, DEFAULT_SPECKLE_LOOKS, DEFAULT_SPECKLE_TO_DB,
    DEFAULT_SPECKLE_WINDOW, DEFAULT_TERRAINRGB_BASEVAL, DEFAULT_TERRAINRGB_INTERVAL,
    DEFAULT_TITILER_AZIMUTH_DEG, DEFAULT_TPI_RADIUS, DEFAULT_Z_FACTOR, OutputDtype, ParamDef,
    ParamDefault, ParamKind,
};

const P_AZIMUTH: ParamDef = ParamDef::int("azimuth", "Azimuth", DEFAULT_TITILER_AZIMUTH_DEG, 0.0, 360.0);
const P_ALTITUDE: ParamDef = ParamDef::float("angle_altitude", "Angle Altitude", DEFAULT_ALTITUDE_DEG, -90.0, 90.0);
const P_BUFFER: ParamDef = ParamDef::int("buffer", "Buffer", DEFAULT_DEM_BUFFER as i64, 0.0, 99.0);
const P_BUFFER_EDGE: ParamDef = P_BUFFER.desc("Buffer size for edge effects");
const P_Z: ParamDef = ParamDef::float("z_exaggeration", "Z Exaggeration", DEFAULT_Z_FACTOR, 1e-6, 1_000_000.0);
const P_RADIUS_HORIZON: ParamDef =
    ParamDef::int("radius", "Radius", DEFAULT_HORIZON_RADIUS as i64, 8.0, 64.0)
        .desc("Horizon search radius in output pixels (8..=64)");
const P_DIRECTIONS: ParamDef =
    ParamDef::int("directions", "Directions", DEFAULT_DIRECTIONS as i64, 4.0, 32.0)
        .desc("Number of evenly spaced horizon azimuths (4..=32)");
const P_NODATA_HEIGHT: ParamDef = ParamDef::opt_float("nodata_height", "Nodata Height", -99_999.0, 99_999.0);

const SPECKLE_PARAMS: &[ParamDef] = &[
    ParamDef::new(
        "window",
        "Window Size",
        ParamKind::OddInt,
        ParamDefault::Int(DEFAULT_SPECKLE_WINDOW as i64),
        3.0,
        15.0,
    )
    .desc("Odd local window width in pixels (3..=15)."),
    ParamDef::float("looks", "Number of Looks", DEFAULT_SPECKLE_LOOKS, 0.25, 256.0)
        .desc("Equivalent number of looks (ENL) >= 0.25."),
    ParamDef::bool_param("to_db", "Convert to dB", DEFAULT_SPECKLE_TO_DB)
        .desc("Apply 10*log10 decibel conversion after filtering in linear power."),
];

const HILLSHADE_PARAMS: &[ParamDef] = &[P_AZIMUTH, P_ALTITUDE, P_BUFFER, P_Z];

const MULTIDIRECTIONAL_HILLSHADE_PARAMS: &[ParamDef] = &[
    ParamDef::float("altitude", "Altitude", DEFAULT_MULTI_HILLSHADE_ALTITUDE_DEG, 0.0, 90.0)
        .desc("Solar elevation angle in degrees [0, 90]."),
    P_BUFFER,
    P_Z,
];

const SHADED_RELIEF_PARAMS: &[ParamDef] = &[
    P_AZIMUTH,
    P_ALTITUDE,
    P_Z,
    ParamDef::float("blend_intensity", "Blend Intensity", DEFAULT_BLEND_INTENSITY, 0.0, 1.0)
        .desc("Hillshade lightness modulation strength in [0, 1]."),
    ParamDef::bool_param("multidirectional", "Multidirectional", DEFAULT_MULTIDIRECTIONAL)
        .desc("Use 4-azimuth aspect-weighted hillshading instead of single azimuth."),
    ParamDef::float("minz", "Min Elevation", DEFAULT_SHADED_RELIEF_MINZ, -12000.0, 10000.0)
        .desc("Fallback lower elevation bound when ?rescale= is not set."),
    ParamDef::float("maxz", "Max Elevation", DEFAULT_SHADED_RELIEF_MAXZ, -12000.0, 10000.0)
        .desc("Fallback upper elevation bound when ?rescale= is not set."),
    P_BUFFER,
    ParamDef::bool_param("cast_shadows", "Cast Shadows", DEFAULT_CAST_SHADOWS)
        .desc("Enable ray-marched solar cast shadows and self-shadowing."),
    ParamDef::float("ambient_svf", "Ambient SVF", DEFAULT_AMBIENT_SVF, 0.0, 1.0)
        .desc("Sky-View Factor ambient occlusion strength in [0, 1]."),
    ParamDef::int("shadow_radius", "Shadow Radius", DEFAULT_SHADOW_RADIUS as i64, 8.0, 64.0)
        .desc("Horizon ray-march radius in output pixels (8..=64) when shadows or ambient SVF are enabled."),
    ParamDef::float("penumbra_deg", "Solar Penumbra (deg)", DEFAULT_PENUMBRA_DEG, 0.0, 10.0)
        .desc("Solar angular diameter in degrees for soft shadow penumbra (0 = hard, 0.53 = solar disk)."),
];

const SLOPE_ASPECT_PARAMS: &[ParamDef] = &[P_BUFFER_EDGE, P_Z];

const CURVATURE_KINDS: &[&str] = &["mean", "profile", "planform", "tangential", "gaussian"];
const CURVATURE_PARAMS: &[ParamDef] = &[
    P_BUFFER_EDGE,
    ParamDef::new("kind", "Kind", ParamKind::Enum(CURVATURE_KINDS), ParamDefault::Str("mean"), 0.0, 0.0)
        .desc("Curvature measure: mean, profile, planform, tangential, or gaussian"),
    P_Z,
];

const NORMALIZE_DEM_PARAMS: &[ParamDef] = &[
    ParamDef::bool_param("normalize", "Normalize by Pixel Size", DEFAULT_DEM_NORMALIZE)
        .desc("Divide output by ground pixel spacing (dx) for zoom-invariant dimensionless relief"),
];

const TPI_PARAMS: &[ParamDef] = &[
    ParamDef::int("radius", "Radius", DEFAULT_TPI_RADIUS as i64, 1.0, 32.0)
        .desc("Window radius in pixels (1 = 3x3 GDAL TPI; 2..=32 = multi-scale TPI)"),
    ParamDef::opt_float("radius_m", "Radius (metres)", 1.0, 100_000.0)
        .desc("World-space window radius in metres (overrides pixel radius via round(radius_m / dx).clamp(1, 32))"),
    ParamDef::bool_param("normalize", "Normalize by Window Radius", DEFAULT_DEM_NORMALIZE)
        .desc("Divide TPI by effective window radius in metres (radius * dx) for zoom-invariant prominence"),
];

const SVF_PARAMS: &[ParamDef] = &[P_RADIUS_HORIZON, P_DIRECTIONS, P_Z];

const OPENNESS_KINDS: &[&str] = &["positive", "negative"];
const OPENNESS_PARAMS: &[ParamDef] = &[
    ParamDef::new("kind", "Kind", ParamKind::Enum(OPENNESS_KINDS), ParamDefault::Str("positive"), 0.0, 0.0)
        .desc("Topographic openness variant: positive (zenith) or negative (nadir)"),
    P_RADIUS_HORIZON,
    P_DIRECTIONS,
    P_Z,
];

const SHADOWS_PARAMS: &[ParamDef] = &[
    ParamDef::float("azimuth", "Solar Azimuth (deg)", DEFAULT_AZIMUTH_DEG, 0.0, 360.0)
        .desc("Compass solar azimuth in degrees clockwise from North (0=N, 90=E, 180=S, 270=W, 315=NW)"),
    ParamDef::float("altitude", "Solar Altitude (deg)", DEFAULT_SHADOWS_ALTITUDE_DEG, 0.0, 90.0)
        .desc("Solar elevation angle above horizon in degrees [0, 90]"),
    ParamDef::int("radius", "Radius", DEFAULT_HORIZON_RADIUS as i64, 8.0, 64.0)
        .desc("Ray-march search radius in output pixels (8..=64)"),
    P_Z,
    ParamDef::float("penumbra_deg", "Solar Penumbra (deg)", DEFAULT_PENUMBRA_DEG, 0.0, 10.0)
        .desc("Solar angular diameter in degrees for soft penumbra (0 = crisp edge, 0.53 = solar disk)"),
];

const TERRARIUM_PARAMS: &[ParamDef] = &[P_NODATA_HEIGHT];
const TERRAINRGB_PARAMS: &[ParamDef] = &[
    ParamDef::float("interval", "Interval", DEFAULT_TERRAINRGB_INTERVAL, 0.0, 1.0),
    ParamDef::float("baseval", "Baseval", DEFAULT_TERRAINRGB_BASEVAL, -99_999.0, 99_999.0),
    P_NODATA_HEIGHT,
];

const CONTOURS_PARAMS: &[ParamDef] = &[
    ParamDef::new(
        "increment",
        "Increment",
        ParamKind::FloatSchemaInt,
        ParamDefault::Int(DEFAULT_CONTOUR_INCREMENT as i64),
        0.0,
        999.0,
    ),
    ParamDef::int("thickness", "Thickness", DEFAULT_CONTOUR_THICKNESS as i64, 0.0, 10.0),
    ParamDef::int("minz", "Minz", DEFAULT_CONTOUR_MINZ as i64, -99_999.0, 99_999.0),
    ParamDef::int("maxz", "Maxz", DEFAULT_CONTOUR_MAXZ as i64, -99_999.0, 99_999.0),
];

const LUPTON_PARAMS: &[ParamDef] = &[
    ParamDef::float("q", "Q", DEFAULT_LUPTON_Q, 0.01, 1_000.0).desc("Non-linearity softening parameter"),
    ParamDef::float("stretch", "Stretch", DEFAULT_LUPTON_STRETCH, 1e-4, 1e6).desc("Linear normalization scale"),
    ParamDef::new("minimum", "Minimum", ParamKind::FloatOrFloat3, ParamDefault::Float(0.0), -1e6, 1e6)
        .desc("Per-channel or scalar black-level pedestal"),
];

const PANSHARPEN_PARAMS: &[ParamDef] = &[
    ParamDef::new(
        "method",
        "Method",
        ParamKind::StringEnum(&["brovey", "ihs", "weighted", "vey", "hpm"]),
        ParamDefault::Str("brovey"),
        0.0,
        0.0,
    )
    .desc("Pansharpening intensity-injection method"),
    ParamDef::new("weights", "Weights", ParamKind::FloatList, ParamDefault::Null, -10.0, 10.0)
        .desc("Optional per-MS-band pseudo-pan weights [w_r, w_g, w_b[, w_nir]]"),
    ParamDef::opt_float("ratio", "Ratio", 1.0, 32.0)
        .desc("Optional MS-to-PAN GSD ratio for HPM low-pass filtering (auto-inferred when omitted)"),
    ParamDef::opt_float("sigma", "Sigma", 0.25, 16.0).desc("Optional Gaussian low-pass sigma in PAN pixels for HPM"),
];

use AlgorithmId as Id;
use AlgorithmKind as Kind;
use OutputDtype as Out;
use SampleType as St;

/// The single authoritative table of all supported algorithms.
pub const ALGORITHMS: &[AlgorithmDef] = &[
    AlgorithmDef::new(Id::Hillshade, "hillshade", "Hillshade", "Create hillshade from DEM dataset.", Kind::Dem, Out::Fixed(St::Uint8))
        .pydantic("HillShade").bands(Some(1), Some(1)).dem_margin(3.0).params(HILLSHADE_PARAMS),
    AlgorithmDef::new(Id::MultidirectionalHillshade, "multidirectional_hillshade", "Multidirectional Hillshade", "Create 4-azimuth weighted multidirectional hillshade from DEM dataset.", Kind::Dem, Out::Fixed(St::Uint8))
        .pydantic("MultidirectionalHillshade").bands(Some(1), Some(1)).range(0.0, 255.0).dem_margin(3.0).params(MULTIDIRECTIONAL_HILLSHADE_PARAMS),
    AlgorithmDef::new(Id::ShadedRelief, "shaded_relief", "Shaded Relief", "Fuse hypsometric elevation colormap with OKLab hillshade lightness modulation in a single pass.", Kind::Dem, Out::Fixed(St::Uint8))
        .pydantic("ShadedRelief").bands(Some(1), Some(3)).range(0.0, 255.0).dem_margin(3.0).params(SHADED_RELIEF_PARAMS),
    AlgorithmDef::new(Id::Slope, "slope", "Slope", "Calculate degrees of slope from DEM dataset.", Kind::Dem, Out::Fixed(St::Float32))
        .pydantic("Slope").bands(Some(1), Some(1)).range(0.0, 90.0).dem_margin(3.0).params(SLOPE_ASPECT_PARAMS),
    AlgorithmDef::new(Id::Aspect, "aspect", "Aspect", "Calculate compass aspect in degrees (0-360) from DEM dataset.", Kind::Dem, Out::AspectNative)
        .pydantic("Aspect").bands(Some(1), Some(1)).range(0.0, 360.0).dem_margin(3.0).params(SLOPE_ASPECT_PARAMS),
    AlgorithmDef::new(Id::Terrarium, "terrarium", "Terrarium", "Encode DEM into RGB (Mapzen Terrarium).", Kind::Dem, Out::Fixed(St::Uint8))
        .pydantic("Terrarium").bands(Some(1), Some(3)).params(TERRARIUM_PARAMS),
    AlgorithmDef::new(Id::TerrainRgb, "terrainrgb", "TerrainRGB", "Encode DEM into RGB (Mapbox Terrain RGB).", Kind::Dem, Out::Fixed(St::Uint8))
        .aliases(&["terrain-rgb", "mapbox"]).pydantic("TerrainRGB").bands(Some(1), Some(3)).params(TERRAINRGB_PARAMS),
    AlgorithmDef::new(Id::NormalizedIndex, "normalizedIndex", "Normalized Difference Index", "Compute normalized difference index from two bands.", Kind::BandMath, Out::Fixed(St::Float32))
        .bands(Some(2), Some(1)).range(-1.0, 1.0),
    AlgorithmDef::new(Id::Cast, "cast", "Cast data to Integer", "Cast data to Integer.", Kind::BandMath, Out::CastParam)
        .range(0.0, 255.0),
    AlgorithmDef::new(Id::Ceil, "ceil", "Round data to the smallest integer", "Round data to the smallest integer.", Kind::BandMath, Out::Fixed(St::Uint8))
        .range(0.0, 255.0),
    AlgorithmDef::new(Id::Floor, "floor", "Round data to the largest integer", "Round data to the largest integer.", Kind::BandMath, Out::Fixed(St::Uint8))
        .range(0.0, 255.0),
    AlgorithmDef::new(Id::Min, "min", "Minimum", "Return the Minimum along the `bands` axis.", Kind::BandMath, Out::SameAsInput)
        .bands(None, Some(1)),
    AlgorithmDef::new(Id::Max, "max", "Maximum", "Return the Maximum along the `bands` axis.", Kind::BandMath, Out::SameAsInput)
        .bands(None, Some(1)),
    AlgorithmDef::new(Id::Median, "median", "Median", "Return the Median along the `bands` axis.", Kind::BandMath, Out::MedianWiden)
        .bands(None, Some(1)),
    AlgorithmDef::new(Id::Mean, "mean", "Mean", "Return the Mean along the `bands` axis.", Kind::BandMath, Out::Fixed(St::Float64))
        .bands(None, Some(1)),
    AlgorithmDef::new(Id::Std, "std", "Standard deviation", "Return the Standard Deviation along the `bands` axis.", Kind::BandMath, Out::Fixed(St::Float64))
        .bands(None, Some(1)),
    AlgorithmDef::new(Id::Var, "var", "Variance", "Return Variance along the `bands` axis.", Kind::BandMath, Out::Fixed(St::Float64))
        .bands(None, Some(1)),
    AlgorithmDef::new(Id::Sum, "sum", "Sum", "Return the Sum along the `bands` axis.", Kind::BandMath, Out::SumWiden)
        .bands(None, Some(1)),
    AlgorithmDef::new(Id::Grayscale, "grayscale", "Transform a RGB Image to Grayscale", "Transform a RGB Image to Grayscale using the ITU-R 601-2 luma.", Kind::BandMath, Out::SameAsInput)
        .bands(None, Some(1)),
    AlgorithmDef::new(Id::Bitonal, "bitonal", "Transform an Image to Bitonal", "All values larger than 127 are set to 255 (white), all other values to 0 (black).", Kind::BandMath, Out::Fixed(St::Uint8))
        .bands(None, Some(1)),
    AlgorithmDef::new(Id::Contours, "contours", "Contours", "Create contours from DEM dataset.", Kind::Dem, Out::Fixed(St::Uint8))
        .pydantic("Contours").bands(Some(1), Some(3)).params(CONTOURS_PARAMS),
    AlgorithmDef::new(Id::Lee, "lee", "Lee Speckle Filter", "Edge-preserving O(1)/px Lee MMSE SAR speckle filter in linear power domain.", Kind::Windowed, Out::Fixed(St::Float32))
        .pydantic("LeeFilter").params(SPECKLE_PARAMS),
    AlgorithmDef::new(Id::GammaMap, "gamma_map", "Gamma-MAP Speckle Filter", "Edge-preserving O(1)/px Gamma-MAP SAR speckle filter in linear power domain.", Kind::Windowed, Out::Fixed(St::Float32))
        .aliases(&["gammamap", "gamma-map"]).pydantic("GammaMapFilter").params(SPECKLE_PARAMS),
    AlgorithmDef::new(Id::RefinedLee, "refined_lee", "Refined Lee Speckle Filter", "8-directional edge-aligned O(1)/px Refined Lee (1981) SAR speckle filter in linear power domain.", Kind::Windowed, Out::Fixed(St::Float32))
        .aliases(&["refinedlee", "refined-lee"]).pydantic("RefinedLeeFilter").params(SPECKLE_PARAMS),
    AlgorithmDef::new(Id::Curvature, "curvature", "Surface Curvature", "Calculate differential-geometry surface curvature (mean, profile, planform, tangential, gaussian) in m^-1.", Kind::Dem, Out::Fixed(St::Float32))
        .pydantic("Curvature").bands(Some(1), Some(1)).range(-1.0, 1.0).dem_margin(3.0).params(CURVATURE_PARAMS),
    AlgorithmDef::new(Id::LuptonRgb, "lupton_rgb", "Lupton Asinh RGB Stretch", "Highlight-preserving intensity-coupled asinh RGB stretch (Lupton et al. 2004).", Kind::BandMath, Out::Fixed(St::Uint8))
        .aliases(&["lupton", "asinh_rgb", "asinh"]).pydantic("LuptonRGB").bands(Some(3), Some(3)).range(0.0, 255.0).params(LUPTON_PARAMS),
    AlgorithmDef::new(Id::Tri, "tri", "Terrain Ruggedness Index", "Calculate Terrain Ruggedness Index (Riley 1999 / gdaldem TRI) over a 3x3 neighborhood.", Kind::Dem, Out::Fixed(St::Float32))
        .pydantic("Tri").bands(Some(1), Some(1)).min(0.0).params(NORMALIZE_DEM_PARAMS),
    AlgorithmDef::new(Id::Roughness, "roughness", "Roughness", "Calculate terrain roughness (max - min elevation over a 3x3 neighborhood, matching gdaldem roughness).", Kind::Dem, Out::Fixed(St::Float32))
        .pydantic("Roughness").bands(Some(1), Some(1)).min(0.0).params(NORMALIZE_DEM_PARAMS),
    AlgorithmDef::new(Id::Tpi, "tpi", "Topographic Position Index", "Calculate Topographic Position Index (z_center - mean(neighbors)) over radius 1..=32 px.", Kind::Dem, Out::Fixed(St::Float32))
        .pydantic("Tpi").bands(Some(1), Some(1)).params(TPI_PARAMS),
    AlgorithmDef::new(Id::Pansharpen, "pansharpen", "Pansharpening", "Multi-resolution RGB pansharpening over [R, G, B, PAN] or [R, G, B, NIR, PAN].", Kind::BandMath, Out::SameAsInput)
        .aliases(&["pan_sharpen"]).pydantic("Pansharpen").bands(None, Some(3)).params(PANSHARPEN_PARAMS),
    AlgorithmDef::new(Id::Isobands, "isobands", "Filled Isobands", "Extract saddle-consistent filled elevation/scalar polygon bands (.mvt, .pbf, .geojson, or /contours).", Kind::Vector, Out::Fixed(St::Float32))
        .pydantic("Isobands").bands(Some(1), None).params(CONTOURS_PARAMS),
    AlgorithmDef::new(Id::Polygonize, "polygonize", "Discrete Polygonize", "Polygonize discrete/categorical raster classes along exact pixel-corner boundaries (.mvt, .pbf, .geojson, or /contours).", Kind::Vector, Out::Fixed(St::Float32))
        .pydantic("Polygonize").bands(Some(1), None),
    AlgorithmDef::new(Id::Svf, "svf", "Sky-View Factor", "Calculate horizontal-plane Sky-View Factor (Zaksek et al. 2011) in [0, 1] via horizon ray-marching.", Kind::Dem, Out::Fixed(St::Float32))
        .aliases(&["sky_view_factor"]).pydantic("SkyViewFactor").bands(Some(1), Some(1)).range(0.0, 1.0).params(SVF_PARAMS),
    AlgorithmDef::new(Id::Openness, "openness", "Topographic Openness", "Calculate positive or negative topographic openness (Yokoyama et al. 2002) in degrees [0, 180].", Kind::Dem, Out::Fixed(St::Float32))
        .aliases(&["topographic_openness"]).pydantic("Openness").bands(Some(1), Some(1)).range(0.0, 180.0).params(OPENNESS_PARAMS),
    AlgorithmDef::new(Id::Shadows, "shadows", "Solar Cast Shadows", "Calculate ray-marched solar terrain cast shadows and self-shadowing in [0, 1] (0=umbra, 1=sunlit).", Kind::Dem, Out::Fixed(St::Float32))
        .aliases(&["cast_shadows"]).pydantic("Shadows").bands(Some(1), Some(1)).range(0.0, 1.0).params(SHADOWS_PARAMS),
];

/// Canonical list of advertised algorithm names, derived from [`ALGORITHMS`].
pub const SUPPORTED_ALGORITHMS: &[&str] = &[
    ALGORITHMS[0].name, ALGORITHMS[1].name, ALGORITHMS[2].name, ALGORITHMS[3].name, ALGORITHMS[4].name,
    ALGORITHMS[5].name, ALGORITHMS[6].name, ALGORITHMS[7].name, ALGORITHMS[8].name, ALGORITHMS[9].name,
    ALGORITHMS[10].name, ALGORITHMS[11].name, ALGORITHMS[12].name, ALGORITHMS[13].name, ALGORITHMS[14].name,
    ALGORITHMS[15].name, ALGORITHMS[16].name, ALGORITHMS[17].name, ALGORITHMS[18].name, ALGORITHMS[19].name,
    ALGORITHMS[20].name, ALGORITHMS[21].name, ALGORITHMS[22].name, ALGORITHMS[23].name, ALGORITHMS[24].name,
    ALGORITHMS[25].name, ALGORITHMS[26].name, ALGORITHMS[27].name, ALGORITHMS[28].name, ALGORITHMS[29].name,
    ALGORITHMS[30].name, ALGORITHMS[31].name, ALGORITHMS[32].name, ALGORITHMS[33].name, ALGORITHMS[34].name,
];

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use cogzilla_raster::SampleType;
    use serde_json::{Map, Value, json};

    use super::*;
    use crate::algorithms::{
        get_algorithm_json, is_supported_algorithm, lookup_algorithm, params,
        supported_algorithms_display,
    };
    use crate::error::TilerError;

    const ALL_ALGORITHM_IDS: &[AlgorithmId] = &[
        AlgorithmId::Hillshade,
        AlgorithmId::MultidirectionalHillshade,
        AlgorithmId::ShadedRelief,
        AlgorithmId::Slope,
        AlgorithmId::Aspect,
        AlgorithmId::Curvature,
        AlgorithmId::Tri,
        AlgorithmId::Roughness,
        AlgorithmId::Tpi,
        AlgorithmId::Svf,
        AlgorithmId::Openness,
        AlgorithmId::Shadows,
        AlgorithmId::Terrarium,
        AlgorithmId::TerrainRgb,
        AlgorithmId::NormalizedIndex,
        AlgorithmId::Cast,
        AlgorithmId::Ceil,
        AlgorithmId::Floor,
        AlgorithmId::Min,
        AlgorithmId::Max,
        AlgorithmId::Median,
        AlgorithmId::Mean,
        AlgorithmId::Std,
        AlgorithmId::Var,
        AlgorithmId::Sum,
        AlgorithmId::Grayscale,
        AlgorithmId::Bitonal,
        AlgorithmId::Contours,
        AlgorithmId::Isobands,
        AlgorithmId::Polygonize,
        AlgorithmId::Lee,
        AlgorithmId::GammaMap,
        AlgorithmId::RefinedLee,
        AlgorithmId::LuptonRgb,
        AlgorithmId::Pansharpen,
    ];

    fn assert_exhaustive_id_match(id: AlgorithmId) {
        match id {
            AlgorithmId::Hillshade
            | AlgorithmId::MultidirectionalHillshade
            | AlgorithmId::ShadedRelief
            | AlgorithmId::Slope
            | AlgorithmId::Aspect
            | AlgorithmId::Curvature
            | AlgorithmId::Tri
            | AlgorithmId::Roughness
            | AlgorithmId::Tpi
            | AlgorithmId::Svf
            | AlgorithmId::Openness
            | AlgorithmId::Shadows
            | AlgorithmId::Terrarium
            | AlgorithmId::TerrainRgb
            | AlgorithmId::NormalizedIndex
            | AlgorithmId::Cast
            | AlgorithmId::Ceil
            | AlgorithmId::Floor
            | AlgorithmId::Min
            | AlgorithmId::Max
            | AlgorithmId::Median
            | AlgorithmId::Mean
            | AlgorithmId::Std
            | AlgorithmId::Var
            | AlgorithmId::Sum
            | AlgorithmId::Grayscale
            | AlgorithmId::Bitonal
            | AlgorithmId::Contours
            | AlgorithmId::Isobands
            | AlgorithmId::Polygonize
            | AlgorithmId::Lee
            | AlgorithmId::GammaMap
            | AlgorithmId::RefinedLee
            | AlgorithmId::LuptonRgb
            | AlgorithmId::Pansharpen => {}
        }
    }

    fn check_json(name: &str, body: Value) -> Result<(), String> {
        params::check(name, body.as_object().expect("JSON object"))
    }

    #[test]
    fn registry_covers_all_algorithm_ids_uniquely_and_matches_supported_list() {
        assert_eq!(SUPPORTED_ALGORITHMS.len(), ALGORITHMS.len());
        assert_eq!(ALL_ALGORITHM_IDS.len(), ALGORITHMS.len());

        let mut seen_ids = HashSet::new();
        for (idx, def) in ALGORITHMS.iter().enumerate() {
            assert_exhaustive_id_match(def.id);
            assert!(seen_ids.insert(def.id), "duplicate AlgorithmId {:?} in ALGORITHMS", def.id);
            assert_eq!(SUPPORTED_ALGORITHMS[idx], def.name);
            assert_eq!(def.id.as_str(), def.name);
            assert_eq!(def.id.to_string(), def.name);
            assert_eq!(def.name.parse::<AlgorithmId>().unwrap(), def.id);
        }

        for &id in ALL_ALGORITHM_IDS {
            assert!(seen_ids.contains(&id), "AlgorithmId::{id:?} missing from ALGORITHMS");
        }

        assert_eq!(supported_algorithms_display(), SUPPORTED_ALGORITHMS.join(", "));
    }

    #[test]
    fn canonical_names_and_aliases_are_globally_unique_and_case_insensitive() {
        let mut seen_names = HashSet::new();
        for def in ALGORITHMS {
            assert!(!def.name.is_empty());
            assert_eq!(def.name, def.name.trim(), "canonical name '{}' has leading/trailing whitespace", def.name);
            assert!(
                seen_names.insert(def.name.to_ascii_lowercase()),
                "duplicate canonical/alias name '{}'",
                def.name
            );

            let canonical_json = get_algorithm_json(def.name).unwrap();
            let upper = def.name.to_ascii_uppercase();
            assert!(def.matches_name(&upper));
            assert!(is_supported_algorithm(&upper));
            assert_eq!(lookup_algorithm(&upper).map(|d| d.id), Some(def.id));
            assert_eq!(get_algorithm_json(&upper).unwrap(), canonical_json);
            assert_eq!(format!("  {upper}  ").parse::<AlgorithmId>().unwrap(), def.id);

            for &alias in def.aliases {
                assert!(!alias.is_empty());
                assert_eq!(alias, alias.trim(), "alias '{alias}' has leading/trailing whitespace");
                assert!(
                    seen_names.insert(alias.to_ascii_lowercase()),
                    "duplicate alias '{alias}' on '{}'",
                    def.name
                );
                assert!(def.matches_name(alias));
                assert!(is_supported_algorithm(alias));
                assert_eq!(lookup_algorithm(alias).map(|d| d.id), Some(def.id));
                assert_eq!(get_algorithm_json(alias).unwrap(), canonical_json);
                assert_eq!(alias.parse::<AlgorithmId>().unwrap(), def.id);

                let upper_alias = alias.to_ascii_uppercase();
                assert!(def.matches_name(&upper_alias));
                assert_eq!(lookup_algorithm(&upper_alias).map(|d| d.id), Some(def.id));
                assert_eq!(get_algorithm_json(&upper_alias).unwrap(), canonical_json);
                assert_eq!(upper_alias.parse::<AlgorithmId>().unwrap(), def.id);
            }
        }

        // Spot-check key documented aliases and mixed-case variants.
        let alias_cases = [
            ("terrain-rgb", AlgorithmId::TerrainRgb),
            ("TERRAIN-RGB", AlgorithmId::TerrainRgb),
            ("MapBox", AlgorithmId::TerrainRgb),
            ("gammamap", AlgorithmId::GammaMap),
            ("Gamma-Map", AlgorithmId::GammaMap),
            ("refinedlee", AlgorithmId::RefinedLee),
            ("Refined-Lee", AlgorithmId::RefinedLee),
            ("lupton", AlgorithmId::LuptonRgb),
            ("asinh_rgb", AlgorithmId::LuptonRgb),
            ("ASINH", AlgorithmId::LuptonRgb),
            ("pan_sharpen", AlgorithmId::Pansharpen),
            ("sky_view_factor", AlgorithmId::Svf),
            ("topographic_openness", AlgorithmId::Openness),
            ("cast_shadows", AlgorithmId::Shadows),
            ("normalizedindex", AlgorithmId::NormalizedIndex),
            ("NormalizedIndex", AlgorithmId::NormalizedIndex),
        ];
        for (query, expected) in alias_cases {
            assert_eq!(
                lookup_algorithm(query).map(|d| d.id),
                Some(expected),
                "lookup failed for '{query}'"
            );
            assert_eq!(query.parse::<AlgorithmId>().unwrap(), expected);
        }
    }

    #[test]
    fn unknown_algorithm_handling() {
        for bad in ["", "   ", "unknown", "ndvi", "hill_shade", "terrain_rgb", "hillshade ", " hillshade"] {
            assert!(lookup_algorithm(bad).is_none(), "expected None for '{bad}'");
            assert!(!is_supported_algorithm(bad), "expected false for '{bad}'");
            match get_algorithm_json(bad) {
                Err(TilerError::NotFound(msg)) => {
                    assert!(msg.contains(&format!("unknown algorithm '{bad}'")), "unexpected msg: {msg}");
                    assert!(msg.contains("hillshade"), "error should list supported algorithms: {msg}");
                }
                other => panic!("expected TilerError::NotFound for '{bad}', got {other:?}"),
            }
        }

        // FromStr trims whitespace, so padded valid names succeed while padded unknown names fail.
        assert_eq!("  hillshade \t".parse::<AlgorithmId>().unwrap(), AlgorithmId::Hillshade);
        let err = "bogus_algo".parse::<AlgorithmId>().unwrap_err().to_string();
        assert!(err.contains("unknown algorithm 'bogus_algo'"), "unexpected FromStr error: {err}");
        assert!(err.contains(&supported_algorithms_display()), "FromStr error should list supported algorithms");
    }

    #[test]
    fn metadata_schema_descriptions_and_io_contracts_for_all_algorithms() {
        let mut color_byte_ids = Vec::new();
        let mut visual_only_ids = Vec::new();
        let mut speckle_ids = Vec::new();

        for def in ALGORITHMS {
            assert!(!def.title.is_empty(), "empty title for {}", def.name);
            assert!(!def.description.is_empty(), "empty description for {}", def.name);

            if let (Some(lo), Some(hi)) = (def.out_min, def.out_max) {
                assert!(lo < hi, "invalid output range ({lo}, {hi}) for {}", def.name);
            }
            if let Some(margin) = def.dem_margin {
                assert!(margin > 0.0 && margin.is_finite(), "invalid dem_margin {margin} for {}", def.name);
            }

            let meta = def.to_metadata_json();
            assert_eq!(meta["title"], def.title);
            assert_eq!(meta["description"], def.description);
            assert_eq!(meta["inputs"]["nbands"], json!(def.input_bands));
            assert_eq!(meta["outputs"]["nbands"], json!(def.out_bands));
            assert_eq!(meta["outputs"]["dtype"], json!(def.out_dtype.schema_name()));
            assert_eq!(meta["outputs"]["min"], def.out_min.map(|v| json!([v])).unwrap_or(Value::Null));
            assert_eq!(meta["outputs"]["max"], def.out_max.map(|v| json!([v])).unwrap_or(Value::Null));

            let params_obj = meta["parameters"].as_object().expect("parameters must be JSON object");
            assert_eq!(params_obj.len(), def.params.len(), "param count mismatch for {}", def.name);

            if def.emits_color_bytes() {
                color_byte_ids.push(def.id);
            }
            if def.is_visual_only() {
                visual_only_ids.push(def.id);
            }
            if def.id.to_speckle_algorithm(7, 1.0, false).is_some() {
                assert_eq!(def.kind, AlgorithmKind::Windowed);
                speckle_ids.push(def.id);
            } else {
                assert_ne!(def.kind, AlgorithmKind::Windowed);
            }
        }

        assert_eq!(
            color_byte_ids,
            vec![
                AlgorithmId::ShadedRelief,
                AlgorithmId::Terrarium,
                AlgorithmId::TerrainRgb,
                AlgorithmId::Contours,
                AlgorithmId::LuptonRgb,
            ]
        );
        assert_eq!(visual_only_ids, vec![AlgorithmId::ShadedRelief]);
        assert_eq!(speckle_ids, vec![AlgorithmId::Lee, AlgorithmId::GammaMap, AlgorithmId::RefinedLee]);
    }

    #[test]
    fn parameter_definitions_invariants_and_schema_serialization() {
        for def in ALGORITHMS {
            if !def.params.is_empty() {
                assert!(
                    def.pydantic_name.is_some(),
                    "algorithm '{}' has params but no pydantic_name for validation",
                    def.name
                );
            }

            let meta = def.to_metadata_json();
            let params_obj = meta["parameters"].as_object().unwrap();
            let mut seen_params = HashSet::new();

            for p in def.params {
                assert!(!p.name.is_empty(), "empty param name on {}", def.name);
                assert!(!p.title.is_empty(), "empty param title on {}.{}", def.name, p.name);
                assert!(seen_params.insert(p.name), "duplicate param '{}' on {}", p.name, def.name);

                let schema = &params_obj[p.name];
                assert_eq!(schema["title"], p.title);

                match p.kind {
                    ParamKind::Int | ParamKind::OddInt | ParamKind::FloatSchemaInt => {
                        assert!(p.min.is_finite() && p.max.is_finite() && p.min < p.max);
                        let ParamDefault::Int(d) = p.default else {
                            panic!("{}.{} expected Int default, got {:?}", def.name, p.name, p.default);
                        };
                        assert!(
                            (d as f64) >= p.min && (d as f64) <= p.max,
                            "{}.{} default {d} outside [{}, {}]",
                            def.name,
                            p.name,
                            p.min,
                            p.max
                        );
                        if matches!(p.kind, ParamKind::OddInt) {
                            assert_ne!(d % 2, 0, "{}.{} OddInt default {d} must be odd", def.name, p.name);
                        }
                        assert_eq!(schema["type"], "integer");
                        assert_eq!(schema["default"], json!(d));
                        assert_eq!(schema["minimum"], json!(p.min as i64));
                        assert_eq!(schema["maximum"], json!(p.max as i64));
                    }
                    ParamKind::Float | ParamKind::FloatOrFloat3 => {
                        assert!(p.min.is_finite() && p.max.is_finite() && p.min < p.max);
                        let ParamDefault::Float(d) = p.default else {
                            panic!("{}.{} expected Float default, got {:?}", def.name, p.name, p.default);
                        };
                        assert!(
                            d.is_finite() && d >= p.min && d <= p.max,
                            "{}.{} default {d} outside [{}, {}]",
                            def.name,
                            p.name,
                            p.min,
                            p.max
                        );
                        assert_eq!(schema["type"], "number");
                        assert_eq!(schema["default"], json!(d));
                        assert_eq!(schema["minimum"], json!(p.min));
                        assert_eq!(schema["maximum"], json!(p.max));
                    }
                    ParamKind::Bool => {
                        let ParamDefault::Bool(d) = p.default else {
                            panic!("{}.{} expected Bool default, got {:?}", def.name, p.name, p.default);
                        };
                        assert_eq!(schema["type"], "boolean");
                        assert_eq!(schema["default"], json!(d));
                    }
                    ParamKind::OptionalFloat => {
                        assert!(p.min.is_finite() && p.max.is_finite() && p.min < p.max);
                        assert_eq!(p.default, ParamDefault::Null);
                        assert_eq!(schema["default"], Value::Null);
                        assert_eq!(
                            schema["anyOf"],
                            json!([{ "maximum": p.max, "minimum": p.min, "type": "number" }, { "type": "null" }])
                        );
                    }
                    ParamKind::Enum(variants) | ParamKind::StringEnum(variants) => {
                        assert!(!variants.is_empty(), "{}.{} has empty enum variants", def.name, p.name);
                        let unique: HashSet<&str> = variants.iter().copied().collect();
                        assert_eq!(unique.len(), variants.len(), "{}.{} has duplicate enum variants", def.name, p.name);
                        let ParamDefault::Str(d) = p.default else {
                            panic!("{}.{} expected Str default, got {:?}", def.name, p.name, p.default);
                        };
                        assert!(variants.contains(&d), "{}.{} default '{d}' not in {:?}", def.name, p.name, variants);
                        assert_eq!(schema["type"], "string");
                        assert_eq!(schema["default"], json!(d));
                        assert_eq!(schema["enum"], json!(variants));
                    }
                    ParamKind::FloatList => {
                        assert!(p.min.is_finite() && p.max.is_finite() && p.min < p.max);
                        assert_eq!(p.default, ParamDefault::Null);
                        assert_eq!(schema["type"], "array");
                        assert_eq!(schema["default"], Value::Null);
                        assert_eq!(
                            schema["items"],
                            json!({ "type": "number", "minimum": p.min, "maximum": p.max })
                        );
                    }
                }

                if !matches!(p.kind, ParamKind::OptionalFloat) {
                    match p.description {
                        Some(desc) => {
                            assert!(!desc.is_empty());
                            assert_eq!(schema["description"], desc);
                        }
                        None => assert!(schema.get("description").is_none()),
                    }
                }
            }
        }
    }

    #[test]
    fn all_registry_defaults_pass_validation_and_bounds_are_enforced() {
        let empty = Map::new();
        for def in ALGORITHMS {
            assert!(params::check(def.name, &empty).is_ok(), "empty params failed for {}", def.name);

            let meta = def.to_metadata_json();
            let mut defaults_map = Map::new();
            for (k, v) in meta["parameters"].as_object().unwrap() {
                defaults_map.insert(k.clone(), v["default"].clone());
            }
            assert!(
                params::check(def.name, &defaults_map).is_ok(),
                "advertised defaults failed validation for {}: {:?}",
                def.name,
                params::check(def.name, &defaults_map)
            );
            for &alias in def.aliases {
                assert!(
                    params::check(alias, &defaults_map).is_ok(),
                    "advertised defaults failed validation via alias '{alias}'"
                );
            }
        }

        // Unknown algorithm is a no-op for params::check.
        assert!(check_json("nonexistent", json!({"azimuth": 9999})).is_ok());

        // Int bounds (hillshade.azimuth: 0..=360)
        assert!(check_json("hillshade", json!({"azimuth": 0, "angle_altitude": -90, "buffer": 0})).is_ok());
        assert!(check_json("hillshade", json!({"azimuth": 360, "angle_altitude": 90, "buffer": 99})).is_ok());
        assert!(check_json("hillshade", json!({"azimuth": -1})).is_err());
        assert!(check_json("hillshade", json!({"buffer": 100})).is_err());

        // OddInt bounds (lee / gamma_map / refined_lee window: odd 3..=15)
        for name in ["lee", "gamma-map", "refinedlee"] {
            assert!(check_json(name, json!({"window": 3, "looks": 0.25, "to_db": false})).is_ok());
            assert!(check_json(name, json!({"window": 15, "looks": 256.0, "to_db": true})).is_ok());
            assert!(check_json(name, json!({"window": 4})).unwrap_err().contains("odd_int"));
            assert!(check_json(name, json!({"window": 1})).unwrap_err().contains("greater_than_equal"));
            assert!(check_json(name, json!({"window": 17})).unwrap_err().contains("less_than_equal"));
            assert!(check_json(name, json!({"looks": 0.1})).unwrap_err().contains("greater_than_equal"));
        }

        // FloatOrFloat3 + param aliases ("Q" -> "q", "min" -> "minimum") on lupton_rgb
        assert!(check_json("lupton", json!({"Q": 0.01, "stretch": 1e-4, "min": 0.0})).is_ok());
        assert!(check_json("asinh_rgb", json!({"q": 1000.0, "stretch": 1e6, "minimum": [0.0, 0.1, 0.2]})).is_ok());
        assert!(check_json("lupton_rgb", json!({"Q": 0.0})).unwrap_err().contains("greater_than_equal"));
        assert!(check_json("lupton_rgb", json!({"minimum": [0.0, 0.1]})).unwrap_err().contains("list_type"));
        assert!(check_json("lupton_rgb", json!({"minimum": [0.0, 2e6, 0.0]})).unwrap_err().contains("less_than_equal"));

        // StringEnum + FloatList + OptionalFloat on pansharpen
        for method in ["brovey", "ihs", "weighted", "vey", "hpm", "HPM"] {
            assert!(check_json("pan_sharpen", json!({"method": method})).is_ok());
        }
        assert!(check_json("pansharpen", json!({"method": "gram_schmidt"})).unwrap_err().contains("enum"));
        assert!(check_json("pansharpen", json!({"method": 42})).unwrap_err().contains("string_type"));
        assert!(check_json("pansharpen", json!({"weights": null})).is_ok());
        assert!(check_json("pansharpen", json!({"weights": [0.3, 0.5, 0.2]})).is_ok());
        assert!(check_json("pansharpen", json!({"weights": [0.25, 0.25, 0.25, 0.25]})).is_ok());
        assert!(check_json("pansharpen", json!({"weights": [0.5, 0.5]})).unwrap_err().contains("too_short"));
        assert!(check_json("pansharpen", json!({"weights": [0.0, 0.0, 0.0]})).unwrap_err().contains("value_error"));
        assert!(check_json("pansharpen", json!({"weights": "bad"})).unwrap_err().contains("list_type"));
        assert!(check_json("pansharpen", json!({"ratio": 4.0, "sigma": 0.5})).is_ok());
        assert!(check_json("pansharpen", json!({"ratio": 0.5})).unwrap_err().contains("greater_than_equal"));
        assert!(check_json("pansharpen", json!({"sigma": 20.0})).unwrap_err().contains("less_than_equal"));

        // OptionalFloat + Bool on tpi / tri / roughness
        assert!(check_json("tpi", json!({"radius": 1, "radius_m": null, "normalize": true})).is_ok());
        assert!(check_json("tpi", json!({"radius": 32, "radius_m": 100000.0, "normalize": "off"})).is_ok());
        assert!(check_json("tpi", json!({"radius": 0})).unwrap_err().contains("greater_than_equal"));
        assert!(check_json("tpi", json!({"radius_m": 0.5})).unwrap_err().contains("greater_than_equal"));
        assert!(check_json("tri", json!({"normalize": "yes"})).is_ok());
        assert!(check_json("roughness", json!({"normalize": "invalid"})).unwrap_err().contains("bool_parsing"));

        // Enum (case-sensitive literal) on curvature and openness
        for kind in CURVATURE_KINDS {
            assert!(check_json("curvature", json!({"kind": kind})).is_ok());
        }
        assert!(check_json("curvature", json!({"kind": "MEAN"})).unwrap_err().contains("literal_error"));
        for kind in OPENNESS_KINDS {
            assert!(check_json("topographic_openness", json!({"kind": kind})).is_ok());
        }
        assert!(check_json("openness", json!({"kind": "both"})).unwrap_err().contains("literal_error"));

        // Multidirectional hillshade altitude + alias angle_altitude
        assert!(check_json("multidirectional_hillshade", json!({"altitude": 0.0})).is_ok());
        assert!(check_json("multidirectional_hillshade", json!({"angle_altitude": 90.0})).is_ok());
        assert!(check_json("multidirectional_hillshade", json!({"angle_altitude": -5.0})).unwrap_err().contains("greater_than_equal"));

        // Vector algorithm with CONTOURS_PARAMS (isobands)
        assert!(check_json("isobands", json!({"increment": 0.5, "thickness": 2, "minz": -500, "maxz": 3000})).is_ok());
        assert!(check_json("isobands", json!({"increment": 1000})).unwrap_err().contains("less_than_equal"));
    }

    #[test]
    fn output_dtype_schema_names_and_resolution() {
        assert_eq!(OutputDtype::Fixed(SampleType::Uint8).schema_name(), Some("uint8"));
        assert_eq!(OutputDtype::Fixed(SampleType::Float32).schema_name(), Some("float32"));
        assert_eq!(OutputDtype::Fixed(SampleType::Float64).schema_name(), Some("float64"));
        assert_eq!(OutputDtype::Fixed(SampleType::Int16).schema_name(), None);
        assert_eq!(OutputDtype::CastParam.schema_name(), Some("uint8"));
        assert_eq!(OutputDtype::AspectNative.schema_name(), Some("float32"));
        assert_eq!(OutputDtype::MedianWiden.schema_name(), Some("float64"));
        assert_eq!(OutputDtype::SameAsInput.schema_name(), None);
        assert_eq!(OutputDtype::SumWiden.schema_name(), None);

        assert!(OutputDtype::Fixed(SampleType::Uint8).is_uint8());
        assert!(!OutputDtype::Fixed(SampleType::Float32).is_uint8());
        assert!(!OutputDtype::CastParam.is_uint8());

        assert_eq!(OutputDtype::CastParam.resolve(Some(SampleType::Int16), SampleType::Float32), Some(SampleType::Int16));
        assert_eq!(OutputDtype::CastParam.resolve(None, SampleType::Float32), None);
        assert_eq!(OutputDtype::Fixed(SampleType::Uint8).resolve(None, SampleType::Float32), Some(SampleType::Uint8));
        assert_eq!(OutputDtype::SameAsInput.resolve(None, SampleType::Uint16), Some(SampleType::Uint16));
        assert_eq!(OutputDtype::SumWiden.resolve(None, SampleType::Uint8), Some(SampleType::Uint64));
        assert_eq!(OutputDtype::SumWiden.resolve(None, SampleType::Int16), Some(SampleType::Int64));
        assert_eq!(OutputDtype::SumWiden.resolve(None, SampleType::Float16), Some(SampleType::Float32));
        assert_eq!(OutputDtype::SumWiden.resolve(None, SampleType::Float32), Some(SampleType::Float32));
        assert_eq!(OutputDtype::SumWiden.resolve(None, SampleType::Float64), Some(SampleType::Float64));
        assert_eq!(OutputDtype::MedianWiden.resolve(None, SampleType::Float32), Some(SampleType::Float32));
        assert_eq!(OutputDtype::MedianWiden.resolve(None, SampleType::Uint8), Some(SampleType::Float64));
        assert_eq!(OutputDtype::AspectNative.resolve(None, SampleType::Float32), None);
    }

    #[test]
    fn algorithm_kind_classification_and_key_entries() {
        let count_kind = |kind: AlgorithmKind| ALGORITHMS.iter().filter(|d| d.kind == kind).count();
        assert_eq!(count_kind(AlgorithmKind::Dem), 15);
        assert_eq!(count_kind(AlgorithmKind::Windowed), 3);
        assert_eq!(count_kind(AlgorithmKind::BandMath), 15);
        assert_eq!(count_kind(AlgorithmKind::Vector), 2);
        assert_eq!(
            count_kind(AlgorithmKind::Dem)
                + count_kind(AlgorithmKind::Windowed)
                + count_kind(AlgorithmKind::BandMath)
                + count_kind(AlgorithmKind::Vector),
            ALGORITHMS.len()
        );

        let sr = lookup_algorithm("shaded_relief").unwrap();
        assert_eq!(sr.params.len(), 12);
        assert_eq!((sr.input_bands, sr.out_bands), (Some(1), Some(3)));
        assert_eq!(sr.dem_margin, Some(3.0));

        let isobands = lookup_algorithm("isobands").unwrap();
        assert_eq!(isobands.kind, AlgorithmKind::Vector);
        assert_eq!((isobands.input_bands, isobands.out_bands), (Some(1), None));

        let polygonize = lookup_algorithm("polygonize").unwrap();
        assert_eq!(polygonize.kind, AlgorithmKind::Vector);
        assert!(polygonize.params.is_empty());

        let pansharpen = lookup_algorithm("pansharpen").unwrap();
        assert_eq!(pansharpen.out_dtype, OutputDtype::SameAsInput);
        assert_eq!((pansharpen.input_bands, pansharpen.out_bands), (None, Some(3)));

        let ni = lookup_algorithm("normalizedIndex").unwrap();
        assert_eq!((ni.input_bands, ni.out_bands), (Some(2), Some(1)));
        assert_eq!((ni.out_min, ni.out_max), (Some(-1.0), Some(1.0)));
    }
}
