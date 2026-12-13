//! Parameter definitions and authoritative algorithm registry table.

use cogzilla_raster::SampleType;

use super::{
    AlgorithmDef, AlgorithmId, AlgorithmKind, DEFAULT_ALTITUDE_DEG, DEFAULT_AMBIENT_SVF,
    DEFAULT_AZIMUTH_DEG, DEFAULT_BLEND_INTENSITY, DEFAULT_CAST_SHADOWS, DEFAULT_CONTOUR_INCREMENT,
    DEFAULT_CONTOUR_MAXZ, DEFAULT_CONTOUR_MINZ, DEFAULT_CONTOUR_THICKNESS, DEFAULT_DEM_BUFFER,
    DEFAULT_DEM_NORMALIZE, DEFAULT_DIRECTIONS, DEFAULT_HORIZON_RADIUS, DEFAULT_LUPTON_Q,
    DEFAULT_LUPTON_STRETCH, DEFAULT_MULTI_HILLSHADE_ALTITUDE_DEG, DEFAULT_MULTIDIRECTIONAL,
    DEFAULT_PENUMBRA_DEG, DEFAULT_SHADED_RELIEF_MAXZ, DEFAULT_SHADED_RELIEF_MINZ,
    DEFAULT_SHADOW_RADIUS, DEFAULT_SHADOWS_ALTITUDE_DEG, DEFAULT_SPECKLE_LOOKS,
    DEFAULT_SPECKLE_TO_DB, DEFAULT_SPECKLE_WINDOW, DEFAULT_TERRAINRGB_BASEVAL,
    DEFAULT_TERRAINRGB_INTERVAL, DEFAULT_TITILER_AZIMUTH_DEG, DEFAULT_TPI_RADIUS, DEFAULT_Z_FACTOR,
    OutputDtype, ParamDef, ParamDefault, ParamKind,
};

const P_AZIMUTH: ParamDef = ParamDef::int(
    "azimuth",
    "Azimuth",
    DEFAULT_TITILER_AZIMUTH_DEG,
    0.0,
    360.0,
);
const P_ALTITUDE: ParamDef = ParamDef::float(
    "angle_altitude",
    "Angle Altitude",
    DEFAULT_ALTITUDE_DEG,
    -90.0,
    90.0,
);
const P_BUFFER: ParamDef = ParamDef::int("buffer", "Buffer", DEFAULT_DEM_BUFFER as i64, 0.0, 99.0);
const P_BUFFER_EDGE: ParamDef = P_BUFFER.desc("Buffer size for edge effects");
const P_Z: ParamDef = ParamDef::float(
    "z_exaggeration",
    "Z Exaggeration",
    DEFAULT_Z_FACTOR,
    1e-6,
    1_000_000.0,
);
const P_RADIUS_HORIZON: ParamDef =
    ParamDef::int("radius", "Radius", DEFAULT_HORIZON_RADIUS as i64, 8.0, 64.0)
        .desc("Horizon search radius in output pixels (8..=64)");
const P_DIRECTIONS: ParamDef = ParamDef::int(
    "directions",
    "Directions",
    DEFAULT_DIRECTIONS as i64,
    4.0,
    32.0,
)
.desc("Number of evenly spaced horizon azimuths (4..=32)");
const P_NODATA_HEIGHT: ParamDef =
    ParamDef::opt_float("nodata_height", "Nodata Height", -99_999.0, 99_999.0);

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
    ParamDef::float(
        "looks",
        "Number of Looks",
        DEFAULT_SPECKLE_LOOKS,
        0.25,
        256.0,
    )
    .desc("Equivalent number of looks (ENL) >= 0.25."),
    ParamDef::bool_param("to_db", "Convert to dB", DEFAULT_SPECKLE_TO_DB)
        .desc("Apply 10*log10 decibel conversion after filtering in linear power."),
];

const HILLSHADE_PARAMS: &[ParamDef] = &[P_AZIMUTH, P_ALTITUDE, P_BUFFER, P_Z];

const MULTIDIRECTIONAL_HILLSHADE_PARAMS: &[ParamDef] = &[
    ParamDef::float(
        "altitude",
        "Altitude",
        DEFAULT_MULTI_HILLSHADE_ALTITUDE_DEG,
        0.0,
        90.0,
    )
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

const P_GLYPH_UNITS: ParamDef = ParamDef::new(
    "units",
    "Units",
    ParamKind::StringEnum(&["m/s", "kt"]),
    ParamDefault::Str("m/s"),
    0.0,
    0.0,
)
.desc("Units of the (U, V) components: m/s (converted at 1.943844 kt per m/s) or kt.");
const P_GLYPH_SPACING: ParamDef = ParamDef::int(
    "spacing",
    "Spacing",
    cogzilla_kernel::DEFAULT_GLYPH_SPACING as i64,
    cogzilla_kernel::GLYPH_SPACING_RANGE.0 as f64,
    cogzilla_kernel::GLYPH_SPACING_RANGE.1 as f64,
)
.desc("Pixel spacing of the global glyph lattice, anchored to the TileMatrixSet's pixel grid so tiles join seamlessly.");
const P_GLYPH_UV_FRAME: ParamDef =
    ParamDef::new("uv_frame", "UV Frame", ParamKind::StringEnum(&["auto", "earth", "grid"]), ParamDefault::Str("auto"), 0.0, 0.0)
        .desc("Frame of (U, V): auto (grid on projected CRSes), earth, or grid. Overrides the uv_frame query parameter.");
const P_GLYPH_LINE_WIDTH: ParamDef = ParamDef::float(
    "line_width",
    "Line Width",
    cogzilla_kernel::DEFAULT_GLYPH_LINE_WIDTH as f64,
    0.5,
    6.0,
)
.desc("Stroke width in output pixels.");

const WIND_BARBS_PARAMS: &[ParamDef] = &[
    P_GLYPH_UNITS,
    P_GLYPH_SPACING,
    P_GLYPH_UV_FRAME,
    P_GLYPH_LINE_WIDTH,
];

const QUIVER_PARAMS: &[ParamDef] = &[
    P_GLYPH_UNITS,
    P_GLYPH_SPACING,
    P_GLYPH_UV_FRAME,
    P_GLYPH_LINE_WIDTH,
    ParamDef::float(
        "scale",
        "Scale",
        cogzilla_kernel::DEFAULT_QUIVER_SCALE as f64,
        0.1,
        1000.0,
    )
    .desc("Speed, in units, drawn one lattice spacing long (arrows are capped at 0.95 spacing)."),
];

const SLOPE_ASPECT_PARAMS: &[ParamDef] = &[P_BUFFER_EDGE, P_Z];

const CURVATURE_KINDS: &[&str] = &["mean", "profile", "planform", "tangential", "gaussian"];
const CURVATURE_PARAMS: &[ParamDef] = &[
    P_BUFFER_EDGE,
    ParamDef::new(
        "kind",
        "Kind",
        ParamKind::Enum(CURVATURE_KINDS),
        ParamDefault::Str("mean"),
        0.0,
        0.0,
    )
    .desc("Curvature measure: mean, profile, planform, tangential, or gaussian"),
    P_Z,
];

const NORMALIZE_DEM_PARAMS: &[ParamDef] = &[ParamDef::bool_param(
    "normalize",
    "Normalize by Pixel Size",
    DEFAULT_DEM_NORMALIZE,
)
.desc("Divide output by ground pixel spacing (dx) for zoom-invariant dimensionless relief")];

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
    ParamDef::new(
        "kind",
        "Kind",
        ParamKind::Enum(OPENNESS_KINDS),
        ParamDefault::Str("positive"),
        0.0,
        0.0,
    )
    .desc("Topographic openness variant: positive (zenith) or negative (nadir)"),
    P_RADIUS_HORIZON,
    P_DIRECTIONS,
    P_Z,
];

const SHADOWS_PARAMS: &[ParamDef] = &[
    ParamDef::float(
        "azimuth",
        "Solar Azimuth (deg)",
        DEFAULT_AZIMUTH_DEG,
        0.0,
        360.0,
    )
    .desc(
        "Compass solar azimuth in degrees clockwise from North (0=N, 90=E, 180=S, 270=W, 315=NW)",
    ),
    ParamDef::float(
        "altitude",
        "Solar Altitude (deg)",
        DEFAULT_SHADOWS_ALTITUDE_DEG,
        0.0,
        90.0,
    )
    .desc("Solar elevation angle above horizon in degrees [0, 90]"),
    ParamDef::int("radius", "Radius", DEFAULT_HORIZON_RADIUS as i64, 8.0, 64.0)
        .desc("Ray-march search radius in output pixels (8..=64)"),
    P_Z,
    ParamDef::float(
        "penumbra_deg",
        "Solar Penumbra (deg)",
        DEFAULT_PENUMBRA_DEG,
        0.0,
        10.0,
    )
    .desc(
        "Solar angular diameter in degrees for soft penumbra (0 = crisp edge, 0.53 = solar disk)",
    ),
];

const TERRARIUM_PARAMS: &[ParamDef] = &[P_NODATA_HEIGHT];
const TERRAINRGB_PARAMS: &[ParamDef] = &[
    ParamDef::float(
        "interval",
        "Interval",
        DEFAULT_TERRAINRGB_INTERVAL,
        0.0,
        1.0,
    ),
    ParamDef::float(
        "baseval",
        "Baseval",
        DEFAULT_TERRAINRGB_BASEVAL,
        -99_999.0,
        99_999.0,
    ),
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
    ParamDef::int(
        "thickness",
        "Thickness",
        DEFAULT_CONTOUR_THICKNESS as i64,
        0.0,
        10.0,
    ),
    ParamDef::int(
        "minz",
        "Minz",
        DEFAULT_CONTOUR_MINZ as i64,
        -99_999.0,
        99_999.0,
    ),
    ParamDef::int(
        "maxz",
        "Maxz",
        DEFAULT_CONTOUR_MAXZ as i64,
        -99_999.0,
        99_999.0,
    ),
];

const LUPTON_PARAMS: &[ParamDef] = &[
    ParamDef::float("q", "Q", DEFAULT_LUPTON_Q, 0.01, 1_000.0)
        .desc("Non-linearity softening parameter"),
    ParamDef::float("stretch", "Stretch", DEFAULT_LUPTON_STRETCH, 1e-4, 1e6)
        .desc("Linear normalization scale"),
    ParamDef::new(
        "minimum",
        "Minimum",
        ParamKind::FloatOrFloat3,
        ParamDefault::Float(0.0),
        -1e6,
        1e6,
    )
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
    ParamDef::new(
        "weights",
        "Weights",
        ParamKind::FloatList,
        ParamDefault::Null,
        -10.0,
        10.0,
    )
    .desc("Optional per-MS-band pseudo-pan weights [w_r, w_g, w_b[, w_nir]]"),
    ParamDef::opt_float("ratio", "Ratio", 1.0, 32.0).desc(
        "Optional MS-to-PAN GSD ratio for HPM low-pass filtering (auto-inferred when omitted)",
    ),
    ParamDef::opt_float("sigma", "Sigma", 0.25, 16.0)
        .desc("Optional Gaussian low-pass sigma in PAN pixels for HPM"),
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
    AlgorithmDef::new(Id::Divergence, "divergence", "Divergence", "Horizontal divergence (s^-1) of a 2-band (U, V) vector field, with spherical metric terms (uv_frame=auto|earth|grid).", Kind::VectorField, Out::Fixed(St::Float32))
        .bands(Some(2), Some(1)),
    AlgorithmDef::new(Id::Vorticity, "vorticity", "Vorticity", "Relative vorticity (s^-1) of a 2-band (U, V) vector field, with spherical metric terms (uv_frame=auto|earth|grid).", Kind::VectorField, Out::Fixed(St::Float32))
        .bands(Some(2), Some(1)),
    AlgorithmDef::new(Id::ShearStrain, "shear_strain", "Shear Strain", "Total deformation sqrt(stretching^2 + shearing^2) (s^-1) of a 2-band (U, V) vector field.", Kind::VectorField, Out::Fixed(St::Float32))
        .bands(Some(2), Some(1)).min(0.0),
    AlgorithmDef::new(Id::WindPng, "wind_png", "Wind PNG", "Pack earth-relative (U, V) into PNG red/green over rescale= ranges (default -50,50), blue 0, alpha 0 where missing.", Kind::VectorField, Out::Fixed(St::Uint8))
        .bands(Some(2), Some(3)).range(0.0, 255.0),
    AlgorithmDef::new(Id::WindBarbs, "wind_barbs", "Wind Barbs", "WMO wind barbs (pennant 50 kt, feather 10 kt, half feather 5 kt, circle below 2.5 kt; flipped in the Southern Hemisphere) of a 2-band (U, V) field on a seamless global pixel lattice, as anti-aliased RGBA.", Kind::VectorField, Out::Fixed(St::Uint8))
        .pydantic("WindBarbs").bands(Some(2), Some(4)).range(0.0, 255.0).params(WIND_BARBS_PARAMS),
    AlgorithmDef::new(Id::Quiver, "quiver", "Quiver", "Arrows downstream, scaled by speed, of a 2-band (U, V) field on a seamless global pixel lattice, as anti-aliased RGBA.", Kind::VectorField, Out::Fixed(St::Uint8))
        .pydantic("Quiver").bands(Some(2), Some(4)).range(0.0, 255.0).params(QUIVER_PARAMS),
];

/// Canonical list of advertised algorithm names, derived from [`ALGORITHMS`].
pub const SUPPORTED_ALGORITHMS: &[&str] = &[
    ALGORITHMS[0].name,
    ALGORITHMS[1].name,
    ALGORITHMS[2].name,
    ALGORITHMS[3].name,
    ALGORITHMS[4].name,
    ALGORITHMS[5].name,
    ALGORITHMS[6].name,
    ALGORITHMS[7].name,
    ALGORITHMS[8].name,
    ALGORITHMS[9].name,
    ALGORITHMS[10].name,
    ALGORITHMS[11].name,
    ALGORITHMS[12].name,
    ALGORITHMS[13].name,
    ALGORITHMS[14].name,
    ALGORITHMS[15].name,
    ALGORITHMS[16].name,
    ALGORITHMS[17].name,
    ALGORITHMS[18].name,
    ALGORITHMS[19].name,
    ALGORITHMS[20].name,
    ALGORITHMS[21].name,
    ALGORITHMS[22].name,
    ALGORITHMS[23].name,
    ALGORITHMS[24].name,
    ALGORITHMS[25].name,
    ALGORITHMS[26].name,
    ALGORITHMS[27].name,
    ALGORITHMS[28].name,
    ALGORITHMS[29].name,
    ALGORITHMS[30].name,
    ALGORITHMS[31].name,
    ALGORITHMS[32].name,
    ALGORITHMS[33].name,
    ALGORITHMS[34].name,
    ALGORITHMS[35].name,
    ALGORITHMS[36].name,
    ALGORITHMS[37].name,
    ALGORITHMS[38].name,
    ALGORITHMS[39].name,
    ALGORITHMS[40].name,
];

#[cfg(test)]
mod tests;
