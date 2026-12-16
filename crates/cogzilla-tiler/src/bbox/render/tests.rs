use std::sync::Arc;

#[cfg(feature = "expr-vm")]
use crate::ExprProgram;
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{
    ColormapName, DemAlgorithm, LuptonParams, OutputFormat, PansharpenParams, ResampleMode,
    SpeckleAlgorithm, SpectralExpr,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::{ComplexMode, SampleType};
use cogzilla_tiff::geotiff::{
    GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
};

use super::*;
use crate::ortho::OrthoOptions;
use crate::plan::{ContourExtractSpec, RenderPath, VectorExtractMode};

fn make_f32_cog_bytes(w: u32, h: u32, bbox: [f64; 4], epsg: u16, values: &[f32]) -> Vec<u8> {
    assert_eq!(values.len(), (w * h) as usize);
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        SampleType::Float32,
        None,
        None,
        |v| v,
        GeoTiffGridSpec {
            width: w,
            height: h,
            bbox,
            epsg,
            return_mask: false,
            options: GeoTiffWriteOptions::default(),
        },
    )
    .to_vec()
}

fn identity_resolved(w: usize, h: usize, crs: CrsModel) -> BboxResolvedRender {
    BboxResolvedRender {
        w,
        h,
        crs,
        ifd_idx: 0,
        dlx: 1.0,
        dly: 1.0,
        geom: BboxGridGeom {
            direct_grid: false,
            coord_map: BboxCoordMap::Separable {
                u_cols: (0..w).map(|x| x as f32).collect(),
                v_rows: (0..h).map(|y| y as f32).collect(),
            },
            footprint_sx: 1.0,
            footprint_sy: 1.0,
            oblique: None,
            widen_kernel: false,
            tx0: 0,
            tx1: 0,
            ty0: 0,
            ty1: 0,
            grid_w: 1,
            grid_h: 1,
            hole_cols: None,
            halo_ring: None,
        },
    }
}

fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[cfg(feature = "expr-vm")]
#[test]
fn validate_and_collect_planar_bands_covers_all_styles_dedup_and_bounds() {
    // Non-planar returns empty vec when valid.
    let single = RenderStyle::SingleBand {
        band_1based: 2,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    assert!(
        validate_and_collect_planar_bands(&single, 3, false)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        validate_and_collect_planar_bands(&single, 3, true).unwrap(),
        vec![1]
    );

    // Out-of-range: 0 and > max_bands
    let band0 = RenderStyle::SingleBand {
        band_1based: 0,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    assert!(matches!(
        validate_and_collect_planar_bands(&band0, 3, true),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        validate_and_collect_planar_bands(&single, 1, true),
        Err(TilerError::BadRequest(_))
    ));

    // Rgb deduplicates repeated bands preserving order
    let rgb = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [3, 1, 3],
        rescale_min: [0.0; 3],
        rescale_max: [1.0; 3],
    };
    assert_eq!(
        validate_and_collect_planar_bands(&rgb, 4, true).unwrap(),
        vec![2, 0]
    );

    // LuptonRgb, SarRgb, Complex, ComplexCoherence
    let lupton = RenderStyle::LuptonRgb {
        bands_1based: [1, 2, 3],
        params: LuptonParams::default(),
    };
    assert_eq!(
        validate_and_collect_planar_bands(&lupton, 3, true).unwrap(),
        vec![0, 1, 2]
    );

    let sar = RenderStyle::SarRgb {
        bands_1based: [2, 1],
        rescale_min: [0.0; 3],
        rescale_max: [1.0; 3],
    };
    assert_eq!(
        validate_and_collect_planar_bands(&sar, 2, true).unwrap(),
        vec![1, 0]
    );

    let complex = RenderStyle::Complex {
        band_1based: 1,
        mode: ComplexMode::Amplitude,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    assert_eq!(
        validate_and_collect_planar_bands(&complex, 2, true).unwrap(),
        vec![0]
    );

    let coh = RenderStyle::ComplexCoherence {
        bands_1based: [1, 2],
        window: 3,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    assert_eq!(
        validate_and_collect_planar_bands(&coh, 2, true).unwrap(),
        vec![0, 1]
    );

    // Spectral checks only required_bands (NDVI needs 2, trailing 0s ignored)
    let spec = RenderStyle::Spectral {
        expr: SpectralExpr::NormalizedDiff,
        bands_1based: [4, 2, 0, 0],
        rescale: (-1.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    assert_eq!(
        validate_and_collect_planar_bands(&spec, 4, true).unwrap(),
        vec![3, 1]
    );

    // Pansharpen checks only ..band_count (trailing 0 ignored)
    let pan = RenderStyle::Pansharpen {
        bands_1based: [1, 2, 3, 4, 0],
        band_count: 4,
        params: PansharpenParams::default(),
        ms_resample: ResampleMode::Nearest,
        rescale_min: [0.0; 3],
        rescale_max: [1.0; 3],
    };
    assert_eq!(
        validate_and_collect_planar_bands(&pan, 4, true).unwrap(),
        vec![0, 1, 2, 3]
    );

    // Dem & Terrain with and without math
    let dem_nomath = RenderStyle::Dem {
        band_1based: 2,
        algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
        rescale: (0.0, 90.0),
        colormap: ColormapName::Grayscale,
        math: None,
    };
    assert_eq!(
        validate_and_collect_planar_bands(&dem_nomath, 3, true).unwrap(),
        vec![1]
    );

    let dem_math = RenderStyle::Dem {
        band_1based: 99, // ignored when math is Some
        algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
        rescale: (0.0, 90.0),
        colormap: ColormapName::Grayscale,
        math: Some(ExprProgram::compile("b1 + b3").unwrap()),
    };
    assert_eq!(
        validate_and_collect_planar_bands(&dem_math, 3, true).unwrap(),
        vec![0, 2]
    );

    let terrain_math = RenderStyle::Terrain {
        band_1based: 99,
        algorithm: DemAlgorithm::Terrarium {
            nodata_height: None,
        },
        math: Some(ExprProgram::compile("b2 * 2").unwrap()),
    };
    assert_eq!(
        validate_and_collect_planar_bands(&terrain_math, 3, true).unwrap(),
        vec![1]
    );

    // ExprVm, ExprRgb, ExprMulti, MultiBand, Speckle
    let evm = RenderStyle::ExprVm {
        prog: ExprProgram::compile("b3 - b1").unwrap(),
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    assert_eq!(
        validate_and_collect_planar_bands(&evm, 3, true).unwrap(),
        vec![0, 2]
    );

    let ergb = RenderStyle::ExprRgb {
        progs: [
            ExprProgram::compile("b1").unwrap(),
            ExprProgram::compile("b2 + b1").unwrap(),
            ExprProgram::compile("b3").unwrap(),
        ],
        rescale_min: [0.0; 3],
        rescale_max: [1.0; 3],
    };
    assert_eq!(
        validate_and_collect_planar_bands(&ergb, 3, true).unwrap(),
        vec![0, 1, 2]
    );

    let emulti = RenderStyle::ExprMulti {
        progs: vec![
            ExprProgram::compile("b2").unwrap(),
            ExprProgram::compile("b4").unwrap(),
        ],
    };
    assert_eq!(
        validate_and_collect_planar_bands(&emulti, 4, true).unwrap(),
        vec![1, 3]
    );

    let multi = RenderStyle::MultiBand {
        bands_1based: vec![3, 1, 3],
    };
    assert_eq!(
        validate_and_collect_planar_bands(&multi, 3, true).unwrap(),
        vec![2, 0]
    );

    let speckle = RenderStyle::Speckle {
        bands_1based: vec![2, 1],
        algorithm: SpeckleAlgorithm::Lee {
            window: 3,
            looks: 1.0,
            to_db: false,
        },
        post: None,
        rescale_min: [0.0; 3],
        rescale_max: [1.0; 3],
        colormap: ColormapName::Grayscale,
    };
    assert_eq!(
        validate_and_collect_planar_bands(&speckle, 2, true).unwrap(),
        vec![1, 0]
    );

    // Vector with and without math
    let spec = ContourExtractSpec {
        increment: 10.0,
        minz: None,
        maxz: None,
        max_levels: 64,
    };
    let vec_nomath = RenderStyle::Vector {
        band_1based: 2,
        math: None,
        mode: VectorExtractMode::Contours,
        spec,
        mvt_extent: 4096,
        mvt_buffer: 64,
        corner_lattice: false,
    };
    assert_eq!(
        validate_and_collect_planar_bands(&vec_nomath, 3, true).unwrap(),
        vec![1]
    );

    let vec_math = RenderStyle::Vector {
        band_1based: 99,
        math: Some(ExprProgram::compile("b1 + b2").unwrap()),
        mode: VectorExtractMode::Contours,
        spec,
        mvt_extent: 4096,
        mvt_buffer: 64,
        corner_lattice: false,
    };
    assert_eq!(
        validate_and_collect_planar_bands(&vec_math, 3, true).unwrap(),
        vec![0, 1]
    );
}

#[tokio::test]
async fn render_bbox_with_geom_single_band_raw_npy_rgba_and_band_validation() {
    let store = MemoryByteStore::new();
    let vals: Vec<f32> = (0..16).map(|i| i as f32 * 10.0).collect();
    let uri = "mem://bbox_render_single_4326.tif";
    store.insert(
        uri,
        make_f32_cog_bytes(4, 4, [0.0, 0.0, 4.0, 4.0], 4326, &vals),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog(uri).await.unwrap();
    let cogs = vec![Arc::clone(&cog)];
    let ortho = OrthoOptions::default();

    let style = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 150.0),
        colormap: ColormapName::Grayscale,
    };

    // 1. RawF32
    let req_f32 = BboxRenderRequest {
        bbox: [0.0, 0.0, 4.0, 4.0],
        dst_crs: &CrsModel::WGS84,
        native_preview: false,
        width: 4,
        height: 4,
        poly_mask: None,
        style: &style,
        resample: ResampleMode::Nearest,
        format: OutputFormat::RawF32,
        nodata_override: None,
        custom_lut: None,
        color_formula: None,
        return_mask: false,
        unscale: false,
        ortho: &ortho,
    };
    let out = render_bbox_with_geom(
        &ctx,
        &Default::default(),
        &cogs,
        &req_f32,
        identity_resolved(4, 4, CrsModel::WGS84),
        BboxOutputTarget::Encoded,
        None,
    )
    .await
    .unwrap();
    let BboxRenderOutput::Bytes(bytes, receipt) = out else {
        panic!("expected Bytes output");
    };
    assert!(matches!(
        receipt.to_render_path(),
        RenderPath::FusedCpu | RenderPath::Gpu
    ));
    assert_eq!(bytes_to_f32s(&bytes), vals);

    // 2. Npy (without and with return_mask)
    let req_npy_no_mask = BboxRenderRequest {
        format: OutputFormat::Npy,
        return_mask: false,
        ..req_f32
    };
    let BboxRenderOutput::Bytes(npy0, _) = render_bbox_with_geom(
        &ctx,
        &Default::default(),
        &cogs,
        &req_npy_no_mask,
        identity_resolved(4, 4, CrsModel::WGS84),
        BboxOutputTarget::Encoded,
        None,
    )
    .await
    .unwrap() else {
        panic!("expected Bytes");
    };
    assert!(npy0.starts_with(b"\x93NUMPY"));

    let req_npy_mask = BboxRenderRequest {
        format: OutputFormat::Npy,
        return_mask: true,
        ..req_f32
    };
    let BboxRenderOutput::Bytes(npy1, _) = render_bbox_with_geom(
        &ctx,
        &Default::default(),
        &cogs,
        &req_npy_mask,
        identity_resolved(4, 4, CrsModel::WGS84),
        BboxOutputTarget::Encoded,
        None,
    )
    .await
    .unwrap() else {
        panic!("expected Bytes");
    };
    assert!(npy1.starts_with(b"\x93NUMPY"));
    assert!(npy1.len() > npy0.len());

    // 3. RawRgba
    let req_rgba = BboxRenderRequest {
        format: OutputFormat::RawRgba,
        return_mask: true,
        ..req_f32
    };
    let BboxRenderOutput::Bytes(rgba, receipt_rgba) = render_bbox_with_geom(
        &ctx,
        &Default::default(),
        &cogs,
        &req_rgba,
        identity_resolved(4, 4, CrsModel::WGS84),
        BboxOutputTarget::Encoded,
        None,
    )
    .await
    .unwrap() else {
        panic!("expected Bytes");
    };
    assert!(matches!(
        receipt_rgba.to_render_path(),
        RenderPath::FusedCpu | RenderPath::Gpu
    ));
    assert_eq!(rgba.len(), 16 * 4);
    assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
    assert_eq!(&rgba[15 * 4..16 * 4], &[255, 255, 255, 255]);

    // 4. Out-of-range band returns BadRequest
    let bad_style = RenderStyle::SingleBand {
        band_1based: 2,
        rescale: (0.0, 150.0),
        colormap: ColormapName::Grayscale,
    };
    let bad_req = BboxRenderRequest {
        style: &bad_style,
        ..req_f32
    };
    let err = render_bbox_with_geom(
        &ctx,
        &Default::default(),
        &cogs,
        &bad_req,
        identity_resolved(4, 4, CrsModel::WGS84),
        BboxOutputTarget::Encoded,
        None,
    )
    .await;
    assert!(matches!(err, Err(TilerError::BadRequest(_))));
}

#[cfg(feature = "expr-vm")]
#[tokio::test]
async fn render_bbox_with_geom_zero_band_expr_skips_tile_fetch() {
    let store = MemoryByteStore::new();
    let uri = "mem://bbox_render_zero_band.tif";
    store.insert(
        uri,
        make_f32_cog_bytes(4, 4, [0.0, 0.0, 4.0, 4.0], 4326, &[1.0; 16]),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog(uri).await.unwrap();
    let ortho = OrthoOptions::default();

    let const_style = RenderStyle::ExprVm {
        prog: ExprProgram::compile("42").unwrap(),
        rescale: (0.0, 100.0),
        colormap: ColormapName::Grayscale,
    };
    let req = BboxRenderRequest {
        bbox: [0.0, 0.0, 4.0, 4.0],
        dst_crs: &CrsModel::WGS84,
        native_preview: false,
        width: 4,
        height: 4,
        poly_mask: None,
        style: &const_style,
        resample: ResampleMode::Nearest,
        format: OutputFormat::RawF32,
        nodata_override: None,
        custom_lut: None,
        color_formula: None,
        return_mask: false,
        unscale: false,
        ortho: &ortho,
    };
    let BboxRenderOutput::Bytes(bytes, _) = render_bbox_with_geom(
        &ctx,
        &Default::default(),
        &[cog],
        &req,
        identity_resolved(4, 4, CrsModel::WGS84),
        BboxOutputTarget::Encoded,
        None,
    )
    .await
    .unwrap() else {
        panic!("expected Bytes");
    };
    assert_eq!(bytes_to_f32s(&bytes), vec![42.0; 16]);
}

#[tokio::test]
async fn render_bbox_with_geom_multi_cog_rgb_raw_and_rgba() {
    let store = MemoryByteStore::new();
    let uri_r = "mem://bbox_render_multi_r.tif";
    let uri_g = "mem://bbox_render_multi_g.tif";
    let uri_b = "mem://bbox_render_multi_b.tif";
    store.insert(
        uri_r,
        make_f32_cog_bytes(4, 4, [0.0, 0.0, 4.0, 4.0], 4326, &[255.0; 16]),
    );
    store.insert(
        uri_g,
        make_f32_cog_bytes(4, 4, [0.0, 0.0, 4.0, 4.0], 4326, &[128.0; 16]),
    );
    store.insert(
        uri_b,
        make_f32_cog_bytes(4, 4, [0.0, 0.0, 4.0, 4.0], 4326, &[64.0; 16]),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cogs = vec![
        ctx.open_cog(uri_r).await.unwrap(),
        ctx.open_cog(uri_g).await.unwrap(),
        ctx.open_cog(uri_b).await.unwrap(),
    ];
    let ortho = OrthoOptions::default();

    let rgb = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };
    let req_f32 = BboxRenderRequest {
        bbox: [0.0, 0.0, 4.0, 4.0],
        dst_crs: &CrsModel::WGS84,
        native_preview: false,
        width: 4,
        height: 4,
        poly_mask: None,
        style: &rgb,
        resample: ResampleMode::Nearest,
        format: OutputFormat::RawF32,
        nodata_override: None,
        custom_lut: None,
        color_formula: None,
        return_mask: false,
        unscale: false,
        ortho: &ortho,
    };
    let BboxRenderOutput::Bytes(raw, _) = render_bbox_with_geom(
        &ctx,
        &Default::default(),
        &cogs,
        &req_f32,
        identity_resolved(4, 4, CrsModel::WGS84),
        BboxOutputTarget::Encoded,
        None,
    )
    .await
    .unwrap() else {
        panic!("expected Bytes");
    };
    let f32s = bytes_to_f32s(&raw);
    assert_eq!(f32s.len(), 48);
    assert_eq!(f32s[0], 255.0);
    assert_eq!(f32s[16], 128.0);
    assert_eq!(f32s[32], 64.0);

    let req_rgba = BboxRenderRequest {
        format: OutputFormat::RawRgba,
        return_mask: true,
        ..req_f32
    };
    let BboxRenderOutput::Bytes(rgba, _) = render_bbox_with_geom(
        &ctx,
        &Default::default(),
        &cogs,
        &req_rgba,
        identity_resolved(4, 4, CrsModel::WGS84),
        BboxOutputTarget::Encoded,
        None,
    )
    .await
    .unwrap() else {
        panic!("expected Bytes");
    };
    assert_eq!(&rgba[0..4], &[255, 128, 64, 255]);
}

#[tokio::test]
async fn render_bbox_with_geom_native_preview_and_3857_ground_meters_scale() {
    let store = MemoryByteStore::new();
    let ramp: Vec<f32> = (0..16).map(|i| 100.0 + i as f32 * 5.0).collect();
    let uri_4326 = "mem://bbox_render_dem_4326.tif";
    let uri_3857 = "mem://bbox_render_dem_3857.tif";
    store.insert(
        uri_4326,
        make_f32_cog_bytes(4, 4, [0.0, 0.0, 4.0, 4.0], 4326, &ramp),
    );
    store.insert(
        uri_3857,
        make_f32_cog_bytes(4, 4, [0.0, 0.0, 4000.0, 4000.0], 3857, &ramp),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog_4326 = ctx.open_cog(uri_4326).await.unwrap();
    let cog_3857 = ctx.open_cog(uri_3857).await.unwrap();
    let ortho = OrthoOptions::default();

    let dem = RenderStyle::Dem {
        band_1based: 1,
        algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
        rescale: (0.0, 90.0),
        colormap: ColormapName::Grayscale,
        math: None,
    };

    // Native preview on EPSG:4326
    let req_np_4326 = BboxRenderRequest {
        bbox: [0.0, 0.0, 4.0, 4.0],
        dst_crs: &CrsModel::WGS84,
        native_preview: true,
        width: 4,
        height: 4,
        poly_mask: None,
        style: &dem,
        resample: ResampleMode::Nearest,
        format: OutputFormat::RawF32,
        nodata_override: None,
        custom_lut: None,
        color_formula: None,
        return_mask: false,
        unscale: false,
        ortho: &ortho,
    };
    let BboxRenderOutput::Bytes(b1, _) = render_bbox_with_geom(
        &ctx,
        &Default::default(),
        &[cog_4326],
        &req_np_4326,
        identity_resolved(4, 4, CrsModel::WGS84),
        BboxOutputTarget::Encoded,
        None,
    )
    .await
    .unwrap() else {
        panic!("expected Bytes");
    };
    assert_eq!(bytes_to_f32s(&b1).len(), 16);

    // Native preview on EPSG:3857
    let req_np_3857 = BboxRenderRequest {
        bbox: [0.0, 0.0, 4000.0, 4000.0],
        dst_crs: &CrsModel::WEB_MERCATOR,
        native_preview: true,
        ..req_np_4326
    };
    let BboxRenderOutput::Bytes(b2, _) = render_bbox_with_geom(
        &ctx,
        &Default::default(),
        &[Arc::clone(&cog_3857)],
        &req_np_3857,
        identity_resolved(4, 4, CrsModel::WEB_MERCATOR),
        BboxOutputTarget::Encoded,
        None,
    )
    .await
    .unwrap() else {
        panic!("expected Bytes");
    };
    assert_eq!(bytes_to_f32s(&b2).len(), 16);

    // Non-native preview on EPSG:3857 (exercises mercator_cos_lat branch)
    let req_3857 = BboxRenderRequest {
        native_preview: false,
        ..req_np_3857
    };
    let BboxRenderOutput::Bytes(b3, _) = render_bbox_with_geom(
        &ctx,
        &Default::default(),
        &[cog_3857],
        &req_3857,
        identity_resolved(4, 4, CrsModel::WEB_MERCATOR),
        BboxOutputTarget::Encoded,
        None,
    )
    .await
    .unwrap() else {
        panic!("expected Bytes");
    };
    assert_eq!(bytes_to_f32s(&b3).len(), 16);
}

#[tokio::test]
async fn geographic_dem_slope_and_hillshade_scale_degrees_to_meters_while_3857_stays_projected_1823()
 {
    let store = MemoryByteStore::new();
    let src_w = 64usize;
    let src_h = 64usize;
    let src_bbox = [9.6, 59.6, 10.4, 60.4];
    let dx_deg = (src_bbox[2] - src_bbox[0]) / src_w as f64;
    let dy_deg = (src_bbox[3] - src_bbox[1]) / src_h as f64;
    let cos60 = 60.0_f64.to_radians().cos();

    // East-facing 26.565° plane at 60°N: z = 0.5 * (lon - 10.0) * 111320 * cos(60°)
    let mut east_plane = vec![0.0f32; src_w * src_h];
    // North-facing 26.565° plane at 60°N: z = 0.5 * (lat - 60.0) * 111320
    let mut north_plane = vec![0.0f32; src_w * src_h];
    for row in 0..src_h {
        let lat = src_bbox[3] - (row as f64 + 0.5) * dy_deg;
        for col in 0..src_w {
            let lon = src_bbox[0] + (col as f64 + 0.5) * dx_deg;
            east_plane[row * src_w + col] = (0.5 * (lon - 10.0) * 111_320.0 * cos60) as f32;
            north_plane[row * src_w + col] = (0.5 * (lat - 60.0) * 111_320.0) as f32;
        }
    }
    let uri_east = "mem://dem_east_60n_1823.tif";
    let uri_north = "mem://dem_north_60n_1823.tif";
    store.insert(
        uri_east,
        make_f32_cog_bytes(src_w as u32, src_h as u32, src_bbox, 4326, &east_plane),
    );
    store.insert(
        uri_north,
        make_f32_cog_bytes(src_w as u32, src_h as u32, src_bbox, 4326, &north_plane),
    );

    // Projected EPSG:3857 plane at 60°N (y ≈ 8_399_738 m): z = 0.5 * (x - x0)
    // Web Mercator gdaldem parity: Slope uses raw projection meters -> atan(0.5) = 26.565°
    let bbox_3857 = [1_110_000.0, 8_396_000.0, 1_116_400.0, 8_402_400.0];
    let dx_3857 = (bbox_3857[2] - bbox_3857[0]) / src_w as f64;
    let mut plane_3857 = vec![0.0f32; src_w * src_h];
    for row in 0..src_h {
        for col in 0..src_w {
            let x = bbox_3857[0] + (col as f64 + 0.5) * dx_3857;
            plane_3857[row * src_w + col] = (0.5 * (x - bbox_3857[0])) as f32;
        }
    }
    let uri_3857 = "mem://dem_3857_60n_1823.tif";
    store.insert(
        uri_3857,
        make_f32_cog_bytes(src_w as u32, src_h as u32, bbox_3857, 3857, &plane_3857),
    );

    let ctx = TilerContext::new(store, 16 * 1024 * 1024);
    let cog_east = ctx.open_cog(uri_east).await.unwrap();
    let cog_north = ctx.open_cog(uri_north).await.unwrap();
    let cog_3857 = ctx.open_cog(uri_3857).await.unwrap();
    let ortho = OrthoOptions::default();

    let slope_style = RenderStyle::Dem {
        band_1based: 1,
        algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
        rescale: (0.0, 90.0),
        colormap: ColormapName::Grayscale,
        math: None,
    };
    let req_bbox = [9.7, 59.7, 10.3, 60.3];
    let out_w = 32u32;
    let out_h = 32u32;
    let expected_slope = 0.5_f32.atan().to_degrees(); // 26.565°

    // 1. East-facing geographic plane at 60°N -> ~26.565° (not 89.99°)
    let req_east = BboxRenderRequest {
        bbox: req_bbox,
        dst_crs: &CrsModel::WGS84,
        native_preview: false,
        width: out_w,
        height: out_h,
        poly_mask: None,
        style: &slope_style,
        resample: ResampleMode::Bilinear,
        format: OutputFormat::RawF32,
        nodata_override: None,
        custom_lut: None,
        color_formula: None,
        return_mask: false,
        unscale: false,
        ortho: &ortho,
    };
    let bytes_east = crate::bbox::core::render_same_grid_bbox_with_ortho(
        &ctx,
        &[Arc::clone(&cog_east)],
        &req_east,
    )
    .await
    .unwrap();
    let vals_east = bytes_to_f32s(&bytes_east);
    let mid_east = vals_east[(out_h as usize / 2) * out_w as usize + (out_w as usize / 2)];
    assert!(
        (mid_east - expected_slope).abs() < 0.25,
        "east-facing EPSG:4326 slope at 60N: expected ~{expected_slope:.3}°, got {mid_east:.4}°"
    );

    // 2. Native preview on geographic COG at 60°N -> also ~26.565°
    let req_native = BboxRenderRequest {
        bbox: src_bbox,
        native_preview: true,
        ..req_east
    };
    let bytes_native = crate::bbox::core::render_same_grid_bbox_with_ortho(
        &ctx,
        &[Arc::clone(&cog_east)],
        &req_native,
    )
    .await
    .unwrap();
    let vals_native = bytes_to_f32s(&bytes_native);
    let mid_native = vals_native[(out_h as usize / 2) * out_w as usize + (out_w as usize / 2)];
    assert!(
        (mid_native - expected_slope).abs() < 0.25,
        "native_preview EPSG:4326 slope at 60N: expected ~{expected_slope:.3}°, got {mid_native:.4}°"
    );

    // 3. North-facing geographic plane at 60°N -> ~26.565° (proves separate X cos(lat) and Y scaling)
    let bytes_north =
        crate::bbox::core::render_same_grid_bbox_with_ortho(&ctx, &[cog_north], &req_east)
            .await
            .unwrap();
    let vals_north = bytes_to_f32s(&bytes_north);
    let mid_north = vals_north[(out_h as usize / 2) * out_w as usize + (out_w as usize / 2)];
    assert!(
        (mid_north - expected_slope).abs() < 0.25,
        "north-facing EPSG:4326 slope at 60N: expected ~{expected_slope:.3}°, got {mid_north:.4}°"
    );

    // 4. Hillshade on geographic EPSG:4326 at 60°N -> intermediate non-saturated value
    // (Hillshade uses per-pixel elevation difference to match TiTiler's pixel-space gradient)
    let hs_alg = DemAlgorithm::Hillshade {
        azimuth_deg: 315.0,
        altitude_deg: 45.0,
        z_factor: 1.0,
    };
    let hs_style = RenderStyle::Dem {
        band_1based: 1,
        algorithm: hs_alg,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Grayscale,
        math: None,
    };
    let req_hs = BboxRenderRequest {
        style: &hs_style,
        ..req_east
    };
    let bytes_hs = crate::bbox::core::render_same_grid_bbox_with_ortho(&ctx, &[cog_east], &req_hs)
        .await
        .unwrap();
    let vals_hs = bytes_to_f32s(&bytes_hs);
    let mid_hs = vals_hs[(out_h as usize / 2) * out_w as usize + (out_w as usize / 2)];
    let dz_per_px = (0.5 * ((req_bbox[2] - req_bbox[0]) / out_w as f64) * 111_320.0 * cos60) as f32;
    let expected_hs = cogzilla_kernel::eval_dem_stencil(
        cogzilla_kernel::DemStencil3x3::cross(0.0, -dz_per_px, 0.0, dz_per_px, 0.0),
        1.0,
        1.0,
        hs_alg,
    );
    assert!(
        mid_hs > 20.0 && mid_hs < 240.0 && (mid_hs - expected_hs).abs() < 2.0,
        "EPSG:4326 hillshade at 60N: expected ~{expected_hs:.2}, got {mid_hs:.2}"
    );

    // 5. Web Mercator EPSG:3857 parity: Slope stays in raw projection meters (26.565°, not 45°)
    let req_3857 = BboxRenderRequest {
        bbox: [1_111_000.0, 8_397_000.0, 1_115_400.0, 8_401_400.0],
        dst_crs: &CrsModel::WEB_MERCATOR,
        native_preview: false,
        ..req_east
    };
    let bytes_3857 =
        crate::bbox::core::render_same_grid_bbox_with_ortho(&ctx, &[cog_3857], &req_3857)
            .await
            .unwrap();
    let vals_3857 = bytes_to_f32s(&bytes_3857);
    let mid_3857 = vals_3857[(out_h as usize / 2) * out_w as usize + (out_w as usize / 2)];
    assert!(
        (mid_3857 - expected_slope).abs() < 0.25,
        "EPSG:3857 projection-meter parity slope at 60N: expected ~{expected_slope:.3}°, got {mid_3857:.4}°"
    );
}
