//! Core `DatasetReader` RPITIT trait (zero `Box<dyn Future>` on hot tile loops) with
//! dual `read(&GeoBox, &ReadOpts)` and `render(&GeoBox, &RenderPlan)` execution paths.

use std::future::Future;
use std::sync::Arc;

use cogzilla_io::{MaybeSend, MaybeSync};
use cogzilla_kernel::{ColormapName, ComplexMode, OutputFormat};
use cogzilla_raster::SampleType;
use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, GeoTiffWriteOptions,
    try_write_geotiff_affine_with_options,
};
use cogzilla_tms::GeoBox;
use cogzilla_zonal::{BandHistogram, BandStats, StatCount, StatScalar};

use crate::buffer::{BandBuffer, BandMeta, RasterBuffer, RasterPlanes, RasterStorage};
use crate::encode::{encode_npy_f32_planes, encode_rgba_output, raster_content_type};
use crate::error::TilerError;
use crate::output::product::ValidatedProduct;
use crate::plan::grid::ValidatedGrid;
use crate::plan::{
    BandSelection, DatasetInfo, DatasetStatistics, DatasetStatsOpts, EncodedOutput, PointOpts,
    PointResult, ReadOpts, RenderPath, RenderPlan, RenderStyle,
};

/// Zero-vtable async dataset reader trait implemented by all 7 live readers:
/// [`CogReader`](crate::CogReader), [`MultiCogReader`](crate::MultiCogReader),
/// `ZarrReader` (`zarr`), `StacReader` & `StacMultiEpochReader` (`stac`),
/// and `MosaicReader` & `MosaicDiffReader` (`mosaic`).
///
/// Uses RPITIT + [`MaybeSend`] matching [`cogzilla_io::ByteStore`] so native callers monomorphize
/// statically without heap-allocated futures while single-threaded `wasm32` builds compile cleanly.
pub trait DatasetReader: MaybeSend + MaybeSync {
    /// Return summary spatial & band metadata for this dataset.
    ///
    /// Note: this infallible convenience method may fall back to world bounds and `crs: None` when
    /// georeferencing, CRS, or bounds cannot be resolved. Prefer [`Self::try_info`] when you need
    /// explicit [`TilerError`] outcomes for unsupported CRS or unavailable bounds.
    fn info(&self) -> DatasetInfo;

    /// Fallible version of [`Self::info`] that returns an explicit [`TilerError`] instead of
    /// fabricating fallback bounds or `crs: None` when CRS resolution fails or dataset bounds are
    /// unavailable.
    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        Ok(self.info())
    }

    /// Read a typed `(C, H, W)` [`RasterBuffer`] aligned to `geobox`.
    fn read(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> impl Future<Output = Result<RasterBuffer, TilerError>> + MaybeSend;

    /// Render an encoded raster or vector tile directly from `geobox` and `plan`.
    ///
    /// Every [`DatasetReader`] MUST implement this explicitly to select its fastest applicable
    /// execution path ([`RenderPath::Passthrough`], [`RenderPath::Gpu`], [`RenderPath::FusedCpu`],
    /// or [`render_via_read`] -> [`RenderPath::Generic`] only when no faster path exists).
    fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> impl Future<Output = Result<EncodedOutput, TilerError>> + MaybeSend;

    /// Sample exact dataset values at WGS84 `(lon, lat)`.
    fn point(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> impl Future<Output = Result<PointResult, TilerError>> + MaybeSend;

    /// Compute typed per-band dataset summary statistics (`BTreeMap<String, BandStats>`).
    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl Future<Output = Result<DatasetStatistics, TilerError>> + MaybeSend;

    /// Shared transient working-memory budget backing this reader, if any.
    fn working_mem(&self) -> Option<&Arc<cogzilla_raster::WorkingMemoryBudget>> {
        None
    }
}

impl<R: DatasetReader> DatasetReader for Arc<R> {
    fn info(&self) -> DatasetInfo {
        (**self).info()
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        (**self).try_info()
    }

    fn read(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> impl Future<Output = Result<RasterBuffer, TilerError>> + MaybeSend {
        (**self).read(geobox, opts)
    }

    fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> impl Future<Output = Result<EncodedOutput, TilerError>> + MaybeSend {
        (**self).render(geobox, plan)
    }

    fn point(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> impl Future<Output = Result<PointResult, TilerError>> + MaybeSend {
        (**self).point(lon, lat, opts)
    }

    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl Future<Output = Result<DatasetStatistics, TilerError>> + MaybeSend {
        (**self).statistics(opts)
    }

    fn working_mem(&self) -> Option<&Arc<cogzilla_raster::WorkingMemoryBudget>> {
        (**self).working_mem()
    }
}

/// Translate a [`BandSelection`] into `(RenderStyle, output_band_count, Vec<BandMeta>)`
/// for COG and Multi-COG `DatasetReader::read` implementations.
pub(crate) fn resolve_band_selection(
    selection: &BandSelection,
    available_bands: u16,
    build_band_meta: impl Fn(&[u16]) -> Vec<BandMeta>,
) -> Result<(RenderStyle, usize, Vec<BandMeta>), TilerError> {
    let f32_meta = |name: String| BandMeta {
        name,
        source_sample_type: SampleType::Float32,
        ..BandMeta::default()
    };
    match selection {
        BandSelection::All | BandSelection::Indices(_) => {
            let indices: Vec<u16> = match selection {
                BandSelection::All => (1..=available_bands).collect(),
                BandSelection::Indices(v) if v.is_empty() => {
                    return Err(TilerError::BadRequest(
                        "band selection indices must be non-empty".into(),
                    ));
                }
                BandSelection::Indices(v) => v.clone(),
                _ => unreachable!(),
            };
            let meta = build_band_meta(&indices);
            let n = indices.len();
            let style = if n == 1 {
                RenderStyle::SingleBand {
                    band_1based: indices[0],
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                }
            } else {
                RenderStyle::MultiBand {
                    bands_1based: indices,
                }
            };
            Ok((style, n, meta))
        }
        BandSelection::Expr(prog) => Ok((
            RenderStyle::ExprVm {
                prog: prog.clone(),
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            1,
            vec![f32_meta("expr".into())],
        )),
        BandSelection::ExprMulti(progs) => {
            let n = progs.len();
            let meta = (1..=n).map(|i| f32_meta(format!("expr_{i}"))).collect();
            Ok((
                RenderStyle::ExprMulti {
                    progs: progs.clone(),
                },
                n,
                meta,
            ))
        }
        BandSelection::Complex { band_1based, mode } => Ok((
            RenderStyle::Complex {
                band_1based: *band_1based,
                mode: mode.unwrap_or(ComplexMode::Amplitude),
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            1,
            build_band_meta(&[*band_1based]),
        )),
        BandSelection::ComplexCoherence {
            bands_1based,
            window,
        } => Ok((
            RenderStyle::ComplexCoherence {
                bands_1based: *bands_1based,
                window: *window,
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            1,
            vec![f32_meta("coherence".into())],
        )),
        BandSelection::Speckle {
            bands_1based,
            algorithm,
            post,
        } => {
            let style = RenderStyle::Speckle {
                bands_1based: bands_1based.clone(),
                algorithm: *algorithm,
                post: *post,
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
                colormap: ColormapName::Grayscale,
            };
            let n = style.output_bands();
            let meta = (1..=n).map(|i| f32_meta(format!("speckle_{i}"))).collect();
            Ok((style, n, meta))
        }
        BandSelection::Pansharpen {
            bands_1based,
            band_count,
            params,
            ms_resample,
        } => Ok((
            RenderStyle::Pansharpen {
                bands_1based: *bands_1based,
                band_count: *band_count,
                params: *params,
                ms_resample: *ms_resample,
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
            },
            3,
            build_band_meta(&bands_1based[..3]),
        )),
    }
}

/// Generic fallback helper executing [`DatasetReader::read`] followed by [`encode_raster_buffer`],
/// returning [`EncodedOutput`] with [`RenderPath::Generic`].
///
/// Readers should only delegate here when no passthrough, GPU, or fused CPU render path applies.
pub async fn render_via_read<R: DatasetReader + ?Sized>(
    reader: &R,
    geobox: &GeoBox,
    plan: &RenderPlan,
) -> Result<EncodedOutput, TilerError> {
    let product = ValidatedProduct::classify(&plan.style, &plan.format)?;
    let target_geobox = ValidatedGrid::try_new(geobox)?.padded_geobox(plan.buffer_px)?;
    ValidatedGrid::try_new(&target_geobox)?;
    let bands = match &plan.style {
        RenderStyle::SingleBand { band_1based, .. } => BandSelection::Indices(vec![*band_1based]),
        RenderStyle::Rgb { bands_1based, .. } => BandSelection::Indices(bands_1based.to_vec()),
        RenderStyle::MultiBand { bands_1based } => BandSelection::Indices(bands_1based.clone()),
        RenderStyle::ExprVm { prog, .. } => BandSelection::Expr(prog.clone()),
        RenderStyle::ExprRgb { progs, .. } => BandSelection::ExprMulti(progs.to_vec()),
        RenderStyle::ExprMulti { progs } => BandSelection::ExprMulti(progs.clone()),
        other => {
            return Err(TilerError::NotImplemented(format!(
                "render_via_read does not support style {}",
                other.variant_name()
            )));
        }
    };
    let read_opts = ReadOpts {
        bands,
        resample: plan.resample,
        unscale: plan.unscale,
        nodata_override: plan.nodata_override,
        return_mask: plan.return_mask,
        ortho: plan.ortho.clone(),
    };
    let buf = reader.read(&target_geobox, &read_opts).await?;
    encode_raster_buffer_validated(&buf, plan, product)
}

/// Maximum single-axis dimension supported by the bbox GeoTIFF renderers.
///
/// The underlying bbox renderer clamps output dimensions to `4096`; rejecting larger
/// GeoTIFF requests upfront prevents writing a header with the requested dimensions
/// over a clamped pixel buffer.
pub(crate) const MAX_GEOTIFF_RENDER_DIM: u32 = 4096;

/// Classify `plan` into a [`ValidatedProduct`] and validate + pad `geobox` by `plan.buffer_px`.
pub(crate) fn prepare_render_target(
    geobox: &GeoBox,
    plan: &RenderPlan,
) -> Result<(crate::output::product::ValidatedProduct, GeoBox), TilerError> {
    let product = crate::output::product::ValidatedProduct::classify(&plan.style, &plan.format)?;
    let padded =
        crate::plan::grid::ValidatedGrid::try_new(geobox)?.padded_geobox(plan.buffer_px)?;
    crate::plan::grid::ValidatedGrid::try_new(&padded)?;
    Ok((product, padded))
}

/// Encode raw little-endian CHW `f32` bytes into a GeoTIFF [`EncodedOutput`], preserving
/// affine georeferencing when `use_affine` is `true` (e.g. `CogReader`) or north-up bbox
/// georeferencing when `false` (`MultiCogReader`, `StacReader`).
#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_geotiff_f32_chw_output(
    geobox: &GeoBox,
    bbox: [f64; 4],
    epsg: u16,
    raw: &[u8],
    sample_type: cogzilla_raster::SampleType,
    nodata: Option<f64>,
    return_mask: bool,
    options: GeoTiffWriteOptions,
    use_affine: bool,
    path: RenderPath,
) -> Result<EncodedOutput, TilerError> {
    let grid_spec = cogzilla_tiff::geotiff::GeoTiffGridSpec {
        width: geobox.width,
        height: geobox.height,
        bbox,
        epsg,
        return_mask,
        options,
    };
    let bytes = if use_affine {
        let plane_bytes = (geobox.width as usize)
            .saturating_mul(geobox.height as usize)
            .saturating_mul(4);
        if plane_bytes == 0 || raw.is_empty() || !raw.len().is_multiple_of(plane_bytes) {
            return Err(TilerError::BadRequest(format!(
                "GeoTIFF raster buffer size {} does not match {}x{} f32 planes",
                raw.len(),
                geobox.width,
                geobox.height
            )));
        }
        let aff = geobox.affine;
        cogzilla_tiff::geotiff::try_write_geotiff_typed_f32_chw_affine_with_options(
            raw,
            sample_type,
            None,
            nodata,
            |v| v,
            grid_spec,
            [aff.a, aff.b, aff.c, aff.d, aff.e, aff.f],
        )
        .map_err(|e| TilerError::BadRequest(format!("invalid GeoTIFF write options: {e}")))?
    } else {
        cogzilla_tiff::geotiff::write_geotiff_typed_f32_chw_with_options(
            raw,
            sample_type,
            None,
            nodata,
            |v| v,
            grid_spec,
        )
    };
    Ok(EncodedOutput {
        bytes,
        content_type: crate::encode::GEOTIFF_CONTENT_TYPE,
        path,
    })
}

/// Encode raw little-endian CHW `f64` bytes into a typed GeoTIFF [`EncodedOutput`].
#[cfg(feature = "stac")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_geotiff_f64_chw_output(
    geobox: &GeoBox,
    bbox: [f64; 4],
    epsg: u16,
    raw: &[u8],
    sample_type: cogzilla_raster::SampleType,
    nodata: Option<f64>,
    return_mask: bool,
    options: GeoTiffWriteOptions,
    path: RenderPath,
) -> EncodedOutput {
    let n_px = (geobox.width as usize).saturating_mul(geobox.height as usize);
    let vals: Vec<f64> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let bands = if n_px > 0 && vals.len() >= n_px {
        vals.len() / n_px
    } else {
        1
    };
    let grid_spec = cogzilla_tiff::geotiff::GeoTiffGridSpec {
        width: geobox.width,
        height: geobox.height,
        bbox,
        epsg,
        return_mask,
        options,
    };
    let bytes = cogzilla_tiff::geotiff::write_geotiff_typed_f64_with_nodata_and_options(
        &vals,
        bands,
        sample_type,
        nodata,
        grid_spec,
    );
    EncodedOutput {
        bytes,
        content_type: crate::encode::GEOTIFF_CONTENT_TYPE,
        path,
    }
}

/// Prepare the sampling [`GeoBox`] and [`ReadOpts`] for a `RenderStyle::Vector` request.
#[cfg(any(
    all(not(target_arch = "wasm32"), feature = "mosaic"),
    feature = "stac"
))]
pub(crate) fn prepare_vector_read(
    target_geobox: &GeoBox,
    plan: &RenderPlan,
) -> Result<(GeoBox, ReadOpts), TilerError> {
    let RenderStyle::Vector {
        band_1based,
        ref math,
        mode,
        corner_lattice,
        ..
    } = plan.style
    else {
        unreachable!("prepare_vector_read called with non-Vector RenderStyle");
    };
    let bands = match math {
        Some(prog) => BandSelection::Expr(prog.clone()),
        None => BandSelection::Indices(vec![band_1based]),
    };
    let sample_geobox =
        crate::cog_reader::vector_sample_geobox(target_geobox, mode, corner_lattice)?;
    let read_opts = ReadOpts {
        bands,
        resample: plan.resample,
        unscale: plan.unscale,
        nodata_override: plan.nodata_override,
        return_mask: true,
        ortho: plan.ortho.clone(),
    };
    Ok((sample_geobox, read_opts))
}

/// Encode a single-band [`RasterBuffer`] into MVT / GeoJSON vector output for `plan`.
#[cfg(any(
    all(not(target_arch = "wasm32"), feature = "mosaic"),
    feature = "stac"
))]
pub(crate) fn encode_vector_from_buffer(
    buf: &RasterBuffer,
    target_geobox: &GeoBox,
    clip_bbox: [f64; 4],
    sample_geobox: &GeoBox,
    plan: &RenderPlan,
) -> Result<EncodedOutput, TilerError> {
    let RenderStyle::Vector {
        mode,
        spec,
        mvt_buffer,
        corner_lattice,
        ..
    } = plan.style
    else {
        unreachable!("encode_vector_from_buffer called with non-Vector RenderStyle");
    };
    let plane = buf
        .band_to_f32(0)
        .ok_or_else(|| TilerError::BadRequest("missing vector source band".into()))?;
    let grid_vals: Vec<f64> = plane.into_iter().map(f64::from).collect();
    crate::cog_reader::encode_vector_grid(
        grid_vals,
        &crate::cog_reader::EncodeVectorGridParams {
            target_geobox,
            clip_bbox,
            grid_w: sample_geobox.width,
            grid_h: sample_geobox.height,
            mode,
            spec: &spec,
            mvt_buffer,
            corner_lattice,
            format: &plan.format,
            geojson_crs: None,
        },
    )
}

/// Reject GeoTIFF render requests whose dimensions exceed [`MAX_GEOTIFF_RENDER_DIM`].
#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
pub(crate) fn check_geotiff_render_dims(geobox: &GeoBox) -> Result<(), TilerError> {
    if geobox.width > MAX_GEOTIFF_RENDER_DIM || geobox.height > MAX_GEOTIFF_RENDER_DIM {
        return Err(TilerError::BadRequest(format!(
            "GeoTIFF output dimensions {}x{} exceed maximum {}x{}",
            geobox.width, geobox.height, MAX_GEOTIFF_RENDER_DIM, MAX_GEOTIFF_RENDER_DIM
        )));
    }
    Ok(())
}

/// Resolve the EPSG code to write into GeoTIFF GeoKeys for `geobox`.
///
/// Validates that any explicit [`GeoBox::epsg`] tag is consistent with [`GeoBox::crs`],
/// returning [`TilerError::BadRequest`] on mismatch or when the CRS has no known EPSG code
/// rather than silently tagging a projected CRS as `EPSG:4326`.
pub(crate) fn geobox_geotiff_epsg(geobox: &GeoBox) -> Result<u16, TilerError> {
    let epsg = geobox
        .validated_epsg()
        .map_err(|e| TilerError::BadRequest(format!("cannot encode GeoTIFF: {e}")))?;
    epsg.ok_or_else(|| {
        TilerError::BadRequest(format!(
            "cannot encode GeoTIFF: GeoBox CRS {:?} has no known EPSG code for GeoKeys; \
             construct the GeoBox with an EPSG code (e.g. GeoBox::try_with_epsg or GeoBox::from_bbox_epsg)",
            geobox.crs
        ))
    })
}

fn raster_planes_geotiff_sample(planes: &RasterPlanes) -> Result<GeoTiffSample, TilerError> {
    match planes {
        RasterPlanes::Bool(_) | RasterPlanes::U8(_) => Ok(GeoTiffSample::U8),
        RasterPlanes::I8(_) => Ok(GeoTiffSample::I8),
        RasterPlanes::U16(_) => Ok(GeoTiffSample::U16),
        RasterPlanes::I16(_) => Ok(GeoTiffSample::I16),
        RasterPlanes::U32(_) => Ok(GeoTiffSample::U32),
        RasterPlanes::I32(_) => Ok(GeoTiffSample::I32),
        RasterPlanes::U64(_) => Ok(GeoTiffSample::U64),
        RasterPlanes::I64(_) => Ok(GeoTiffSample::I64),
        RasterPlanes::F32(_) => Ok(GeoTiffSample::F32),
        RasterPlanes::F64(_) => Ok(GeoTiffSample::F64),
        RasterPlanes::F16(_)
        | RasterPlanes::ComplexF32(_)
        | RasterPlanes::ComplexF64(_) => Err(TilerError::BadRequest(format!(
            "cannot encode GeoTIFF: unsupported sample type {:?}",
            planes.sample_type()
        ))),
    }
}

fn write_raster_planes_le(out: &mut bytes::BytesMut, planes: &RasterPlanes, count: usize) {
    if !matches!(
        planes,
        RasterPlanes::F16(_) | RasterPlanes::ComplexF32(_) | RasterPlanes::ComplexF64(_)
    ) {
        planes.write_le_bytes(out, count);
    }
}

fn write_mask_plane_le(out: &mut bytes::BytesMut, alpha: &[u8], sample: GeoTiffSample) {
    match sample {
        GeoTiffSample::U8 => {
            for &a in alpha {
                out.extend_from_slice(&[if a != 0 { 255u8 } else { 0u8 }]);
            }
        }
        GeoTiffSample::I8 => {
            for &a in alpha {
                out.extend_from_slice(&(if a != 0 { 127i8 } else { 0i8 }).to_le_bytes());
            }
        }
        GeoTiffSample::U16 => {
            for &a in alpha {
                out.extend_from_slice(&(if a != 0 { 255u16 } else { 0u16 }).to_le_bytes());
            }
        }
        GeoTiffSample::I16 => {
            for &a in alpha {
                out.extend_from_slice(&(if a != 0 { 255i16 } else { 0i16 }).to_le_bytes());
            }
        }
        GeoTiffSample::U32 => {
            for &a in alpha {
                out.extend_from_slice(&(if a != 0 { 255u32 } else { 0u32 }).to_le_bytes());
            }
        }
        GeoTiffSample::I32 => {
            for &a in alpha {
                out.extend_from_slice(&(if a != 0 { 255i32 } else { 0i32 }).to_le_bytes());
            }
        }
        GeoTiffSample::U64 => {
            for &a in alpha {
                out.extend_from_slice(&(if a != 0 { 255u64 } else { 0u64 }).to_le_bytes());
            }
        }
        GeoTiffSample::I64 => {
            for &a in alpha {
                out.extend_from_slice(&(if a != 0 { 255i64 } else { 0i64 }).to_le_bytes());
            }
        }
        GeoTiffSample::F32 => {
            for &a in alpha {
                out.extend_from_slice(&(if a != 0 { 255.0f32 } else { 0.0f32 }).to_le_bytes());
            }
        }
        GeoTiffSample::F64 => {
            for &a in alpha {
                out.extend_from_slice(&(if a != 0 { 255.0f64 } else { 0.0f64 }).to_le_bytes());
            }
        }
    }
}

fn encode_geotiff_from_buffer(
    buf: &RasterBuffer,
    opts: GeoTiffWriteOptions,
    return_mask: bool,
) -> Result<EncodedOutput, TilerError> {
    let w = buf.width();
    let h = buf.height();
    let n = buf.pixels();
    let bands = buf.bands();
    if w == 0 || h == 0 || bands == 0 {
        return Err(TilerError::BadRequest(format!(
            "cannot encode empty GeoTIFF ({bands}x{h}x{w})"
        )));
    }
    let epsg = geobox_geotiff_epsg(&buf.geobox)?;
    let t = buf.geobox.affine;
    let affine = [t.a, t.b, t.c, t.d, t.e, t.f];
    let nodata_str = buf
        .band_meta
        .first()
        .and_then(|m| m.nodata)
        .map(|nd| if nd.is_nan() { "nan".to_string() } else { nd.to_string() });

    let data_bands = u16::try_from(bands)
        .map_err(|_| TilerError::BadRequest(format!("too many bands for GeoTIFF: {bands}")))?;
    let total_bands = data_bands
        .checked_add(u16::from(return_mask))
        .ok_or_else(|| TilerError::BadRequest(format!("too many bands for GeoTIFF: {bands}")))?;

    let build_spec = |sample: GeoTiffSample| -> (GeoTiffPhotometric, Vec<u16>) {
        let is_rgb = data_bands == 3 && sample == GeoTiffSample::U8;
        let photometric = if is_rgb {
            GeoTiffPhotometric::Rgb
        } else {
            GeoTiffPhotometric::MinIsBlack
        };
        let first_extra = if is_rgb { 3 } else { 1 };
        let extra = (first_extra..total_bands)
            .map(|b| if return_mask && b + 1 == total_bands { 2 } else { 0 })
            .collect();
        (photometric, extra)
    };

    let bytes = match &buf.storage {
        RasterStorage::ContiguousChw { bands: c, data } => {
            let expected = c
                .checked_mul(n)
                .ok_or_else(|| TilerError::BadRequest("raster sample count overflow".into()))?;
            if data.len() < expected {
                return Err(TilerError::BadRequest(format!(
                    "contiguous raster buffer truncated: expected {expected} samples, got {}",
                    data.len()
                )));
            }
            let sample = raster_planes_geotiff_sample(data)?;
            let (photometric, extra) = build_spec(sample);
            let spec = GeoTiffSpec {
                width: w as u32,
                height: h as u32,
                bands: total_bands,
                sample,
                sample_format_tag: true,
                layout: GeoTiffLayout::Planar,
                photometric,
                extra_samples: &extra,
                nodata: nodata_str.as_deref(),
                bbox: buf.geobox.bounds(),
                epsg,
            };
            try_write_geotiff_affine_with_options(&spec, affine, opts, |out| {
                write_raster_planes_le(out, data, expected);
                if return_mask {
                    let alpha = buf.mask.to_alpha_vec(n);
                    write_mask_plane_le(out, &alpha, sample);
                }
            })
            .map_err(|e| TilerError::BadRequest(e.to_string()))?
        }
        RasterStorage::Heterogeneous(band_bufs) => {
            let uniform_sample: Option<GeoTiffSample> = band_bufs
                .iter()
                .map(|b| match b {
                    BandBuffer::Scalar(p) => raster_planes_geotiff_sample(p).ok(),
                    BandBuffer::ComplexF32 { .. } | BandBuffer::ComplexF64 { .. } => None,
                })
                .try_fold(None, |acc, cur| {
                    let s = cur?;
                    match acc {
                        None => Some(Some(s)),
                        Some(prev) if prev == s => Some(Some(prev)),
                        Some(_) => None,
                    }
                })
                .flatten();

            if let Some(sample) = uniform_sample {
                let (photometric, extra) = build_spec(sample);
                let spec = GeoTiffSpec {
                    width: w as u32,
                    height: h as u32,
                    bands: total_bands,
                    sample,
                    sample_format_tag: true,
                    layout: GeoTiffLayout::Planar,
                    photometric,
                    extra_samples: &extra,
                    nodata: nodata_str.as_deref(),
                    bbox: buf.geobox.bounds(),
                    epsg,
                };
                try_write_geotiff_affine_with_options(&spec, affine, opts, |out| {
                    for b in band_bufs {
                        if let BandBuffer::Scalar(p) = b {
                            write_raster_planes_le(out, p, n);
                        }
                    }
                    if return_mask {
                        let alpha = buf.mask.to_alpha_vec(n);
                        write_mask_plane_le(out, &alpha, sample);
                    }
                })
                .map_err(|e| TilerError::BadRequest(e.to_string()))?
            } else {
                let sample = GeoTiffSample::F32;
                let (photometric, extra) = build_spec(sample);
                let mut planes: Vec<Vec<f32>> = Vec::with_capacity(bands);
                for b in 0..bands {
                    let p = buf
                        .band_to_f32(b)
                        .ok_or_else(|| TilerError::BadRequest(format!("missing band plane {b}")))?;
                    planes.push(p);
                }
                let spec = GeoTiffSpec {
                    width: w as u32,
                    height: h as u32,
                    bands: total_bands,
                    sample,
                    sample_format_tag: true,
                    layout: GeoTiffLayout::Planar,
                    photometric,
                    extra_samples: &extra,
                    nodata: nodata_str.as_deref(),
                    bbox: buf.geobox.bounds(),
                    epsg,
                };
                try_write_geotiff_affine_with_options(&spec, affine, opts, |out| {
                    for p in &planes {
                        for &v in p.iter().take(n) {
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    if return_mask {
                        let alpha = buf.mask.to_alpha_vec(n);
                        write_mask_plane_le(out, &alpha, sample);
                    }
                })
                .map_err(|e| TilerError::BadRequest(e.to_string()))?
            }
        }
    };

    Ok(EncodedOutput {
        bytes,
        content_type: "image/tiff; application=geotiff",
        path: RenderPath::Generic,
    })
}

/// Generic fallback encoder turning a [`RasterBuffer`] into [`EncodedOutput`] according to `plan`.
/// Always reports [`RenderPath::Generic`].
pub fn encode_raster_buffer(
    buf: &RasterBuffer,
    plan: &RenderPlan,
) -> Result<EncodedOutput, TilerError> {
    let product = ValidatedProduct::classify(&plan.style, &plan.format)?;
    encode_raster_buffer_validated(buf, plan, product)
}

fn encode_raster_buffer_validated(
    buf: &RasterBuffer,
    plan: &RenderPlan,
    product: ValidatedProduct,
) -> Result<EncodedOutput, TilerError> {
    let (w, h, n, c) = (buf.width(), buf.height(), buf.pixels(), buf.bands().max(1));
    match product {
        ValidatedProduct::VectorGeoJson | ValidatedProduct::VectorMvt => {
            return Err(TilerError::NotImplemented(
                "vector tile rendering requires a specialized DatasetReader::render implementation"
                    .into(),
            ));
        }
        ValidatedProduct::GeoTiff(opts) => {
            return encode_geotiff_from_buffer(buf, opts, plan.return_mask);
        }
        ValidatedProduct::Numeric(fmt @ (OutputFormat::RawF64 | OutputFormat::NpyF64)) => {
            let shape = crate::buffer::ChwShape::new(c, h, w);
            let total_samples = shape.samples().ok_or_else(|| {
                TilerError::BadRequest("CHW raster sample count overflow".into())
            })?;
            let mut vals = Vec::with_capacity(total_samples);
            for b in 0..c {
                let p = buf
                    .band_to_f64(b)
                    .ok_or_else(|| TilerError::BadRequest(format!("missing band plane {b}")))?;
                if p.len() != n {
                    return Err(TilerError::BadRequest(format!(
                        "band plane {b} length mismatch: expected {n} samples, got {}",
                        p.len()
                    )));
                }
                vals.extend_from_slice(&p);
            }
            let bytes = match fmt {
                OutputFormat::NpyF64 => cogzilla_kernel::encode_npy_typed_f64(
                    &vals,
                    c,
                    h,
                    w,
                    cogzilla_raster::SampleType::Float64,
                    None,
                    plan.return_mask,
                ),
                OutputFormat::RawF64 => {
                    let out_bytes = shape.byte_len(8).ok_or_else(|| {
                        TilerError::BadRequest("CHW f64 raster byte length overflow".into())
                    })?;
                    let mut out = Vec::with_capacity(out_bytes);
                    for &v in &vals {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    bytes::Bytes::from(out)
                }
                _ => unreachable!(),
            };
            return Ok(EncodedOutput {
                bytes,
                content_type: raster_content_type(fmt),
                path: RenderPath::Generic,
            });
        }
        ValidatedProduct::Numeric(_)
        | ValidatedProduct::AutoVisual
        | ValidatedProduct::Visual(_) => {}
    }

    let planes: Vec<Vec<f32>> = (0..c)
        .map(|b| {
            buf.band_to_f32(b)
                .ok_or_else(|| TilerError::BadRequest(format!("missing band plane {b}")))
        })
        .collect::<Result<_, _>>()?;
    let plane_refs: Vec<&[f32]> = planes.iter().map(Vec::as_slice).collect();

    if let ValidatedProduct::Numeric(fmt) = product {
        let bytes = match fmt {
            OutputFormat::Npy => encode_npy_f32_planes(&plane_refs, w, h),
            OutputFormat::RawF32 => {
                let mut out = Vec::with_capacity(c * n * 4);
                for p in &plane_refs {
                    for &v in *p {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                bytes::Bytes::from(out)
            }
            _ => unreachable!("ValidatedProduct::Numeric only wraps RawF32/RawF64/Npy/NpyF64"),
        };
        return Ok(EncodedOutput {
            bytes,
            content_type: raster_content_type(fmt),
            path: RenderPath::Generic,
        });
    }

    let alpha = buf.mask.to_alpha_vec(n);
    let mut rgba = vec![0u8; n * 4];
    match &plan.style {
        RenderStyle::Rgb {
            rescale_min,
            rescale_max,
            ..
        }
        | RenderStyle::ExprRgb {
            rescale_min,
            rescale_max,
            ..
        } if plane_refs.len() >= 3 => {
            for i in 0..n {
                for k in 0..3 {
                    let v = plane_refs[k][i];
                    let lo = rescale_min[k];
                    let hi = rescale_max[k];
                    let t = if (hi - lo).abs() > 1e-12 {
                        ((v - lo) / (hi - lo)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    rgba[i * 4 + k] = (t * 255.0).round() as u8;
                }
                rgba[i * 4 + 3] = alpha[i];
            }
        }
        RenderStyle::SingleBand {
            rescale, colormap, ..
        }
        | RenderStyle::ExprVm {
            rescale, colormap, ..
        } => {
            let lut = colormap.lut().rgb;
            let (lo, hi) = *rescale;
            let inv = if (hi - lo).abs() > 1e-12 {
                1.0 / (hi - lo)
            } else {
                0.0
            };
            for i in 0..n {
                let idx =
                    (((plane_refs[0][i] - lo) * inv).clamp(0.0, 1.0) * 255.0).round() as usize;
                let rgb = lut[idx.min(255)];
                rgba[i * 4] = rgb[0];
                rgba[i * 4 + 1] = rgb[1];
                rgba[i * 4 + 2] = rgb[2];
                rgba[i * 4 + 3] = alpha[i];
            }
        }
        other => {
            return Err(TilerError::NotImplemented(format!(
                "encode_raster_buffer does not support style {}",
                other.variant_name()
            )));
        }
    }
    let fmt = match product {
        ValidatedProduct::AutoVisual if plan.return_mask && alpha.iter().any(|&a| a < 255) => {
            OutputFormat::Png
        }
        ValidatedProduct::AutoVisual => OutputFormat::Jpeg { quality: 85 },
        ValidatedProduct::Visual(f) => f,
        _ => unreachable!("visual arm only handles AutoVisual and Visual"),
    };
    Ok(EncodedOutput {
        bytes: encode_rgba_output(w, h, &rgba, fmt, plan.return_mask),
        content_type: raster_content_type(fmt),
        path: RenderPath::Generic,
    })
}

/// Convert a TiTiler-compatible per-band JSON statistics object into a typed [`BandStats`],
/// preserving categorical `categories`, categorical `histogram` payloads, and sorted percentiles.
pub(crate) fn json_to_band_stats(v: &serde_json::Value) -> BandStats {
    let f = |k: &str| v.get(k).and_then(|x| x.as_f64());
    let count_field = |k: &str| {
        v.get(k)
            .and_then(|x| {
                x.as_u64()
                    .map(|n| StatCount::Int(n as usize))
                    .or_else(|| x.as_f64().map(StatCount::Float))
            })
            .unwrap_or(StatCount::Int(0))
    };

    let categories = v
        .get("categories")
        .and_then(|c| c.as_object())
        .cloned();
    let category_areas = v
        .get("category_areas")
        .and_then(|c| c.as_object())
        .cloned();

    let hist = if categories.is_some() {
        BandHistogram::Categorical(
            v.get("histogram")
                .cloned()
                .unwrap_or_else(|| serde_json::json!([[], []])),
        )
    } else {
        v.get("histogram")
            .and_then(|h| h.as_array())
            .and_then(|arr| {
                let counts: Vec<u64> = arr
                    .first()?
                    .as_array()?
                    .iter()
                    .map(|x| x.as_u64().unwrap_or(0))
                    .collect();
                let edges: Vec<f64> = arr
                    .get(1)?
                    .as_array()?
                    .iter()
                    .filter_map(|x| x.as_f64())
                    .collect();
                Some(BandHistogram::NumericInt(counts, edges))
            })
            .unwrap_or_else(|| BandHistogram::NumericInt(Vec::new(), Vec::new()))
    };

    let mut percentiles = Vec::new();
    if let Some(obj) = v.as_object() {
        for (k, val) in obj {
            if let Some(rest) = k.strip_prefix("percentile_")
                && let Ok(p) = rest.parse::<f64>()
            {
                percentiles.push((p, val.as_f64().map(StatScalar::F64)));
            }
        }
    }
    percentiles.sort_by(|a, b| a.0.total_cmp(&b.0));

    BandStats {
        min: f("min").map(StatScalar::F64),
        max: f("max").map(StatScalar::F64),
        mean: f("mean"),
        count: count_field("count"),
        sum: f("sum").unwrap_or(0.0),
        std: f("std"),
        median: f("median").map(StatScalar::F64),
        majority: f("majority").map(StatScalar::F64),
        minority: f("minority").map(StatScalar::F64),
        unique: count_field("unique"),
        valid_percent: f("valid_percent").unwrap_or(0.0),
        masked_pixels: count_field("masked_pixels"),
        valid_pixels: count_field("valid_pixels"),
        percentiles,
        histogram: hist,
        categories,
        category_areas,
        area: v.get("area").map(|a| a.as_f64()),
        length: f("length"),
        description: v
            .get("description")
            .and_then(|d| d.as_str())
            .map(String::from),
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use cogzilla_codec::AlignedF32Slab;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_tiff::geotiff::GeoTiffWriteOptions;
    use cogzilla_kernel::{ColormapName, ResampleMode};
    use cogzilla_proj::CrsModel;

    use cogzilla_raster::SampleType;
    use cogzilla_tiff::geotiff::write_geotiff_typed_f32_chw_with_options;
    use crate::buffer::{BandMeta, RasterMask, RasterPlanes, RasterStorage};
    use crate::cog::TilerContext;
    use crate::cog_reader::CogReader;
    use crate::ortho::OrthoOptions;
    use crate::plan::TilerOutputFormat;

    fn make_sf_wgs84_cog_bytes() -> Vec<u8> {
        let w = 32u32;
        let h = 32u32;
        let mut raw = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let v = (x as f32) * 1.5 + (y as f32) * 2.0 + 10.0;
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            cogzilla_tiff::geotiff::GeoTiffGridSpec {
                width: w,
                height: h,
                bbox: [-123.0, 37.0, -122.0, 38.0],
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec()
    }

    fn geotiff_single_band_plan() -> RenderPlan {
        RenderPlan {
            style: RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 255.0),
                colormap: ColormapName::Grayscale,
            },
            format: TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
            resample: ResampleMode::Nearest,
            unscale: false,
            nodata_override: None,
            return_mask: false,
            buffer_px: 0,
            custom_colormap: None,
            color_formula: None,
            ortho: OrthoOptions::default(),
        }
    }

    #[tokio::test]
    async fn geotiff_utm_crs_tagging_via_cog_reader_and_encode_raster_buffer() {
        let store = MemoryByteStore::new();
        store.insert("mem://sf.tif", make_sf_wgs84_cog_bytes());
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let reader = CogReader::open(ctx, "mem://sf.tif").await.unwrap();

        let utm_geobox = GeoBox::centered_utm(-122.4194, 37.7749, 16, 16, 100.0).unwrap();
        assert_eq!(utm_geobox.epsg(), Some(32610));
        let plan = geotiff_single_band_plan();

        // 1. Direct CogReader::render -> GeoTIFF must carry EPSG:32610 (not 4326)
        let rendered = reader.render(&utm_geobox, &plan).await.unwrap();
        let parsed_render = cogzilla_tiff::parse_cog(&rendered.bytes).unwrap();
        assert_eq!(parsed_render.geo_keys.projected_cs_type, Some(32610));
        assert_eq!(parsed_render.geo_keys.geographic_type, None);

        // 2. Generic encode_raster_buffer -> GeoTIFF must also carry EPSG:32610
        let buf = reader.read(&utm_geobox, &ReadOpts::default()).await.unwrap();
        let encoded = encode_raster_buffer(&buf, &plan).unwrap();
        let parsed_generic = cogzilla_tiff::parse_cog(&encoded.bytes).unwrap();
        assert_eq!(parsed_generic.geo_keys.projected_cs_type, Some(32610));
        assert_eq!(parsed_generic.geo_keys.geographic_type, None);

        // 3. Explicit non-UTM projected EPSG via GeoBox::from_bbox_epsg (Albers EPSG:5070)
        let albers_geobox =
            GeoBox::from_bbox_epsg([-2_000_000.0, 1_500_000.0, -1_990_000.0, 1_510_000.0], 5070, 8, 8)
                .unwrap();
        let mut slab = AlignedF32Slab::new_uninit(64);
        slab.as_mut_slice().fill(42.0);
        let albers_buf = RasterBuffer {
            geobox: albers_geobox,
            storage: RasterStorage::ContiguousChw {
                bands: 1,
                data: RasterPlanes::F32(slab),
            },
            mask: RasterMask::AllValid,
            band_meta: vec![BandMeta::default()],
        };
        let albers_out = encode_raster_buffer(&albers_buf, &plan).unwrap();
        let parsed_albers = cogzilla_tiff::parse_cog(&albers_out.bytes).unwrap();
        assert_eq!(parsed_albers.geo_keys.projected_cs_type, Some(5070));
        assert_eq!(parsed_albers.geo_keys.geographic_type, None);
    }

    #[tokio::test]
    async fn geotiff_untaggable_crs_returns_error_instead_of_4326() {
        let store = MemoryByteStore::new();
        store.insert("mem://sf.tif", make_sf_wgs84_cog_bytes());
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let reader = CogReader::open(ctx, "mem://sf.tif").await.unwrap();

        // Construct a custom Transverse Mercator GeoBox with no registered EPSG code.
        let custom_tm = CrsModel::TransverseMercator(cogzilla_proj::TransverseMercator::new(
            cogzilla_proj::Ellipsoid::WGS84,
            12.345,
            1.234,
            0.9997,
            123_456.0,
            654_321.0,
        ));
        let untagged = GeoBox::from_bbox(
            [-2_000_000.0, 1_500_000.0, -1_990_000.0, 1_510_000.0],
            custom_tm,
            8,
            8,
        )
        .unwrap();
        assert_eq!(untagged.epsg(), None);
        assert!(matches!(
            geobox_geotiff_epsg(&untagged),
            Err(TilerError::BadRequest(_))
        ));

        let plan = geotiff_single_band_plan();

        // CogReader::render must fail instead of silently tagging EPSG:4326
        let render_err = reader.render(&untagged, &plan).await;
        assert!(
            matches!(render_err, Err(TilerError::BadRequest(_))),
            "expected BadRequest for untaggable CRS, got {render_err:?}"
        );

        // encode_raster_buffer must also fail instead of silently tagging EPSG:4326
        let mut slab = AlignedF32Slab::new_uninit(64);
        slab.as_mut_slice().fill(1.0);
        let buf = RasterBuffer {
            geobox: untagged,
            storage: RasterStorage::ContiguousChw {
                bands: 1,
                data: RasterPlanes::F32(slab),
            },
            mask: RasterMask::AllValid,
            band_meta: vec![BandMeta::default()],
        };
        let encode_err = encode_raster_buffer(&buf, &plan);
        assert!(
            matches!(encode_err, Err(TilerError::BadRequest(_))),
            "expected BadRequest for untaggable CRS, got {encode_err:?}"
        );
    }

    #[tokio::test]
    async fn geotiff_roundtrip_preserves_coordinates_and_epsg_and_rejects_mismatch() {
        let store = MemoryByteStore::new();
        store.insert("mem://sf.tif", make_sf_wgs84_cog_bytes());
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let reader = CogReader::open(ctx, "mem://sf.tif").await.unwrap();
        let plan = geotiff_single_band_plan();

        // 1. Valid projected UTM grid round-trips with matching EPSG tag and affine coordinates
        let utm_geobox = GeoBox::centered_utm(-122.4194, 37.7749, 16, 16, 100.0).unwrap();
        assert_eq!(utm_geobox.epsg(), Some(32610));
        let rendered = reader.render(&utm_geobox, &plan).await.unwrap();
        let parsed = cogzilla_tiff::parse_cog(&rendered.bytes).unwrap();
        assert_eq!(parsed.epsg(), Some(32610));
        assert_eq!(parsed.full_res().pixel_to_crs, utm_geobox.affine);
        assert_eq!((parsed.full_res().width, parsed.full_res().height), (16, 16));

        // 2. Conflicting tag rejected at tagging boundary AND at GeoTIFF encode boundary
        assert!(matches!(
            utm_geobox.clone().try_with_epsg(4326),
            Err(cogzilla_tms::TmsError::CrsMismatch {
                expected: Some(32610),
                actual: 4326,
            })
        ));
        let mut tampered = utm_geobox.clone();
        tampered.epsg = Some(4326);
        assert!(matches!(
            reader.render(&tampered, &plan).await,
            Err(TilerError::BadRequest(_))
        ));

        // 3. EPSG:3035 constructed from CrsModel::from_epsg(3035) preserves EPSG:3035 and affine
        let laea_geobox = GeoBox::from_bbox(
            [2_500_000.0, 1_500_000.0, 2_500_800.0, 1_500_800.0],
            CrsModel::from_epsg(3035).unwrap(),
            8,
            8,
        )
        .unwrap();
        assert_eq!(laea_geobox.epsg(), Some(3035));
        let mut slab = AlignedF32Slab::new_uninit(64);
        slab.as_mut_slice().fill(7.0);
        let laea_buf = RasterBuffer {
            geobox: laea_geobox.clone(),
            storage: RasterStorage::ContiguousChw {
                bands: 1,
                data: RasterPlanes::F32(slab),
            },
            mask: RasterMask::AllValid,
            band_meta: vec![BandMeta::default()],
        };
        let laea_out = encode_raster_buffer(&laea_buf, &plan).unwrap();
        let parsed_laea = cogzilla_tiff::parse_cog(&laea_out.bytes).unwrap();
        assert_eq!(parsed_laea.epsg(), Some(3035));
        assert_eq!(parsed_laea.full_res().pixel_to_crs, laea_geobox.affine);
    }

    #[tokio::test]
    async fn render_via_read_and_encode_reject_unsupported_styles_instead_of_grey() {
        let store = MemoryByteStore::new();
        store.insert("mem://sf.tif", make_sf_wgs84_cog_bytes());
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let reader = CogReader::open(ctx, "mem://sf.tif").await.unwrap();
        let geobox = GeoBox::from_bbox([-123.0, 37.0, -122.0, 38.0], CrsModel::Geographic, 8, 8)
            .unwrap();

        let dem_plan = RenderPlan::new(
            RenderStyle::Dem {
                band_1based: 1,
                algorithm: cogzilla_kernel::DemAlgorithm::Hillshade {
                    azimuth_deg: 315.0,
                    altitude_deg: 45.0,
                    z_factor: 1.0,
                },
                rescale: (0.0, 255.0),
                colormap: ColormapName::Grayscale,
                math: None,
            },
            TilerOutputFormat::Raster(OutputFormat::Png),
        );

        let err = render_via_read(&reader, &geobox, &dem_plan).await;
        assert!(
            matches!(err, Err(TilerError::NotImplemented(_))),
            "expected NotImplemented from render_via_read for Dem style, got {err:?}"
        );

        let buf = reader.read(&geobox, &ReadOpts::default()).await.unwrap();
        let encode_err = encode_raster_buffer(&buf, &dem_plan);
        assert!(
            matches!(encode_err, Err(TilerError::NotImplemented(_))),
            "expected NotImplemented from encode_raster_buffer for Dem style, got {encode_err:?}"
        );

        for (style, fmt) in [
            (RenderStyle::MultiBand { bands_1based: vec![1] }, TilerOutputFormat::Raster(OutputFormat::Png)),
            (RenderStyle::ExprMulti { progs: vec![cogzilla_kernel::ExprProgram::compile("b1").unwrap()] }, TilerOutputFormat::Auto),
        ] {
            let bad = RenderPlan::new(style, fmt);
            assert!(matches!(render_via_read(&reader, &geobox, &bad).await, Err(TilerError::BadRequest(_))));
            assert!(matches!(encode_raster_buffer(&buf, &bad), Err(TilerError::BadRequest(_))));
        }

        let two_band_buf = RasterBuffer {
            geobox: geobox.clone(),
            storage: RasterStorage::ContiguousChw {
                bands: 2,
                data: RasterPlanes::from_f32_planes(&[&vec![1.5_f32; 64], &vec![42.25_f32; 64]]),
            },
            mask: RasterMask::AllValid,
            band_meta: vec![BandMeta::default(); 2],
        };
        let npy_plan = RenderPlan::new(
            RenderStyle::MultiBand { bands_1based: vec![1, 2] },
            TilerOutputFormat::Raster(OutputFormat::Npy),
        );
        let npy = encode_raster_buffer(&two_band_buf, &npy_plan).unwrap();
        assert_eq!(npy.content_type, raster_content_type(OutputFormat::Npy));
        assert!(npy.bytes.starts_with(b"\x93NUMPY"));
        let hdr_len = u16::from_le_bytes([npy.bytes[8], npy.bytes[9]]) as usize;
        assert!(std::str::from_utf8(&npy.bytes[10..10 + hdr_len]).unwrap().contains("(2, 8, 8)"));
        let vals: Vec<f32> = npy.bytes[10 + hdr_len..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert_eq!(vals.len(), 128);
        assert!(vals[..64].iter().all(|&v| v == 1.5) && vals[64..].iter().all(|&v| v == 42.25));
    }

    #[test]
    fn encode_raster_buffer_preserves_native_dtypes_and_rejects_unsupported() {
        use cogzilla_raster::SampleType;
        use cogzilla_tiff::geotiff::GeoTiffWriteOptions;
        use cogzilla_tiff::{Compression, Predictor};

        let geobox = GeoBox::from_bbox([-123.0, 37.0, -122.0, 38.0], CrsModel::Geographic, 3, 2)
            .unwrap();
        let plan = RenderPlan::new(
            RenderStyle::MultiBand {
                bands_1based: vec![1],
            },
            TilerOutputFormat::GeoTiff(GeoTiffWriteOptions {
                compression: Compression::Deflate,
                predictor: Some(Predictor::HorizontalInt),
                tile_size: Some(16),
                overviews: false,
                ..GeoTiffWriteOptions::default()
            }),
        );

        let check_dtype = |planes: RasterPlanes, expected_type: SampleType| {
            let buf = RasterBuffer {
                geobox: geobox.clone(),
                storage: RasterStorage::ContiguousChw {
                    bands: 1,
                    data: planes,
                },
                mask: RasterMask::AllValid,
                band_meta: vec![BandMeta::default()],
            };
            let out = encode_raster_buffer(&buf, &plan).unwrap();
            let parsed = cogzilla_tiff::parse_cog(&out.bytes).unwrap();
            assert_eq!(parsed.full_res().layout.sample_type, expected_type);
        };

        check_dtype(RasterPlanes::U16(vec![300; 6]), SampleType::Uint16);
        check_dtype(RasterPlanes::U32(vec![16_777_217; 6]), SampleType::Uint32);
        check_dtype(RasterPlanes::I32(vec![-16_777_217; 6]), SampleType::Int32);
        check_dtype(
            RasterPlanes::F64(vec![1.0 + 2.0f64.powi(-40); 6]),
            SampleType::Float64,
        );
        check_dtype(RasterPlanes::U64(vec![1u64 << 50; 6]), SampleType::Uint64);
        check_dtype(RasterPlanes::I64(vec![-(1i64 << 50); 6]), SampleType::Int64);

        // Unsupported sample types must return an explicit BadRequest error.
        for unsupported in [
            RasterPlanes::F16(vec![half::f16::from_f32(1.0); 6]),
            RasterPlanes::ComplexF32(vec![[1.0, 2.0]; 6]),
            RasterPlanes::ComplexF64(vec![[1.0, 2.0]; 6]),
        ] {
            let sample_ty = unsupported.sample_type();
            let buf = RasterBuffer {
                geobox: geobox.clone(),
                storage: RasterStorage::ContiguousChw {
                    bands: 1,
                    data: unsupported,
                },
                mask: RasterMask::AllValid,
                band_meta: vec![BandMeta::default()],
            };
            let err = encode_raster_buffer(&buf, &plan);
            assert!(
                matches!(err, Err(TilerError::BadRequest(_))),
                "expected BadRequest for unsupported {sample_ty:?}, got {err:?}"
            );
        }
        let _ = SampleType::Float32;
    }

    #[test]
    fn encode_raster_buffer_preserves_rotated_sheared_affine() {
        use cogzilla_tiff::geotiff::GeoTiffWriteOptions;
        use cogzilla_tms::Affine2D;

        let affine = Affine2D {
            a: 2.0,
            b: 0.5,
            c: 10.0,
            d: 0.25,
            e: -3.0,
            f: 20.0,
        };
        let geobox = GeoBox::new(CrsModel::Epsg3857, affine, 3, 2).unwrap();
        let buf = RasterBuffer {
            geobox,
            storage: RasterStorage::ContiguousChw {
                bands: 1,
                data: RasterPlanes::U16(vec![10, 20, 30, 40, 50, 60]),
            },
            mask: RasterMask::AllValid,
            band_meta: vec![BandMeta::default()],
        };
        let plan = RenderPlan::new(
            RenderStyle::MultiBand {
                bands_1based: vec![1],
            },
            TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
        );
        let out = encode_raster_buffer(&buf, &plan).unwrap();
        let parsed = cogzilla_tiff::parse_cog(&out.bytes).unwrap();
        assert_eq!(parsed.geo_keys.projected_cs_type, Some(3857));
        let p = parsed.full_res().pixel_to_crs;
        assert_eq!(
            (p.a, p.b, p.c, p.d, p.e, p.f),
            (2.0, 0.5, 10.0, 0.25, -3.0, 20.0)
        );
    }

    #[tokio::test]
    async fn raw_f64_and_npy_f64_preserve_f64_precision_through_cog_reader_and_encode_raster_buffer() {
        use std::sync::Arc;
        use cogzilla_io::MemoryByteStore;
        use cogzilla_raster::SampleType;
        use cogzilla_tiff::geotiff::{
            GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f64_with_nodata_and_options,
        };
        use crate::cog::TilerContext;
        use crate::cog_reader::CogReader;

        let precise = 1.0_f64 + 2.0_f64.powi(-40);
        assert_ne!(f64::from(precise as f32).to_bits(), precise.to_bits());

        let vals = vec![precise, precise + 1.0, precise + 2.0, precise + 3.0];
        let cog_bytes = write_geotiff_typed_f64_with_nodata_and_options(
            &vals,
            1,
            SampleType::Float64,
            None,
            GeoTiffGridSpec {
                width: 2,
                height: 2,
                bbox: [0.0, 0.0, 2.0, 2.0],
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec();

        let store = MemoryByteStore::new();
        store.insert("mem://precise_f64.tif", cog_bytes);
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let reader = CogReader::open(ctx, "mem://precise_f64.tif").await.unwrap();
        let geobox = GeoBox::from_bbox([0.0, 0.0, 2.0, 2.0], CrsModel::Geographic, 2, 2).unwrap();

        let raw_plan = RenderPlan::new(
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 1.0),
                colormap: cogzilla_kernel::ColormapName::Grayscale,
            },
            TilerOutputFormat::Raster(OutputFormat::RawF64),
        );
        let rendered = reader.render(&geobox, &raw_plan).await.unwrap();
        assert_eq!(rendered.bytes.len(), 4 * 8);
        let rendered_vals: Vec<u64> = rendered
            .bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c).to_bits())
            .collect();
        let expected_bits: Vec<u64> = vals.iter().map(|v| v.to_bits()).collect();
        assert_eq!(rendered_vals, expected_bits);

        let npy_plan = RenderPlan::new(
            RenderStyle::MultiBand {
                bands_1based: vec![1],
            },
            TilerOutputFormat::Raster(OutputFormat::NpyF64),
        );

        // Both ContiguousChw and Heterogeneous RasterPlanes::F64 must preserve 1 + 2^-40 bit-exact.
        for storage in [
            RasterStorage::ContiguousChw {
                bands: 1,
                data: RasterPlanes::F64(vals.clone()),
            },
            RasterStorage::Heterogeneous(vec![BandBuffer::Scalar(RasterPlanes::F64(vals.clone()))]),
        ] {
            let buf = RasterBuffer {
                geobox: geobox.clone(),
                storage,
                mask: RasterMask::AllValid,
                band_meta: vec![BandMeta::default()],
            };

            let raw_out = encode_raster_buffer(&buf, &raw_plan).unwrap();
            assert_eq!(raw_out.bytes.len(), 4 * 8);
            let raw_bits: Vec<u64> = raw_out
                .bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c).to_bits())
                .collect();
            assert_eq!(raw_bits, expected_bits);

            let npy_out = encode_raster_buffer(&buf, &npy_plan).unwrap();
            assert!(npy_out.bytes.starts_with(b"\x93NUMPY"));
            let hdr_len = u16::from_le_bytes([npy_out.bytes[8], npy_out.bytes[9]]) as usize;
            let hdr = std::str::from_utf8(&npy_out.bytes[10..10 + hdr_len]).unwrap();
            assert!(hdr.contains("<f8"), "expected <f8 header, got: {hdr}");
            let body = &npy_out.bytes[10 + hdr_len..];
            assert_eq!(body.len(), 2 * 4 * 8);
            let npy_bits: Vec<u64> = body[..4 * 8]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c).to_bits())
                .collect();
            assert_eq!(npy_bits, expected_bits);
        }
    }
}
