//! `CogReader<S>` implementing [`DatasetReader`] with zero-copy contiguous `(C, H, W)`
//! `read(&GeoBox, &ReadOpts)` and zero-decode passthrough / fused SIMD+GPU `render(&GeoBox, &RenderPlan)`.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_codec::AlignedF32Slab;
use cogzilla_io::{MaybeSend, OpenedCog};
use cogzilla_kernel::geotiff::write_geotiff_typed_f32_chw_with_options;
use cogzilla_kernel::{ColormapName, ComplexMode, OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord, normalize_geographic_lon, tile_bounds_3857};
use cogzilla_raster::{ContourGrid, SampleType};
use cogzilla_tms::GeoBox;
use cogzilla_zonal::{BandHistogram, BandStats, StatCount, StatScalar};

use crate::bbox::{render_crs_bbox_style_with_ortho, render_crs_bbox_style_with_ortho_and_path};
use crate::block_store::CogBlockStore;
use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::cog::{BandRequest, TileDispatch, TilerContext};
use crate::encode::raster_content_type;
use crate::error::TilerError;
use crate::ortho::{OrthoOptions, cog_web_mercator_zoom_range_with_ortho};
use crate::plan::{
    BandSelection, DatasetInfo, DatasetStatistics, DatasetStatsOpts, EncodedOutput, PointOpts,
    PointResult, ReadOpts, RenderPath, RenderPlan, RenderStyle, TilerOutputFormat,
    VectorExtractMode,
};
use crate::point_batch::sample_cog_points_at_ifd_with_ortho;
use crate::reader::DatasetReader;
use crate::statistics::compute_statistics_with_options_and_ortho;
use crate::vector::{
    ContourExtractSpec as VectorContourSpec, VectorExtractMode as VecMode, expanded_corner_bbox,
    extract_vector_geojson, extract_vector_mvt, sample_cog_scalar_grid_with_ortho,
};

/// Cheaply cloneable COG dataset reader backed by any [`CogBlockStore`] (`CogStore`,
/// `MemoryByteStore`, `FetchByteStore`, `CogSource`).
#[derive(Clone)]
pub struct CogReader<S: CogBlockStore> {
    pub ctx: Arc<TilerContext<S>>,
    pub cog: Arc<OpenedCog>,
}

impl<S: CogBlockStore> std::fmt::Debug for CogReader<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CogReader")
            .field("uri", &self.cog.uri)
            .field("id", &self.cog.id)
            .finish_non_exhaustive()
    }
}

impl<S: CogBlockStore> CogReader<S> {
    /// Open a COG from `uri` through `ctx`.
    pub async fn open(ctx: Arc<TilerContext<S>>, uri: &str) -> Result<Self, TilerError> {
        let cog = ctx.open_cog(uri).await?;
        Ok(Self { ctx, cog })
    }

    /// Wrap an already-opened [`OpenedCog`] in a [`CogReader`].
    pub fn from_opened(ctx: Arc<TilerContext<S>>, cog: Arc<OpenedCog>) -> Self {
        Self { ctx, cog }
    }

    /// Compute [`DatasetInfo`] honouring explicit RPC00B / DEM orthorectification options (#823).
    pub fn info_with_ortho(&self, ortho: &OrthoOptions) -> Result<DatasetInfo, TilerError> {
        let full = self.cog.index.full_res();
        let bounds_wgs84 = if let Some(resolved) = crate::ortho::resolve_cog_rpc(&self.cog, ortho)? {
            resolved.model.wgs84_bounds(full.width, full.height, resolved.base_height)
        } else {
            self.ctx.cached_wgs84_bounds(&self.cog)?
        };
        let (minzoom, maxzoom) =
            cog_web_mercator_zoom_range_with_ortho(&self.ctx, &self.cog, ortho)?;
        Ok(DatasetInfo {
            bounds_wgs84,
            minzoom,
            maxzoom,
            width: full.width,
            height: full.height,
            band_count: full.samples_per_pixel,
            sample_type: full.sample_type,
            nodata: self.cog.index.nodata.map(f64::from),
            band_descriptions: self.cog.index.band_descriptions.clone(),
        })
    }

    fn build_band_meta(&self, indices_1based: &[u16]) -> Vec<BandMeta> {
        let full = self.cog.index.full_res();
        indices_1based
            .iter()
            .map(|&b1| {
                let idx = usize::from(b1.saturating_sub(1));
                let desc = self
                    .cog
                    .index
                    .band_descriptions
                    .get(idx)
                    .filter(|s| !s.is_empty())
                    .cloned();
                BandMeta {
                    name: desc.clone().unwrap_or_else(|| format!("b{b1}")),
                    source_sample_type: full.sample_type,
                    nodata: self.cog.index.nodata.map(f64::from),
                    scale: self.cog.index.scales_f64.get(idx).copied().unwrap_or(1.0),
                    offset: self.cog.index.offsets_f64.get(idx).copied().unwrap_or(0.0),
                    description: desc,
                    wavelength: None,
                    colorinterp: None,
                }
            })
            .collect()
    }
}

/// Detect whether `geobox` exactly matches a WebMercator (`EPSG:3857`) XYZ tile of size `256` or `512`
/// so [`CogReader::render`] can take the zero-decode JPEG/WebP passthrough + fused XYZ tile fast path.
pub(crate) fn match_webmercator_xyz_tile(geobox: &GeoBox) -> Option<TileCoord> {
    if !matches!(geobox.crs, CrsModel::Epsg3857) {
        return None;
    }
    if geobox.width != geobox.height || (geobox.width != 256 && geobox.width != 512) {
        return None;
    }
    if !geobox.affine.is_axis_aligned() || geobox.affine.a <= 0.0 || geobox.affine.e >= 0.0 {
        return None;
    }
    const HALF_WORLD: f64 = cogzilla_proj::ORIGIN_SHIFT;
    const FULL_WORLD: f64 = 2.0 * HALF_WORLD;
    let span_x = geobox.affine.a * f64::from(geobox.width);
    let span_y = (-geobox.affine.e) * f64::from(geobox.height);
    if (span_x - span_y).abs() > span_x * 1e-6 || span_x <= 0.0 {
        return None;
    }
    let tiles_f = FULL_WORLD / span_x;
    let z_f = tiles_f.log2();
    let z_round = z_f.round();
    if !(0.0..=24.0).contains(&z_round) || (z_f - z_round).abs() > 1e-4 {
        return None;
    }
    let z = z_round as u8;
    let x_f = (geobox.affine.c + HALF_WORLD) / span_x;
    let y_f = (HALF_WORLD - geobox.affine.f) / span_y;
    let x_round = x_f.round();
    let y_round = y_f.round();
    let max_idx = (1u64 << z) as f64;
    if x_round < 0.0
        || y_round < 0.0
        || x_round >= max_idx
        || y_round >= max_idx
        || (x_f - x_round).abs() > 1e-3
        || (y_f - y_round).abs() > 1e-3
    {
        return None;
    }
    let tc = TileCoord {
        z,
        x: x_round as u32,
        y: y_round as u32,
    };
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tc);
    let gb = geobox.bounds();
    let tol = span_x * 1e-4;
    if (gb[0] - min_x).abs() <= tol
        && (gb[1] - min_y).abs() <= tol
        && (gb[2] - max_x).abs() <= tol
        && (gb[3] - max_y).abs() <= tol
    {
        Some(tc)
    } else {
        None
    }
}

pub(crate) fn render_style_to_band_request(style: &RenderStyle) -> Result<BandRequest, TilerError> {
    Ok(match style {
        RenderStyle::SingleBand {
            band_1based,
            rescale,
            colormap,
        } => BandRequest::Single {
            band_1based: *band_1based,
            rescale: *rescale,
            colormap: *colormap,
        },
        RenderStyle::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => BandRequest::Rgb {
            bands_1based: *bands_1based,
            rescale_min: *rescale_min,
            rescale_max: *rescale_max,
        },
        RenderStyle::Spectral {
            expr,
            bands_1based,
            rescale,
            colormap,
        } => BandRequest::Spectral {
            expr: *expr,
            bands_1based: *bands_1based,
            rescale: *rescale,
            colormap: *colormap,
        },
        RenderStyle::SarRgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => BandRequest::SarRgb {
            bands_1based: *bands_1based,
            rescale_min: *rescale_min,
            rescale_max: *rescale_max,
        },
        RenderStyle::LuptonRgb {
            bands_1based,
            params,
        } => BandRequest::LuptonRgb {
            bands_1based: *bands_1based,
            params: *params,
        },
        RenderStyle::ExprVm {
            prog,
            rescale,
            colormap,
        } => BandRequest::CustomExpr {
            prog: prog.clone(),
            rescale: *rescale,
            colormap: *colormap,
        },
        RenderStyle::ExprRgb {
            progs,
            rescale_min,
            rescale_max,
        } => BandRequest::CustomExprRgb {
            progs: progs.clone(),
            rescale_min: *rescale_min,
            rescale_max: *rescale_max,
        },
        RenderStyle::ExprMulti { progs } => BandRequest::CustomExprMulti {
            progs: progs.clone(),
        },
        RenderStyle::MultiBand { bands_1based } => BandRequest::MultiBand {
            bands_1based: bands_1based.clone(),
        },
        RenderStyle::Dem {
            band_1based,
            algorithm,
            rescale,
            colormap,
            math,
        } => BandRequest::Dem {
            band_1based: *band_1based,
            algorithm: *algorithm,
            rescale: *rescale,
            colormap: *colormap,
            math: math.clone(),
        },
        RenderStyle::Terrain {
            band_1based,
            algorithm,
            math,
        } => BandRequest::Terrain {
            band_1based: *band_1based,
            algorithm: *algorithm,
            math: math.clone(),
        },
        RenderStyle::Speckle {
            bands_1based,
            algorithm,
            post,
            rescale_min,
            rescale_max,
            colormap,
        } => BandRequest::Speckle {
            bands_1based: bands_1based.clone(),
            algorithm: *algorithm,
            post: *post,
            rescale_min: *rescale_min,
            rescale_max: *rescale_max,
            colormap: *colormap,
        },
        RenderStyle::Complex {
            band_1based,
            mode,
            rescale,
            colormap,
        } => BandRequest::Complex {
            band_1based: *band_1based,
            mode: *mode,
            rescale: *rescale,
            colormap: *colormap,
        },
        RenderStyle::ComplexCoherence {
            bands_1based,
            window,
            rescale,
            colormap,
        } => BandRequest::ComplexCoherence {
            bands_1based: *bands_1based,
            window: *window,
            rescale: *rescale,
            colormap: *colormap,
        },
        RenderStyle::Pansharpen {
            bands_1based,
            band_count,
            params,
            ms_resample,
            rescale_min,
            rescale_max,
        } => BandRequest::Pansharpen {
            bands_1based: *bands_1based,
            band_count: *band_count,
            params: *params,
            ms_resample: *ms_resample,
            rescale_min: *rescale_min,
            rescale_max: *rescale_max,
        },
        RenderStyle::Vector { .. } => {
            return Err(TilerError::BadRequest(
                "RenderStyle::Vector must be handled by the vector extraction path".into(),
            ));
        }
    })
}

impl From<&BandRequest> for RenderStyle {
    fn from(req: &BandRequest) -> Self {
        match req {
            BandRequest::Single {
                band_1based,
                rescale,
                colormap,
            } => Self::SingleBand {
                band_1based: *band_1based,
                rescale: *rescale,
                colormap: *colormap,
            },
            BandRequest::Rgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => Self::Rgb {
                bands_1based: *bands_1based,
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
            },
            BandRequest::Spectral {
                expr,
                bands_1based,
                rescale,
                colormap,
            } => Self::Spectral {
                expr: *expr,
                bands_1based: *bands_1based,
                rescale: *rescale,
                colormap: *colormap,
            },
            BandRequest::SarRgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => Self::SarRgb {
                bands_1based: *bands_1based,
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
            },
            BandRequest::LuptonRgb {
                bands_1based,
                params,
            } => Self::LuptonRgb {
                bands_1based: *bands_1based,
                params: *params,
            },
            BandRequest::CustomExpr {
                prog,
                rescale,
                colormap,
            } => Self::ExprVm {
                prog: prog.clone(),
                rescale: *rescale,
                colormap: *colormap,
            },
            BandRequest::CustomExprRgb {
                progs,
                rescale_min,
                rescale_max,
            } => Self::ExprRgb {
                progs: progs.clone(),
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
            },
            BandRequest::CustomExprMulti { progs } => Self::ExprMulti {
                progs: progs.clone(),
            },
            BandRequest::MultiBand { bands_1based } => Self::MultiBand {
                bands_1based: bands_1based.clone(),
            },
            BandRequest::Dem {
                band_1based,
                algorithm,
                rescale,
                colormap,
                math,
            } => Self::Dem {
                band_1based: *band_1based,
                algorithm: *algorithm,
                rescale: *rescale,
                colormap: *colormap,
                math: math.clone(),
            },
            BandRequest::Terrain {
                band_1based,
                algorithm,
                math,
            } => Self::Terrain {
                band_1based: *band_1based,
                algorithm: *algorithm,
                math: math.clone(),
            },
            BandRequest::Speckle {
                bands_1based,
                algorithm,
                post,
                rescale_min,
                rescale_max,
                colormap,
            } => Self::Speckle {
                bands_1based: bands_1based.clone(),
                algorithm: *algorithm,
                post: *post,
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
                colormap: *colormap,
            },
            BandRequest::Complex {
                band_1based,
                mode,
                rescale,
                colormap,
            } => Self::Complex {
                band_1based: *band_1based,
                mode: *mode,
                rescale: *rescale,
                colormap: *colormap,
            },
            BandRequest::ComplexCoherence {
                bands_1based,
                window,
                rescale,
                colormap,
            } => Self::ComplexCoherence {
                bands_1based: *bands_1based,
                window: *window,
                rescale: *rescale,
                colormap: *colormap,
            },
            BandRequest::Pansharpen {
                bands_1based,
                band_count,
                params,
                ms_resample,
                rescale_min,
                rescale_max,
            } => Self::Pansharpen {
                bands_1based: *bands_1based,
                band_count: *band_count,
                params: *params,
                ms_resample: *ms_resample,
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
            },
        }
    }
}

impl From<BandRequest> for RenderStyle {
    fn from(req: BandRequest) -> Self {
        Self::from(&req)
    }
}

/// Convert raw little-endian `f32` bytes (`C * H * W * 4`) into a single contiguous `AlignedF32Slab`
/// and derive the validity mask (`AlphaU8` when any pixel is NaN across bands, else `AllValid`).
pub(crate) fn raw_f32_bytes_to_contiguous_slab(
    raw: &[u8],
    bands: usize,
    pixels: usize,
    return_mask: bool,
) -> Result<(AlignedF32Slab, RasterMask), TilerError> {
    let expected_vals = bands.saturating_mul(pixels);
    let expected_bytes = expected_vals.saturating_mul(4);
    if raw.len() != expected_bytes {
        return Err(TilerError::BadRequest(format!(
            "raw f32 buffer length mismatch: expected {expected_bytes} bytes ({bands}x{pixels}), got {}",
            raw.len()
        )));
    }
    let mut slab = AlignedF32Slab::new_uninit(expected_vals);
    let dst = slab.as_mut_slice();
    for (i, chunk) in raw.chunks_exact(4).enumerate() {
        dst[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    let mask = if !return_mask {
        RasterMask::AllValid
    } else {
        let mut alpha = vec![255u8; pixels];
        let mut any_invalid = false;
        for px in 0..pixels {
            let mut valid = false;
            for b in 0..bands {
                if dst[b * pixels + px].is_finite() {
                    valid = true;
                    break;
                }
            }
            if !valid {
                alpha[px] = 0;
                any_invalid = true;
            }
        }
        if any_invalid {
            RasterMask::AlphaU8(alpha)
        } else {
            RasterMask::AllValid
        }
    };
    Ok((slab, mask))
}

pub(crate) fn json_to_band_stats(v: &serde_json::Value) -> BandStats {
    let f = |k: &str| v.get(k).and_then(|x| x.as_f64());
    let u = |k: &str| v.get(k).and_then(|x| x.as_u64()).unwrap_or(0) as usize;
    let hist = v
        .get("histogram")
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
        .unwrap_or_else(|| BandHistogram::NumericInt(Vec::new(), Vec::new()));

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

    BandStats {
        min: f("min").map(StatScalar::F64),
        max: f("max").map(StatScalar::F64),
        mean: f("mean"),
        count: StatCount::Int(u("count")),
        sum: f("sum").unwrap_or(0.0),
        std: f("std"),
        median: f("median").map(StatScalar::F64),
        majority: f("majority").map(StatScalar::F64),
        minority: f("minority").map(StatScalar::F64),
        unique: StatCount::Int(u("unique")),
        valid_percent: f("valid_percent").unwrap_or(0.0),
        masked_pixels: StatCount::Int(u("masked_pixels")),
        valid_pixels: StatCount::Int(u("valid_pixels")),
        percentiles,
        histogram: hist,
        categories: None,
        category_areas: None,
        area: None,
        length: None,
        description: v
            .get("description")
            .and_then(|d| d.as_str())
            .map(String::from),
    }
}

impl<S: CogBlockStore> DatasetReader for CogReader<S> {
    fn info(&self) -> DatasetInfo {
        self.info_with_ortho(&OrthoOptions::default())
            .unwrap_or_else(|_| {
                let full = self.cog.index.full_res();
                DatasetInfo {
                    bounds_wgs84: [-180.0, -90.0, 180.0, 90.0],
                    minzoom: 0,
                    maxzoom: 0,
                    width: full.width,
                    height: full.height,
                    band_count: full.samples_per_pixel,
                    sample_type: full.sample_type,
                    nodata: self.cog.index.nodata.map(f64::from),
                    band_descriptions: self.cog.index.band_descriptions.clone(),
                }
            })
    }

    fn read(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> impl Future<Output = Result<RasterBuffer, TilerError>> + MaybeSend {
        let ctx = Arc::clone(&self.ctx);
        let cog = Arc::clone(&self.cog);
        let geobox = geobox.clone();
        let opts = opts.clone();
        let band_meta_builder = self.clone();
        async move {
            let full = cog.index.full_res();
            let bbox = geobox.bounds();
            let w = geobox.width;
            let h = geobox.height;
            let pixels = (w as usize).saturating_mul(h as usize);
            let nodata_f32 = opts.nodata_override.map(|v| v as f32);

            // Handle raw Complex SAR (re, im) read -> contiguous interleaved `RasterPlanes::ComplexF32`.
            if let BandSelection::Complex {
                band_1based,
                mode: None,
            } = opts.bands
                && matches!(
                    full.sample_type,
                    SampleType::CInt16
                        | SampleType::CInt32
                        | SampleType::CFloat32
                        | SampleType::CFloat64
                )
            {
                let req_re = RenderStyle::Complex {
                    band_1based,
                    mode: ComplexMode::Real,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                };
                let req_im = RenderStyle::Complex {
                    band_1based,
                    mode: ComplexMode::Imag,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                };
                let (raw_re, raw_im) = futures_util::future::try_join(
                    render_crs_bbox_style_with_ortho(
                        &ctx,
                        std::slice::from_ref(&cog),
                        bbox,
                        &geobox.crs,
                        w,
                        h,
                        None,
                        &req_re,
                        opts.resample,
                        OutputFormat::RawF32,
                        nodata_f32,
                        None,
                        None,
                        opts.return_mask,
                        opts.unscale,
                        &opts.ortho,
                    ),
                    render_crs_bbox_style_with_ortho(
                        &ctx,
                        std::slice::from_ref(&cog),
                        bbox,
                        &geobox.crs,
                        w,
                        h,
                        None,
                        &req_im,
                        opts.resample,
                        OutputFormat::RawF32,
                        nodata_f32,
                        None,
                        None,
                        opts.return_mask,
                        opts.unscale,
                        &opts.ortho,
                    ),
                )
                .await?;
                let mut pairs = Vec::with_capacity(pixels);
                let mut alpha = vec![255u8; pixels];
                let mut any_invalid = false;
                for (i, (rc, ic)) in raw_re
                    .chunks_exact(4)
                    .zip(raw_im.chunks_exact(4))
                    .enumerate()
                {
                    let re = f32::from_le_bytes([rc[0], rc[1], rc[2], rc[3]]);
                    let im = f32::from_le_bytes([ic[0], ic[1], ic[2], ic[3]]);
                    if opts.return_mask && (!re.is_finite() || !im.is_finite()) {
                        alpha[i] = 0;
                        any_invalid = true;
                    }
                    pairs.push([re, im]);
                }
                let mask = if any_invalid {
                    RasterMask::AlphaU8(alpha)
                } else {
                    RasterMask::AllValid
                };
                return Ok(RasterBuffer {
                    geobox,
                    storage: RasterStorage::ContiguousChw {
                        bands: 1,
                        data: RasterPlanes::ComplexF32(pairs),
                    },
                    mask,
                    band_meta: band_meta_builder.build_band_meta(&[band_1based]),
                });
            }

            let (style, out_bands, band_meta) = match &opts.bands {
                BandSelection::All => {
                    let indices: Vec<u16> = (1..=full.samples_per_pixel.max(1)).collect();
                    let meta = band_meta_builder.build_band_meta(&indices);
                    let req = if indices.len() == 1 {
                        RenderStyle::SingleBand {
                            band_1based: indices[0],
                            rescale: (0.0, 1.0),
                            colormap: ColormapName::Grayscale,
                        }
                    } else {
                        RenderStyle::MultiBand {
                            bands_1based: indices.clone(),
                        }
                    };
                    (req, indices.len(), meta)
                }
                BandSelection::Indices(indices) => {
                    if indices.is_empty() {
                        return Err(TilerError::BadRequest(
                            "BandSelection::Indices must be non-empty".into(),
                        ));
                    }
                    let meta = band_meta_builder.build_band_meta(indices);
                    let req = if indices.len() == 1 {
                        RenderStyle::SingleBand {
                            band_1based: indices[0],
                            rescale: (0.0, 1.0),
                            colormap: ColormapName::Grayscale,
                        }
                    } else {
                        RenderStyle::MultiBand {
                            bands_1based: indices.clone(),
                        }
                    };
                    (req, indices.len(), meta)
                }
                BandSelection::Expr(prog) => (
                    RenderStyle::ExprVm {
                        prog: prog.clone(),
                        rescale: (0.0, 1.0),
                        colormap: ColormapName::Grayscale,
                    },
                    1,
                    vec![BandMeta {
                        name: "expr".into(),
                        source_sample_type: SampleType::Float32,
                        ..BandMeta::default()
                    }],
                ),
                BandSelection::ExprMulti(progs) => {
                    let n = progs.len();
                    let meta = (0..n)
                        .map(|i| BandMeta {
                            name: format!("expr_{}", i + 1),
                            source_sample_type: SampleType::Float32,
                            ..BandMeta::default()
                        })
                        .collect();
                    (
                        RenderStyle::ExprMulti {
                            progs: progs.clone(),
                        },
                        n,
                        meta,
                    )
                }
                BandSelection::Complex { band_1based, mode } => (
                    RenderStyle::Complex {
                        band_1based: *band_1based,
                        mode: mode.unwrap_or(ComplexMode::Amplitude),
                        rescale: (0.0, 1.0),
                        colormap: ColormapName::Grayscale,
                    },
                    1,
                    band_meta_builder.build_band_meta(&[*band_1based]),
                ),
                BandSelection::ComplexCoherence {
                    bands_1based,
                    window,
                } => (
                    RenderStyle::ComplexCoherence {
                        bands_1based: *bands_1based,
                        window: *window,
                        rescale: (0.0, 1.0),
                        colormap: ColormapName::Grayscale,
                    },
                    1,
                    vec![BandMeta {
                        name: "coherence".into(),
                        source_sample_type: SampleType::Float32,
                        ..BandMeta::default()
                    }],
                ),
                BandSelection::Speckle {
                    bands_1based,
                    algorithm,
                    post,
                } => {
                    let req = RenderStyle::Speckle {
                        bands_1based: bands_1based.clone(),
                        algorithm: *algorithm,
                        post: *post,
                        rescale_min: [0.0; 3],
                        rescale_max: [1.0; 3],
                        colormap: ColormapName::Grayscale,
                    };
                    let n = req.output_bands();
                    let meta = (0..n)
                        .map(|i| BandMeta {
                            name: format!("speckle_{}", i + 1),
                            source_sample_type: SampleType::Float32,
                            ..BandMeta::default()
                        })
                        .collect();
                    (req, n, meta)
                }
                BandSelection::Pansharpen {
                    bands_1based,
                    band_count,
                    params,
                    ms_resample,
                } => (
                    RenderStyle::Pansharpen {
                        bands_1based: *bands_1based,
                        band_count: *band_count,
                        params: *params,
                        ms_resample: *ms_resample,
                        rescale_min: [0.0; 3],
                        rescale_max: [1.0; 3],
                    },
                    3,
                    band_meta_builder.build_band_meta(&bands_1based[..3]),
                ),
            };

            let raw = render_crs_bbox_style_with_ortho(
                &ctx,
                std::slice::from_ref(&cog),
                bbox,
                &geobox.crs,
                w,
                h,
                None,
                &style,
                opts.resample,
                OutputFormat::RawF32,
                nodata_f32,
                None,
                None,
                opts.return_mask,
                opts.unscale,
                &opts.ortho,
            )
            .await?;

            let (slab, mask) =
                raw_f32_bytes_to_contiguous_slab(&raw, out_bands, pixels, opts.return_mask)?;
            Ok(RasterBuffer {
                geobox,
                storage: RasterStorage::ContiguousChw {
                    bands: out_bands,
                    data: RasterPlanes::F32(slab),
                },
                mask,
                band_meta,
            })
        }
    }

    fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> impl Future<Output = Result<EncodedOutput, TilerError>> + MaybeSend {
        let ctx = Arc::clone(&self.ctx);
        let cog = Arc::clone(&self.cog);
        let geobox = if plan.buffer_px > 0 {
            geobox.pad_pixels(plan.buffer_px).unwrap_or_else(|_| geobox.clone())
        } else {
            geobox.clone()
        };
        let plan = plan.clone();
        async move {
            // 1. Vector extraction path (MVT 2.1 / GeoJSON contours, isobands, polygonize; #813)
            if let RenderStyle::Vector {
                band_1based,
                math,
                mode,
                spec,
                mvt_buffer,
                corner_lattice,
                ..
            } = &plan.style
            {
                let vec_mode = match mode {
                    VectorExtractMode::Contours => VecMode::Contours,
                    VectorExtractMode::Isobands => VecMode::Isobands,
                    VectorExtractMode::Polygonize => VecMode::Polygonize,
                };
                let band_req = match math {
                    Some(prog) => BandRequest::CustomExpr {
                        prog: prog.clone(),
                        rescale: (0.0, 1.0),
                        colormap: ColormapName::Grayscale,
                    },
                    None => BandRequest::Single {
                        band_1based: *band_1based,
                        rescale: (0.0, 1.0),
                        colormap: ColormapName::Grayscale,
                    },
                };
                let tile_bbox = geobox.bounds();
                let (render_bbox, grid_w, grid_h) = if *corner_lattice {
                    let n = geobox.width.max(geobox.height);
                    let (exp_bbox, n_verts) = expanded_corner_bbox(tile_bbox, n);
                    (exp_bbox, n_verts, n_verts)
                } else {
                    (tile_bbox, geobox.width, geobox.height)
                };
                let grid_vals = sample_cog_scalar_grid_with_ortho(
                    &ctx,
                    std::slice::from_ref(&cog),
                    render_bbox,
                    &geobox.crs,
                    grid_w,
                    grid_h,
                    &band_req,
                    plan.resample,
                    plan.nodata_override,
                    plan.unscale,
                    &plan.ortho,
                )
                .await?;
                let grid = if *corner_lattice {
                    ContourGrid::from_vertex_corners(
                        tile_bbox,
                        grid_w as usize,
                        grid_h as usize,
                        grid_vals,
                    )
                } else {
                    ContourGrid::from_pixel_centers(
                        tile_bbox,
                        grid_w as usize,
                        grid_h as usize,
                        grid_vals,
                    )
                }
                .map_err(TilerError::BadRequest)?;
                let vec_spec = VectorContourSpec::from_opts(
                    Some(f64::from(spec.increment)),
                    spec.minz.map(f64::from),
                    spec.maxz.map(f64::from),
                )?;
                let bytes = match plan.format {
                    TilerOutputFormat::Mvt => {
                        extract_vector_mvt(&grid, tile_bbox, vec_mode, &vec_spec, *mvt_buffer)?
                    }
                    TilerOutputFormat::GeoJson => extract_vector_geojson(
                        &grid,
                        &geobox.crs,
                        &CrsModel::Geographic,
                        vec_mode,
                        &vec_spec,
                    )?,
                    _ => {
                        return Err(TilerError::BadRequest(
                            "RenderStyle::Vector requires TilerOutputFormat::Mvt or GeoJson".into(),
                        ));
                    }
                };
                return Ok(EncodedOutput {
                    bytes: Bytes::from(bytes),
                    content_type: plan.format.content_type(),
                    path: RenderPath::FusedCpu,
                });
            }

            // 2. GeoTIFF / COG output via cogzilla-kernel::geotiff (#850)
            if let TilerOutputFormat::GeoTiff(ref gt_opts) = plan.format {
                let epsg = crate::reader::geobox_geotiff_epsg(&geobox)?;
                let (raw, path) = render_crs_bbox_style_with_ortho_and_path(
                    &ctx,
                    std::slice::from_ref(&cog),
                    geobox.bounds(),
                    &geobox.crs,
                    geobox.width,
                    geobox.height,
                    None,
                    &plan.style,
                    plan.resample,
                    OutputFormat::RawF32,
                    plan.nodata_override,
                    None,
                    None,
                    plan.return_mask,
                    plan.unscale,
                    &plan.ortho,
                )
                .await?;
                let tif_bytes = write_geotiff_typed_f32_chw_with_options(
                    &raw,
                    geobox.width,
                    geobox.height,
                    SampleType::Float32,
                    None,
                    geobox.bounds(),
                    epsg,
                    plan.return_mask,
                    cog.index.nodata.map(f64::from),
                    |v| v,
                    *gt_opts,
                );
                return Ok(EncodedOutput {
                    bytes: tif_bytes,
                    content_type: "image/tiff; application=geotiff",
                    path,
                });
            }

            // 3. Zero-decode JPEG/WebP passthrough + fused single-pass SIMD/GPU XYZ tile fast path
            let raster_fmt = match plan.format {
                TilerOutputFormat::Raster(f) => f,
                TilerOutputFormat::Auto => OutputFormat::Png,
                _ => {
                    return Err(TilerError::BadRequest(
                        "vector output format requires RenderStyle::Vector".into(),
                    ));
                }
            };
            let xyz_tile_style_supported = !matches!(
                plan.style,
                RenderStyle::ExprRgb { .. }
                    | RenderStyle::ExprMulti { .. }
                    | RenderStyle::Pansharpen { .. }
                    | RenderStyle::MultiBand { .. }
                    | RenderStyle::Vector { .. }
            );
            if plan.buffer_px == 0
                && plan.nodata_override.is_none()
                && plan.custom_colormap.is_none()
                && plan.color_formula.is_none()
                && plan.return_mask
                && xyz_tile_style_supported
                && let Some(tile) = match_webmercator_xyz_tile(&geobox)
            {
                let dispatch = TileDispatch {
                    tile,
                    tile_size: geobox.width,
                    style: &plan.style,
                    resample: plan.resample,
                    format: raster_fmt,
                    unscale: plan.unscale,
                };
                let (bytes, path) = ctx
                    .render_tile_style_with_ortho_and_path(&cog, dispatch, &plan.ortho)
                    .await?;
                return Ok(EncodedOutput {
                    bytes,
                    content_type: raster_content_type(raster_fmt),
                    path,
                });
            }

            // 4. General fused CRS bbox fast path (arbitrary CRS, non-square, buffered, rotated)
            let (bytes, path) = render_crs_bbox_style_with_ortho_and_path(
                &ctx,
                std::slice::from_ref(&cog),
                geobox.bounds(),
                &geobox.crs,
                geobox.width,
                geobox.height,
                None,
                &plan.style,
                plan.resample,
                raster_fmt,
                plan.nodata_override,
                plan.custom_colormap.as_ref(),
                plan.color_formula.as_ref(),
                plan.return_mask,
                plan.unscale,
                &plan.ortho,
            )
            .await?;
            Ok(EncodedOutput {
                bytes,
                content_type: raster_content_type(raster_fmt),
                path,
            })
        }
    }

    fn point(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> impl Future<Output = Result<PointResult, TilerError>> + MaybeSend {
        let ctx = Arc::clone(&self.ctx);
        let cog = Arc::clone(&self.cog);
        let opts = opts.clone();
        async move {
            let Some(norm_lon) = normalize_geographic_lon(lon) else {
                return Err(TilerError::NotFound(format!(
                    "point ({lon}, {lat}) is outside dataset bounds"
                )));
            };
            let sampled = sample_cog_points_at_ifd_with_ortho(
                &ctx,
                &cog,
                0,
                &[(norm_lon, lat)],
                None,
                ResampleMode::Nearest,
                opts.unscale,
                opts.nodata_override,
                0,
                &opts.ortho,
            )
            .await?;
            if sampled.in_bounds_points == 0 {
                return Err(TilerError::NotFound(format!(
                    "point ({lon}, {lat}) is outside dataset bounds"
                )));
            }
            let values = sampled
                .values_as_json_rows()
                .into_iter()
                .next()
                .unwrap_or_default()
                .into_iter()
                .map(|v| v.as_f64())
                .collect();
            Ok(PointResult {
                coordinates: [lon, lat],
                values,
                band_names: sampled.band_names,
            })
        }
    }

    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl Future<Output = Result<DatasetStatistics, TilerError>> + MaybeSend {
        let ctx = Arc::clone(&self.ctx);
        let cog = Arc::clone(&self.cog);
        let opts = opts.clone();
        async move {
            let json = compute_statistics_with_options_and_ortho(
                &ctx,
                &cog,
                opts.max_size,
                None,
                opts.unscale,
                opts.nodata_override,
                &opts.stats,
                &opts.ortho,
            )
            .await?;
            let mut bands = BTreeMap::new();
            if let Some(obj) = json.as_object() {
                for (k, v) in obj {
                    bands.insert(k.clone(), json_to_band_stats(v));
                }
            }
            Ok(DatasetStatistics { bands })
        }
    }
}
