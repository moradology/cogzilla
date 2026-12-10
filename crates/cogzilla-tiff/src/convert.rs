//! Conversions from the external `cog-header` crate's parsed index to the `cogzilla-raster` /
//! `cogzilla-codec` vocabulary used throughout cogzilla.
//!
//! `cog-header` is codec-free and dependency-free: it carries its own copies of the small TIFF
//! vocabulary (`SampleType`, `Compression`, `Predictor`, ...), exposes metadata through
//! accessors, and leaves codec/photometric support decisions to the caller. This module reads
//! those accessors into cogzilla's flat [`CogIndex`] / [`IfdMeta`] model and applies cogzilla's
//! own support policy (compression codes and photometric interpretations it can render).

use std::sync::Arc;

use cog_header as ch;
use cogzilla_codec as cc;
use cogzilla_raster as cr;

use crate::types::{CogIndex, Georef, IfdMeta, MaskIfdMeta, TiffError, photometric_name};

/// Identity pixel <-> CRS transform used for ungeoreferenced rasters (pixel-space metadata).
const IDENTITY: cr::Affine2D = cr::Affine2D {
    a: 1.0,
    b: 0.0,
    c: 0.0,
    d: 0.0,
    e: 1.0,
    f: 0.0,
};

pub(crate) fn sample_type(v: ch::SampleType) -> Result<cr::SampleType, TiffError> {
    use ch::SampleType as S;
    Ok(match v {
        S::Bool => cr::SampleType::Bool,
        S::Uint1 => cr::SampleType::Uint1,
        S::Uint4 => cr::SampleType::Uint4,
        S::Uint8 => cr::SampleType::Uint8,
        S::Int8 => cr::SampleType::Int8,
        S::Uint12 => cr::SampleType::Uint12,
        S::Uint16 => cr::SampleType::Uint16,
        S::Int16 => cr::SampleType::Int16,
        S::Uint32 => cr::SampleType::Uint32,
        S::Int32 => cr::SampleType::Int32,
        S::Uint64 => cr::SampleType::Uint64,
        S::Int64 => cr::SampleType::Int64,
        S::Float16 => cr::SampleType::Float16,
        S::Float32 => cr::SampleType::Float32,
        S::Float64 => cr::SampleType::Float64,
        S::CInt16 => cr::SampleType::CInt16,
        S::CInt32 => cr::SampleType::CInt32,
        S::CFloat32 => cr::SampleType::CFloat32,
        S::CFloat64 => cr::SampleType::CFloat64,
        _ => return Err(TiffError::Corrupt("unrecognized cog-header sample type")),
    })
}

pub(crate) fn byte_order(v: ch::ByteOrder) -> cc::ByteOrder {
    match v {
        ch::ByteOrder::Little => cc::ByteOrder::Little,
        ch::ByteOrder::Big => cc::ByteOrder::Big,
    }
}

/// Map a block compression, rejecting codes cogzilla has no decoder for.
pub(crate) fn compression(v: ch::Compression) -> Result<cc::Compression, TiffError> {
    use ch::Compression as C;
    Ok(match v {
        C::None => cc::Compression::None,
        C::Lzw => cc::Compression::Lzw,
        C::Jpeg => cc::Compression::Jpeg,
        C::Deflate => cc::Compression::Deflate,
        C::PackBits => cc::Compression::PackBits,
        C::Zstd => cc::Compression::Zstd,
        C::Webp => cc::Compression::Webp,
        C::Jxl => cc::Compression::Jxl,
        C::Lerc => cc::Compression::Lerc,
        C::LercDeflate => cc::Compression::LercDeflate,
        C::LercZstd => cc::Compression::LercZstd,
        other => return Err(TiffError::UnsupportedCompression(other.tiff_code())),
    })
}

pub(crate) fn predictor(v: ch::Predictor) -> Result<cc::Predictor, TiffError> {
    Ok(match v {
        ch::Predictor::None => cc::Predictor::None,
        ch::Predictor::HorizontalInt => cc::Predictor::HorizontalInt,
        ch::Predictor::FloatingPoint => cc::Predictor::FloatingPoint,
        other => return Err(TiffError::UnsupportedPredictor(other.tiff_code())),
    })
}

pub(crate) fn planar_config(v: ch::PlanarConfig) -> cc::PlanarConfig {
    match v {
        ch::PlanarConfig::Chunky => cc::PlanarConfig::Chunky,
        ch::PlanarConfig::Planar => cc::PlanarConfig::Planar,
    }
}

/// Photometric interpretations the renderer converts. Anything else (CIELab, ICCLab, ITULab,
/// CFA, LogL, LogLuv, CMYK, ...) is refused rather than served as mislabelled RGB/gray.
fn checked_photometric(v: ch::Photometric) -> Result<u16, TiffError> {
    let code = v.tiff_code();
    if matches!(code, 0 | 1 | 2 | 3 | 6) {
        Ok(code)
    } else {
        Err(TiffError::UnsupportedPhotometric {
            code,
            name: photometric_name(code),
        })
    }
}

fn block_layout(v: &ch::BlockLayout) -> Result<cc::BlockLayout, TiffError> {
    let (tile_width, tile_height) = v.block_size();
    Ok(cc::BlockLayout {
        tile_width,
        tile_height,
        sample_type: sample_type(v.sample_type())?,
        samples_per_pixel: v.samples_per_pixel(),
        planar_config: planar_config(v.planar_config()),
        compression: compression(v.compression())?,
        predictor: predictor(v.predictor())?,
        byte_order: byte_order(v.byte_order()),
        photometric: checked_photometric(v.photometric())?,
        extra_samples: v.extra_samples().to_vec(),
        jpeg_tables: v.jpeg_tables().map(Box::from),
        is_stripped: matches!(v.chunking(), ch::Chunking::Strips { .. }),
        ycbcr: v.ycbcr().map(|p| cc::YCbCrParams {
            coefficients: p.coefficients,
            reference_black_white: p.reference_black_white,
        }),
    })
}

fn mask_block_layout(v: &ch::MaskBlockLayout) -> Result<cc::MaskBlockLayout, TiffError> {
    let (tile_width, tile_height) = v.block_size();
    Ok(cc::MaskBlockLayout {
        tile_width,
        tile_height,
        bits_per_sample: v.bits_per_sample(),
        compression: compression(v.compression())?,
        predictor: predictor(v.predictor())?,
    })
}

pub(crate) fn affine(v: ch::Affine2D) -> cr::Affine2D {
    cr::Affine2D {
        a: v.a,
        b: v.b,
        c: v.c,
        d: v.d,
        e: v.e,
        f: v.f,
    }
}

pub(crate) fn geo_keys(v: &ch::GeoKeys) -> cr::GeoKeys {
    // Both types are `#[non_exhaustive]`: start from the default and copy every known key.
    let mut g = cr::GeoKeys::default();
    macro_rules! copy {
        ($($f:ident),* $(,)?) => { $( g.$f = v.$f.clone(); )* };
    }
    copy!(
        model_type,
        raster_type,
        geographic_type,
        vertical_type,
        vertical_units,
        projected_cs_type,
        projection_code,
        proj_coord_trans,
        proj_linear_units,
        semi_major_axis,
        semi_minor_axis,
        inv_flattening,
        std_parallel_1,
        std_parallel_2,
        nat_origin_long,
        nat_origin_lat,
        false_easting,
        false_northing,
        center_long,
        center_lat,
        scale_at_nat_origin,
        geodetic_datum,
        prime_meridian,
        prime_meridian_long,
        geog_angular_units,
        ellipsoid,
        false_origin_long,
        false_origin_lat,
        false_origin_easting,
        false_origin_northing,
        center_easting,
        center_northing,
        scale_at_center,
        azimuth_angle,
        straight_vert_pole_long,
        rectified_grid_angle,
        gt_citation,
        pcs_citation,
    );
    g
}

pub(crate) fn rpc_coeffs(v: ch::RpcCoeffs) -> cr::RpcCoeffs {
    cr::RpcCoeffs {
        err_bias: v.err_bias,
        err_rand: v.err_rand,
        line_off: v.line_off,
        samp_off: v.samp_off,
        lat_off: v.lat_off,
        long_off: v.long_off,
        height_off: v.height_off,
        line_scale: v.line_scale,
        samp_scale: v.samp_scale,
        lat_scale: v.lat_scale,
        long_scale: v.long_scale,
        height_scale: v.height_scale,
        line_num_coeff: v.line_num_coeff,
        line_den_coeff: v.line_den_coeff,
        samp_num_coeff: v.samp_num_coeff,
        samp_den_coeff: v.samp_den_coeff,
        pixel_is_area: v.pixel_is_area,
    }
}

/// Linear `(tile_offsets, tile_byte_counts)` tables.
type BlockTables = (Box<[u64]>, Box<[u32]>);

/// Offset/byte-count tables for `tiles_across x tiles_down` blocks (times `planes` for planar
/// layouts), in cogzilla's band-major linear order; sparse blocks are `(0, 0)`.
fn block_tables(
    planes: u16,
    (tiles_across, tiles_down): (u32, u32),
    mut tile: impl FnMut(u32, u32, u16) -> Result<ch::TileLocation, ch::TiffError>,
) -> Result<BlockTables, TiffError> {
    let n = usize::from(planes)
        .checked_mul(tiles_across as usize)
        .and_then(|n| n.checked_mul(tiles_down as usize))
        .ok_or(TiffError::Corrupt("tile table size overflows usize"))?;
    let mut offsets = Vec::with_capacity(n);
    let mut counts = Vec::with_capacity(n);
    for band in 0..planes {
        for ty in 0..tiles_down {
            for tx in 0..tiles_across {
                match tile(tx, ty, band).map_err(tiff_error)? {
                    ch::TileLocation::Data(r) => {
                        offsets.push(r.start());
                        counts.push(
                            u32::try_from(r.len())
                                .map_err(|_| TiffError::Corrupt("tile byte count exceeds u32"))?,
                        );
                    }
                    ch::TileLocation::Sparse => {
                        offsets.push(0);
                        counts.push(0);
                    }
                }
            }
        }
    }
    Ok((offsets.into_boxed_slice(), counts.into_boxed_slice()))
}

fn mask_ifd(v: &ch::MaskIfd) -> Result<MaskIfdMeta, TiffError> {
    let (width, height) = v.size();
    let layout = mask_block_layout(v.layout())?;
    let (tiles_across, tiles_down) = v.tile_grid();
    let (tile_offsets, tile_byte_counts) =
        block_tables(1, (tiles_across, tiles_down), |tx, ty, _| v.tile(tx, ty))?;
    Ok(MaskIfdMeta {
        width,
        height,
        tile_width: layout.tile_width,
        tile_height: layout.tile_height,
        tiles_across,
        tiles_down,
        bits_per_sample: layout.bits_per_sample,
        compression: layout.compression,
        predictor: layout.predictor,
        is_stripped: matches!(v.layout().chunking(), ch::Chunking::Strips { .. }),
        layout,
        tile_offsets,
        tile_byte_counts,
    })
}

fn ifd(v: &ch::Ifd, gcp_poly: Option<cr::GcpPoly>) -> Result<IfdMeta, TiffError> {
    let (width, height) = v.size();
    let layout = block_layout(v.layout())?;
    let (tiles_across, tiles_down) = v.tile_grid();
    let planes = match layout.planar_config {
        cc::PlanarConfig::Chunky => 1,
        cc::PlanarConfig::Planar => layout.samples_per_pixel,
    };
    let (tile_offsets, tile_byte_counts) =
        block_tables(planes, (tiles_across, tiles_down), |tx, ty, b| {
            v.tile(tx, ty, b)
        })?;
    let (pixel_to_crs, crs_to_pixel) = match v.transform() {
        Some(t) => {
            let fwd = affine(t.affine());
            // `PixelTransform` guarantees an invertible affine.
            (fwd, fwd.invert().unwrap_or(IDENTITY))
        }
        None => (IDENTITY, IDENTITY),
    };
    Ok(IfdMeta {
        width,
        height,
        tile_width: layout.tile_width,
        tile_height: layout.tile_height,
        tiles_across,
        tiles_down,
        sample_type: layout.sample_type,
        samples_per_pixel: layout.samples_per_pixel,
        planar_config: layout.planar_config,
        compression: layout.compression,
        predictor: layout.predictor,
        photometric: layout.photometric,
        extra_samples: layout.extra_samples.clone(),
        jpeg_tables: layout.jpeg_tables.clone(),
        mask_ifd: v.mask().map(mask_ifd).transpose()?.map(Box::new),
        is_stripped: layout.is_stripped,
        layout,
        pixel_to_crs,
        crs_to_pixel,
        gcp_poly: gcp_poly.map(Box::new),
        tile_offsets,
        tile_byte_counts,
    })
}

/// cogzilla's `(nodata f64, i64, u64, unparseable raw text)` view of `GDAL_NODATA`.
fn nodata_views(v: Option<&ch::Nodata>) -> (Option<f64>, Option<i64>, Option<u64>, Option<String>) {
    let Some(n) = v else {
        return (None, None, None, None);
    };
    match n.value() {
        None => (None, None, None, Some(n.raw().to_owned())),
        // Integer zero written as "-0" keeps its sign and never gets an unsigned view.
        Some(ch::NodataValue::Int(0)) if n.raw().trim_start().starts_with('-') => {
            (Some(-0.0), Some(0), None, None)
        }
        Some(_) => (n.as_f64(), n.as_i64(), n.as_u64(), None),
    }
}

/// Convert a parsed `cog-header` index into cogzilla's typed [`CogIndex`].
///
/// `tiepoints` is consulted only for GCP-georeferenced rasters: it must return the full-res
/// IFD's `ModelTiepoint` array so the GCP polynomial can be fitted in `cogzilla-raster`'s
/// (`pure-proj`'s) representation, which `cog-header` does not expose.
pub(crate) fn cog_index(
    v: &ch::CogIndex,
    tiepoints: impl FnOnce() -> Option<Vec<f64>>,
) -> Result<CogIndex, TiffError> {
    let full = v.full_res();
    let rpc_valid = v.rpc().valid();
    let (georef, rpc) = match v.georef() {
        ch::GeorefSource::Affine => (Georef::Affine, rpc_valid),
        ch::GeorefSource::Gcp { residual_px } => (Georef::Gcp { residual_px }, rpc_valid),
        // A valid RPC whose tangent affine is singular cannot drive overview selection.
        ch::GeorefSource::Rpc if full.transform().is_some() => (Georef::RpcOnly, rpc_valid),
        ch::GeorefSource::Rpc => (Georef::None { rpc_unusable: true }, None),
        _ => (
            Georef::None {
                rpc_unusable: matches!(v.rpc(), ch::RpcState::Invalid),
            },
            None,
        ),
    };

    // GCP warp: refit from the tiepoints in `pure-proj` (same algorithm as `cog-header`), then
    // scale per overview exactly as `cog-header` scales its own transforms.
    let base_poly = if full
        .transform()
        .and_then(ch::PixelTransform::gcp_poly)
        .is_some()
    {
        let pixel_is_point = v.geo_keys().raster_type == Some(2);
        tiepoints()
            .and_then(|tp| cr::fit_gcps(&tp, pixel_is_point))
            .and_then(|fit| fit.poly().cloned())
    } else {
        None
    };
    let (bw, bh) = full.size();
    let ifds: Arc<[IfdMeta]> = v
        .levels()
        .enumerate()
        .map(|(i, level)| {
            let poly = base_poly.as_ref().map(|p| {
                if i == 0 {
                    p.clone()
                } else {
                    let (w, h) = level.size();
                    p.scaled_for_overview(
                        f64::from(bw) / f64::from(w),
                        f64::from(bh) / f64::from(h),
                    )
                }
            });
            ifd(level, poly)
        })
        .collect::<Result<Vec<_>, _>>()?
        .into();

    let (nodata_f64, nodata_i64, nodata_u64, nodata_raw) = nodata_views(v.nodata());
    let scales_f64: Vec<f64> = v.bands().map(ch::Band::scale).collect();
    let offsets_f64: Vec<f64> = v.bands().map(ch::Band::offset).collect();
    Ok(CogIndex {
        byte_order: byte_order(v.byte_order()),
        is_bigtiff: v.variant() == ch::TiffVariant::Big,
        georef,
        rpc: rpc.map(|r| Box::new(rpc_coeffs(r.coeffs().clone()))),
        main_ifd_offset: full.offset(),
        ifd_offsets: v.levels().map(ch::Ifd::offset).collect(),
        nodata: nodata_f64.map(|v| v as f32),
        nodata_f64,
        nodata_i64,
        nodata_u64,
        nodata_raw,
        scales: scales_f64.iter().map(|&s| s as f32).collect(),
        offsets: offsets_f64.iter().map(|&o| o as f32).collect(),
        scales_f64,
        offsets_f64,
        band_metadata: v.bands().map(|b| b.metadata().to_vec()).collect(),
        band_descriptions: v.bands().map(|b| b.description().to_owned()).collect(),
        color_map: v.color_map().map(<[[u8; 4]]>::to_vec),
        geo_keys: geo_keys(v.geo_keys()),
        ifds,
    })
}

pub(crate) fn tiff_error(v: ch::TiffError) -> TiffError {
    use ch::TiffError as E;
    use ch::Unsupported as U;
    match v {
        E::Truncated {
            required,
            available,
        } => TiffError::NeedMoreBytes {
            required,
            available,
        },
        E::InvalidHeader => TiffError::InvalidHeader,
        E::Corrupt { what, .. } => TiffError::Corrupt(what),
        E::LimitExceeded { limit } => TiffError::Corrupt(limit),
        E::InvalidRpc => TiffError::Corrupt("invalid RPC00B coefficients"),
        E::TileOutOfRange {
            tx,
            ty,
            band,
            tiles_across,
            tiles_down,
            bands,
        } => TiffError::TileOutOfRange {
            tx,
            ty,
            band,
            tiles_across,
            tiles_down,
            bands,
        },
        E::Unsupported(u) => match u {
            U::SampleFormat { format, bits } => TiffError::UnsupportedSampleFormat { format, bits },
            U::HeterogeneousBands => TiffError::Corrupt(
                "heterogeneous BitsPerSample or SampleFormat across bands is not supported",
            ),
            U::Predictor(code) => TiffError::UnsupportedPredictor(code),
            U::PredictorForSampleType {
                predictor: p,
                sample_type: st,
            } => TiffError::UnsupportedPredictorForSampleType {
                predictor: p.tiff_code(),
                predictor_name: predictor(p).map_or("unknown", cc::Predictor::name),
                sample_type: sample_type(st).map_or("unknown", cc::sample_type_label),
            },
            U::YCbCr => TiffError::UnsupportedPhotometric {
                code: 6,
                name: photometric_name(6),
            },
            U::NotTiled => TiffError::NotTiled,
            U::TooFewGcps(n) => TiffError::UnsupportedGcpGeoreferencing(n),
            _ => TiffError::Corrupt("unsupported TIFF feature"),
        },
        _ => TiffError::Corrupt("unrecognized cog-header error"),
    }
}
