//! Conversions from the external `cog-header` crate's parsed index to the `cogzilla-raster` /
//! `cogzilla-codec` vocabulary used throughout cogzilla.
//!
//! `cog-header` is codec-free: it carries its own copies of the small TIFF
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

fn block_layout(v: ch::BlockLayout) -> Result<cc::BlockLayout, TiffError> {
    let (tile_width, tile_height) = v.block_size();
    let sample_type = sample_type(v.sample_type())?;
    let samples_per_pixel = v.samples_per_pixel();
    let planar_config = planar_config(v.planar_config());
    let compression = compression(v.compression())?;
    let predictor = predictor(v.predictor())?;
    let byte_order = byte_order(v.byte_order());
    let photometric = checked_photometric(v.photometric())?;
    let is_stripped = matches!(v.chunking(), ch::Chunking::Strips { .. });
    let ycbcr = v.ycbcr().map(|p| cc::YCbCrParams {
        coefficients: p.coefficients,
        reference_black_white: p.reference_black_white,
    });
    let (extra_samples, jpeg_tables) = v.into_buffers();
    Ok(cc::BlockLayout {
        tile_width,
        tile_height,
        sample_type,
        samples_per_pixel,
        planar_config,
        compression,
        predictor,
        byte_order,
        photometric,
        extra_samples: extra_samples.into_vec(),
        jpeg_tables,
        is_stripped,
        ycbcr,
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

pub(crate) fn geo_keys(v: ch::GeoKeys) -> cr::GeoKeys {
    // `cog-header` and `cogzilla-raster` may resolve `GeoKeys` from different `pure-proj` revisions;
    // the `#[non_exhaustive]` struct is rebuilt field by field from `Default`.
    let mut out = cr::GeoKeys::default();
    out.model_type = v.model_type;
    out.raster_type = v.raster_type;
    out.geographic_type = v.geographic_type;
    out.vertical_type = v.vertical_type;
    out.vertical_units = v.vertical_units;
    out.projected_cs_type = v.projected_cs_type;
    out.projection_code = v.projection_code;
    out.proj_coord_trans = v.proj_coord_trans;
    out.proj_linear_units = v.proj_linear_units;
    out.semi_major_axis = v.semi_major_axis;
    out.semi_minor_axis = v.semi_minor_axis;
    out.inv_flattening = v.inv_flattening;
    out.std_parallel_1 = v.std_parallel_1;
    out.std_parallel_2 = v.std_parallel_2;
    out.nat_origin_long = v.nat_origin_long;
    out.nat_origin_lat = v.nat_origin_lat;
    out.false_easting = v.false_easting;
    out.false_northing = v.false_northing;
    out.center_long = v.center_long;
    out.center_lat = v.center_lat;
    out.scale_at_nat_origin = v.scale_at_nat_origin;
    out.geodetic_datum = v.geodetic_datum;
    out.prime_meridian = v.prime_meridian;
    out.prime_meridian_long = v.prime_meridian_long;
    out.geog_angular_units = v.geog_angular_units;
    out.ellipsoid = v.ellipsoid;
    out.false_origin_long = v.false_origin_long;
    out.false_origin_lat = v.false_origin_lat;
    out.false_origin_easting = v.false_origin_easting;
    out.false_origin_northing = v.false_origin_northing;
    out.center_easting = v.center_easting;
    out.center_northing = v.center_northing;
    out.scale_at_center = v.scale_at_center;
    out.azimuth_angle = v.azimuth_angle;
    out.straight_vert_pole_long = v.straight_vert_pole_long;
    out.rectified_grid_angle = v.rectified_grid_angle;
    out.gt_citation = v.gt_citation;
    out.pcs_citation = v.pcs_citation;
    out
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

fn ifd(v: ch::Ifd, gcp_poly: Option<cr::GcpPoly>) -> Result<IfdMeta, TiffError> {
    let (width, height) = v.size();
    let (tiles_across, tiles_down) = v.tile_grid();
    let planes = match v.layout().planar_config() {
        ch::PlanarConfig::Chunky => 1,
        ch::PlanarConfig::Planar => v.layout().samples_per_pixel(),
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
    let mask_ifd = v.mask().map(mask_ifd).transpose()?.map(Box::new);
    let layout = block_layout(v.into_layout())?;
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
        mask_ifd,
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

/// Convert a parsed `cog-header` index into cogzilla's typed [`CogIndex`], moving owned buffers
/// (bands, palette, tile layouts, RPC) out of `cog-header` without redundant copies.
pub(crate) fn cog_index(v: ch::CogIndex) -> Result<CogIndex, TiffError> {
    let parts = v.into_parts();
    let rpc_unusable = matches!(parts.rpc, ch::RpcState::Invalid);
    let rpc_valid = match parts.rpc {
        ch::RpcState::Valid(r) => Some(r),
        _ => None,
    };
    let full_has_transform = parts.full_res.transform().is_some();
    let (georef, rpc) = match parts.georef {
        ch::GeorefSource::Affine => (Georef::Affine, rpc_valid),
        ch::GeorefSource::Gcp { residual_px } => (Georef::Gcp { residual_px }, rpc_valid),
        // A valid RPC whose tangent affine is singular cannot drive overview selection.
        ch::GeorefSource::Rpc if full_has_transform => (Georef::RpcOnly, rpc_valid),
        ch::GeorefSource::Rpc => (Georef::None { rpc_unusable: true }, None),
        _ => (Georef::None { rpc_unusable }, None),
    };

    // GCP warp: fit from `cog-header`'s already-parsed `tiepoints` into `pure-proj`'s `GcpPoly`
    // (which keeps its coefficients private), then scale per overview.
    let base_poly = if parts
        .full_res
        .transform()
        .and_then(ch::PixelTransform::gcp_poly)
        .is_some()
        && !parts.tiepoints.is_empty()
    {
        let pixel_is_point = parts.geo_keys.raster_type == Some(2);
        cr::fit_gcps(&parts.tiepoints, pixel_is_point)
            .ok()
            .and_then(|fit| fit.into_parts().1)
    } else {
        None
    };

    let (bw, bh) = parts.full_res.size();
    let main_ifd_offset = parts.full_res.offset();
    let mut ifd_offsets = Vec::with_capacity(1 + parts.overviews.len());
    ifd_offsets.push(main_ifd_offset);
    for ov in &parts.overviews {
        ifd_offsets.push(ov.offset());
    }

    let mut ifds_vec = Vec::with_capacity(1 + parts.overviews.len());
    ifds_vec.push(ifd(parts.full_res, base_poly.clone())?);
    for level in parts.overviews {
        let poly = base_poly.as_ref().map(|p| {
            let (w, h) = level.size();
            p.scaled_for_overview(f64::from(bw) / f64::from(w), f64::from(bh) / f64::from(h))
        });
        ifds_vec.push(ifd(level, poly)?);
    }

    // #3255: GDAL_METADATA COLORINTERP overrides take precedence over Photometric/ExtraSamples.
    // E.g. GDAL 3.12 default 4-band UInt8 COGs carry ExtraSamples=[2] alongside
    // <Item name="COLORINTERP" sample="3" role="colorinterp">Undefined</Item>.
    // Clear alpha ExtraSamples entries for any band explicitly declared non-alpha.
    for meta_ifd in &mut ifds_vec {
        let spp = meta_ifd.samples_per_pixel as usize;
        let extra_len = meta_ifd.extra_samples.len();
        if extra_len > 0 && extra_len < spp {
            let base = spp - extra_len;
            let mut changed = false;
            for (pos, es) in meta_ifd.extra_samples.iter_mut().enumerate() {
                if let Some(band) = parts.bands.get(base + pos)
                    && let Some((_, ci)) = band
                        .metadata
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("colorinterp"))
                {
                    let is_alpha = ci.trim().eq_ignore_ascii_case("alpha");
                    if (*es == 1 || *es == 2) && !is_alpha {
                        *es = 0;
                        changed = true;
                    } else if *es == 0 && is_alpha {
                        *es = 2;
                        changed = true;
                    }
                }
            }
            if changed {
                meta_ifd.layout.extra_samples = meta_ifd.extra_samples.clone();
            }
        } else if extra_len == 0 && spp > 1 {
            // Synthesize ExtraSamples when the tag was omitted but GDAL_METADATA explicitly
            // declares COLORINTERP=Alpha on an extra band (#3322).
            let base = match meta_ifd.photometric {
                0 | 1 => 1,
                2 | 6 => 3,
                5 => 4,
                _ => continue,
            };
            if spp > base {
                let mut synthesized = vec![0u16; spp - base];
                let mut found_alpha = false;
                for (pos, es) in synthesized.iter_mut().enumerate() {
                    if let Some(band) = parts.bands.get(base + pos)
                        && let Some((_, ci)) = band
                            .metadata
                            .iter()
                            .find(|(k, _)| k.eq_ignore_ascii_case("colorinterp"))
                        && ci.trim().eq_ignore_ascii_case("alpha")
                    {
                        *es = 2;
                        found_alpha = true;
                    }
                }
                if found_alpha {
                    meta_ifd.extra_samples = synthesized.clone();
                    meta_ifd.layout.extra_samples = synthesized;
                }
            }
        }
    }
    let ifds: Arc<[IfdMeta]> = ifds_vec.into();

    let (nodata_f64, nodata_i64, nodata_u64, nodata_raw) = nodata_views(parts.nodata.as_ref());
    let n_bands = parts.bands.len();
    let mut scales = Vec::with_capacity(n_bands);
    let mut offsets = Vec::with_capacity(n_bands);
    let mut scales_f64 = Vec::with_capacity(n_bands);
    let mut offsets_f64 = Vec::with_capacity(n_bands);
    let mut band_metadata = Vec::with_capacity(n_bands);
    let mut band_descriptions = Vec::with_capacity(n_bands);
    for band in parts.bands {
        scales.push(band.scale as f32);
        offsets.push(band.offset as f32);
        scales_f64.push(band.scale);
        offsets_f64.push(band.offset);
        band_metadata.push(band.metadata);
        band_descriptions.push(band.description);
    }

    Ok(CogIndex {
        byte_order: byte_order(parts.byte_order),
        is_bigtiff: parts.variant == ch::TiffVariant::Big,
        georef,
        rpc: rpc.map(|r| Box::new(rpc_coeffs(r.into_coeffs()))),
        main_ifd_offset,
        known_incompatible_edition: false,
        ifd_offsets,
        nodata: nodata_f64.map(|v| v as f32),
        nodata_f64,
        nodata_i64,
        nodata_u64,
        nodata_raw,
        scales,
        offsets,
        scales_f64,
        offsets_f64,
        band_metadata,
        band_descriptions,
        color_map: parts.color_map.map(Vec::from),
        geo_keys: geo_keys(parts.geo_keys),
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
        E::InvalidHeader { .. } => TiffError::InvalidHeader,
        E::Corrupt { what, .. } => TiffError::Corrupt(what),
        E::LimitExceeded { limit, actual, max } => TiffError::LimitExceeded { limit, actual, max },
        E::InvalidRpc { .. } => TiffError::Corrupt("invalid RPC00B coefficients"),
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
            U::HeterogeneousBands => {
                TiffError::Unsupported("heterogeneous BitsPerSample or SampleFormat across bands")
            }
            U::Predictor(code) => TiffError::UnsupportedPredictor(code),
            U::PredictorForSampleType {
                predictor: p,
                sample_type: st,
            } => TiffError::UnsupportedPredictorForSampleType {
                predictor: p.tiff_code(),
                predictor_name: predictor(p).map_or("unknown", cc::Predictor::name),
                sample_type: sample_type(st).map_or("unknown", cc::sample_type_label),
            },
            U::YCbCr { .. } => TiffError::UnsupportedPhotometric {
                code: 6,
                name: photometric_name(6),
            },
            U::NotTiled => TiffError::NotTiled,
            U::TooFewGcps(n) => TiffError::UnsupportedGcpGeoreferencing(n),
            _ => TiffError::Unsupported("unrecognized cog-header feature"),
        },
        _ => TiffError::Corrupt("unrecognized cog-header error"),
    }
}

#[cfg(test)]
mod tests;
