//! Thin conversions from the external `cog-header` crate's metadata types to the
//! `cogzilla-raster` / `cogzilla-codec` vocabulary used throughout cogzilla.
//!
//! `cog-header` is codec-free and dependency-free, so it carries its own copies of the small
//! TIFF vocabulary (`SampleType`, `Compression`, `Predictor`, ...) and geo leaf types. Every
//! conversion here is a field-for-field copy.

use std::sync::Arc;

use cog_header as ch;
use cogzilla_codec as cc;
use cogzilla_raster as cr;

use crate::types::{CogIndex, Georef, IfdMeta, MaskIfdMeta, TiffError, TileLocation};

pub(crate) fn sample_type(v: ch::SampleType) -> cr::SampleType {
    use ch::SampleType as S;
    match v {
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
    }
}

pub(crate) fn byte_order(v: ch::ByteOrder) -> cc::ByteOrder {
    match v {
        ch::ByteOrder::Little => cc::ByteOrder::Little,
        ch::ByteOrder::Big => cc::ByteOrder::Big,
    }
}

pub(crate) fn compression(v: ch::Compression) -> cc::Compression {
    use ch::Compression as C;
    match v {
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
    }
}

pub(crate) fn predictor(v: ch::Predictor) -> cc::Predictor {
    match v {
        ch::Predictor::None => cc::Predictor::None,
        ch::Predictor::HorizontalInt => cc::Predictor::HorizontalInt,
        ch::Predictor::FloatingPoint => cc::Predictor::FloatingPoint,
    }
}

pub(crate) fn planar_config(v: ch::PlanarConfig) -> cc::PlanarConfig {
    match v {
        ch::PlanarConfig::Chunky => cc::PlanarConfig::Chunky,
        ch::PlanarConfig::Planar => cc::PlanarConfig::Planar,
    }
}

fn block_layout(v: ch::BlockLayout) -> cc::BlockLayout {
    cc::BlockLayout {
        tile_width: v.tile_width,
        tile_height: v.tile_height,
        sample_type: sample_type(v.sample_type),
        samples_per_pixel: v.samples_per_pixel,
        planar_config: planar_config(v.planar_config),
        compression: compression(v.compression),
        predictor: predictor(v.predictor),
        byte_order: byte_order(v.byte_order),
        photometric: v.photometric,
        extra_samples: v.extra_samples,
        jpeg_tables: v.jpeg_tables,
        is_stripped: v.is_stripped,
        ycbcr: v.ycbcr.map(|p| cc::YCbCrParams {
            coefficients: p.coefficients,
            reference_black_white: p.reference_black_white,
        }),
    }
}

fn mask_block_layout(v: ch::MaskBlockLayout) -> cc::MaskBlockLayout {
    cc::MaskBlockLayout {
        tile_width: v.tile_width,
        tile_height: v.tile_height,
        bits_per_sample: v.bits_per_sample,
        compression: compression(v.compression),
        predictor: predictor(v.predictor),
    }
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

pub(crate) fn geo_keys(v: ch::GeoKeys) -> cr::GeoKeys {
    cr::GeoKeys {
        model_type: v.model_type,
        raster_type: v.raster_type,
        geographic_type: v.geographic_type,
        vertical_type: v.vertical_type,
        vertical_units: v.vertical_units,
        projected_cs_type: v.projected_cs_type,
        projection_code: v.projection_code,
        proj_coord_trans: v.proj_coord_trans,
        proj_linear_units: v.proj_linear_units,
        semi_major_axis: v.semi_major_axis,
        semi_minor_axis: v.semi_minor_axis,
        inv_flattening: v.inv_flattening,
        std_parallel_1: v.std_parallel_1,
        std_parallel_2: v.std_parallel_2,
        nat_origin_long: v.nat_origin_long,
        nat_origin_lat: v.nat_origin_lat,
        false_easting: v.false_easting,
        false_northing: v.false_northing,
        center_long: v.center_long,
        center_lat: v.center_lat,
        scale_at_nat_origin: v.scale_at_nat_origin,
        geodetic_datum: v.geodetic_datum,
        prime_meridian: v.prime_meridian,
        prime_meridian_long: v.prime_meridian_long,
        geog_angular_units: v.geog_angular_units,
        ellipsoid: v.ellipsoid,
        false_origin_long: v.false_origin_long,
        false_origin_lat: v.false_origin_lat,
        false_origin_easting: v.false_origin_easting,
        false_origin_northing: v.false_origin_northing,
        center_easting: v.center_easting,
        center_northing: v.center_northing,
        scale_at_center: v.scale_at_center,
        azimuth_angle: v.azimuth_angle,
        straight_vert_pole_long: v.straight_vert_pole_long,
        rectified_grid_angle: v.rectified_grid_angle,
        gt_citation: v.gt_citation,
        pcs_citation: v.pcs_citation,
    }
}

fn gcp_poly(v: ch::GcpPoly) -> cr::GcpPoly {
    cr::GcpPoly {
        order: v.order,
        u_mean: v.u_mean,
        u_scale: v.u_scale,
        v_mean: v.v_mean,
        v_scale: v.v_scale,
        fwd_x: v.fwd_x,
        fwd_y: v.fwd_y,
        x_mean: v.x_mean,
        x_scale: v.x_scale,
        y_mean: v.y_mean,
        y_scale: v.y_scale,
        inv_c: v.inv_c,
        inv_r: v.inv_r,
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

fn georef(v: ch::Georef) -> Georef {
    match v {
        ch::Georef::Affine => Georef::Affine,
        ch::Georef::Gcp { residual_px } => Georef::Gcp { residual_px },
        ch::Georef::RpcOnly => Georef::RpcOnly,
        ch::Georef::None { rpc_unusable } => Georef::None { rpc_unusable },
    }
}

fn mask_ifd(v: ch::MaskIfdMeta) -> MaskIfdMeta {
    MaskIfdMeta {
        width: v.width,
        height: v.height,
        tile_width: v.tile_width,
        tile_height: v.tile_height,
        tiles_across: v.tiles_across,
        tiles_down: v.tiles_down,
        bits_per_sample: v.bits_per_sample,
        compression: compression(v.compression),
        predictor: predictor(v.predictor),
        is_stripped: v.is_stripped,
        layout: mask_block_layout(v.layout),
        tile_offsets: v.tile_offsets,
        tile_byte_counts: v.tile_byte_counts,
    }
}

fn ifd(v: ch::IfdMeta) -> IfdMeta {
    IfdMeta {
        width: v.width,
        height: v.height,
        tile_width: v.tile_width,
        tile_height: v.tile_height,
        tiles_across: v.tiles_across,
        tiles_down: v.tiles_down,
        sample_type: sample_type(v.sample_type),
        samples_per_pixel: v.samples_per_pixel,
        planar_config: planar_config(v.planar_config),
        compression: compression(v.compression),
        predictor: predictor(v.predictor),
        photometric: v.photometric,
        extra_samples: v.extra_samples,
        jpeg_tables: v.jpeg_tables,
        mask_ifd: v.mask_ifd.map(|m| Box::new(mask_ifd(*m))),
        is_stripped: v.is_stripped,
        layout: block_layout(v.layout),
        pixel_to_crs: affine(v.pixel_to_crs),
        crs_to_pixel: affine(v.crs_to_pixel),
        gcp_poly: v.gcp_poly.map(|p| Box::new(gcp_poly(*p))),
        tile_offsets: v.tile_offsets,
        tile_byte_counts: v.tile_byte_counts,
    }
}

/// Convert a parsed `cog-header` index into cogzilla's typed [`CogIndex`].
pub(crate) fn cog_index(v: ch::CogIndex) -> CogIndex {
    // `Arc<[T]>` cannot be unwrapped into owned elements, so the per-IFD tables are cloned once
    // here (a one-off cost at parse time, not per tile request).
    let ifds: Arc<[IfdMeta]> = v.ifds.iter().cloned().map(ifd).collect();
    CogIndex {
        byte_order: byte_order(v.byte_order),
        is_bigtiff: v.is_bigtiff,
        georef: georef(v.georef),
        rpc: v.rpc.map(|r| Box::new(rpc_coeffs(*r))),
        main_ifd_offset: v.main_ifd_offset,
        ifd_offsets: v.ifd_offsets,
        nodata: v.nodata,
        nodata_f64: v.nodata_f64,
        nodata_i64: v.nodata_i64,
        nodata_u64: v.nodata_u64,
        nodata_raw: v.nodata_raw,
        scales: v.scales,
        offsets: v.offsets,
        scales_f64: v.scales_f64,
        offsets_f64: v.offsets_f64,
        band_metadata: v.band_metadata,
        band_descriptions: v.band_descriptions,
        color_map: v.color_map,
        geo_keys: geo_keys(v.geo_keys),
        ifds,
    }
}

pub(crate) fn tiff_error(v: ch::TiffError) -> TiffError {
    use ch::TiffError as E;
    match v {
        E::NeedMoreBytes { required, available } => TiffError::NeedMoreBytes { required, available },
        E::NeedRange { offset, end } => TiffError::NeedRange { offset, end },
        E::InvalidHeader => TiffError::InvalidHeader,
        E::UnsupportedSampleFormat { format, bits } => TiffError::UnsupportedSampleFormat { format, bits },
        E::UnsupportedCompression(c) => TiffError::UnsupportedCompression(c),
        E::UnsupportedPredictor(p) => TiffError::UnsupportedPredictor(p),
        E::UnsupportedPredictorForSampleType { predictor, predictor_name, sample_type } => {
            TiffError::UnsupportedPredictorForSampleType { predictor, predictor_name, sample_type }
        }
        E::UnsupportedPhotometric { code, name } => TiffError::UnsupportedPhotometric { code, name },
        E::NotTiled => TiffError::NotTiled,
        E::MissingGeoTransform => TiffError::MissingGeoTransform,
        E::UnsupportedGcpGeoreferencing(n) => TiffError::UnsupportedGcpGeoreferencing(n),
        E::Corrupt(msg) => TiffError::Corrupt(msg),
        E::TileOutOfRange { tx, ty, band, tiles_across, tiles_down, bands } => {
            TiffError::TileOutOfRange { tx, ty, band, tiles_across, tiles_down, bands }
        }
        _ => TiffError::Corrupt("unrecognized cog-header error"),
    }
}

#[allow(dead_code)]
pub(crate) fn tile_location(v: ch::TileLocation) -> TileLocation {
    match v {
        ch::TileLocation::Data { offset, len } => TileLocation::Data { offset, len },
        ch::TileLocation::Sparse => TileLocation::Sparse,
    }
}
