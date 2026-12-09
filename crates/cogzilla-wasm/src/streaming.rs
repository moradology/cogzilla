//! Native-grid TIFF streaming. A session pins its opened sources during setup.
//! Each physical block has its own decoder, while each decoded band (including
//! masks) has its own zipper input.
use crate::{RenderOptions, WasmEngine, WasmError};
use cogzilla_tiler::streaming::*;
use cogzilla_tiler::{
    Compression, CrsModel, IfdMeta, OpenedCog, SampleType, lonlat_deg_to_mercator,
};
use serde_json::{Value, json};
use std::sync::Arc;

#[cfg(target_arch = "wasm32")]
pub(crate) mod bindings;
mod session;
use session::Style;
#[cfg(test)]
mod tests;

type Result<T> = std::result::Result<T, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

struct Sources {
    cogs: Vec<Arc<OpenedCog>>,
    options: RenderOptions,
    auto_stretch: bool,
}

impl Sources {
    async fn open(
        engine: &WasmEngine,
        url: &str,
        json: &str,
    ) -> std::result::Result<Self, WasmError> {
        let invalid = |e: serde_json::Error| WasmError::bad_request(e.to_string());
        let mut value: Value = serde_json::from_str(json).map_err(invalid)?;
        let auto_stretch = value
            .as_object_mut()
            .and_then(|v| v.remove("auto_stretch"))
            .map(serde_json::from_value)
            .transpose()
            .map_err(invalid)?
            .unwrap_or(false);
        let options: RenderOptions = serde_json::from_value(value).map_err(invalid)?;
        let mut cogs = Vec::new();
        for uri in std::iter::once(url).chain(options.extra_urls.iter().map(String::as_str)) {
            cogs.push(engine.open_reader(uri).await?.cog);
        }
        Ok(Self {
            cogs,
            options,
            auto_stretch,
        })
    }

    fn style(&self) -> Result<Style> {
        let primary = &self.cogs[0].index;
        if self.auto_stretch && self.options.rescale.is_none() && self.options.rescale_rgb.is_none()
        {
            return Err("global auto-stretch requires an explicit rescale hint".into());
        }
        #[cfg(feature = "mosaic")]
        if self.options.pixel_selection.is_some() {
            return Err("mosaic selection requires fallback".into());
        }
        for (n, cog) in self.cogs.iter().enumerate() {
            let index = &cog.index;
            if !index.has_geo_transform() {
                return Err("missing affine or GCP georeferencing".into());
            }
            CrsModel::from_geo_keys(&index.geo_keys).map_err(err)?;
            if index.ifds.len() != primary.ifds.len() || index.geo_keys != primary.geo_keys {
                return Err("unaligned source CRS or overview pyramid".into());
            }
            for (ifd, base) in index.ifds.iter().zip(primary.ifds.iter()) {
                let (data, mask) = block_specs(cog, ifd, 0)?;
                data.validated_sizes().map_err(err)?;
                if ifd.sample_type.is_complex()
                    || matches!(
                        ifd.sample_type,
                        SampleType::Int64 | SampleType::Uint64 | SampleType::Bool
                    )
                    || !matches!(ifd.photometric, 1 | 2)
                    || !ifd.predictor.is_supported_for(ifd.sample_type)
                {
                    return Err(
                        "unsupported sample layout, photometric interpretation, or predictor"
                            .into(),
                    );
                }
                if ifd.extra_samples.iter().any(|s| *s != 0)
                    && !(ifd.extra_samples == [2]
                        && ifd.samples_per_pixel == 4
                        && ifd.sample_type == SampleType::Uint8
                        && self.cogs.len() == 1)
                {
                    return Err("unsupported alpha layout".into());
                }
                if n > 0 {
                    sampling(base, ifd)?;
                }
                if let (Some(m), Some(mask)) = (&ifd.mask_ifd, mask) {
                    mask.validated_sizes().map_err(err)?;
                    if (m.width, m.height, m.tile_width, m.tile_height)
                        != (ifd.width, ifd.height, ifd.tile_width, ifd.tile_height)
                        || !matches!(m.bits_per_sample, 1 | 8)
                        || !m.predictor.is_supported_for(mask.sample_type)
                    {
                        return Err("unsupported internal mask grid or predictor".into());
                    }
                }
            }
        }
        let base = primary.full_res();
        let count = if self.cogs.len() == 1 {
            cogzilla_tiler::output::data_band_count(base)
        } else {
            if self
                .cogs
                .iter()
                .any(|c| c.index.ifds.iter().any(|i| i.samples_per_pixel != 1))
            {
                return Err("cross-COG streams require single-band sources".into());
            }
            u16::try_from(self.cogs.len()).map_err(err)?
        };
        let style = Style::resolve(&self.options, count, base.extra_samples == [2])?;
        if self.cogs.len() == 1
            && primary.ifds.iter().any(|i| {
                i.samples_per_pixel != base.samples_per_pixel
                    || i.extra_samples != base.extra_samples
            })
        {
            return Err("overview band layouts differ".into());
        }
        Ok(style)
    }

    fn nodata(&self, cog: &OpenedCog) -> Option<f64> {
        self.options
            .nodata
            .or(cog.index.nodata_f64)
            .or(cog.index.nodata.map(f64::from))
    }

    fn plan(&self) -> Value {
        let index = &self.cogs[0].index;
        let style = self.style().and_then(|style| {
            style.validate_pyramid(&self.cogs[0])?;
            Ok(style)
        });
        let tier = style.as_ref().map_or("fallback", Style::tier);
        let nodata = self.nodata(&self.cogs[0]);
        let ifds: Vec<_> = index
            .ifds
            .iter()
            .map(|i| {
                let (bits, format) = sample_tags(i.sample_type);
                let mask = i.mask_ifd.as_ref().map(|m| json!({
                "width": m.width, "height": m.height,
                "tile_width": m.tile_width, "tile_height": m.tile_height,
                "tiles_across": m.tiles_across, "tiles_down": m.tiles_down,
                "bits_per_sample": m.bits_per_sample, "sample_format": 1,
                "samples_per_pixel": 1, "planar_config": 1,
                "compression": m.compression.tiff_code(), "predictor": m.predictor.tiff_code()
            }));
                json!({
                    "width": i.width, "height": i.height,
                    "tile_width": i.tile_width, "tile_height": i.tile_height,
                    "tiles_across": i.tiles_across, "tiles_down": i.tiles_down,
                    "bits_per_sample": bits, "sample_format": format,
                    "samples_per_pixel": i.samples_per_pixel,
                    "planar_config": if i.planar_config == PlanarConfig::Planar { 2 } else { 1 },
                    "compression": i.compression.tiff_code(), "predictor": i.predictor.tiff_code(),
                    "nodata": nodata, "mask_ifd": mask
                })
            })
            .collect();
        json!({
            "streamable": style.is_ok(), "tier": tier, "fallback_reason": style.err(),
            "coarsest_ifd_index": ifds.len().checked_sub(1), "ifds": ifds
        })
    }
}

fn sample_tags(s: SampleType) -> (usize, u8) {
    use SampleType::*;
    let bits = match s {
        Uint1 | Bool => 1,
        Uint4 => 4,
        Uint12 => 12,
        _ => s.bytes_per_sample() * 8,
    };
    (
        bits,
        match s {
            Int8 | Int16 | Int32 | Int64 => 2,
            Float16 | Float32 | Float64 => 3,
            CInt16 | CInt32 => 5,
            CFloat32 | CFloat64 => 6,
            _ => 1,
        },
    )
}

fn compression(c: Compression) -> Result<StreamingCompression> {
    if (c == Compression::Deflate && !cfg!(feature = "deflate"))
        || (c == Compression::Zstd && !cfg!(feature = "zstd"))
    {
        return Err(format!("{c:?} streaming is disabled"));
    }
    StreamingCompression::try_from(c).map_err(err)
}

// Block zero is the largest stored block for a stripped IFD. A session
// supplies its actual index so the final partial strip uses its stored height.
fn block_specs(
    cog: &OpenedCog,
    i: &IfdMeta,
    idx: usize,
) -> Result<(StreamingBlockSpec, Option<StreamingBlockSpec>)> {
    let data = StreamingBlockSpec {
        width: i.tile_width,
        height: i.block_height(u32::try_from(idx).map_err(err)?),
        samples_per_pixel: if i.planar_config == PlanarConfig::Planar {
            1
        } else {
            i.samples_per_pixel
        },
        sample_type: i.sample_type,
        byte_order: cog.index.byte_order,
        predictor: i.predictor,
        compression: compression(i.compression)?,
    };
    let mask = if let Some(m) = &i.mask_ifd {
        Some(StreamingBlockSpec {
            width: m.tile_width,
            height: m.block_height(idx),
            samples_per_pixel: 1,
            sample_type: if m.bits_per_sample == 1 {
                SampleType::Uint1
            } else {
                SampleType::Uint8
            },
            byte_order: cog.index.byte_order,
            predictor: m.predictor,
            compression: compression(m.compression)?,
        })
    } else {
        None
    };
    Ok((data, mask))
}

// Equal corner coordinates plus doubled row vectors establish co-location over
// the entire affine grid, including rotated grids.
fn sampling(base: &IfdMeta, i: &IfdMeta) -> Result<VerticalSampling> {
    let a = base.pixel_to_crs;
    let b = i.pixel_to_crs;
    for ratio in [1, 2] {
        let r = f64::from(ratio);
        if base.width == i.width
            && i.height.checked_mul(ratio) == Some(base.height)
            && base.tile_width == i.tile_width
            && i.tile_height.checked_mul(ratio) == Some(base.tile_height)
            && base.gcp_poly.is_none()
            && i.gcp_poly.is_none()
            && [a.a, a.b * r, a.c, a.d, a.e * r, a.f] == [b.a, b.b, b.c, b.d, b.e, b.f]
        {
            return Ok(if ratio == 1 {
                VerticalSampling::Native
            } else if i.mask_ifd.is_some() || i.tiles_down > 1 {
                VerticalSampling::Nearest2x
            } else {
                VerticalSampling::Bilinear2x
            });
        }
    }
    Err("unaligned source tile grids".into())
}

fn tile_extent(i: &IfdMeta, tx: u32, ty: u32) -> Result<(u32, u32, u32, u32)> {
    if tx >= i.tiles_across || ty >= i.tiles_down {
        return Err("tile coordinate outside IFD".into());
    }
    let x = tx * i.tile_width;
    let y = ty * i.tile_height;
    Ok((
        x,
        y,
        i.tile_width.min(i.width - x),
        i.tile_height.min(i.height - y),
    ))
}

fn ranges(i: &IfdMeta, tx: u32, ty: u32) -> Result<Value> {
    tile_extent(i, tx, ty)?;
    // Decimal offsets preserve every BigTIFF offset when JSON crosses into JS.
    let range = |o: u64, n: u64| -> Result<Value> {
        Ok(json!({"offset":o.to_string(),"byte_count":u32::try_from(n).map_err(err)?}))
    };
    let planes = if i.planar_config == PlanarConfig::Planar {
        i.samples_per_pixel
    } else {
        1
    };
    let data: Vec<_> = (0..planes)
        .map(|b| {
            i.tile_byte_range_checked(tx, ty, b)
                .map(|r| range(r.start, r.len()))
                .transpose()
        })
        .collect::<Result<_>>()?;
    let mask = if let Some(m) = &i.mask_ifd {
        if (m.tile_width, m.tile_height) != (i.tile_width, i.tile_height) {
            return Err("internal mask uses a different tile grid".into());
        }
        m.tile_byte_range_checked(i.tile_index(tx, ty, 0))
            .map(|r| range(r.start, r.len()))
            .transpose()?
    } else {
        None
    };
    Ok(json!({"data":data,"mask":mask}))
}

fn lonlat(crs: &CrsModel, i: &IfdMeta, x: f64, y: f64) -> (f64, f64) {
    let (x, y) = i.pixel_to_crs_pt(x, y);
    crs.to_lonlat_deg(x, y)
}

fn mesh(crs: &CrsModel, i: &IfdMeta, tx: u32, ty: u32, n: Option<u32>) -> Result<Vec<f32>> {
    let (x, y, w, h) = tile_extent(i, tx, ty)?;
    let point = |u: f64, v: f64| {
        let (px, py) = i.pixel_to_crs_pt(
            f64::from(x) + u * f64::from(w),
            f64::from(y) + v * f64::from(h),
        );
        // Geographic coordinates already identify the source world copy, even
        // for a 180-degree step where normalized endpoints are ambiguous.
        if matches!(crs, CrsModel::Geographic) {
            (px, py)
        } else {
            crs.to_lonlat_deg(px, py)
        }
    };
    let n = n.unwrap_or(8).clamp(1, 64);
    let mut out = Vec::with_capacity(((n + 1).pow(2) * 4) as usize);
    let mut previous = vec![0.; n as usize + 1];
    for row in 0..=n {
        for col in 0..=n {
            let u = f64::from(col) / f64::from(n);
            let v = f64::from(row) / f64::from(n);
            let (lon, lat) = point(u, v);
            if !lon.is_finite() || !lat.is_finite() {
                return Err("non-finite mesh projection".into());
            }
            let col = col as usize;
            let above = previous[col];
            let reference = if col > 0 {
                previous[col - 1]
            } else if row > 0 {
                above
            } else {
                lon
            };
            let lon = if matches!(crs, CrsModel::Geographic) || (lon - reference).abs() <= 180. {
                lon
            } else {
                unwrap_lon_near(lon, reference)
            };
            if (col > 0 && (lon - previous[col - 1]).abs() > 180.)
                || (row > 0 && (lon - above).abs() > 180.)
            {
                return Err("longitude discontinuity in tile mesh (possible pole)".into());
            }
            previous[col] = lon;
            let (mx, my) = lonlat_deg_to_mercator(lon, lat);
            out.extend([
                (0.5 + mx / (2.0 * ORIGIN_SHIFT)) as f32,
                (0.5 - my / (2.0 * ORIGIN_SHIFT)) as f32,
                u as f32,
                v as f32,
            ]);
        }
    }
    Ok(out)
}
