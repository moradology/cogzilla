//! DEM fast-path (all-COG) and mixed COG/Zarr plane-based DEM algorithm evaluation.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::CustomColormap;
use cogzilla_proj::CrsModel;
use cogzilla_raster::DemAlgorithm;

use crate::bbox::core::{BboxRenderRequest, render_same_grid_bbox_with_ortho};
use crate::bbox::grid::cogs_share_base_grid;
use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::plan::RenderStyle;

use super::{apply_bool_mask_nan, slot_band_at};

/// When all assets are COGs and `req.style` is `RenderStyle::Dem`, delegate directly to
/// [`render_same_grid_bbox_with_ortho`] after validating and remapping band indices.
pub(crate) async fn try_render_all_cog_dem<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    asset_bands: Option<&[u16]>,
) -> Result<Option<Bytes>, TilerError> {
    let RenderStyle::Dem {
        band_1based,
        algorithm,
        rescale,
        colormap,
        math,
    } = req.style
    else {
        return Ok(None);
    };

    let max_b = cogs.len() as u16;
    let slot_band = |slot: u16| slot_band_at(asset_bands, slot);
    let wanted: Vec<u16> = math
        .as_ref()
        .map_or_else(|| vec![*band_1based], |prog| prog.used_bands.clone());
    for &b in &wanted {
        if b == 0 || b > max_b {
            return Err(TilerError::BadRequest(format!(
                "band {b} out of range (dataset has {max_b} assets)"
            )));
        }
    }
    let (read_cogs, single_dem) = match math {
        None => (
            vec![cogs[(*band_1based - 1) as usize].clone()],
            RenderStyle::Dem {
                band_1based: slot_band(*band_1based),
                algorithm: *algorithm,
                rescale: *rescale,
                colormap: *colormap,
                math: None,
            },
        ),
        Some(prog) => {
            if wanted.is_empty() {
                let first = cogs.first().ok_or_else(|| {
                    TilerError::BadRequest("DEM expression requires at least one asset".into())
                })?;
                (
                    vec![first.clone()],
                    RenderStyle::Dem {
                        band_1based: 1,
                        algorithm: *algorithm,
                        rescale: *rescale,
                        colormap: *colormap,
                        math: Some(prog.clone()),
                    },
                )
            } else {
                let first = &cogs[(wanted[0] - 1) as usize];
                let mut remapped = prog.clone();
                let read_cogs = if wanted
                    .iter()
                    .all(|&b| Arc::ptr_eq(&cogs[(b - 1) as usize], first))
                {
                    remapped.used_bands = wanted.iter().map(|&b| slot_band(b)).collect();
                    vec![first.clone()]
                } else if wanted.iter().all(|&b| slot_band(b) == 1) {
                    let mut read: Vec<Arc<OpenedCog>> = Vec::new();
                    remapped.used_bands = wanted
                        .iter()
                        .map(|&b| {
                            let cog = &cogs[(b - 1) as usize];
                            let at = read
                                .iter()
                                .position(|c| Arc::ptr_eq(c, cog))
                                .unwrap_or_else(|| {
                                    read.push(cog.clone());
                                    read.len() - 1
                                });
                            (at + 1) as u16
                        })
                        .collect();
                    if !cogs_share_base_grid(&read) {
                        return Err(TilerError::BadRequest(
                            "a terrain algorithm over band math reads assets on one grid".into(),
                        ));
                    }
                    read
                } else {
                    return Err(TilerError::BadRequest(
                        "a terrain algorithm over band math reads the bands of one asset, or the first band of several"
                            .into(),
                    ));
                };
                (
                    read_cogs,
                    RenderStyle::Dem {
                        band_1based: 1,
                        algorithm: *algorithm,
                        rescale: *rescale,
                        colormap: *colormap,
                        math: Some(remapped),
                    },
                )
            }
        }
    };
    let dem_req = BboxRenderRequest {
        style: &single_dem,
        ..*req
    };
    let bytes = Box::pin(render_same_grid_bbox_with_ortho(ctx, &read_cogs, &dem_req)).await?;
    Ok(Some(bytes))
}

pub(super) struct DemPlaneParams<'a> {
    pub dem_halo: Option<(DemAlgorithm, usize)>,
    pub dem_poly_keep: Option<&'a [bool]>,
    pub eff_bbox: [f64; 4],
    pub eff_crs: &'a CrsModel,
    pub w: usize,
    pub h: usize,
    pub custom_lut: Option<&'a CustomColormap>,
}

/// Evaluate DEM algorithms directly over halo-padded sampled planes (used when Zarr assets
/// participate in `RenderStyle::Dem`).
pub(super) fn eval_dem_planes<'a>(
    bands: &RenderStyle,
    get_plane: &dyn Fn(u16) -> &'a [f32],
    params: &DemPlaneParams<'_>,
) -> (Option<Vec<f32>>, Option<Vec<u8>>) {
    let DemPlaneParams {
        dem_halo,
        dem_poly_keep,
        eff_bbox,
        eff_crs,
        w,
        h,
        custom_lut,
    } = *params;
    let RenderStyle::Dem {
        band_1based,
        algorithm,
        rescale,
        colormap,
        math,
    } = bands
    else {
        return (None, None);
    };

    let (resolved, halo) =
        dem_halo.unwrap_or((*algorithm, algorithm.halo_pixels().max(1) as usize));
    let rw = w + 2 * halo;
    let rh = h + 2 * halo;
    let base: Vec<f32> = match math {
        Some(prog) => {
            let inputs: Vec<&[f32]> = prog.used_bands.iter().map(|&b| get_plane(b)).collect();
            let mut vals = vec![0.0f32; inputs.len()];
            (0..rw * rh)
                .map(|i| {
                    for (v, p) in vals.iter_mut().zip(&inputs) {
                        *v = p[i];
                    }
                    if vals.iter().any(|v| v.is_nan()) {
                        f32::NAN
                    } else {
                        cogzilla_kernel::band_math_nan_to_num(prog.eval(&vals))
                    }
                })
                .collect()
        }
        None => get_plane(*band_1based).to_vec(),
    };

    let mut dx = ((eff_bbox[2] - eff_bbox[0]) / (w.max(1) as f64))
        .abs()
        .max(1e-12);
    let mut dy = ((eff_bbox[3] - eff_bbox[1]) / (h.max(1) as f64))
        .abs()
        .max(1e-12);
    if eff_crs.is_geographic() {
        let (mx, my) = cogzilla_proj::Ellipsoid::WGS84
            .meters_per_degree(0.5 * (eff_bbox[1] + eff_bbox[3]));
        dx = (dx * mx).max(1e-6);
        dy = (dy * my).max(1e-6);
    } else if resolved.uses_ground_meters() && matches!(eff_crs, CrsModel::Epsg3857) {
        let c = cogzilla_proj::mercator_cos_lat(0.5 * (eff_bbox[1] + eff_bbox[3]));
        dx = (dx * c).max(1e-6);
        dy = (dy * c).max(1e-6);
    }

    if resolved.is_colorized_rgba() {
        let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
        let lut_rgb = &colormap.lut().rgb;
        let mut rgba_out = vec![0u8; w * h * 4];
        let sr_style = cogzilla_kernel::ShadedReliefStyle {
            min_val: rescale.0,
            inv_range: inv,
            lut_rgb,
            custom: custom_lut,
            alg: resolved,
        };
        if resolved.uses_horizon_lighting() {
            let all_fin = base.iter().all(|v| v.is_finite());
            let h_rgba = cogzilla_kernel::eval_shaded_relief_horizon_plane(
                &base,
                cogzilla_kernel::HorizonPlaneGrid {
                    w,
                    h,
                    halo,
                    dx_m: dx as f32,
                    dy_m: dy as f32,
                },
                sr_style,
                all_fin,
            );
            for (idx, px) in h_rgba.into_iter().enumerate() {
                if dem_poly_keep.is_some_and(|k| !k[idx]) {
                    continue;
                }
                rgba_out[idx * 4..idx * 4 + 4].copy_from_slice(&px);
            }
        } else {
            for row in 0..h {
                let r0 = (row + halo - 1) * rw;
                let r1 = (row + halo) * rw;
                let r2 = (row + halo + 1) * rw;
                for col in 0..w {
                    let idx = row * w + col;
                    if dem_poly_keep.is_some_and(|k| !k[idx]) {
                        continue;
                    }
                    let cx = col + halo;
                    let px = cogzilla_kernel::eval_shaded_relief_pixel(
                        [
                            base[r0 + cx],
                            base[r1 + cx - 1],
                            base[r1 + cx],
                            base[r1 + cx + 1],
                            base[r2 + cx],
                        ],
                        sr_style,
                    );
                    rgba_out[idx * 4..idx * 4 + 4].copy_from_slice(&px);
                }
            }
        }
        (None, Some(rgba_out))
    } else if resolved.is_horizon() {
        let mut out = cogzilla_kernel::eval_horizon_plane(
            &base, w, h, halo, dx as f32, dy as f32, resolved,
        );
        if let Some(keep) = dem_poly_keep {
            apply_bool_mask_nan(&mut out, keep);
        }
        (Some(out), None)
    } else if let DemAlgorithm::Tpi {
        radius, normalize, ..
    } = resolved
        && radius > 1
    {
        let mut out = cogzilla_kernel::eval_tpi_windowed(&base, w, h, halo);
        if normalize {
            let inv_r = (1.0 / ((radius as f64) * (0.5 * (dx + dy)).max(1e-9))) as f32;
            for v in &mut out {
                *v *= inv_r;
            }
        }
        if let Some(keep) = dem_poly_keep {
            apply_bool_mask_nan(&mut out, keep);
        }
        (Some(out), None)
    } else {
        let inv_dx = (1.0 / dx) as f32;
        let inv_dy = (1.0 / dy) as f32;
        let mut out = vec![f32::NAN; w * h];
        for row in 0..h {
            let r0 = (row + halo - 1) * rw;
            let r1 = (row + halo) * rw;
            let r2 = (row + halo + 1) * rw;
            for col in 0..w {
                let idx = row * w + col;
                if dem_poly_keep.is_some_and(|k| !k[idx]) {
                    continue;
                }
                let stencil =
                    cogzilla_kernel::DemStencil3x3::from_ring(&base, r0, r1, r2, col + halo);
                out[idx] = cogzilla_kernel::eval_dem_stencil(stencil, inv_dx, inv_dy, resolved);
            }
        }
        (Some(out), None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bbox::mixed_grid::{
        MixedPlanesEncodeParams, evaluate_and_encode_mixed_planes, le_bytes_to_f32_vec,
    };
    use crate::ortho::OrthoOptions;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::{ColormapName, ExprProgram, OutputFormat, ResampleMode};
    use cogzilla_raster::{CurvatureKind, OpennessKind, SampleType};
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
    };
    use cogzilla_zonal::PolygonMask;

    fn make_f32_cog_bytes(
        w: u32,
        h: u32,
        bbox: [f64; 4],
        epsg: u16,
        planes: &[Vec<f32>],
    ) -> Vec<u8> {
        let mut raw = Vec::with_capacity(planes.len() * (w * h * 4) as usize);
        for plane in planes {
            assert_eq!(plane.len(), (w * h) as usize);
            for &v in plane {
                raw.extend_from_slice(&v.to_le_bytes());
            }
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

    fn make_ramp_plane(w: usize, h: usize, x_slope: f32, y_slope: f32, offset: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(w * h);
        for r in 0..h {
            for c in 0..w {
                out.push(offset + x_slope * (c as f32) + y_slope * (r as f32));
            }
        }
        out
    }

    fn make_req<'a>(
        bbox: [f64; 4],
        dst_crs: &'a CrsModel,
        width: u32,
        height: u32,
        style: &'a RenderStyle,
        format: OutputFormat,
        ortho: &'a OrthoOptions,
    ) -> BboxRenderRequest<'a> {
        BboxRenderRequest {
            bbox,
            dst_crs,
            native_preview: false,
            width,
            height,
            poly_mask: None,
            style,
            resample: ResampleMode::Nearest,
            format,
            nodata_override: None,
            custom_lut: None,
            color_formula: None,
            return_mask: false,
            unscale: false,
            ortho,
        }
    }

    #[tokio::test]
    async fn try_render_all_cog_dem_returns_none_for_non_dem_styles() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 8.0, 8.0];
        store.insert(
            "mem://dem_flat.tif",
            make_f32_cog_bytes(8, 8, bbox, 4326, &[vec![100.0; 64]]),
        );
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog("mem://dem_flat.tif").await.unwrap();
        let crs = CrsModel::Geographic;
        let ortho = OrthoOptions::default();

        let styles = [
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 255.0),
                colormap: ColormapName::Grayscale,
            },
            RenderStyle::Terrain {
                band_1based: 1,
                algorithm: DemAlgorithm::TerrainRgb { nodata_height: None },
                math: None,
            },
            RenderStyle::Rgb {
                bands_1based: [1, 1, 1],
                rescale_min: [0.0; 3],
                rescale_max: [255.0; 3],
            },
        ];

        for style in &styles {
            let req = make_req(bbox, &crs, 4, 4, style, OutputFormat::RawF32, &ortho);
            let res = try_render_all_cog_dem(&ctx, std::slice::from_ref(&cog), &req, None)
                .await
                .unwrap();
            assert!(res.is_none(), "expected Ok(None) for non-DEM style");
        }
    }

    #[tokio::test]
    async fn try_render_all_cog_dem_validates_band_bounds_and_empty_cogs() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 8.0, 8.0];
        store.insert(
            "mem://dem_b1.tif",
            make_f32_cog_bytes(8, 8, bbox, 4326, &[vec![10.0; 64]]),
        );
        store.insert(
            "mem://dem_b2.tif",
            make_f32_cog_bytes(8, 8, bbox, 4326, &[vec![20.0; 64]]),
        );
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let c1 = ctx.open_cog("mem://dem_b1.tif").await.unwrap();
        let c2 = ctx.open_cog("mem://dem_b2.tif").await.unwrap();
        let crs = CrsModel::Geographic;
        let ortho = OrthoOptions::default();

        // Empty cogs with band 1 -> BadRequest
        let dem_b1 = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Terrain,
            math: None,
        };
        let err = try_render_all_cog_dem(
            &ctx,
            &[],
            &make_req(bbox, &crs, 4, 4, &dem_b1, OutputFormat::RawF32, &ortho),
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");

        // band_1based == 0 and band_1based > cogs.len() -> BadRequest
        for bad_band in [0u16, 3u16] {
            let style = RenderStyle::Dem {
                band_1based: bad_band,
                algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
                rescale: (0.0, 90.0),
                colormap: ColormapName::Terrain,
                math: None,
            };
            let err = try_render_all_cog_dem(
                &ctx,
                &[c1.clone(), c2.clone()],
                &make_req(bbox, &crs, 4, 4, &style, OutputFormat::RawF32, &ortho),
                None,
            )
            .await
            .unwrap_err();
            assert!(matches!(err, TilerError::BadRequest(_)), "band {bad_band}: {err:?}");
        }

        // Band math referencing out-of-range band b3 -> BadRequest
        let math_oob = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Terrain,
            math: Some(ExprProgram::compile("b1 + b3").unwrap()),
        };
        let err = try_render_all_cog_dem(
            &ctx,
            &[c1, c2],
            &make_req(bbox, &crs, 4, 4, &math_oob, OutputFormat::RawF32, &ortho),
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");
    }

    #[tokio::test]
    async fn try_render_all_cog_dem_single_band_remapping_formats_nodata_and_poly_mask() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 8.0, 8.0];
        let flat = vec![50.0f32; 64];
        let ramp8 = make_ramp_plane(8, 8, 10.0, 0.0, 0.0);
        let ramp4 = make_ramp_plane(4, 4, 20.0, 0.0, 0.0);

        store.insert(
            "mem://dem_flat8.tif",
            make_f32_cog_bytes(8, 8, bbox, 4326, std::slice::from_ref(&flat)),
        );
        store.insert(
            "mem://dem_ramp4.tif",
            make_f32_cog_bytes(4, 4, bbox, 4326, &[ramp4]),
        );
        // 2-band COG: band 1 = flat, band 2 = east-sloping ramp
        store.insert(
            "mem://dem_2band.tif",
            make_f32_cog_bytes(8, 8, bbox, 4326, &[flat, ramp8]),
        );

        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let c_flat8 = ctx.open_cog("mem://dem_flat8.tif").await.unwrap();
        let c_ramp4 = ctx.open_cog("mem://dem_ramp4.tif").await.unwrap();
        let c_2band = ctx.open_cog("mem://dem_2band.tif").await.unwrap();
        let crs = CrsModel::Geographic;
        let ortho = OrthoOptions::default();

        // 1. Mixed-grid stack [flat8 (8x8), ramp4 (4x4)]: selecting band_1based=2 renders ramp4 cleanly.
        let slope_b2 = RenderStyle::Dem {
            band_1based: 2,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Terrain,
            math: None,
        };
        let raw = try_render_all_cog_dem(
            &ctx,
            &[c_flat8.clone(), c_ramp4],
            &make_req(bbox, &crs, 4, 4, &slope_b2, OutputFormat::RawF32, &ortho),
            None,
        )
        .await
        .unwrap()
        .expect("should render DEM");
        let vals = le_bytes_to_f32_vec(&raw, 16);
        // 10 m / 1 deg (~111.3 km) -> ~0.00516 deg slope
        assert!(
            vals.iter().all(|&v| v.is_finite() && (0.003..0.008).contains(&v)),
            "expected ~0.00516 deg slope from ramp asset 2, got {vals:?}"
        );

        // 2. Single 2-band COG duplicated with asset_bands=[1, 2]:
        //    band_1based=1 -> band 1 (flat -> slope == 0), band_1based=2 -> band 2 (ramp -> slope > 1)
        let dup = [c_2band.clone(), c_2band];
        let asset_bands = [1u16, 2];
        let slope_b1 = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Terrain,
            math: None,
        };
        let raw_flat = try_render_all_cog_dem(
            &ctx,
            &dup,
            &make_req(bbox, &crs, 4, 4, &slope_b1, OutputFormat::RawF32, &ortho),
            Some(&asset_bands),
        )
        .await
        .unwrap()
        .unwrap();
        let flat_vals = le_bytes_to_f32_vec(&raw_flat, 16);
        assert!(
            flat_vals.iter().all(|&v| v.is_finite() && v.abs() < 1e-4),
            "band 1 is flat, expected ~0 slope, got {flat_vals:?}"
        );

        let raw_ramp = try_render_all_cog_dem(
            &ctx,
            &dup,
            &make_req(bbox, &crs, 4, 4, &slope_b2, OutputFormat::RawF32, &ortho),
            Some(&asset_bands),
        )
        .await
        .unwrap()
        .unwrap();
        let ramp_vals = le_bytes_to_f32_vec(&raw_ramp, 16);
        assert!(
            ramp_vals.iter().all(|&v| v.is_finite() && (0.003..0.008).contains(&v)),
            "band 2 is sloped, expected ~0.00516 deg slope, got {ramp_vals:?}"
        );

        // 3. Output formats: Npy, RawRgba, Png
        let npy = try_render_all_cog_dem(
            &ctx,
            &dup,
            &make_req(bbox, &crs, 4, 4, &slope_b2, OutputFormat::Npy, &ortho),
            Some(&asset_bands),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(npy.starts_with(b"\x93NUMPY"));

        let rgba = try_render_all_cog_dem(
            &ctx,
            &dup,
            &make_req(bbox, &crs, 4, 4, &slope_b2, OutputFormat::RawRgba, &ortho),
            Some(&asset_bands),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(rgba.len(), 16 * 4);
        assert!(rgba.chunks_exact(4).all(|px| px[3] == 255));

        let png = try_render_all_cog_dem(
            &ctx,
            &dup,
            &make_req(bbox, &crs, 4, 4, &slope_b2, OutputFormat::Png, &ortho),
            Some(&asset_bands),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 4. nodata_override matching flat value masks entire output to NaN
        let mut req_nd = make_req(bbox, &crs, 4, 4, &slope_b1, OutputFormat::RawF32, &ortho);
        req_nd.nodata_override = Some(50.0);
        let raw_nd = try_render_all_cog_dem(&ctx, &[c_flat8], &req_nd, None)
            .await
            .unwrap()
            .unwrap();
        let nd_vals = le_bytes_to_f32_vec(&raw_nd, 16);
        assert!(
            nd_vals.iter().all(|v| v.is_nan()),
            "expected all NaN with nodata_override=50.0, got {nd_vals:?}"
        );

        // 5. Polygon mask covering bottom-left quadrant [0, 0, 4, 4] masks outside pixels to NaN
        let (poly_mask, _) = PolygonMask::from_geojson(&serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
        }))
        .expect("valid polygon");
        let mut req_poly = make_req(bbox, &crs, 4, 4, &slope_b2, OutputFormat::RawF32, &ortho);
        req_poly.poly_mask = Some(&poly_mask);
        let raw_poly = try_render_all_cog_dem(&ctx, &dup, &req_poly, Some(&asset_bands))
            .await
            .unwrap()
            .unwrap();
        let poly_vals = le_bytes_to_f32_vec(&raw_poly, 16);
        // Row 0 is y in [6, 8] (outside polygon); row 3, col 0 is x in [0, 2], y in [0, 2] (inside).
        assert!(poly_vals[0].is_nan(), "outside polygon must be NaN");
        assert!(poly_vals[3 * 4].is_finite(), "inside polygon must be finite");
    }

    #[tokio::test]
    async fn try_render_all_cog_dem_band_math_single_asset_shared_grid_and_error_cases() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 8.0, 8.0];
        let ramp_a = make_ramp_plane(8, 8, 10.0, 0.0, 0.0);
        let ramp_b = make_ramp_plane(8, 8, 5.0, 0.0, 100.0);
        let flat = vec![100.0f32; 64];
        let coarse = make_ramp_plane(4, 4, 10.0, 0.0, 0.0);

        store.insert(
            "mem://math_multi.tif",
            make_f32_cog_bytes(8, 8, bbox, 4326, &[flat, ramp_a.clone()]),
        );
        store.insert(
            "mem://math_c1.tif",
            make_f32_cog_bytes(8, 8, bbox, 4326, &[ramp_a]),
        );
        store.insert(
            "mem://math_c2.tif",
            make_f32_cog_bytes(8, 8, bbox, 4326, &[ramp_b]),
        );
        store.insert(
            "mem://math_coarse.tif",
            make_f32_cog_bytes(4, 4, bbox, 4326, &[coarse]),
        );

        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let multi = ctx.open_cog("mem://math_multi.tif").await.unwrap();
        let c1 = ctx.open_cog("mem://math_c1.tif").await.unwrap();
        let c2 = ctx.open_cog("mem://math_c2.tif").await.unwrap();
        let c_coarse = ctx.open_cog("mem://math_coarse.tif").await.unwrap();
        let crs = CrsModel::Geographic;
        let ortho = OrthoOptions::default();

        // Case A: All wanted slots point to the same Arc<OpenedCog> (multi-band asset)
        let style_sub = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Terrain,
            math: Some(ExprProgram::compile("b2 - b1").unwrap()),
        };
        let raw_single = try_render_all_cog_dem(
            &ctx,
            &[multi.clone(), multi.clone()],
            &make_req(bbox, &crs, 4, 4, &style_sub, OutputFormat::RawF32, &ortho),
            Some(&[1, 2]),
        )
        .await
        .unwrap()
        .unwrap();
        let vals_single = le_bytes_to_f32_vec(&raw_single, 16);
        assert!(
            vals_single.iter().all(|&v| v.is_finite() && (0.003..0.008).contains(&v)),
            "Case A (single multi-band asset) expected ~0.00516 deg slope, got {vals_single:?}"
        );

        // Case B: Distinct Arc<OpenedCog>s sharing the same base grid with slot_band == 1
        // Also tests deduplication when c1 appears in slots 1 and 3 alongside c2 in slot 2.
        let style_sum3 = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Terrain,
            math: Some(ExprProgram::compile("b1 + b2 + b3").unwrap()),
        };
        let raw_shared = try_render_all_cog_dem(
            &ctx,
            &[c1.clone(), c2.clone(), c1.clone()],
            &make_req(bbox, &crs, 4, 4, &style_sum3, OutputFormat::RawF32, &ortho),
            Some(&[1, 1, 1]),
        )
        .await
        .unwrap()
        .unwrap();
        let vals_shared = le_bytes_to_f32_vec(&raw_shared, 16);
        // 25 m / 1 deg (~111.3 km) -> ~0.0129 deg slope
        assert!(
            vals_shared.iter().all(|&v| v.is_finite() && (0.010..0.016).contains(&v)),
            "Case B (shared base grid + dedup) expected ~0.0129 deg slope, got {vals_shared:?}"
        );

        // Case B error: Distinct COGs on differing base grids -> BadRequest
        let style_add = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Terrain,
            math: Some(ExprProgram::compile("b1 + b2").unwrap()),
        };
        let err_grid = try_render_all_cog_dem(
            &ctx,
            &[c1.clone(), c_coarse],
            &make_req(bbox, &crs, 4, 4, &style_add, OutputFormat::RawF32, &ortho),
            None,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&err_grid, TilerError::BadRequest(msg) if msg.contains("one grid")),
            "expected differing-grid BadRequest, got {err_grid:?}"
        );

        // Case C error: Distinct COGs where a slot requests band != 1 -> BadRequest
        let err_band = try_render_all_cog_dem(
            &ctx,
            &[c1, c2],
            &make_req(bbox, &crs, 4, 4, &style_add, OutputFormat::RawF32, &ortho),
            Some(&[1, 2]),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&err_band, TilerError::BadRequest(msg) if msg.contains("first band of several")),
            "expected multi-asset non-band-1 BadRequest, got {err_band:?}"
        );
    }

    #[test]
    fn eval_dem_planes_non_dem_stencil_algorithms_band_math_nan_and_poly_mask() {
        let utm = CrsModel::from_epsg(32610).unwrap();
        let (w, h, halo) = (4usize, 4usize, 1usize);
        let (rw, rh) = (w + 2 * halo, h + 2 * halo);
        // Projected 1m x 1m pixels: bbox [0, 0, 4, 4] -> dx = 1.0, dy = 1.0
        let bbox = [0.0, 0.0, 4.0, 4.0];

        // 1. Non-DEM styles return (None, None)
        let flat = vec![10.0f32; rw * rh];
        let get_flat = |_: u16| flat.as_slice();
        let base_params = DemPlaneParams {
            dem_halo: None,
            dem_poly_keep: None,
            eff_bbox: bbox,
            eff_crs: &utm,
            w,
            h,
            custom_lut: None,
        };
        let non_dem = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        assert_eq!(eval_dem_planes(&non_dem, &get_flat, &base_params), (None, None));

        // 2. Slope on z = x (dz/dx = 1, dz/dy = 0): exact 45 degrees; z_factor=2 -> atan(2)
        let ramp_east = make_ramp_plane(rw, rh, 1.0, 0.0, 0.0);
        let get_east = |_: u16| ramp_east.as_slice();
        let slope1 = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let (out_s1, rgba_s1) = eval_dem_planes(&slope1, &get_east, &base_params);
        assert!(rgba_s1.is_none());
        let s1 = out_s1.unwrap();
        assert_eq!(s1.len(), w * h);
        assert!(
            s1.iter().all(|&v| (v - 45.0).abs() < 1e-3),
            "expected 45 deg slope, got {s1:?}"
        );

        let slope2 = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 2.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let expected_s2 = 2.0f32.atan().to_degrees();
        let s2 = eval_dem_planes(&slope2, &get_east, &base_params).0.unwrap();
        assert!(
            s2.iter().all(|&v| (v - expected_s2).abs() < 1e-3),
            "expected {expected_s2} deg, got {s2:?}"
        );

        // 3. Aspect on plane sloping downward to the east (z = -x -> aspect = 90 deg)
        let down_east = make_ramp_plane(rw, rh, -1.0, 0.0, 100.0);
        let aspect_style = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Aspect,
            rescale: (0.0, 360.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let asp = eval_dem_planes(&aspect_style, &|_| down_east.as_slice(), &base_params)
            .0
            .unwrap();
        assert!(
            asp.iter().all(|&v| (v - 90.0).abs() < 1e-3),
            "expected 90 deg aspect, got {asp:?}"
        );

        // 4. Hillshade & MultidirectionalHillshade produce finite values in [0, 255]
        for alg in [
            DemAlgorithm::Hillshade {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
            },
            DemAlgorithm::MultidirectionalHillshade {
                altitude_deg: 45.0,
                z_factor: 1.0,
            },
        ] {
            let st = RenderStyle::Dem {
                band_1based: 1,
                algorithm: alg,
                rescale: (0.0, 255.0),
                colormap: ColormapName::Grayscale,
                math: None,
            };
            let hs = eval_dem_planes(&st, &get_east, &base_params).0.unwrap();
            assert!(
                hs.iter().all(|&v| v.is_finite() && (0.0..=255.0).contains(&v)),
                "hillshade out of range for {alg:?}: {hs:?}"
            );
        }

        // 5. 3x3 stencil TRI, Roughness, and TPI(radius=1): flat -> 0, center spike -> positive
        let mut spike = vec![0.0f32; rw * rh];
        spike[(1 + halo) * rw + (1 + halo)] = 10.0; // output pixel (row=1, col=1) -> idx 5
        for alg in [
            DemAlgorithm::Tri { normalize: false },
            DemAlgorithm::Tri { normalize: true },
            DemAlgorithm::Roughness { normalize: false },
            DemAlgorithm::Roughness { normalize: true },
            DemAlgorithm::Tpi {
                radius: 1,
                radius_m: None,
                normalize: false,
            },
            DemAlgorithm::Tpi {
                radius: 1,
                radius_m: None,
                normalize: true,
            },
        ] {
            let st = RenderStyle::Dem {
                band_1based: 1,
                algorithm: alg,
                rescale: (0.0, 10.0),
                colormap: ColormapName::Grayscale,
                math: None,
            };
            let flat_out = eval_dem_planes(&st, &get_flat, &base_params).0.unwrap();
            assert!(
                flat_out.iter().all(|&v| v.abs() < 1e-5),
                "flat plane should be 0 for {alg:?}, got {flat_out:?}"
            );
            let spike_out = eval_dem_planes(&st, &|_| spike.as_slice(), &base_params)
                .0
                .unwrap();
            assert!(
                spike_out[5] > 0.0,
                "spike center should be > 0 for {alg:?}, got {}",
                spike_out[5]
            );
        }

        // 6. Band math with NaN propagation and band_math_nan_to_num (0/0 -> 0.0 -> flat slope 0.0)
        let mut p1 = make_ramp_plane(rw, rh, 0.5, 0.0, 0.0);
        let p2 = make_ramp_plane(rw, rh, 0.5, 0.0, 0.0);
        p1[(halo) * rw + halo] = f32::NAN; // output pixel (0, 0)
        let get_pair = |b: u16| if b == 1 { p1.as_slice() } else { p2.as_slice() };
        let slope_math = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Grayscale,
            math: Some(ExprProgram::compile("b1 + b2").unwrap()),
        };
        let math_out = eval_dem_planes(&slope_math, &get_pair, &base_params)
            .0
            .unwrap();
        assert!(math_out[0].is_nan(), "NaN in b1 must propagate to output pixel 0");
        // Far corner (row=3, col=3 -> idx 15) is unaffected by NaN at (0,0) and has slope 1.0 -> 45 deg
        assert!((math_out[15] - 45.0).abs() < 1e-3);

        // Division 0/0 with finite inputs converts via band_math_nan_to_num -> 0.0 -> flat slope 0.0
        let zeros = vec![0.0f32; rw * rh];
        let slope_div0 = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Grayscale,
            math: Some(ExprProgram::compile("b1 / b1").unwrap()),
        };
        let div0_out = eval_dem_planes(&slope_div0, &|_| zeros.as_slice(), &base_params)
            .0
            .unwrap();
        assert!(div0_out.iter().all(|&v| v.is_finite() && v.abs() < 1e-5));

        // 7. dem_poly_keep masks out false pixels to NaN
        let mut keep = vec![true; w * h];
        keep[2] = false;
        keep[7] = false;
        let masked_params = DemPlaneParams {
            dem_poly_keep: Some(&keep),
            ..base_params
        };
        let masked_out = eval_dem_planes(&slope1, &get_east, &masked_params).0.unwrap();
        assert!(masked_out[2].is_nan());
        assert!(masked_out[7].is_nan());
        assert!((masked_out[0] - 45.0).abs() < 1e-3);

        // 8. Degenerate zero-span bbox does not panic or yield NaN
        let deg_params = DemPlaneParams {
            eff_bbox: [5.0, 5.0, 5.0, 5.0],
            ..base_params
        };
        let deg_out = eval_dem_planes(&slope1, &get_flat, &deg_params).0.unwrap();
        assert!(deg_out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn eval_dem_planes_ground_meters_scaling_across_crs_models() {
        let (w, h, halo) = (4usize, 4usize, 1usize);
        let (rw, rh) = (w + 2 * halo, h + 2 * halo);
        // Parabolic bowl z = (c - 3)^2 + (r - 3)^2 has constant positive Laplacian (mean curvature)
        let mut bowl = Vec::with_capacity(rw * rh);
        for r in 0..rh {
            for c in 0..rw {
                let x = (c as f32) - 3.0;
                let y = (r as f32) - 3.0;
                bowl.push(100.0 * (x * x + y * y));
            }
        }
        let get_bowl = |_: u16| bowl.as_slice();
        let curv_style = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Curvature {
                kind: CurvatureKind::Mean,
                z_factor: 1.0,
            },
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };

        // 1. Projected UTM (dx = dy = 100 m) vs Web Mercator at equator (y in [-200, 200], cos_lat ≈ 1.0)
        let utm = CrsModel::from_epsg(32610).unwrap();
        let c_utm = eval_dem_planes(
            &curv_style,
            &get_bowl,
            &DemPlaneParams {
                dem_halo: None,
                dem_poly_keep: None,
                eff_bbox: [0.0, 0.0, 400.0, 400.0],
                eff_crs: &utm,
                w,
                h,
                custom_lut: None,
            },
        )
        .0
        .unwrap();

        let c_3857_eq = eval_dem_planes(
            &curv_style,
            &get_bowl,
            &DemPlaneParams {
                dem_halo: None,
                dem_poly_keep: None,
                eff_bbox: [0.0, -200.0, 400.0, 200.0],
                eff_crs: &CrsModel::Epsg3857,
                w,
                h,
                custom_lut: None,
            },
        )
        .0
        .unwrap();
        assert!(c_utm[5].is_finite() && c_utm[5].abs() > 0.0);
        assert!(
            (c_utm[5] - c_3857_eq[5]).abs() < 1e-4,
            "3857 at equator ({}) should match projected UTM ({})",
            c_3857_eq[5],
            c_utm[5]
        );

        // 2. Web Mercator at high latitude (y ≈ 6_000_000 m, cos_lat < 1):
        //    smaller physical ground dx -> strictly larger |curvature| than at equator.
        let c_3857_hi = eval_dem_planes(
            &curv_style,
            &get_bowl,
            &DemPlaneParams {
                dem_halo: None,
                dem_poly_keep: None,
                eff_bbox: [0.0, 6_000_000.0, 400.0, 6_000_400.0],
                eff_crs: &CrsModel::Epsg3857,
                w,
                h,
                custom_lut: None,
            },
        )
        .0
        .unwrap();
        assert!(
            c_3857_hi[5].abs() > c_3857_eq[5].abs() * 1.2,
            "high-lat 3857 curvature ({}) must exceed equatorial ({})",
            c_3857_hi[5],
            c_3857_eq[5]
        );

        // 3. Geographic (EPSG:4326): 0.004 deg span (~111 m/px at equator vs smaller mx at 60 deg N)
        let c_geo_eq = eval_dem_planes(
            &curv_style,
            &get_bowl,
            &DemPlaneParams {
                dem_halo: None,
                dem_poly_keep: None,
                eff_bbox: [0.0, -0.002, 0.004, 0.002],
                eff_crs: &CrsModel::Geographic,
                w,
                h,
                custom_lut: None,
            },
        )
        .0
        .unwrap();
        let c_geo_60 = eval_dem_planes(
            &curv_style,
            &get_bowl,
            &DemPlaneParams {
                dem_halo: None,
                dem_poly_keep: None,
                eff_bbox: [0.0, 59.998, 0.004, 60.002],
                eff_crs: &CrsModel::Geographic,
                w,
                h,
                custom_lut: None,
            },
        )
        .0
        .unwrap();
        assert!(c_geo_eq[5].is_finite() && c_geo_60[5].is_finite());
        assert!(
            c_geo_60[5].abs() > c_geo_eq[5].abs(),
            "geographic curvature at 60N ({}) should exceed equator ({})",
            c_geo_60[5],
            c_geo_eq[5]
        );
    }

    #[test]
    fn eval_dem_planes_colorized_rgba_shaded_relief_contours_horizon_lighting_and_custom_lut() {
        let utm = CrsModel::from_epsg(32610).unwrap();
        let (w, h) = (4usize, 4usize);
        let bbox = [0.0, 0.0, 40.0, 40.0];

        // 1. Standard ShadedRelief (halo=1, no horizon lighting): single & multidirectional
        let halo1 = 1usize;
        let (rw1, rh1) = (w + 2 * halo1, h + 2 * halo1);
        let mut ramp1 = make_ramp_plane(rw1, rh1, 10.0, 5.0, 0.0);
        // Put NaN at output pixel (0, 0) -> plane index (1, 1)
        ramp1[halo1 * rw1 + halo1] = f32::NAN;

        let mut keep = vec![true; w * h];
        keep[3] = false; // mask out pixel (0, 3)

        let lut = CustomColormap::from_json_str_with_type(
            r#"{"0":[255,0,0,255],"255":[0,0,255,255]}"#,
            true,
            true,
        )
        .unwrap();

        for multi in [false, true] {
            let sr = RenderStyle::Dem {
                band_1based: 1,
                algorithm: DemAlgorithm::ShadedRelief {
                    azimuth_deg: 315.0,
                    altitude_deg: 45.0,
                    z_factor: 1.0,
                    blend_intensity: 0.5,
                    multidirectional: multi,
                    cast_shadows: false,
                    ambient_svf: 0.0,
                    shadow_radius: 8,
                    penumbra_deg: 0.0,
                },
                rescale: (0.0, 100.0),
                colormap: ColormapName::Terrain,
                math: None,
            };
            let (scalar, rgba_builtin) = eval_dem_planes(
                &sr,
                &|_| ramp1.as_slice(),
                &DemPlaneParams {
                    dem_halo: None,
                    dem_poly_keep: Some(&keep),
                    eff_bbox: bbox,
                    eff_crs: &utm,
                    w,
                    h,
                    custom_lut: None,
                },
            );
            assert!(scalar.is_none());
            let rgba_b = rgba_builtin.unwrap();
            assert_eq!(rgba_b.len(), w * h * 4);
            // Pixel 0 had NaN -> transparent; pixel 3 was masked by dem_poly_keep -> transparent
            assert_eq!(&rgba_b[0..4], &[0, 0, 0, 0]);
            assert_eq!(&rgba_b[3 * 4..3 * 4 + 4], &[0, 0, 0, 0]);
            // Interior valid pixel (row=2, col=2 -> idx 10) is opaque
            assert_eq!(rgba_b[10 * 4 + 3], 255);

            // With custom LUT, RGB differs from builtin Terrain colormap
            let (_, rgba_custom) = eval_dem_planes(
                &sr,
                &|_| ramp1.as_slice(),
                &DemPlaneParams {
                    dem_halo: None,
                    dem_poly_keep: Some(&keep),
                    eff_bbox: bbox,
                    eff_crs: &utm,
                    w,
                    h,
                    custom_lut: Some(&lut),
                },
            );
            let rgba_c = rgba_custom.unwrap();
            assert_eq!(rgba_c[10 * 4 + 3], 255);
            assert_ne!(&rgba_b[10 * 4..10 * 4 + 3], &rgba_c[10 * 4..10 * 4 + 3]);
        }

        // Degenerate zero-span rescale (50.0, 50.0) stays opaque and safe
        let sr_deg = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::ShadedRelief {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
                blend_intensity: 0.5,
                multidirectional: false,
                cast_shadows: false,
                ambient_svf: 0.0,
                shadow_radius: 8,
                penumbra_deg: 0.0,
            },
            rescale: (50.0, 50.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let flat1 = vec![50.0f32; rw1 * rh1];
        let rgba_deg = eval_dem_planes(
            &sr_deg,
            &|_| flat1.as_slice(),
            &DemPlaneParams {
                dem_halo: None,
                dem_poly_keep: None,
                eff_bbox: bbox,
                eff_crs: &utm,
                w,
                h,
                custom_lut: None,
            },
        )
        .1
        .unwrap();
        assert!(rgba_deg.chunks_exact(4).all(|px| px[3] == 255));

        // 2. ShadedRelief WITH horizon lighting (cast_shadows=true, ambient_svf=0.3 -> halo=8):
        //    Tests both all_fin == true and all_fin == false + dem_poly_keep
        let sr_horizon = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::ShadedRelief {
                azimuth_deg: 315.0,
                altitude_deg: 30.0,
                z_factor: 1.0,
                blend_intensity: 0.6,
                multidirectional: false,
                cast_shadows: true,
                ambient_svf: 0.3,
                shadow_radius: 8,
                penumbra_deg: 0.0,
            },
            rescale: (0.0, 200.0),
            colormap: ColormapName::Terrain,
            math: None,
        };
        let halo_h = sr_horizon.halo_pixels(10.0);
        assert_eq!(halo_h, 8);
        let (rwh, rhh) = (w + 2 * halo_h, h + 2 * halo_h);
        let fin_plane = make_ramp_plane(rwh, rhh, 5.0, 2.0, 0.0);
        let (sc_h, rgba_h_fin) = eval_dem_planes(
            &sr_horizon,
            &|_| fin_plane.as_slice(),
            &DemPlaneParams {
                dem_halo: None,
                dem_poly_keep: Some(&keep),
                eff_bbox: bbox,
                eff_crs: &utm,
                w,
                h,
                custom_lut: None,
            },
        );
        assert!(sc_h.is_none());
        let rgba_hf = rgba_h_fin.unwrap();
        assert_eq!(rgba_hf.len(), w * h * 4);
        assert_eq!(&rgba_hf[3 * 4..3 * 4 + 4], &[0, 0, 0, 0]);
        assert_eq!(rgba_hf[3], 255);

        let mut nan_plane = fin_plane;
        nan_plane[halo_h * rwh + halo_h] = f32::NAN;
        let rgba_hn = eval_dem_planes(
            &sr_horizon,
            &|_| nan_plane.as_slice(),
            &DemPlaneParams {
                dem_halo: None,
                dem_poly_keep: None,
                eff_bbox: bbox,
                eff_crs: &utm,
                w,
                h,
                custom_lut: None,
            },
        )
        .1
        .unwrap();
        assert_eq!(&rgba_hn[0..4], &[0, 0, 0, 0], "NaN pixel in horizon shaded relief must be transparent");
        assert_eq!(rgba_hn[15 * 4 + 3], 255);

        // 3. Non-ShadedRelief colorized variant (Contours) hits the is_colorized_rgba() branch
        //    and returns transparent RGBA from eval_shaded_relief_pixel without panicking.
        let contours = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Contours {
                increment: 10.0,
                thickness: 1,
                minz: 0.0,
                maxz: 100.0,
            },
            rescale: (0.0, 100.0),
            colormap: ColormapName::Terrain,
            math: None,
        };
        let ramp_clean = make_ramp_plane(rw1, rh1, 10.0, 0.0, 0.0);
        let (sc_c, rgba_c) = eval_dem_planes(
            &contours,
            &|_| ramp_clean.as_slice(),
            &DemPlaneParams {
                dem_halo: None,
                dem_poly_keep: Some(&keep),
                eff_bbox: bbox,
                eff_crs: &utm,
                w,
                h,
                custom_lut: None,
            },
        );
        assert!(sc_c.is_none());
        let rc = rgba_c.unwrap();
        assert_eq!(rc.len(), w * h * 4);
        assert!(rc.iter().all(|&b| b == 0));
    }

    #[test]
    fn eval_dem_planes_horizon_algorithms_and_multiscale_tpi() {
        let utm = CrsModel::from_epsg(32610).unwrap();
        let (w, h, halo) = (4usize, 4usize, 2usize);
        let (rw, rh) = (w + 2 * halo, h + 2 * halo);
        let bbox = [0.0, 0.0, 40.0, 40.0]; // dx = dy = 10.0 m

        let flat = vec![100.0f32; rw * rh];
        let mut pit = flat.clone();
        pit[(1 + halo) * rw + (1 + halo)] = 0.0; // deep pit at output (1, 1) -> idx 5
        let mut peak = flat.clone();
        peak[(1 + halo) * rw + (1 + halo)] = 200.0; // tall peak at output (1, 1) -> idx 5
        let mut west_wall = flat.clone();
        for r in 0..rh {
            for c in 0..=halo {
                west_wall[r * rw + c] = 500.0; // tall wall immediately west of col 0
            }
        }
        let mut keep = vec![true; w * h];
        keep[0] = false;

        let base_params = DemPlaneParams {
            dem_halo: None,
            dem_poly_keep: Some(&keep),
            eff_bbox: bbox,
            eff_crs: &utm,
            w,
            h,
            custom_lut: None,
        };

        // 1. SVF: flat ≈ 1.0, pit < 1.0, masked pixel == NaN
        let svf = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Svf {
                radius: 2,
                directions: 8,
                z_factor: 1.0,
            },
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let svf_flat = eval_dem_planes(&svf, &|_| flat.as_slice(), &base_params)
            .0
            .unwrap();
        assert!(svf_flat[0].is_nan());
        assert!((svf_flat[5] - 1.0).abs() < 1e-4, "flat SVF should be ~1.0, got {}", svf_flat[5]);
        let svf_pit = eval_dem_planes(&svf, &|_| pit.as_slice(), &base_params)
            .0
            .unwrap();
        assert!(svf_pit[5] < 0.8, "pit SVF should be < 0.8, got {}", svf_pit[5]);

        // 2. Openness (Positive & Negative): flat ≈ 90 deg, peak has pos > 90 and neg < 90
        let open_pos = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Openness {
                kind: OpennessKind::Positive,
                radius: 2,
                directions: 8,
                z_factor: 1.0,
            },
            rescale: (0.0, 180.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let open_neg = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Openness {
                kind: OpennessKind::Negative,
                radius: 2,
                directions: 8,
                z_factor: 1.0,
            },
            rescale: (0.0, 180.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let op_flat = eval_dem_planes(&open_pos, &|_| flat.as_slice(), &base_params)
            .0
            .unwrap();
        assert!((op_flat[5] - 90.0).abs() < 1e-3);
        let op_peak = eval_dem_planes(&open_pos, &|_| peak.as_slice(), &base_params)
            .0
            .unwrap();
        let on_peak = eval_dem_planes(&open_neg, &|_| peak.as_slice(), &base_params)
            .0
            .unwrap();
        assert!(op_peak[5] > 90.0, "peak positive openness > 90, got {}", op_peak[5]);
        assert!(on_peak[5] < 90.0, "peak negative openness < 90, got {}", on_peak[5]);

        // 3. Shadows: sun from West (azimuth 270, altitude 20) -> flat=1.0, east of west_wall < 1.0
        let shadows = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Shadows {
                azimuth_deg: 270.0,
                altitude_deg: 20.0,
                radius: 2,
                z_factor: 1.0,
                penumbra_deg: 0.0,
            },
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let sh_flat = eval_dem_planes(&shadows, &|_| flat.as_slice(), &base_params)
            .0
            .unwrap();
        assert!((sh_flat[4] - 1.0).abs() < 1e-4);
        let sh_wall = eval_dem_planes(&shadows, &|_| west_wall.as_slice(), &base_params)
            .0
            .unwrap();
        // Pixel (row=1, col=1 -> idx 5) sits directly east of the 500m wall at col=0 -> cast in shadow
        assert!(sh_wall[5] < 0.5, "expected shadow behind west wall, got {}", sh_wall[5]);

        // 4. Multi-scale TPI (radius=2 > 1): unnormalized vs normalized + dem_halo override + poly mask
        let tpi_raw_style = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Tpi {
                radius: 2,
                radius_m: None,
                normalize: false,
            },
            rescale: (-100.0, 100.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let tpi_norm_style = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Tpi {
                radius: 2,
                radius_m: None,
                normalize: true,
            },
            rescale: (-10.0, 10.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let tpi_unnorm = eval_dem_planes(&tpi_raw_style, &|_| peak.as_slice(), &base_params)
            .0
            .unwrap();
        let tpi_norm = eval_dem_planes(&tpi_norm_style, &|_| peak.as_slice(), &base_params)
            .0
            .unwrap();
        assert!(tpi_unnorm[0].is_nan(), "dem_poly_keep must mask TPI pixel 0 to NaN");
        assert!(tpi_norm[0].is_nan());
        assert!(tpi_unnorm[5] > 90.0, "peak TPI should be ~100, got {}", tpi_unnorm[5]);
        // normalize divides by radius * 0.5 * (dx + dy) = 2 * 10 = 20.0
        assert!(
            (tpi_norm[5] - tpi_unnorm[5] / 20.0).abs() < 1e-4,
            "expected normalized TPI = {}, got {}",
            tpi_unnorm[5] / 20.0,
            tpi_norm[5]
        );

        // dem_halo overrides unresolved radius_m on bands with resolved (radius=2, halo=2)
        let tpi_unresolved = RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Tpi {
                radius: 1,
                radius_m: Some(20.0),
                normalize: false,
            },
            rescale: (-100.0, 100.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let resolved_alg = DemAlgorithm::Tpi {
            radius: 2,
            radius_m: None,
            normalize: false,
        };
        let tpi_via_override = eval_dem_planes(
            &tpi_unresolved,
            &|_| peak.as_slice(),
            &DemPlaneParams {
                dem_halo: Some((resolved_alg, 2)),
                ..base_params
            },
        )
        .0
        .unwrap();
        assert!((tpi_via_override[5] - tpi_unnorm[5]).abs() < 1e-5);
    }

    #[test]
    fn evaluate_and_encode_mixed_planes_dem_formats_end_to_end() {
        let store = MemoryByteStore::new();
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let utm = CrsModel::from_epsg(32610).unwrap();
        let (w, h, halo) = (4usize, 4usize, 1usize);
        let (rw, rh) = (w + 2 * halo, h + 2 * halo);
        let plane = make_ramp_plane(rw, rh, 1.0, 0.0, 0.0);
        let planes = vec![(1u16, plane)];
        let empty_rgb_masks: [Option<Vec<bool>>; 3] = [None, None, None];

        let slope_alg = DemAlgorithm::Slope { z_factor: 1.0 };
        let slope_style = RenderStyle::Dem {
            band_1based: 1,
            algorithm: slope_alg,
            rescale: (0.0, 90.0),
            colormap: ColormapName::Terrain,
            math: None,
        };

        let make_encode_params = |alg: DemAlgorithm, format: OutputFormat| MixedPlanesEncodeParams {
            dem_halo: Some((alg, halo)),
            halo_poly_keep: None,
            expr_halo: 0,
            expr_progs: &[],
            expr_valid_mask: None,
            expr_rgb_masks: &empty_rgb_masks,
            expr_multi_masks: &[],
            eff_bbox: [0.0, 0.0, 4.0, 4.0],
            eff_crs: &utm,
            w,
            h,
            format,
            custom_lut: None,
            color_formula: None,
            return_mask: false,
        };

        // Scalar DEM across RawF32, RawF64, Npy, NpyF64, RawRgba, Png
        let raw_f32 = evaluate_and_encode_mixed_planes(
            &ctx,
            &planes,
            &slope_style,
            &make_encode_params(slope_alg, OutputFormat::RawF32),
        )
        .unwrap();
        let f32_vals = le_bytes_to_f32_vec(&raw_f32, w * h);
        assert!(f32_vals.iter().all(|&v| (v - 45.0).abs() < 1e-3));

        let raw_f64 = evaluate_and_encode_mixed_planes(
            &ctx,
            &planes,
            &slope_style,
            &make_encode_params(slope_alg, OutputFormat::RawF64),
        )
        .unwrap();
        assert_eq!(raw_f64.len(), w * h * 8);

        for fmt in [OutputFormat::Npy, OutputFormat::NpyF64] {
            let npy = evaluate_and_encode_mixed_planes(
                &ctx,
                &planes,
                &slope_style,
                &make_encode_params(slope_alg, fmt),
            )
            .unwrap();
            assert!(npy.starts_with(b"\x93NUMPY"), "expected NPY header for {fmt:?}");
        }

        let rgba = evaluate_and_encode_mixed_planes(
            &ctx,
            &planes,
            &slope_style,
            &make_encode_params(slope_alg, OutputFormat::RawRgba),
        )
        .unwrap();
        assert_eq!(rgba.len(), w * h * 4);
        assert!(rgba.chunks_exact(4).all(|px| px[3] == 255));

        let png = evaluate_and_encode_mixed_planes(
            &ctx,
            &planes,
            &slope_style,
            &make_encode_params(slope_alg, OutputFormat::Png),
        )
        .unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

        // Colorized ShadedRelief DEM encoded to RawRgba and Png
        let sr_alg = DemAlgorithm::ShadedRelief {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
            blend_intensity: 0.5,
            multidirectional: false,
            cast_shadows: false,
            ambient_svf: 0.0,
            shadow_radius: 8,
            penumbra_deg: 0.0,
        };
        let sr_style = RenderStyle::Dem {
            band_1based: 1,
            algorithm: sr_alg,
            rescale: (0.0, 10.0),
            colormap: ColormapName::Terrain,
            math: None,
        };
        let sr_rgba = evaluate_and_encode_mixed_planes(
            &ctx,
            &planes,
            &sr_style,
            &make_encode_params(sr_alg, OutputFormat::RawRgba),
        )
        .unwrap();
        assert_eq!(sr_rgba.len(), w * h * 4);
        assert!(sr_rgba.chunks_exact(4).all(|px| px[3] == 255));

        let sr_png = evaluate_and_encode_mixed_planes(
            &ctx,
            &planes,
            &sr_style,
            &make_encode_params(sr_alg, OutputFormat::Png),
        )
        .unwrap();
        assert!(sr_png.starts_with(b"\x89PNG\r\n\x1a\n"));
    }
}
