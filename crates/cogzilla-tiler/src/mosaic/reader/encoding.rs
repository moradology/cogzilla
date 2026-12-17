use super::*;

pub(super) struct CompositedPlanes {
    pub(super) bands: usize,
    pub(super) values: Vec<f32>,
    pub(super) mask: RasterMask,
    pub(super) band_meta: Vec<BandMeta>,
}

pub(super) fn encode_mosaic_composited_planes(
    geobox: &GeoBox,
    composited: &CompositedPlanes,
    plan: &RenderPlan,
    product: crate::output::product::ValidatedProduct,
) -> Result<EncodedOutput, TilerError> {
    let n = (geobox.width as usize) * (geobox.height as usize);
    let c = composited.bands.max(1);
    let plane_slices: Vec<&[f32]> = (0..c)
        .map(|b| &composited.values[b * n..(b + 1) * n])
        .collect();
    encode_mosaic_planes_inner(
        geobox,
        &plane_slices,
        &composited.mask,
        &composited.band_meta,
        plan,
        product,
    )
}

#[cfg(test)]
pub(super) fn encode_mosaic_composited_buffer(
    buf: &RasterBuffer,
    plan: &RenderPlan,
    product: crate::output::product::ValidatedProduct,
) -> Result<EncodedOutput, TilerError> {
    let n = buf.pixels();
    let c = buf.bands().max(1);
    let owned_planes: Vec<Vec<f32>>;
    let plane_slices: Vec<&[f32]> = if let RasterStorage::ContiguousChw {
        bands,
        data: RasterPlanes::F32(slab),
    } = &buf.storage
        && *bands >= c
        && slab.len() >= c * n
    {
        let s = slab.as_slice();
        (0..c).map(|b| &s[b * n..(b + 1) * n]).collect()
    } else {
        let mut ps = Vec::with_capacity(c);
        for b in 0..c {
            let p = buf
                .band_to_f32(b)
                .ok_or_else(|| TilerError::BadRequest(format!("missing band plane {b}")))?;
            ps.push(p);
        }
        owned_planes = ps;
        owned_planes.iter().map(Vec::as_slice).collect()
    };
    encode_mosaic_planes_inner(
        &buf.geobox,
        &plane_slices,
        &buf.mask,
        &buf.band_meta,
        plan,
        product,
    )
}

fn encode_mosaic_planes_inner(
    geobox: &GeoBox,
    planes: &[&[f32]],
    mask: &RasterMask,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] band_meta: &[BandMeta],
    plan: &RenderPlan,
    product: crate::output::product::ValidatedProduct,
) -> Result<EncodedOutput, TilerError> {
    let w = geobox.width as usize;
    let h = geobox.height as usize;
    let n = w * h;
    let owned_alpha: Vec<u8>;
    let alpha_slice: Option<&[u8]> = match mask {
        RasterMask::AllValid => None,
        RasterMask::AlphaU8(a) if a.len() == n => Some(a.as_slice()),
        _ => {
            owned_alpha = mask.to_alpha_vec(n);
            Some(owned_alpha.as_slice())
        }
    };
    let alpha_at = |i: usize| alpha_slice.map_or(255u8, |a| a[i]);

    // Derive styled f32 output planes for `Spectral`, `SarRgb`, `LuptonRgb`, `Terrain` when
    // writing raw/npy/GeoTIFF outputs or styled RGBA outputs that consume them.
    let derived_raw_planes: Option<Vec<Vec<f32>>> = match &plan.style {
        RenderStyle::Spectral { expr, .. } => {
            let nb = expr.required_bands().min(planes.len());
            let mut out = vec![f32::NAN; n];
            let mut vals = [0.0f32; 4];
            for i in 0..n {
                if alpha_at(i) == 0 {
                    continue;
                }
                let mut ok = true;
                for j in 0..nb {
                    let v = planes[j][i];
                    if !v.is_finite() {
                        ok = false;
                        break;
                    }
                    vals[j] = v;
                }
                if ok {
                    out[i] = expr.eval_slice(&vals[..nb]);
                }
            }
            Some(vec![out])
        }
        RenderStyle::SarRgb { .. } if planes.len() >= 2 => {
            let mut r = vec![f32::NAN; n];
            let mut g = vec![f32::NAN; n];
            let mut b = vec![f32::NAN; n];
            for i in 0..n {
                if alpha_at(i) == 0 {
                    continue;
                }
                let vv = cogzilla_kernel::fast_db_from_power(planes[0][i]);
                let vh = cogzilla_kernel::fast_db_from_power(planes[1][i]);
                if vv.is_finite() && vh.is_finite() {
                    r[i] = vv;
                    g[i] = vh;
                    b[i] = vv - vh;
                }
            }
            Some(vec![r, g, b])
        }
        RenderStyle::LuptonRgb { params, .. }
            if planes.len() >= 3
                && matches!(
                    product,
                    crate::output::product::ValidatedProduct::GeoTiff(_)
                        | crate::output::product::ValidatedProduct::Numeric(_)
                ) =>
        {
            let mut r = vec![f32::NAN; n];
            let mut g = vec![f32::NAN; n];
            let mut b = vec![f32::NAN; n];
            crate::encode::eval_lupton_planes_f32(
                [planes[0], planes[1], planes[2]],
                params,
                alpha_slice,
                &mut r,
                &mut g,
                &mut b,
            );
            Some(vec![r, g, b])
        }
        RenderStyle::Terrain { algorithm, .. }
            if matches!(
                product,
                crate::output::product::ValidatedProduct::GeoTiff(_)
                    | crate::output::product::ValidatedProduct::Numeric(_)
            ) =>
        {
            let mut r = vec![0.0f32; n];
            let mut g = vec![0.0f32; n];
            let mut b = vec![0.0f32; n];
            crate::encode::eval_terrain_planes_f32(
                planes[0],
                *algorithm,
                alpha_slice,
                &mut r,
                &mut g,
                &mut b,
            );
            Some(vec![r, g, b])
        }
        _ => None,
    };
    let raw_planes: Vec<&[f32]> = match derived_raw_planes.as_ref() {
        Some(v) => v.iter().map(Vec::as_slice).collect(),
        None => planes.to_vec(),
    };

    use crate::output::product::ValidatedProduct;
    match product {
        #[cfg(target_arch = "wasm32")]
        ValidatedProduct::GeoTiff(_) => {
            return Err(TilerError::NotImplemented(
                "GeoTIFF output encoding is not enabled on wasm32".into(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        ValidatedProduct::GeoTiff(gt_opts) => {
            let epsg = geobox_geotiff_epsg(geobox)?;
            // Never forward packed source nodata into unscaled or derived (spectral/expression)
            // Float32 GeoTIFFs where a valid physical/derived value (e.g. 0) can collide with it (#3353).
            let nodata_str = if plan.unscale || derived_raw_planes.is_some() {
                None
            } else {
                band_meta.first().and_then(|m| m.nodata).map(|nd| {
                    if nd.is_nan() {
                        "nan".to_string()
                    } else {
                        nd.to_string()
                    }
                })
            };
            // When derived planes were computed (e.g. spectral expression on `[7, NaN]` -> `NaN`),
            // intersect `alpha_at(i)` with finite derived values so GeoTIFF and NPY agree on
            // masked pixels while preserving explicit mask/partial alpha (#3353).
            let derived = derived_raw_planes.is_some();
            let effective_alpha = |i: usize| -> u8 {
                let a = alpha_at(i);
                if a == 0 || (derived && !raw_planes.iter().any(|p| p[i].is_finite())) {
                    0
                } else {
                    a
                }
            };
            let a = geobox.affine;
            let bytes = crate::encode::encode_f32_planes_to_geotiff(
                &raw_planes,
                w,
                h,
                [a.a, a.b, a.c, a.d, a.e, a.f],
                geobox.bounds(),
                epsg,
                nodata_str.as_deref(),
                plan.return_mask,
                effective_alpha,
                gt_opts,
            )?;
            return Ok(EncodedOutput {
                bytes,
                content_type: "image/tiff; application=geotiff",
                path: RenderPath::Generic,
            });
        }
        ValidatedProduct::Numeric(fmt) => {
            let bytes =
                crate::encode::encode_numeric_f32_planes(&raw_planes, w, h, fmt, plan.return_mask);
            return Ok(EncodedOutput {
                bytes,
                content_type: raster_content_type(fmt),
                path: RenderPath::Generic,
            });
        }
        ValidatedProduct::VectorGeoJson | ValidatedProduct::VectorMvt => unreachable!(),
        ValidatedProduct::AutoVisual | ValidatedProduct::Visual(_) => {}
    }

    let mut rgba = vec![0u8; n * 4];
    let mut apply_rgba_color_formula = false;
    match &plan.style {
        RenderStyle::SingleBand {
            rescale, colormap, ..
        }
        | RenderStyle::ExprVm {
            rescale, colormap, ..
        }
        | RenderStyle::Spectral {
            rescale, colormap, ..
        } => {
            let plane = if matches!(plan.style, RenderStyle::Spectral { .. }) {
                raw_planes[0]
            } else {
                planes[0]
            };
            let colorizer = cogzilla_kernel::ScalarColorizer::new(
                *rescale,
                *colormap,
                plan.custom_colormap.as_ref(),
                plan.color_formula.as_ref(),
            )
            .with_palette_alpha(plan.return_mask);
            crate::encode::paint_scalar_plane_rgba(&mut rgba, plane, alpha_slice, &colorizer);
        }
        RenderStyle::Rgb {
            rescale_min,
            rescale_max,
            ..
        }
        | RenderStyle::ExprRgb {
            rescale_min,
            rescale_max,
            ..
        } if planes.len() >= 3 => {
            apply_rgba_color_formula = true;
            crate::encode::paint_rgb_planes_rgba(
                &mut rgba,
                [planes[0], planes[1], planes[2]],
                *rescale_min,
                *rescale_max,
                alpha_slice,
                crate::encode::RgbValidity::MaskDriven,
            );
        }
        RenderStyle::SarRgb {
            rescale_min,
            rescale_max,
            ..
        } if raw_planes.len() >= 3 => {
            apply_rgba_color_formula = true;
            crate::encode::paint_sar_rgb_planes_rgba(
                &mut rgba,
                [raw_planes[0], raw_planes[1], raw_planes[2]],
                *rescale_min,
                *rescale_max,
                alpha_slice,
            );
        }
        RenderStyle::LuptonRgb { params, .. } if planes.len() >= 3 => {
            apply_rgba_color_formula = true;
            crate::encode::paint_lupton_planes_rgba(
                &mut rgba,
                [planes[0], planes[1], planes[2]],
                params,
                alpha_slice,
            );
        }
        RenderStyle::Terrain { algorithm, .. } => {
            apply_rgba_color_formula = true;
            // Pass `[0; 4]` as missing so `color_formula` runs before `encode_mosaic_rgba_format`
            // fills clear pixels with `terrain_nodata_fill` (avoiding formula mutation of packed
            // nodata heights).
            cogzilla_kernel::write_terrain_plane_rgba(
                &mut rgba,
                planes[0],
                alpha_slice,
                *algorithm,
                [0; 4],
            );
        }
        RenderStyle::MultiBand { .. } | RenderStyle::ExprMulti { .. } => {
            return Err(TilerError::BadRequest(
                "multi-band output is only supported for GeoTIFF, Npy, or RawF32 formats".into(),
            ));
        }
        other => {
            return Err(TilerError::NotImplemented(format!(
                "MosaicReader composited render does not support style {}",
                other.variant_name()
            )));
        }
    }

    if apply_rgba_color_formula {
        // Terrain nodata fill is applied after `color_formula` by `encode_mosaic_rgba_format`.
        crate::encode::apply_post_rgba_color_formula(&mut rgba, plan.color_formula.as_ref(), None);
    }

    let (bytes, content_type) =
        encode_mosaic_rgba_format(&plan.style, w, h, &rgba, &plan.format, plan.return_mask);
    Ok(EncodedOutput {
        bytes,
        content_type,
        path: RenderPath::Generic,
    })
}
