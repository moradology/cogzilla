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

    // Derive styled f32 output planes for `Spectral`, `SarRgb`, `LuptonRgb`, `Terrain` when
    // writing raw/npy/GeoTIFF outputs or styled RGBA outputs that consume them.
    let is_numeric_product = matches!(
        product,
        crate::output::product::ValidatedProduct::GeoTiff(_)
            | crate::output::product::ValidatedProduct::Numeric(_)
    );
    let post_op = match &plan.style {
        RenderStyle::Spectral { expr, .. } => {
            if planes.len() < expr.required_bands() {
                return Err(TilerError::BadRequest(format!(
                    "spectral style requires {} band(s), got {}",
                    expr.required_bands(),
                    planes.len()
                )));
            }
            Some(crate::plan::eval::PostOp::Spectral {
                expr,
                require_finite: true,
            })
        }
        RenderStyle::SarRgb { .. } if planes.len() >= 2 => {
            Some(crate::plan::eval::PostOp::SarFromPower {
                require_finite: true,
            })
        }
        RenderStyle::LuptonRgb { params, .. } if planes.len() >= 3 && is_numeric_product => {
            Some(crate::plan::eval::PostOp::Lupton(params))
        }
        RenderStyle::Terrain { algorithm, .. } if is_numeric_product => {
            Some(crate::plan::eval::PostOp::Terrain(*algorithm))
        }
        _ => None,
    };
    let derived_raw_planes: Option<Vec<Vec<f32>>> =
        post_op.and_then(|op| crate::plan::eval::eval_post_op_to_vecs(op, planes, alpha_slice, n));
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
            let alpha_at = |i: usize| alpha_slice.map_or(255u8, |a| a[i]);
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

    let rgba_finish = crate::output::post::PostFinish::Rgba {
        // Terrain nodata fill is applied after `color_formula` by `encode_mosaic_rgba_format`.
        formula: plan.color_formula.as_ref(),
        terrain_fill: None,
    };
    let (paint_planes, paint, finish): (&[&[f32]], crate::output::post::PostPaint<'_>, _) =
        match &plan.style {
            RenderStyle::SingleBand {
                rescale, colormap, ..
            }
            | RenderStyle::ExprVm {
                rescale, colormap, ..
            }
            | RenderStyle::Spectral {
                rescale, colormap, ..
            } => (
                if matches!(plan.style, RenderStyle::Spectral { .. }) {
                    &raw_planes[..1]
                } else {
                    &planes[..1]
                },
                crate::output::post::PostPaint::Scalar {
                    rescale: *rescale,
                    colormap: *colormap,
                    custom_lut: plan.custom_colormap.as_ref(),
                    color_formula: plan.color_formula.as_ref(),
                    return_mask: plan.return_mask,
                },
                crate::output::post::PostFinish::Complete,
            ),
            RenderStyle::Rgb {
                rescale_min,
                rescale_max,
                ..
            }
            | RenderStyle::ExprRgb {
                rescale_min,
                rescale_max,
                ..
            } if planes.len() >= 3 => (
                &planes[..3],
                crate::output::post::PostPaint::Rgb {
                    lo: *rescale_min,
                    hi: *rescale_max,
                    validity: crate::encode::RgbValidity::MaskDriven,
                },
                rgba_finish,
            ),
            RenderStyle::SarRgb {
                rescale_min,
                rescale_max,
                ..
            } if raw_planes.len() >= 3 => (
                &raw_planes[..3],
                crate::output::post::PostPaint::SarDb {
                    lo: *rescale_min,
                    hi: *rescale_max,
                },
                rgba_finish,
            ),
            RenderStyle::LuptonRgb { params, .. } if planes.len() >= 3 => (
                &planes[..3],
                crate::output::post::PostPaint::Lupton(params),
                rgba_finish,
            ),
            RenderStyle::Terrain { algorithm, .. } => (
                &planes[..1],
                crate::output::post::PostPaint::Terrain {
                    algorithm: *algorithm,
                    color_formula: None,
                    defer_nodata_fill: true,
                },
                rgba_finish,
            ),
            RenderStyle::MultiBand { .. } | RenderStyle::ExprMulti { .. } => {
                return Err(TilerError::BadRequest(
                    "multi-band output is only supported for GeoTIFF, Npy, or RawF32 formats"
                        .into(),
                ));
            }
            other => {
                return Err(TilerError::NotImplemented(format!(
                    "MosaicReader composited render does not support style {}",
                    other.variant_name()
                )));
            }
        };
    let rgba = crate::output::post::PostCompositePicture {
        planes: paint_planes,
        alpha: alpha_slice,
        npix: n,
        paint,
        finish,
    }
    .paint_rgba();

    let (bytes, content_type) =
        encode_mosaic_rgba_format(&plan.style, w, h, &rgba, &plan.format, plan.return_mask);
    Ok(EncodedOutput {
        bytes,
        content_type,
        path: RenderPath::Generic,
    })
}
