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
            for i in 0..n {
                if alpha_at(i) == 0 {
                    continue;
                }
                let (rv, gv, bv) = (planes[0][i], planes[1][i], planes[2][i]);
                if rv.is_finite() || gv.is_finite() || bv.is_finite() {
                    let [ro, go, bo] = cogzilla_kernel::lupton_rgb_f32(
                        if rv.is_finite() { rv } else { 0.0 },
                        if gv.is_finite() { gv } else { 0.0 },
                        if bv.is_finite() { bv } else { 0.0 },
                        params,
                    );
                    r[i] = ro;
                    g[i] = go;
                    b[i] = bo;
                }
            }
            Some(vec![r, g, b])
        }
        RenderStyle::Terrain { algorithm, .. }
            if matches!(
                product,
                crate::output::product::ValidatedProduct::GeoTiff(_)
                    | crate::output::product::ValidatedProduct::Numeric(_)
            ) =>
        {
            let missing = cogzilla_kernel::terrain_missing_planes(*algorithm);
            let mut r = Vec::with_capacity(n);
            let mut g = Vec::with_capacity(n);
            let mut b = Vec::with_capacity(n);
            for (i, &v) in planes[0].iter().enumerate() {
                let [rv, gv, bv] =
                    cogzilla_kernel::terrain_sample_f32(*algorithm, v, alpha_at(i), missing);
                r.push(rv);
                g.push(gv);
                b.push(bv);
            }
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
            let nodata_str = band_meta.first().and_then(|m| m.nodata).map(|nd| {
                if nd.is_nan() {
                    "nan".to_string()
                } else {
                    nd.to_string()
                }
            });
            let data_bands = u16::try_from(raw_planes.len()).map_err(|_| {
                TilerError::BadRequest(format!("too many bands for GeoTIFF: {}", raw_planes.len()))
            })?;
            let total_bands = data_bands
                .checked_add(u16::from(plan.return_mask))
                .ok_or_else(|| {
                    TilerError::BadRequest(format!(
                        "too many bands for GeoTIFF: {}",
                        raw_planes.len()
                    ))
                })?;
            let extra: Vec<u16> = (1..total_bands)
                .map(|b| {
                    if plan.return_mask && b + 1 == total_bands {
                        2
                    } else {
                        0
                    }
                })
                .collect();
            let a = geobox.affine;
            let affine = [a.a, a.b, a.c, a.d, a.e, a.f];
            let spec = cogzilla_tiff::geotiff::GeoTiffSpec {
                width: w as u32,
                height: h as u32,
                bands: total_bands,
                sample: cogzilla_tiff::geotiff::GeoTiffSample::F32,
                sample_format_tag: true,
                layout: cogzilla_tiff::geotiff::GeoTiffLayout::Planar,
                photometric: cogzilla_tiff::geotiff::GeoTiffPhotometric::MinIsBlack,
                extra_samples: &extra,
                nodata: nodata_str.as_deref(),
                bbox: geobox.bounds(),
                epsg,
            };
            let bytes = cogzilla_tiff::geotiff::try_write_geotiff_affine_with_options(
                &spec,
                affine,
                gt_opts,
                |out| {
                    for p in &raw_planes {
                        for &v in p.iter().take(n) {
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    if plan.return_mask {
                        for i in 0..n {
                            let m: f32 = if alpha_at(i) != 0 { 255.0 } else { 0.0 };
                            out.extend_from_slice(&m.to_le_bytes());
                        }
                    }
                },
            )
            .map_err(|e| TilerError::BadRequest(e.to_string()))?;
            return Ok(EncodedOutput {
                bytes,
                content_type: "image/tiff; application=geotiff",
                path: RenderPath::Generic,
            });
        }
        ValidatedProduct::Numeric(fmt) => {
            let bytes = match fmt {
                OutputFormat::Npy => {
                    let mut vals = Vec::with_capacity(raw_planes.len() * n);
                    for p in &raw_planes {
                        vals.extend_from_slice(p);
                    }
                    crate::encode::encode_raw_f32_or_npy(
                        &vals,
                        raw_planes.len(),
                        w as u32,
                        h as u32,
                        true,
                        plan.return_mask,
                    )
                }
                OutputFormat::NpyF64 => {
                    let mut vals = Vec::with_capacity(raw_planes.len() * n);
                    for p in &raw_planes {
                        vals.extend(p.iter().map(|&v| f64::from(v)));
                    }
                    cogzilla_kernel::encode_npy_typed_f64(
                        &vals,
                        raw_planes.len(),
                        h,
                        w,
                        SampleType::Float64,
                        None,
                        plan.return_mask,
                    )
                }
                OutputFormat::RawF32 => {
                    let mut out = Vec::with_capacity(raw_planes.len() * n * 4);
                    for p in &raw_planes {
                        for &v in *p {
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    bytes::Bytes::from(out)
                }
                OutputFormat::RawF64 => {
                    let mut out = Vec::with_capacity(raw_planes.len() * n * 8);
                    for p in &raw_planes {
                        for &v in *p {
                            out.extend_from_slice(&f64::from(v).to_le_bytes());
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
            );
            for (i, dst) in rgba.chunks_exact_mut(4).enumerate() {
                let a = alpha_at(i);
                let v = plane[i];
                if a != 0 && v.is_finite() {
                    let mut px = colorizer.rgba(v);
                    px[3] = ((u16::from(px[3]) * u16::from(a)) / 255) as u8;
                    dst.copy_from_slice(&px);
                }
            }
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
            let inv = [
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
            ];
            let (p0, p1, p2) = (planes[0], planes[1], planes[2]);
            let (r0, g0, b0) = (rescale_min[0], rescale_min[1], rescale_min[2]);
            let (ir, ig, ib) = (inv[0], inv[1], inv[2]);
            if let Some(alpha) = alpha_slice {
                for i in 0..n {
                    let a = alpha[i];
                    if a == 0 {
                        continue;
                    }
                    let (vr, vg, vb) = (p0[i], p1[i], p2[i]);
                    let dst = &mut rgba[i * 4..i * 4 + 4];
                    dst[0] = if vr.is_finite() {
                        ((vr - r0) * ir).clamp(0.0, 255.0) as u8
                    } else {
                        0
                    };
                    dst[1] = if vg.is_finite() {
                        ((vg - g0) * ig).clamp(0.0, 255.0) as u8
                    } else {
                        0
                    };
                    dst[2] = if vb.is_finite() {
                        ((vb - b0) * ib).clamp(0.0, 255.0) as u8
                    } else {
                        0
                    };
                    dst[3] = a;
                }
            } else {
                for (i, dst) in rgba.chunks_exact_mut(4).take(n).enumerate() {
                    let (vr, vg, vb) = (p0[i], p1[i], p2[i]);
                    dst[0] = if vr.is_finite() {
                        ((vr - r0) * ir).clamp(0.0, 255.0) as u8
                    } else {
                        0
                    };
                    dst[1] = if vg.is_finite() {
                        ((vg - g0) * ig).clamp(0.0, 255.0) as u8
                    } else {
                        0
                    };
                    dst[2] = if vb.is_finite() {
                        ((vb - b0) * ib).clamp(0.0, 255.0) as u8
                    } else {
                        0
                    };
                    dst[3] = 255;
                }
            }
        }
        RenderStyle::SarRgb {
            rescale_min,
            rescale_max,
            ..
        } if raw_planes.len() >= 3 => {
            apply_rgba_color_formula = true;
            let inv = [
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
            ];
            for i in 0..n {
                let a = alpha_at(i);
                if a == 0 {
                    continue;
                }
                let (vv, vh, diff) = (raw_planes[0][i], raw_planes[1][i], raw_planes[2][i]);
                if vv.is_finite() && vh.is_finite() {
                    rgba[i * 4] = ((vv - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 1] = ((vh - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 2] = ((diff - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                    rgba[i * 4 + 3] = a;
                }
            }
        }
        RenderStyle::LuptonRgb { params, .. } if planes.len() >= 3 => {
            apply_rgba_color_formula = true;
            for i in 0..n {
                let a = alpha_at(i);
                if a == 0 {
                    continue;
                }
                let (r, g, b) = (planes[0][i], planes[1][i], planes[2][i]);
                if r.is_finite() || g.is_finite() || b.is_finite() {
                    let [ru, gu, bu] = cogzilla_kernel::lupton_rgb_u8(
                        if r.is_finite() { r } else { 0.0 },
                        if g.is_finite() { g } else { 0.0 },
                        if b.is_finite() { b } else { 0.0 },
                        params,
                    );
                    rgba[i * 4..i * 4 + 4].copy_from_slice(&[ru, gu, bu, a]);
                }
            }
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

    if apply_rgba_color_formula && let Some(cf) = plan.color_formula.as_ref() {
        cf.apply_rgba(
            rgba.as_chunks_mut::<4>().0,
            cogzilla_kernel::color_formula::Transparent::Skip,
        );
    }

    let (bytes, content_type) =
        encode_mosaic_rgba_format(&plan.style, w, h, &rgba, &plan.format, plan.return_mask);
    Ok(EncodedOutput {
        bytes,
        content_type,
        path: RenderPath::Generic,
    })
}
