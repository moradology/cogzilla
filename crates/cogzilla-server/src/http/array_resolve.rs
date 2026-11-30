use super::*;

/// What a `/cog` or `/stac` array is decided by.
#[derive(Clone)]
pub(super) enum ArrayAsked {
    /// The values in their type: the rule, the assets asked for (none on `/cog`), the band
    /// math, whether a mask was asked for, the assets' own band math and the request
    /// expression over it (`ParsedQuery::asset_math_stages`), and any explicit `?nodata=`
    /// override.
    Typed(
        array_type::ArrayRule,
        Vec<String>,
        Option<String>,
        bool,
        Option<(Vec<Option<String>>, String)>,
        Option<f64>,
        Box<ParsedQuery>,
    ),
    /// The picture's bytes, for a `.npy` asked with a rescale, a colour map or a colour
    /// formula: the request, which says how they are painted.
    Shown(Box<ParsedQuery>),
}

/// `pq` with its assets' own band math folded into the request expression as
/// [`expand_stac_asset_bidx`] folds it, but with each asset's bands counted from one: `None`
/// when no asset has band math, or the request expression is not over its results.
pub(super) fn fold_asset_math_for_typing(pq: &ParsedQuery) -> Option<ParsedQuery> {
    if pq.asset_exprs.is_empty() {
        return None;
    }
    let names: Vec<String> = pq.assets.iter().map(|a| a.split('|').next().unwrap_or(a).to_string()).collect();
    let own: Vec<Option<String>> = stac_entry_options(pq, &names).into_iter().map(|(own, _)| own).collect();
    let mut folded = pq.clone();
    // The array is typed as numpy types it: each asset's band math over its own raster, the
    // results stacked, then the request expression, if any, over them.
    folded.expr_raw = Some(pq.expr_raw.clone().unwrap_or_else(|| {
        own.iter().map(|e| e.as_deref().unwrap_or("b1")).collect::<Vec<_>>().join(";")
    }));
    folded.asset_math_stages = Some((own, pq.expr_raw.clone().unwrap_or_default()));
    folded.asset_exprs.clear();
    Some(folded)
}

/// What decides the array of a request whose path ends in `last`.
pub(super) fn array_asked(pq: &ParsedQuery, last: Option<&&str>) -> Option<ArrayAsked> {
    // The assets' own band math is typed as the one expression it becomes over the stack
    // (`expand_stac_asset_bidx`): which band each part reads does not change its type.
    let folded;
    let pq = match fold_asset_math_for_typing(pq) {
        Some(f) => {
            folded = f;
            &folded
        }
        None => pq,
    };
    if let Some(rule) = array_type::ArrayRule::of(pq) {
        return Some(ArrayAsked::Typed(
            rule,
            pq.assets.clone(),
            pq.expr_raw.clone(),
            pq.return_mask,
            pq.asset_math_stages.clone(),
            pq.nodata.map(f64::from),
            Box::new(pq.clone()),
        ));
    }
    let npy = last.is_some_and(|last| last.ends_with(".npy")) || pq.format_param.as_deref() == Some("npy");
    let shown = npy && array_type::shown(pq);
    shown.then(|| ArrayAsked::Shown(Box::new(pq.clone())))
}

/// A float32 `.npy` of raw values painted as the request paints them ([`paint_selected`]),
/// as TiTiler writes an array asked with a rescale, a colour map or a colour formula: in
/// bytes, preserving all bands for multi-band rescaled arrays (or 1 grey / 3 RGB bands when
/// painted through a colour map or colour formula), then the mask (`255` where a pixel is
/// there) when it was asked for. `first` is the raster read first, for a colour map of its
/// own. `None` when `data` is not such an array.
pub(super) fn shown_array(pq: &ParsedQuery, first: Option<&cogzilla_io::OpenedCog>, data: &[u8]) -> Option<Bytes> {
    let (shape, start) = cogzilla_kernel::f32_npy_shape(data)?;
    let [planes, height, width] = shape[..] else { return None };
    let pixels = height.checked_mul(width)?;
    let mask = pq.return_mask;
    let bands = planes.checked_sub(usize::from(mask)).filter(|b| *b > 0)?;
    let byte_len = planes.checked_mul(pixels)?.checked_mul(4)?;
    let end = start.checked_add(byte_len)?;
    let body = data.get(start..end)?;
    let floats: Vec<f32> = body.chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])).collect();
    let (values, there) = floats.split_at(bands * pixels);
    // A pixel that is not there is no value, whatever the renderer filled it with.
    let values: Vec<f32> = if mask {
        values
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let m = there[i % pixels];
                if !m.is_finite() || m == 0.0 { f32::NAN } else { *v }
            })
            .collect()
    } else {
        values.to_vec()
    };
    let request = if bands == 1 && pq.expr_raw.is_none() && pq.asset_exprs.is_empty() {
        let rescale = pq
            .first_numeric_rescale()
            .ok()
            .flatten()
            .unwrap_or((0.0, 255.0));
        BandRequest::Single { band_1based: 1, rescale, colormap: pq.colormap }
    } else {
        BandRequest::MultiBand { bands_1based: (1..=bands as u16).collect() }
    };
    let custom = match first {
        Some(first) => resolve_custom_lut(pq, first, &request).ok()?,
        None => pq
            .custom_colormap_json
            .as_deref()
            .map(|json| CustomColormap::from_json_str_with_type(json, !pq.rescale.is_empty(), pq.colormap_type_linear))
            .transpose()
            .ok()?,
    };
    // Preserve all N bands for 2-band and 4+-band rescaled arrays when no colormap/formula is active.
    if bands != 1
        && bands != 3
        && pq.colormap == ColormapName::Grayscale
        && custom.is_none()
        && pq.color_formula.is_none()
    {
        let out_planes = bands + usize::from(mask);
        let hdr = cogzilla_kernel::encode_npy_header("|u1", &[out_planes, height, width]);
        let mut out = Vec::with_capacity(hdr.len() + out_planes * pixels);
        out.extend_from_slice(&hdr);
        let mut valid = if mask { vec![0u8; pixels] } else { Vec::new() };
        let r0 = pq.first_numeric_rescale().ok().flatten();
        for b in 0..bands {
            let (min, max) = pq
                .numeric_rescale_at(b)
                .ok()
                .flatten()
                .or(r0)
                .unwrap_or((0.0, 255.0));
            let plane = &values[b * pixels..(b + 1) * pixels];
            for (p, &v) in plane.iter().enumerate() {
                if v.is_finite() {
                    out.push(paint::rescale_byte(v, min, max));
                    if mask {
                        valid[p] = 255;
                    }
                } else {
                    out.push(0);
                }
            }
        }
        if mask {
            out.extend_from_slice(&valid);
        }
        return Some(Bytes::from(out));
    }
    let selected = cogzilla_catalog::pixel_selection::Selected { bands, values };
    let grey = bands < 3 && pq.colormap == ColormapName::Grayscale && custom.is_none();
    let rgba = paint_selected(selected, pixels, &request, pq, custom.as_ref()).ok()?;
    let shown = if grey { 1 } else { 3 };
    let planes = shown + usize::from(mask);
    let hdr = cogzilla_kernel::encode_npy_header("|u1", &[planes, height, width]);
    let mut out = Vec::with_capacity(hdr.len() + planes * pixels);
    out.extend_from_slice(&hdr);
    for band in 0..shown {
        out.extend(rgba.chunks_exact(4).map(|px| px[band]));
    }
    if mask {
        out.extend(rgba.chunks_exact(4).map(|px| if px[3] == 0 { 0 } else { 255 }));
    }
    Some(Bytes::from(out))
}

/// Apply `ArrayAsked` (typed `.npy`/`.tif` or painted `|u1` `.npy`) over already-opened `cogs`.
/// Single shared entry point used by `/cog`, `/stac`, and `/mosaicjson` so all three route
/// families produce identical dtypes, mask sentinels, and GeoTIFF nodata metadata.
pub(super) fn apply_array_asked<A: StacAssetLike>(
    asked: Option<ArrayAsked>,
    assets: &[A],
    expression_override: Option<&str>,
    data: Bytes,
) -> Bytes {
    let Some(asked) = asked.filter(|_| may_be_f32_array(&data)) else {
        return data;
    };
    if assets.is_empty() {
        return data;
    }
    match asked {
        ArrayAsked::Typed(rule, _, expression, mask, stages, query_nodata, pq) => {
            let reads: Vec<_> = assets.iter().map(StacAssetLike::asset_sample_type).collect();
            let kind = match &stages {
                Some((own, request)) if own.len() == reads.len() => {
                    rule.staged_kind(&reads, own, request)
                }
                _ => rule.kind(&reads, expression_override.or(expression.as_deref())),
            };
            let rounding = kind.and_then(|kind| rule.rounding(kind));
            let nodata_fill = if matches!(rule, array_type::ArrayRule::Data { .. })
                && expression_override.or(expression.as_deref()).is_none()
            {
                query_nodata.or_else(|| assets[0].asset_nodata_f64())
            } else {
                None
            };
            array_in_its_type_rounded(
                data,
                kind,
                mask,
                nodata_fill,
                rounding,
                pq.geotiff_write_options(),
            )
        }
        ArrayAsked::Shown(pq) => {
            shown_array(&pq, assets.first().and_then(StacAssetLike::asset_as_cog), &data).unwrap_or(data)
        }
    }
}

pub(super) async fn resolve_shown_array_asked(
    engine: &TileEngine,
    asked: ArrayAsked,
    cogs: &[Arc<cogzilla_io::OpenedCog>],
    slot_bands: Option<&[u16]>,
) -> ArrayAsked {
    let ArrayAsked::Shown(mut pq) = asked else {
        return asked;
    };
    if pq.has_percentile_rescale() && !cogs.is_empty() {
        let db = if cogs.len() > 1 {
            cogs.len() as u16
        } else {
            data_band_count(cogs[0].index.full_res())
        };
        let st = widest_sample_type(cogs);
        let _ = crate::stats::auto_rescale::resolve_cog_rescale(
            engine,
            &mut pq,
            cogs,
            slot_bands,
            db,
            st,
            OutputFormat::Npy,
            "application/x-npy",
        )
        .await;
    }
    ArrayAsked::Shown(pq)
}

/// A `/cog` answer in the type TiTiler writes its array in: the rasters at `urls` are
/// opened again (they are cached) for their types. Anything but a float32 array, and an
/// array whose rasters cannot be opened, is left as it is.
pub(super) async fn cog_array_in_its_type(
    engine: &TileEngine,
    asked: Option<ArrayAsked>,
    urls: &[String],
    data: Bytes,
) -> Bytes {
    let Some(asked) = asked.filter(|_| may_be_f32_array(&data)) else {
        return data;
    };
    let nodata = match &asked {
        ArrayAsked::Shown(pq) => pq.nodata,
        _ => None,
    };
    let Ok(cogs) = open_query_urls(engine, urls, nodata).await else {
        return data;
    };
    let asked = resolve_shown_array_asked(engine, asked, &cogs, None).await;
    apply_array_asked(Some(asked), &cogs, None, data)
}

/// Multi-epoch / single-item wrapper around [`stac_array_in_its_type`].
pub(super) async fn stac_items_array_in_its_type(
    engine: &TileEngine,
    asked: Option<ArrayAsked>,
    items: &[Arc<crate::stac::StacItem>],
    data: Bytes,
) -> Bytes {
    if items.len() <= 1 {
        if let Some(item) = items.first() {
            return stac_array_in_its_type(engine, asked, item, data).await;
        }
        return data;
    }
    let Some(asked) = asked.filter(|_| may_be_f32_array(&data)) else {
        return data;
    };
    let (pq_ref, expression, nodata) = match &asked {
        ArrayAsked::Typed(_, _, expression, _, _, _, pq) => (pq.as_ref(), expression.clone(), None),
        ArrayAsked::Shown(pq) => (pq.as_ref(), pq.expr_raw.clone(), pq.nodata),
    };
    let Ok(plan) = crate::stac::plan_multi_epoch_stac(
        items,
        &pq_ref.asset_entries,
        &pq_ref.asset_bidx_by_name,
        expression.as_deref(),
        &pq_ref.bidx,
    ) else {
        return data;
    };
    let Ok(resolved) = crate::stac::open_multi_epoch_assets(
        engine,
        items,
        &plan,
        pq_ref.zarr_variable.as_deref(),
        pq_ref.zarr_group.as_deref(),
        &pq_ref.zarr_sel,
        pq_ref.zarr_decode_times,
        nodata,
        true,
    )
    .await
    else {
        return data;
    };
    let Ok((exp_assets, slot_bands, rewritten_expr, _)) = crate::stac::finalize_multi_epoch_expr(
        items,
        &plan,
        resolved.as_polymorphic(),
        expression.as_deref(),
        pq_ref.asset_as_band,
    ) else {
        return data;
    };
    let asked = match asked {
        ArrayAsked::Shown(mut pq) if pq.has_percentile_rescale() => {
            if let Some(ref rw) = rewritten_expr {
                pq.expr_raw = Some(rw.clone());
            }
            if exp_assets
                .iter()
                .all(|a| matches!(a, crate::stac::StacRasterAsset::Cog(_)))
            {
                let cogs: Vec<Arc<cogzilla_io::OpenedCog>> =
                    exp_assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
                resolve_shown_array_asked(engine, ArrayAsked::Shown(pq), &cogs, slot_bands.as_deref())
                    .await
            } else {
                ArrayAsked::Shown(pq)
            }
        }
        other => other,
    };
    apply_array_asked(Some(asked), &exp_assets, rewritten_expr.as_deref(), data)
}

/// A `/stac` answer in the type TiTiler writes its array in, from the types of the item's
/// assets that were read and the band math as it was rewritten over them. As
/// [`cog_array_in_its_type`].
pub(super) async fn stac_array_in_its_type(
    engine: &TileEngine,
    asked: Option<ArrayAsked>,
    item: &crate::stac::StacItem,
    data: Bytes,
) -> Bytes {
    let Some(asked) = asked.filter(|_| may_be_f32_array(&data)) else {
        return data;
    };
    let (pq_ref, expression, nodata) = match &asked {
        ArrayAsked::Typed(_, _, expression, _, _, _, pq) => (pq.as_ref(), expression.clone(), None),
        ArrayAsked::Shown(pq) => (pq.as_ref(), pq.expr_raw.clone(), pq.nodata),
    };
    let Ok(names) = crate::stac::select_stac_asset_names(item, &pq_ref.assets, expression.as_deref()) else {
        return data;
    };
    let slot_opts = stac::stac_zarr_slot_opts(pq_ref, &names);
    let Ok((names, resolved, expression)) = crate::stac::resolve_stac_assets_poly(
        engine,
        item,
        &pq_ref.assets,
        &slot_opts,
        pq_ref.zarr_variable.as_deref(),
        pq_ref.zarr_group.as_deref(),
        &pq_ref.zarr_sel,
        pq_ref.zarr_decode_times,
        expression.as_deref(),
        nodata,
        true,
    )
    .await
    else {
        return data;
    };
    let assets = resolved.into_raster_assets();
    let asked = match asked {
        ArrayAsked::Typed(rule, entries, expr, mask, Some((own, request)), query_nodata, pq) if entries != names => {
            let of_name = |name: &String| -> Vec<&String> {
                entries.iter().zip(&own).filter(|(n, _)| *n == name).filter_map(|(_, e)| e.as_ref()).collect()
            };
            let own = names
                .iter()
                .zip(occurrences(&names))
                .map(|(name, nth)| {
                    let exprs = of_name(name);
                    exprs.get(nth).or(exprs.last()).map(|e| (*e).clone())
                })
                .collect();
            ArrayAsked::Typed(rule, entries, expr, mask, Some((own, request)), query_nodata, pq)
        }
        ArrayAsked::Shown(mut pq) if pq.has_percentile_rescale() => {
            if assets.iter().all(|a| matches!(a, crate::stac::StacRasterAsset::Cog(_))) {
                let cogs: Vec<Arc<cogzilla_io::OpenedCog>> =
                    assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
                let expanded = expand_stac_asset_bidx(&mut pq, &names, cogs, expression.clone(), true);
                if let Ok((exp_cogs, slot_bands)) = expanded {
                    let resolved = resolve_shown_array_asked(engine, ArrayAsked::Shown(pq), &exp_cogs, slot_bands.as_deref()).await;
                    return apply_array_asked(Some(resolved), &exp_cogs, expression.as_deref(), data);
                }
            }
            ArrayAsked::Shown(pq)
        }
        asked => asked,
    };
    apply_array_asked(Some(asked), &assets, expression.as_deref(), data)
}

/// A `/mosaicjson` (or `/mosaic`) answer in the type TiTiler writes its array in, using the
/// exact same [`apply_array_asked`] writer as `/cog` and `/stac`. Zero overhead for non-array
/// image formats (short-circuits immediately on `!may_be_f32_array(&data)`).
pub(super) async fn mosaic_array_in_its_type(
    engine: &TileEngine,
    asked: Option<ArrayAsked>,
    urls: &[String],
    selection: cogzilla_catalog::pixel_selection::Selection,
    data: Bytes,
) -> Bytes {
    let Some(asked) = asked.filter(|_| may_be_f32_array(&data)) else {
        return data;
    };
    if let ArrayAsked::Typed(_, _, _, mask, _, _, pq) = &asked {
        let tiff_opts = pq.geotiff_write_options();
        match selection {
            cogzilla_catalog::pixel_selection::Selection::Stdev => {
                return array_in_its_type(
                    data,
                    Some(cogzilla_raster::SampleType::Float64),
                    *mask,
                    tiff_opts,
                );
            }
            cogzilla_catalog::pixel_selection::Selection::Iqr => {
                let kind = if data.starts_with(b"II*\0") || data.starts_with(b"II+\0") {
                    cogzilla_raster::SampleType::Float64
                } else {
                    cogzilla_raster::SampleType::Float32
                };
                return array_in_its_type(data, Some(kind), *mask, tiff_opts);
            }
            cogzilla_catalog::pixel_selection::Selection::Count => {
                let kind = if urls.len().min(64) <= 255 {
                    cogzilla_raster::SampleType::Uint8
                } else {
                    cogzilla_raster::SampleType::Uint16
                };
                return array_in_its_type(data, Some(kind), *mask, tiff_opts);
            }
            _ => {}
        }
    }
    let cap = urls.len().min(64);
    let mut cogs = Vec::with_capacity(cap);
    for u in urls.iter().take(cap) {
        if let Ok(cog) = engine.store.open_uri(u).await {
            cogs.push(cog);
        }
    }
    apply_array_asked(Some(asked), &cogs, None, data)
}

/// A rendered `/cog` tile, its array in its type: what the tile cache keeps.
pub(super) async fn cog_tile_in_its_type(
    engine: &TileEngine,
    asked: Option<ArrayAsked>,
    urls: &[String],
    rendered: impl std::future::Future<Output = Result<(Bytes, &'static str, Option<String>), EngineError>>,
) -> Result<(Bytes, &'static str, Option<String>), EngineError> {
    let (data, ct, etag_extra) = rendered.await?;
    Ok((cog_array_in_its_type(engine, asked, urls, data).await, ct, etag_extra))
}

/// A rendered `/stac` tile, its array in its type: what the tile cache keeps. The item is
/// the one the tile was drawn from, named by `url` or read from pgSTAC.
pub(super) async fn stac_tile_in_its_type(
    engine: &TileEngine,
    asked: Option<ArrayAsked>,
    source: StacSource,
    rendered: impl std::future::Future<Output = Result<(Bytes, &'static str, Option<String>), EngineError>>,
) -> Result<(Bytes, &'static str, Option<String>), EngineError> {
    let (data, ct, etag_extra) = rendered.await?;
    if asked.is_none() || !may_be_f32_array(&data) {
        return Ok((data, ct, etag_extra));
    }
    match source.load_epochs(engine).await {
        Ok(items) => Ok((
            stac_items_array_in_its_type(engine, asked, &items, data).await,
            ct,
            etag_extra,
        )),
        Err(_) => Ok((data, ct, etag_extra)),
    }
}

/// GeoTIFF options for [`wrap_geotiff_fmt`]: skip intermediate compression/tiling when a
/// downstream [`ArrayAsked::Typed`] retype pass will rewrite the final GeoTIFF cleanly in
/// a single compression pass.
#[inline]
pub(super) fn geotiff_stage_options(
    pq: &ParsedQuery,
    fmt: OutputFormat,
    ct: &str,
    will_retype: bool,
) -> GeoTiffWriteOptions {
    if will_retype
        && ct == GEOTIFF_CONTENT_TYPE
        && matches!(
            fmt,
            OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy
        )
    {
        GeoTiffWriteOptions::default()
    } else {
        pq.geotiff_write_options()
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_image_output(
    data: Bytes,
    ct: &'static str,
    fmt: OutputFormat,
    auto_fmt: bool,
    out_w: u32,
    out_h: u32,
    bbox: [f64; 4],
    epsg: u16,
    jpeg_quality: u8,
    return_mask: bool,
    tiff_options: GeoTiffWriteOptions,
) -> (Bytes, &'static str) {
    if auto_fmt {
        encode_auto_image(out_w as usize, out_h as usize, &data, jpeg_quality, return_mask)
    } else {
        (
            wrap_geotiff_fmt(
                data,
                ct,
                fmt,
                out_w,
                out_h,
                bbox,
                epsg,
                return_mask,
                tiff_options,
            ),
            ct,
        )
    }
}

pub(super) fn attach_x_assets<B>(resp: &mut Response<B>, assets: &[String]) {
    if assets.is_empty() || !resp.status().is_success() {
        return;
    }
    let joined = assets
        .iter()
        .map(|u| cogzilla_io::redact_http_url(u))
        .collect::<Vec<_>>()
        .join(",");
    if let Ok(hv) = hyper::header::HeaderValue::from_str(&joined) {
        resp.headers_mut().insert("x-assets", hv);
    }
}

pub(super) fn attach_x_failed_assets<B>(resp: &mut Response<B>, failed: &[String]) {
    if failed.is_empty() || !resp.status().is_success() {
        return;
    }
    let joined = failed
        .iter()
        .map(|u| cogzilla_io::redact_http_url(u))
        .collect::<Vec<_>>()
        .join(",");
    if let Ok(hv) = hyper::header::HeaderValue::from_str(&joined) {
        resp.headers_mut().insert("x-failed-assets", hv);
    }
}

pub(super) fn parse_ext_format(
    ext: &str,
    webp_quality: Option<f32>,
    jpeg_quality: u8,
) -> Result<(OutputFormat, &'static str), EngineError> {
    match ext {
        "png" | "pngraw" | "" => Ok((OutputFormat::Png, "image/png")),
        "tif" | "tiff" => Ok((OutputFormat::RawRgba, GEOTIFF_CONTENT_TYPE)),
        "webp" => Ok((
            OutputFormat::Webp {
                quality: webp_quality,
            },
            "image/webp",
        )),
        "jpg" | "jpeg" => Ok((OutputFormat::Jpeg { quality: jpeg_quality }, "image/jpeg")),
        "f32" | "bin" | "raw" => Ok((OutputFormat::RawF32, "application/octet-stream")),
        "npy" => Ok((OutputFormat::Npy, "application/x-binary")),
        other => Err(EngineError::BadRequest(format!(
            "unsupported format '.{other}' (use .png, .webp, .jpg, or .f32)"
        ))),
    }
}

