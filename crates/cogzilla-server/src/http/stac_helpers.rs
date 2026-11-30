use super::*;

/// The band math of the `nth` time (from 0) `asset_name` is asked for, or of the last time.
pub(super) fn stac_asset_expr_nth<'a>(pq: &'a ParsedQuery, asset_name: &str, nth: usize) -> Option<&'a str> {
    let mut of_it = pq.asset_exprs.iter().filter(|(n, _)| n == asset_name).map(|(_, e)| e.as_str());
    let last = of_it.clone().next_back();
    of_it.nth(nth).or(last)
}

/// How many times each of `names` came before it in `names`.
pub(super) fn occurrences(names: &[String]) -> Vec<usize> {
    names.iter().enumerate().map(|(i, n)| names[..i].iter().filter(|m| *m == n).count()).collect()
}

/// `expr` with each band token (`b3`, or `B3` as rio-tiler takes it) replaced by what `to`
/// makes of its number, counted from one; a token `to` has nothing for is left as it is.
pub(super) fn substitute_band_tokens(expr: &str, mut to: impl FnMut(usize) -> Option<String>) -> String {
    let bytes = expr.as_bytes();
    let mut out = String::with_capacity(expr.len() + 8);
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &expr[start..i];
            let replaced = ident.strip_prefix(['b', 'B']).filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())).and_then(|n| n.parse().ok()).and_then(&mut to);
            out.push_str(replaced.as_deref().unwrap_or(ident));
        } else {
            let ch = expr[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// The parts of an expression, `;` apart.
pub(super) fn expression_parts(expr: &str) -> impl Iterator<Item = &str> {
    expr.split(';').map(str::trim).filter(|p| !p.is_empty())
}

/// A request expression over the results of the assets' own band math: each `bK` of it is
/// the Kth result, worked out in brackets.
pub(super) fn compose_over_results(request: &str, results: &[String]) -> Result<String, EngineError> {
    let mut missing = None;
    let composed = substitute_band_tokens(request, |k| match results.get(k.wrapping_sub(1)) {
        Some(part) => Some(format!("({part})")),
        None => {
            missing.get_or_insert(k);
            None
        }
    });
    match missing {
        Some(k) => Err(EngineError::BadRequest(format!("band {k} out of range ({} bands)", results.len()))),
        None => Ok(composed),
    }
}

/// Whether `expr` names any of `names` (as `{asset}` or `{asset}_b{k}`), even where the name
/// is spelled as its band would be (an asset named `b2`).
pub(super) fn names_in_expression(expr: &str, names: &[String]) -> bool {
    let found = std::cell::Cell::new(false);
    let _ = crate::stac::rewrite_stac_expr_to(expr, names, |asset, _, _| {
        found.set(true);
        Ok(asset)
    });
    found.get()
}

/// Each of `names`' own band math and own bands: by entry when the query's entries are
/// `names` (an asset asked for twice keeps what each time asked), else by name. An entry's
/// own `|bidx=` wins over what `asset_bidx` gives its asset.
pub(super) fn stac_entry_options(pq: &ParsedQuery, names: &[String]) -> Vec<(Option<String>, Option<Vec<u16>>)> {
    let by_entry = pq.asset_entries.len() == names.len() && pq.asset_entries.iter().zip(names).all(|(e, n)| &e.name == n);
    if by_entry {
        return pq
            .asset_entries
            .iter()
            .map(|e| {
                let named = || pq.asset_bidx_by_name.iter().find(|(n, _)| n == &e.name).map(|(_, b)| b.clone());
                (e.expression.clone(), e.bands.clone().or_else(named))
            })
            .collect();
    }
    let nth = occurrences(names);
    names
        .iter()
        .zip(nth)
        .map(|(name, nth)| {
            (stac_asset_expr_nth(pq, name, nth).map(str::to_string), stac_asset_selected_bands(pq, name).map(<[u16]>::to_vec))
        })
        .collect()
}

/// The bands of a `/stac` request's assets as the renderer reads them, and its expression over
/// them, as rio-tiler stacks a STAC item: of several assets, every band of each (or those its
/// `|bidx=` picks), one after another, so that `bN` is the Nth band of the stack; an asset's
/// own band math (`|expression=`) is over all of its own bands, at its place in the stack, and
/// a request `expression` is then over the results. Asset names in the request expression
/// stand for the asset's first band in the stack (`{asset}_b{k}` for its band `k`), and `bN`
/// for the Nth band of the stack. Under `asset_as_band` each asset must give one band.
///
/// Returns the rasters to read, one per band read when that is not one band per asset,
/// with the band each is read for.
pub(super) fn expand_stac_asset_bidx<A: StacAssetLike>(
    pq: &mut ParsedQuery,
    names: &[String],
    cogs: Vec<A>,
    rewritten: Option<String>,
    read_names: bool,
) -> Result<(Vec<A>, Option<Vec<u16>>), EngineError> {
    let original = std::mem::replace(&mut pq.expr_raw, rewritten);
    let named = read_names && original.as_deref().is_some_and(|expr| names_in_expression(expr, names));
    let options = stac_entry_options(pq, names);
    let mut picked: Vec<Vec<u16>> = Vec::with_capacity(names.len());
    for ((name, cog), (own, sel)) in names.iter().zip(&cogs).zip(&options) {
        let nb = cog.asset_band_count();
        // An asset's band math is over all of its bands, and wins over its `bidx`.
        let bands: Vec<u16> = match (own, sel) {
            (Some(_), _) | (None, None) => (1..=nb).collect(),
            (None, Some(sel)) => {
                if let Some(&b) = sel.iter().find(|&&b| b == 0 || b > nb) {
                    return Err(EngineError::BadRequest(format!(
                        "band {b} out of range for asset '{name}' (dataset has {nb} bands)"
                    )));
                }
                sel.clone()
            }
        };
        let gives = own.as_deref().map_or(bands.len(), |own| expression_parts(own).count());
        if pq.asset_as_band && gives != 1 {
            return Err(EngineError::BadRequest(format!(
                "Can't use `asset_as_band` for multibands asset ('{name}' gives {gives} bands)"
            )));
        }
        picked.push(bands);
    }
    // The type of the folded band math's results, as numpy types them stage by stage: each
    // asset's own over its raster, stacked, then the request's (what an algorithm is given).
    if options.iter().any(|(own, _)| own.is_some()) {
        let reads: Vec<cogzilla_raster::SampleType> = cogs.iter().map(StacAssetLike::asset_sample_type).collect();
        let own: Vec<Option<String>> = options.iter().map(|(own, _)| own.clone()).collect();
        let request = pq.expr_raw.clone().unwrap_or_default();
        pq.band_math_type = array_type::ArrayRule::Math { unscale: pq.unscale }.staged_kind(&reads, &own, &request);
    }
    if names.len() == 1 {
        match &options[0] {
            (Some(own), _) => {
                let results: Vec<String> = expression_parts(own).map(str::to_string).collect();
                pq.expr_raw = Some(match pq.expr_raw.take() {
                    None => own.clone(),
                    Some(request) => compose_over_results(&request, &results)?,
                });
                pq.asset_exprs.clear();
                pq.asset_bidx.clear();
                pq.bidx.clear();
            }
            // Band math over the bands chosen reads them in their order: `bN` is the Nth
            // chosen, whatever top-level `bidx` came with it. On `/stac` the asset's name, read
            // first and whole, is the first band chosen and `{asset}_b{k}` its band `k`.
            (None, Some(sel)) => match original.as_deref() {
                Some(expr) if pq.expr_raw.is_some() => {
                    let read = if read_names { names } else { &[] };
                    let remapped = crate::stac::rewrite_stac_expr_with(
                        expr,
                        read,
                        |_, name, band| match band {
                            Some(k) => {
                                if sel.iter().any(|&b| usize::from(b) == k) {
                                    Ok(k)
                                } else {
                                    Err(EngineError::BadRequest(format!(
                                        "band {k} of asset '{name}' is not read"
                                    )))
                                }
                            }
                            None => Ok(sel.first().map_or(1, |&b| usize::from(b))),
                        },
                        |k| match sel.get(k.wrapping_sub(1)) {
                            Some(&b) => Ok(Some(usize::from(b))),
                            None => Err(EngineError::BadRequest(format!(
                                "band {k} out of range for asset '{}' ({} bands chosen)",
                                names[0],
                                sel.len()
                            ))),
                        },
                    )?;
                    pq.expr_raw = Some(remapped);
                }
                _ if pq.bidx.is_empty() => pq.bidx = sel.clone(),
                _ => {}
            },
            _ => {}
        }
        return Ok((cogs, None));
    }
    let offsets: Vec<usize> = picked
        .iter()
        .scan(0usize, |at, bands| {
            let first = *at;
            *at += bands.len();
            Some(first)
        })
        .collect();
    if options.iter().any(|(own, _)| own.is_some()) {
        if named {
            return Err(EngineError::BadRequest(
                "an expression over the results of the assets' own band math takes b1..bn, not asset names".into(),
            ));
        }
        let mut results: Vec<String> = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let count = picked[i].len();
            match &options[i].0 {
                Some(own) => {
                    for part in expression_parts(own) {
                        let mut beyond = None;
                        let shifted = substitute_band_tokens(part, |j| {
                            if (1..=count).contains(&j) {
                                Some(format!("b{}", offsets[i] + j))
                            } else {
                                beyond.get_or_insert(j);
                                None
                            }
                        });
                        if let Some(j) = beyond {
                            return Err(EngineError::BadRequest(format!(
                                "band {j} out of range for asset '{name}' (dataset has {count} bands)"
                            )));
                        }
                        results.push(shifted);
                    }
                }
                None => results.extend((1..=count).map(|k| format!("b{}", offsets[i] + k))),
            }
        }
        pq.expr_raw = Some(match pq.expr_raw.take() {
            None => results.join(";"),
            Some(request) => compose_over_results(&request, &results)?,
        });
        pq.asset_exprs.clear();
        pq.bidx.clear();
    } else if named && let Some(expr) = original {
        // An asset's name is its first band in the stack, `{asset}_b{k}` its band `k`; `bN`
        // stays the Nth band of the stack.
        pq.expr_raw = Some(crate::stac::rewrite_stac_expr_to(&expr, names, |asset, name, band| {
            let at = asset - 1;
            let place = match band {
                None => Some(0),
                Some(k) => picked[at].iter().position(|&b| usize::from(b) == k),
            };
            place.map(|p| offsets[at] + p + 1).ok_or_else(|| {
                EngineError::BadRequest(format!("band {} of asset '{name}' is not read", band.unwrap_or(0)))
            })
        })?);
    }
    if picked.iter().all(|bands| bands.as_slice() == [1]) {
        return Ok((cogs, None));
    }
    let slots: usize = picked.iter().map(Vec::len).sum();
    if slots > 16 {
        return Err(EngineError::BadRequest(format!(
            "{slots} bands over the assets are more than the 16 read at once; choose bands with `|bidx=`"
        )));
    }
    // Without band math every band read is an output, and an answer holds at most 15.
    if pq.expr_raw.is_none() && pq.bidx.is_empty() && slots > 15 {
        return Err(EngineError::BadRequest(format!(
            "{slots} bands over the assets are more than the 15 an answer holds; choose bands with `|bidx=` or `expression`"
        )));
    }
    let mut expanded_cogs = Vec::with_capacity(slots);
    let mut slot_bands = Vec::with_capacity(slots);
    for (cog, bands) in cogs.into_iter().zip(picked) {
        for b in bands {
            expanded_cogs.push(cog.clone());
            slot_bands.push(b);
        }
    }
    Ok((expanded_cogs, Some(slot_bands)))
}

/// A STAC item's band math for its statistics, read as rio-tiler stacks the assets: every band
/// of each (or those its `|bidx=` picks), an asset's own band math in its place, and the
/// request's expression over the stack ([`expand_stac_asset_bidx`]). Gives the slots to read
/// (the band of each, when not one band of each asset in order) and each result compiled and
/// described as TiTiler and titiler-pgstac describe it, in the names of the stacked bands;
/// no band math when the request and its assets have none. `on_stac`: the `/stac` routes,
/// where assets are named in band math.
#[allow(clippy::type_complexity)]
pub(super) fn stac_stats_band_math<A: StacAssetLike>(
    pq: &ParsedQuery,
    names: &[String],
    cogs: Vec<A>,
    rewritten_expr: Option<String>,
    on_stac: bool,
) -> Result<
    (
        Vec<A>,
        Option<Vec<u16>>,
        Option<(Vec<(String, ExprProgram)>, Option<cogzilla_zonal::histogram::HistDtype>)>,
    ),
    EngineError,
> {
    let options = stac_entry_options(pq, names);
    if rewritten_expr.is_none() && options.iter().all(|(own, _)| own.is_none()) {
        return Ok((cogs, None, None));
    }
    let counts: Vec<u16> = cogs.iter().map(StacAssetLike::asset_band_count).collect();
    let stack_names = item_stack_names(names, &counts, &options, pq.asset_as_band);
    // One band of each asset, as read: the stack is the assets in order, and the rewritten
    // expression reads it as it is.
    let one_band_each = counts.iter().all(|&c| c == 1) && options.iter().all(|(own, sel)| own.is_none() && sel.is_none());
    let mut slot_bands = None;
    let mut expanded = None;
    let (cogs, expr) = if one_band_each {
        (cogs, rewritten_expr.unwrap_or_default())
    } else {
        let mut stacked = pq.clone();
        let (cogs, slots) = expand_stac_asset_bidx(&mut stacked, names, cogs, rewritten_expr, on_stac)?;
        slot_bands = slots;
        let expr = stacked.expr_raw.clone().unwrap_or_default();
        expanded = Some(stacked);
        (cogs, expr)
    };
    let stacked = expanded.as_ref().unwrap_or(pq);
    let parts: Vec<&str> = expression_parts(&expr).collect();
    if parts.len() > 16 {
        return Err(EngineError::BadRequest("expression exceeds max 16 semicolon-separated outputs".into()));
    }
    let descriptions: Vec<String> = match pq.expr_raw.as_deref() {
        Some(request) => {
            let mut sorted_names: Vec<&str> = names.iter().map(String::as_str).collect();
            sorted_names.sort_by_key(|b| std::cmp::Reverse(b.len()));
            expression_parts(request)
                .map(|part| {
                    if on_stac && !sorted_names.is_empty() {
                        // Preserve verbatim asset names (including uppercase `B02` and
                        // hyphenated `SR-B1`) before substituting positional `bN`.
                        let bytes = part.as_bytes();
                        let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
                        let mut out = String::with_capacity(part.len());
                        let mut seg_start = 0usize;
                        let mut i = 0usize;
                        while i < bytes.len() {
                            let at_start = i == 0 || !is_ident(bytes[i - 1]);
                            let matched = if at_start {
                                sorted_names.iter().copied().find(|name| {
                                    part[i..].starts_with(name)
                                        && !bytes
                                            .get(i + name.len())
                                            .is_some_and(|&c| is_ident(c))
                                })
                            } else {
                                None
                            };
                            if let Some(name) = matched {
                                out.push_str(&substitute_band_tokens(&part[seg_start..i], |k| {
                                    stack_names.get(k.wrapping_sub(1)).cloned()
                                }));
                                out.push_str(name);
                                i += name.len();
                                seg_start = i;
                            } else {
                                i += part[i..].chars().next().map_or(1, char::len_utf8);
                            }
                        }
                        out.push_str(&substitute_band_tokens(&part[seg_start..], |k| {
                            stack_names.get(k.wrapping_sub(1)).cloned()
                        }));
                        out
                    } else {
                        substitute_band_tokens(part, |k| {
                            stack_names.get(k.wrapping_sub(1)).cloned()
                        })
                    }
                })
                .collect()
        }
        None => stack_names,
    };
    let described = parts
        .iter()
        .enumerate()
        .map(|(idx, part)| (descriptions.get(idx).cloned().unwrap_or_else(|| part.to_string()), part.to_string()))
        .collect();
    let compiled = compile_stats_parts(stacked, described, Some(reads_type(&cogs)))?;
    Ok((cogs, slot_bands, Some(compiled)))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_stac_raster_bbox_opt(
    engine: &TileEngine,
    assets: &[crate::stac::StacRasterAsset],
    slot_bands: Option<&[u16]>,
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    native_preview: bool,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    fmt: OutputFormat,
    nodata: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    cf: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
) -> Result<Bytes, EngineError> {
    render_stac_raster_bbox_opt_with_ortho(
        engine,
        assets,
        slot_bands,
        bbox,
        dst_crs,
        native_preview,
        out_w,
        out_h,
        poly_mask,
        bands,
        resample,
        fmt,
        nodata,
        custom_lut,
        cf,
        return_mask,
        unscale,
        &cogzilla_tiler::ortho::OrthoOptions::default(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_stac_raster_bbox_opt_with_ortho(
    engine: &TileEngine,
    assets: &[crate::stac::StacRasterAsset],
    slot_bands: Option<&[u16]>,
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    native_preview: bool,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    fmt: OutputFormat,
    nodata: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    cf: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<Bytes, EngineError> {
    if assets.iter().all(|a| matches!(a, crate::stac::StacRasterAsset::Cog(_))) {
        let cogs: Vec<Arc<cogzilla_io::OpenedCog>> = assets
            .iter()
            .filter_map(|a| a.as_cog().cloned())
            .collect();
        return render_stac_bbox_opt_with_ortho(
            engine,
            &cogs,
            slot_bands,
            bbox,
            dst_crs,
            native_preview,
            out_w,
            out_h,
            poly_mask,
            bands,
            resample,
            fmt,
            nodata,
            custom_lut,
            cf,
            return_mask,
            unscale,
            ortho,
        )
        .await;
    }
    let tiler_assets: Vec<cogzilla_tiler::stac::StacRasterAsset> = assets
        .iter()
        .map(crate::stac::StacRasterAsset::to_tiler_asset)
        .collect();
    cogzilla_tiler::stac::multi_asset::render_mixed_raster_bbox_with_ortho(
        &engine.tiler,
        &tiler_assets,
        bbox,
        dst_crs,
        native_preview,
        out_w as usize,
        out_h as usize,
        poly_mask,
        bands,
        resample,
        fmt,
        nodata,
        custom_lut,
        cf,
        return_mask,
        unscale,
        slot_bands,
        ortho,
    )
    .await
    .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_stac_bbox_opt(
    engine: &TileEngine,
    cogs: &[Arc<cogzilla_io::OpenedCog>],
    slot_bands: Option<&[u16]>,
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    native_preview: bool,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    fmt: OutputFormat,
    nodata: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    cf: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
) -> Result<Bytes, EngineError> {
    render_stac_bbox_opt_with_ortho(
        engine,
        cogs,
        slot_bands,
        bbox,
        dst_crs,
        native_preview,
        out_w,
        out_h,
        poly_mask,
        bands,
        resample,
        fmt,
        nodata,
        custom_lut,
        cf,
        return_mask,
        unscale,
        &cogzilla_tiler::ortho::OrthoOptions::default(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_stac_bbox_opt_with_ortho(
    engine: &TileEngine,
    cogs: &[Arc<cogzilla_io::OpenedCog>],
    slot_bands: Option<&[u16]>,
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    native_preview: bool,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    fmt: OutputFormat,
    nodata: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    cf: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<Bytes, EngineError> {
    if let Some(ab) = slot_bands {
        render_multi_asset_bbox_with_ortho(
            &engine.tiler,
            cogs,
            ab,
            bbox,
            dst_crs,
            native_preview,
            out_w,
            out_h,
            poly_mask,
            bands,
            resample,
            fmt,
            nodata,
            custom_lut,
            cf,
            return_mask,
            unscale,
            ortho,
        )
        .await
        .map_err(Into::into)
    } else if native_preview {
        render_native_preview(&engine.tiler,
            cogs,
            bbox,
            out_w,
            out_h,
            bands,
            resample,
            fmt,
            nodata,
            custom_lut,
            cf,
            return_mask,
            unscale,
        )
        .await
        .map_err(Into::into)
    } else {
        render_crs_bbox_with_ortho(&engine.tiler,
            cogs,
            bbox,
            dst_crs,
            out_w,
            out_h,
            poly_mask,
            bands,
            resample,
            fmt,
            nodata,
            custom_lut,
            cf,
            return_mask,
            unscale,
            ortho,
        )
        .await
        .map_err(Into::into)
    }
}

/// Resolve the effective output `(CrsModel, epsg)` for `/{cog,stac,mosaicjson}/bbox` routes:
/// explicit `?dst_crs=` wins, otherwise default to `?coord_crs=` (matching TiTiler 2.4 / `rio-tiler`),
/// falling back to `EPSG:4326`.
pub(super) fn resolve_bbox_dst_crs(pq: &ParsedQuery) -> Option<(cogzilla_proj::CrsModel, u16)> {
    pq.dst_crs
        .clone()
        .or_else(|| pq.coord_crs.clone().zip(pq.coord_crs_epsg))
}

pub(super) fn stac_asset_selected_bands<'a>(pq: &'a ParsedQuery, asset_name: &str) -> Option<&'a [u16]> {
    pq.asset_bidx
        .iter()
        .find(|(n, _)| n == asset_name)
        .map(|(_, bands)| bands.as_slice())
}

