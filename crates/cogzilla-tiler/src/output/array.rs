//! Pure array/band/dtype resolution and painted-array encoding shared across `/cog`,
//! `/stac`, and `/mosaicjson` route families (compatible with `wasm32`).

use std::future::Future;

use crate::shims::GeoTiffWriteOptions;
use bytes::Bytes;
use cogzilla_kernel::pixel_selection::{Selected, Selection};
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormapLookup, encode_npy_header, f32_npy_shape,
};
use cogzilla_raster::{NodataFill, SampleType};

use crate::TilerError;
use crate::array_type::{ArrayRule, ArrayRuleQuery};
use crate::output::finalize::ArrayProduct;
use crate::output::select::{
    StacAssetLike, array_in_its_type, array_in_its_type_rounded, is_geotiff, may_be_f32_array,
    retype_staged_f32_npy_rounded, retype_staged_tiff_rounded,
};
use crate::plan::RenderStyle;
use crate::style::paint;

/// Known staged representation passed to a `Shown` painter without header sniffing (#3402).
#[derive(Debug, Clone, Copy)]
pub enum ShownProduct<'a> {
    /// Staged float32 `.npy` buffer to paint into `|u1` bytes.
    StagedF32Npy(&'a [u8]),
    /// Staged float32 multi-expression GeoTIFF to rescale into a uint8 GeoTIFF.
    StagedTiff(&'a [u8]),
}

/// Pre-expansion occurrence-level sample types and per-asset expressions for STAC staged band
/// math typing (`ArrayRule::staged_kind`), captured before `expand_stac_asset_bidx` mutates the
/// query or expands multi-band slots (#3402).
#[derive(Debug, Clone, Copy)]
pub struct StagedTypingInput<'a> {
    pub sample_types: &'a [SampleType],
    pub own_exprs: &'a [Option<String>],
}

/// What a `/cog`, `/stac`, or `/mosaicjson` array is decided by.
#[derive(Debug, Clone)]
pub enum ArrayAsked<Q> {
    /// The values in their type: the rule, the assets asked for (none on `/cog`), the band
    /// math, whether a mask was asked for, the assets' own band math and the request
    /// expression over it, and any explicit `?nodata=` override.
    Typed(
        ArrayRule,
        Vec<String>,
        Option<String>,
        bool,
        Option<(Vec<Option<String>>, String)>,
        Option<f64>,
        Box<Q>,
    ),
    /// Styling to apply after numeric rendering for a visual NPY or a rescaled
    /// multi-expression GeoTIFF.
    Shown(Box<Q>),
}

impl<Q> ArrayAsked<Q> {
    /// Finish a staged [`ArrayProduct`] when source or dtype resolution could not complete (#3402).
    pub fn fallback_product(
        &self,
        product: ArrayProduct,
        options: impl FnOnce(&Q) -> GeoTiffWriteOptions,
    ) -> Result<Bytes, TilerError> {
        match product {
            ArrayProduct::Complete(data) | ArrayProduct::StagedF32Npy(data) => Ok(data),
            ArrayProduct::StagedTiff(data) => match self {
                #[cfg(feature = "writer")]
                Self::Typed(.., pq) => Ok(
                    cogzilla_tiff::geotiff::reencode_staged_geotiff_if_needed(data, options(pq)),
                ),
                #[cfg(not(feature = "writer"))]
                Self::Typed(.., pq) => {
                    let _ = options(pq);
                    Ok(data)
                }
                Self::Shown(_) => Err(TilerError::Internal(
                    "cannot resolve sources for GeoTIFF rescale".into(),
                )),
            },
        }
    }

    /// Finish a typed TIFF when source or dtype resolution could not complete.
    pub fn fallback(
        &self,
        data: Bytes,
        options: impl FnOnce(&Q) -> GeoTiffWriteOptions,
    ) -> Result<Bytes, TilerError> {
        Ok(match self {
            #[cfg(feature = "writer")]
            Self::Typed(.., pq) => {
                cogzilla_tiff::geotiff::reencode_staged_geotiff_if_needed(data, options(pq))
            }
            #[cfg(not(feature = "writer"))]
            Self::Typed(.., pq) => {
                let _ = options(pq);
                data
            }
            Self::Shown(_) if is_geotiff(&data) => {
                return Err(TilerError::Internal(
                    "cannot resolve sources for GeoTIFF rescale".into(),
                ));
            }
            Self::Shown(_) => data,
        })
    }

    pub fn remap_staged_if_needed(self, names: &[String]) -> Self {
        match self {
            Self::Typed(r, entries, e, m, Some((own, req)), nd, pq) if entries != names => {
                let remapped = remap_staged_own_exprs(&entries, &own, names);
                Self::Typed(r, entries, e, m, Some((remapped, req)), nd, pq)
            }
            other => other,
        }
    }

    pub fn shown_nodata(&self, nodata: impl FnOnce(&Q) -> Option<f64>) -> Option<f64> {
        match self {
            Self::Shown(pq) => nodata(pq),
            Self::Typed(..) => None,
        }
    }

    pub fn expr_and_nodata(
        &self,
        pq_expr: impl FnOnce(&Q) -> Option<String>,
        pq_nodata: impl FnOnce(&Q) -> Option<f64>,
    ) -> (&Q, Option<String>, Option<f64>) {
        match self {
            Self::Typed(_, _, e, _, _, _, pq) => (pq.as_ref(), e.clone(), None),
            Self::Shown(pq) => (pq.as_ref(), pq_expr(pq), pq_nodata(pq)),
        }
    }
}

/// Apply an async retyping step to a rendered `(Bytes, content_type, etag)` tile result.
pub async fn tile_in_its_type<E, F, Fut>(
    rendered: impl Future<Output = Result<(Bytes, &'static str, Option<String>), E>>,
    retype: F,
) -> Result<(Bytes, &'static str, Option<String>), E>
where
    F: FnOnce(Bytes) -> Fut,
    Fut: Future<Output = Result<Bytes, E>>,
{
    let (data, ct, etag) = rendered.await?;
    Ok((retype(data).await?, ct, etag))
}

/// Rescale a staged numeric GeoTIFF without reducing its bands to RGB.
#[cfg(feature = "writer")]
pub fn rescale_expression_geotiff(
    data: &[u8],
    ranges: &[(f32, f32)],
    return_mask: bool,
    options: GeoTiffWriteOptions,
) -> Option<Bytes> {
    let ramps: Vec<_> = ranges
        .iter()
        .map(|&(lo, hi)| cogzilla_raster::RescaleSpec::new(lo, hi))
        .collect();
    let first = *ramps.first()?;
    cogzilla_tiff::geotiff::rescale_f32_expression_geotiff(
        data,
        return_mask,
        |band, value| {
            let ramp = ramps.get(band).copied().unwrap_or(first);
            f64::from(ramp.apply_u8(value as f32))
        },
        options,
    )
}

/// Pure query parameters needed to paint a float32 `.npy` into `|u1` bytes.
#[derive(Debug)]
pub struct ShownPaintSpec<'a> {
    pub return_mask: bool,
    pub colormap: ColormapName,
    pub has_expr: bool,
    pub has_rescale: bool,
    pub rescale_ranges: Vec<(f32, f32)>,
    pub color_formula: Option<&'a str>,
}

/// Compute the folded expression and per-asset stages for typing when assets carry their own
/// band math.
pub fn fold_asset_math_expr(
    own: Vec<Option<String>>,
    expr_raw: Option<String>,
) -> (String, (Vec<Option<String>>, String)) {
    let folded_expr = expr_raw.clone().unwrap_or_else(|| {
        own.iter()
            .map(|e| e.as_deref().unwrap_or("b1"))
            .collect::<Vec<_>>()
            .join(";")
    });
    let stages = (own, expr_raw.unwrap_or_default());
    (folded_expr, stages)
}

/// Decide [`ArrayAsked`] from a query implementing [`ArrayRuleQuery`].
#[allow(clippy::too_many_arguments)]
pub fn build_array_asked<Q: ArrayRuleQuery + Clone>(
    pq: &Q,
    last: Option<&&str>,
    assets: Vec<String>,
    expr_raw: Option<String>,
    return_mask: bool,
    asset_math_stages: Option<(Vec<Option<String>>, String)>,
    nodata: Option<f64>,
    format_param: Option<&str>,
) -> Option<ArrayAsked<Q>> {
    if let Some(rule) = ArrayRule::of(pq) {
        return Some(ArrayAsked::Typed(
            rule,
            assets,
            expr_raw,
            return_mask,
            asset_math_stages,
            nodata,
            Box::new(pq.clone()),
        ));
    }
    let npy = last.is_some_and(|l| l.ends_with(".npy")) || format_param == Some("npy");
    let tif = last.is_some_and(|l| l.ends_with(".tif") || l.ends_with(".tiff"))
        || matches!(format_param, Some("tif" | "tiff"));
    let multi = expr_raw.as_deref().is_some_and(|expr| {
        matches!(
            crate::algorithm_math::expression_parts(expr).count(),
            2 | 4..
        )
    });
    let shown = (npy || (tif && multi)) && pq.is_shown();
    shown.then(|| ArrayAsked::Shown(Box::new(pq.clone())))
}

/// Remap per-asset expression stages when resolved asset `names` differ from requested `entries`.
fn remap_staged_own_exprs(
    entries: &[String],
    own: &[Option<String>],
    names: &[String],
) -> Vec<Option<String>> {
    let mut counts = std::collections::HashMap::<&str, usize>::with_capacity(names.len());
    names
        .iter()
        .map(|name| {
            let nth = *counts
                .entry(name.as_str())
                .and_modify(|c| *c += 1)
                .or_insert(0);
            let exprs: Vec<&String> = entries
                .iter()
                .zip(own)
                .filter(|(n, _)| *n == name)
                .filter_map(|(_, e)| e.as_ref())
                .collect();
            exprs.get(nth).or(exprs.last()).map(|e| (*e).clone())
        })
        .collect()
}

/// Paint a float32 `.npy` of raw values into `|u1` bytes (preserving all bands for 2-band and
/// 4+-band rescaled arrays without colormap/formula, or 1 grey / 3 RGB bands otherwise, plus
/// optional `255`/`0` mask plane).
pub fn shown_array_bytes(
    spec: &ShownPaintSpec<'_>,
    data: &[u8],
    resolve_custom: impl FnOnce(&RenderStyle) -> Option<Option<CustomColormapLookup>>,
) -> Option<Bytes> {
    let (shape, start) = f32_npy_shape(data)?;
    let [planes, height, width] = shape[..] else {
        return None;
    };
    let pixels = height.checked_mul(width)?;
    let mask = spec.return_mask;
    let bands = planes.checked_sub(usize::from(mask)).filter(|b| *b > 0)?;
    let byte_len = planes.checked_mul(pixels)?.checked_mul(4)?;
    let end = start.checked_add(byte_len)?;
    let body = data.get(start..end)?;
    let floats: Vec<f32> = body
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
        .collect();
    let (values, there) = floats.split_at(bands * pixels);
    let mut values: Vec<f32> = if mask {
        values
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let m = there[i % pixels];
                if !m.is_finite() || m == 0.0 {
                    f32::NAN
                } else {
                    *v
                }
            })
            .collect()
    } else {
        values.to_vec()
    };
    if !mask && spec.has_expr && spec.has_rescale {
        crate::bbox::mask_expression_outputs(&mut values, pixels);
    }
    let r0 = spec.rescale_ranges.first().copied();
    let request = if bands == 1 && !spec.has_expr {
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: r0.unwrap_or((0.0, 255.0)),
            colormap: spec.colormap,
        }
    } else {
        RenderStyle::MultiBand {
            bands_1based: (1..=bands as u16).collect(),
        }
    };
    let custom = resolve_custom(&request)?;
    if bands != 1
        && bands != 3
        && spec.colormap == ColormapName::Grayscale
        && custom.is_none()
        && spec.color_formula.is_none()
    {
        let out_planes = bands + usize::from(mask);
        let hdr = encode_npy_header("|u1", &[out_planes, height, width]);
        let mut out = Vec::with_capacity(hdr.len() + out_planes * pixels);
        out.extend_from_slice(&hdr);
        let mut valid = if mask { vec![0u8; pixels] } else { Vec::new() };
        for b in 0..bands {
            let (min, max) = spec
                .rescale_ranges
                .get(b)
                .copied()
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
    let selected = Selected { bands, values };
    let grey = bands < 3 && spec.colormap == ColormapName::Grayscale && custom.is_none();
    let formula = match spec.color_formula {
        Some(s) => Some(ColorFormula::parse(s).ok()?),
        None => None,
    };
    let rescales = if spec.has_rescale {
        spec.rescale_ranges.as_slice()
    } else {
        &[]
    };
    let rgba = paint::paint_selected(
        selected,
        pixels,
        &request,
        rescales,
        spec.colormap,
        custom.as_ref(),
        formula.as_ref(),
    );
    Some(crate::encode::rgba_to_npy_u8(
        &rgba, width, height, grey, mask,
    ))
}

/// A valid dataset pixel can still be missing individual bands (#3256).
/// Restore each sentinel in the same units and order as the selected samples.
fn unscaled_nodata(
    asset: &impl StacAssetLike,
    bidx: &[u16],
    query_nodata: Option<f64>,
) -> Vec<f64> {
    let nd = query_nodata
        .or_else(|| asset.asset_nodata_f64())
        .unwrap_or(f64::NAN);
    let unscale = |b: u16| {
        let (scale, offset) = asset.asset_scale_offset_f64(usize::from(b.saturating_sub(1)));
        nd * scale + offset
    };
    if bidx.is_empty() {
        (1..=asset.asset_band_count()).map(unscale).collect()
    } else {
        bidx.iter().copied().map(unscale).collect()
    }
}

/// Apply [`ArrayAsked`] synchronously to a producer-tagged [`ArrayProduct`] over already-opened
/// `assets`, with zero header sniffing and zero metadata/source I/O (#3402).
#[allow(clippy::too_many_arguments)]
pub fn apply_array_product<Q: ArrayRuleQuery, A: StacAssetLike>(
    asked: Option<ArrayAsked<Q>>,
    resolved_pq: Option<&Q>,
    assets: &[A],
    staged: Option<StagedTypingInput<'_>>,
    expression_override: Option<&str>,
    product: ArrayProduct,
    geotiff_opts: impl FnOnce(&Q) -> GeoTiffWriteOptions,
    paint_shown: impl FnOnce(
        &Q,
        Option<&cogzilla_io::OpenedCog>,
        ShownProduct<'_>,
    ) -> Result<Option<Bytes>, TilerError>,
) -> Result<Bytes, TilerError> {
    if let ArrayProduct::Complete(bytes) = product {
        return Ok(bytes);
    }
    let Some(asked) = asked else {
        return Ok(product.into_bytes());
    };
    if assets.is_empty() {
        return asked.fallback_product(product, geotiff_opts);
    }
    match asked {
        ArrayAsked::Typed(rule, entries, expression, mask, stages, query_nodata, pq) => {
            let effective_pq = resolved_pq.unwrap_or(pq.as_ref());
            let expression = expression_override.or(expression.as_deref());
            let kind = if let Some(st) = staged
                && st.own_exprs.iter().any(Option::is_some)
            {
                let request = stages.as_ref().map_or("", |(_, req)| req.as_str());
                rule.staged_kind(st.sample_types, st.own_exprs, request)
            } else {
                let reads: Vec<_> = match staged {
                    Some(st) if !st.sample_types.is_empty() => st.sample_types.to_vec(),
                    _ => assets
                        .iter()
                        .map(StacAssetLike::asset_sample_type)
                        .collect(),
                };
                match &stages {
                    Some((own, request)) if own.len() == reads.len() => {
                        rule.staged_kind(&reads, own, request)
                    }
                    _ => rule.kind(&reads, expression),
                }
            };
            let rounding = kind.and_then(|k| rule.rounding(k));
            let direct = expression.is_none();
            match product {
                ArrayProduct::Complete(data) => Ok(data),
                ArrayProduct::StagedF32Npy(data) => {
                    let fills;
                    let nodata_fill = if direct
                        && !mask
                        && query_nodata.is_none()
                        && matches!(rule, ArrayRule::Data { unscale: false, .. })
                        && assets.len() > 1
                    {
                        let sentinel = |a: &A| a.asset_nodata_f64().unwrap_or(f64::NAN);
                        let bidx = effective_pq.bidx();
                        fills = if bidx.is_empty() {
                            assets.iter().map(sentinel).collect::<Vec<_>>()
                        } else {
                            bidx.iter()
                                .map(|&b| {
                                    b.checked_sub(1)
                                        .and_then(|i| assets.get(usize::from(i)))
                                        .map_or(f64::NAN, sentinel)
                                })
                                .collect()
                        };
                        NodataFill::PerBand(&fills)
                    } else if direct
                        && mask
                        && matches!(rule, ArrayRule::Data { unscale: true, .. })
                        && entries.is_empty()
                        && let [asset] = assets
                    {
                        fills = unscaled_nodata(asset, effective_pq.bidx(), query_nodata);
                        NodataFill::PerBand(&fills)
                    } else if direct && matches!(rule, ArrayRule::Data { unscale: false, .. }) {
                        NodataFill::Uniform(query_nodata.or_else(|| assets[0].asset_nodata_f64()))
                    } else {
                        NodataFill::Uniform(None)
                    };
                    Ok(retype_staged_f32_npy_rounded(
                        data,
                        kind,
                        mask,
                        nodata_fill,
                        rounding,
                    ))
                }
                ArrayProduct::StagedTiff(data) => {
                    let fills;
                    let nodata_fill = if direct
                        && mask
                        && matches!(rule, ArrayRule::Data { unscale: true, .. })
                        && entries.is_empty()
                        && let [asset] = assets
                    {
                        fills = unscaled_nodata(asset, effective_pq.bidx(), query_nodata);
                        NodataFill::PerBand(&fills)
                    } else if direct && matches!(rule, ArrayRule::Data { unscale: false, .. }) {
                        NodataFill::Uniform(query_nodata.or_else(|| {
                            // A GeoTIFF tag applies to all bands and pixels, so both STAC
                            // stacks and mosaics require agreement across assets. A
                            // single COG satisfies this check trivially.
                            let first = assets[0].asset_nodata_f64()?;
                            if !assets[1..].iter().all(|asset| {
                                asset
                                    .asset_nodata_f64()
                                    .is_some_and(|v| v == first || (v.is_nan() && first.is_nan()))
                            }) {
                                return None;
                            }
                            Some(first)
                        }))
                    } else {
                        NodataFill::Uniform(None)
                    };
                    Ok(retype_staged_tiff_rounded(
                        data,
                        kind,
                        mask,
                        nodata_fill,
                        rounding,
                        geotiff_opts(effective_pq),
                    ))
                }
            }
        }
        ArrayAsked::Shown(pq) => {
            let effective_pq = resolved_pq.unwrap_or(pq.as_ref());
            let first_cog = assets.first().and_then(StacAssetLike::asset_as_cog);
            let painted = match &product {
                ArrayProduct::StagedF32Npy(data) => {
                    paint_shown(effective_pq, first_cog, ShownProduct::StagedF32Npy(data))?
                }
                ArrayProduct::StagedTiff(data) => {
                    paint_shown(effective_pq, first_cog, ShownProduct::StagedTiff(data))?
                }
                ArrayProduct::Complete(_) => unreachable!("Complete returned above"),
            };
            match painted {
                Some(bytes) => Ok(bytes),
                None => ArrayAsked::Shown(pq).fallback_product(product, geotiff_opts),
            }
        }
    }
}

fn apply_resolved_array<Q: ArrayRuleQuery, A: StacAssetLike>(
    asked: ArrayAsked<Q>,
    assets: &[A],
    expression_override: Option<&str>,
    stack_fills: Option<&[f64]>,
    data: Bytes,
    geotiff_opts: impl FnOnce(&Q) -> GeoTiffWriteOptions,
    paint_shown: impl FnOnce(
        &Q,
        Option<&cogzilla_io::OpenedCog>,
        &[u8],
    ) -> Result<Option<Bytes>, TilerError>,
) -> Result<Bytes, TilerError> {
    if assets.is_empty() {
        return asked.fallback(data, geotiff_opts);
    }
    match asked {
        ArrayAsked::Typed(rule, entries, expression, mask, stages, query_nodata, pq) => {
            let reads: Vec<_> = assets
                .iter()
                .map(StacAssetLike::asset_sample_type)
                .collect();
            let expression = expression_override.or(expression.as_deref());
            let kind = match &stages {
                Some((own, request)) if own.len() == reads.len() => {
                    rule.staged_kind(&reads, own, request)
                }
                _ => rule.kind(&reads, expression),
            };
            let rounding = kind.and_then(|k| rule.rounding(k));
            let direct = expression.is_none();
            let fills;
            let nodata_fill = if let Some(values) = stack_fills {
                NodataFill::PerBand(values)
            } else if direct
                && mask
                && matches!(rule, ArrayRule::Data { unscale: true, .. })
                && entries.is_empty()
                && let [asset] = assets
            {
                fills = unscaled_nodata(asset, pq.bidx(), query_nodata);
                NodataFill::PerBand(&fills)
            } else if direct && matches!(rule, ArrayRule::Data { unscale: false, .. }) {
                NodataFill::Uniform(query_nodata.or_else(|| {
                    // A GeoTIFF tag applies to all bands and pixels, so both STAC
                    // stacks and mosaics require agreement across assets. A
                    // single COG satisfies this check trivially.
                    let first = assets[0].asset_nodata_f64()?;
                    if is_geotiff(&data)
                        && !assets[1..].iter().all(|asset| {
                            asset
                                .asset_nodata_f64()
                                .is_some_and(|v| v == first || (v.is_nan() && first.is_nan()))
                        })
                    {
                        return None;
                    }
                    Some(first)
                }))
            } else {
                NodataFill::Uniform(None)
            };
            Ok(array_in_its_type_rounded(
                data,
                kind,
                mask,
                nodata_fill,
                rounding,
                geotiff_opts(&pq),
            ))
        }
        ArrayAsked::Shown(pq) => match paint_shown(
            &pq,
            assets.first().and_then(StacAssetLike::asset_as_cog),
            &data,
        )? {
            Some(bytes) => Ok(bytes),
            None => ArrayAsked::Shown(pq).fallback(data, geotiff_opts),
        },
    }
}

/// Output types fixed by the selector, even for tiles without any source metadata.
pub fn mosaic_selection_dtype(selection: Selection, geotiff: bool) -> Option<SampleType> {
    match selection {
        Selection::Iqr if !geotiff => Some(SampleType::Float32),
        s if s.is_dispersion() => Some(SampleType::Float64),
        // MosaicJSON and catalog folds are limited to 64 scenes.
        Selection::Count => Some(SampleType::Uint8),
        _ => None,
    }
}

/// Apply mosaic array retyping, short-circuiting on selection-driven fixed dtypes before opening
/// any scene COGs.
pub async fn apply_mosaic_array_asked<Q, A, F, Fut>(
    asked: Option<ArrayAsked<Q>>,
    urls: &[String],
    selection: Selection,
    data: Bytes,
    open_cogs: F,
    geotiff_opts: impl FnOnce(&Q) -> GeoTiffWriteOptions,
    paint_shown: impl FnOnce(
        &Q,
        Option<&cogzilla_io::OpenedCog>,
        &[u8],
    ) -> Result<Option<Bytes>, TilerError>,
) -> Result<Bytes, TilerError>
where
    Q: ArrayRuleQuery,
    A: StacAssetLike,
    F: FnOnce(usize) -> Fut,
    Fut: Future<Output = Vec<A>>,
{
    let Some(asked) = asked.filter(|_| may_be_f32_array(&data)) else {
        return Ok(data);
    };
    if let ArrayAsked::Typed(_, _, _, mask, _, _, pq) = &asked
        && let Some(kind) = mosaic_selection_dtype(selection, is_geotiff(&data))
    {
        return Ok(array_in_its_type(data, Some(kind), *mask, geotiff_opts(pq)));
    }
    let cogs = open_cogs(urls.len().min(64)).await;
    apply_resolved_array(asked, &cogs, None, None, data, geotiff_opts, paint_shown)
}

#[cfg(test)]
mod tests;
