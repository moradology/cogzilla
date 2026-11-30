//! Pure array/band/dtype resolution and painted-array encoding shared across `/cog`,
//! `/stac`, and `/mosaicjson` route families (compatible with `wasm32`).

use std::future::Future;

use bytes::Bytes;
use cogzilla_catalog::pixel_selection::{Selected, Selection};
use cogzilla_kernel::geotiff::GeoTiffWriteOptions;
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormap, encode_npy_header, f32_npy_shape,
    safe_rescale_denom,
};
use cogzilla_raster::SampleType;

use crate::BandRequest;
use crate::array_type::{ArrayRule, ArrayRuleQuery};
use crate::server_core::format::{
    StacAssetLike, array_in_its_type, array_in_its_type_rounded, may_be_f32_array,
};
use crate::server_core::paint::{self, Paint};

/// What a `/cog`, `/stac`, or `/mosaicjson` array is decided by.
#[derive(Clone)]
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
    /// The picture's bytes, for a `.npy` asked with a rescale, a colour map or a colour
    /// formula: the request, which says how they are painted.
    Shown(Box<Q>),
}

impl<Q> ArrayAsked<Q> {
    pub fn query_ref(&self) -> &Q {
        match self {
            Self::Typed(_, _, _, _, _, _, pq) | Self::Shown(pq) => pq,
        }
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

    pub fn shown_nodata(&self, nodata: impl FnOnce(&Q) -> Option<f32>) -> Option<f32> {
        match self {
            Self::Shown(pq) => nodata(pq),
            Self::Typed(..) => None,
        }
    }

    pub fn expr_and_nodata(
        &self,
        pq_expr: impl FnOnce(&Q) -> Option<String>,
        pq_nodata: impl FnOnce(&Q) -> Option<f32>,
    ) -> (&Q, Option<String>, Option<f32>) {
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
    Fut: Future<Output = Bytes>,
{
    let (data, ct, etag) = rendered.await?;
    Ok((retype(data).await, ct, etag))
}

/// Pure query parameters needed to paint a float32 `.npy` into `|u1` bytes.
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
    let shown = npy && pq.is_shown();
    shown.then(|| ArrayAsked::Shown(Box::new(pq.clone())))
}

/// Remap per-asset expression stages when resolved asset `names` differ from requested `entries`.
pub fn remap_staged_own_exprs(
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
    resolve_custom: impl FnOnce(&BandRequest) -> Option<Option<CustomColormap>>,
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
    let r0 = spec.rescale_ranges.first().copied();
    let request = if bands == 1 && !spec.has_expr {
        BandRequest::Single {
            band_1based: 1,
            rescale: r0.unwrap_or((0.0, 255.0)),
            colormap: spec.colormap,
        }
    } else {
        BandRequest::MultiBand {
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
    let mut selected = Selected { bands, values };
    let grey = bands < 3 && spec.colormap == ColormapName::Grayscale && custom.is_none();
    let formula = match spec.color_formula {
        Some(s) => Some(ColorFormula::parse(s).ok()?),
        None => None,
    };
    let three = selected.bands >= 3;
    let paint = match (Paint::of(&request), &request) {
        (Some(p @ Paint::Gray { .. }), _) if !three => p,
        (_, BandRequest::MultiBand { .. }) if three && spec.has_rescale => {
            let a = r0.unwrap_or((0.0, 255.0));
            let b = spec.rescale_ranges.get(1).copied().unwrap_or(a);
            let c = spec.rescale_ranges.get(2).copied().unwrap_or(a);
            Paint::Rgb { min: [a.0, b.0, c.0], max: [a.1, b.1, c.1] }
        }
        (_, BandRequest::MultiBand { .. }) if !three && spec.has_rescale => {
            let (min, max) = r0.unwrap_or((0.0, 255.0));
            Paint::Gray { min, max, colormap: spec.colormap }
        }
        _ if three => Paint::Rgb { min: [0.0; 3], max: [255.0; 3] },
        _ => Paint::Gray { min: 0.0, max: 255.0, colormap: spec.colormap },
    };
    let rgba = if three {
        selected.bands = 3;
        let mut rgba = paint.rgba(&selected, pixels);
        if let Some(f) = &formula {
            f.apply_buffer_in_place(&mut rgba, 4);
        }
        rgba
    } else if let (Some(custom), Paint::Gray { min, max, .. }) = (custom.as_ref(), paint) {
        let inv = 255.0 / safe_rescale_denom(min, max);
        let mut rgba = vec![0u8; pixels * 4];
        for (px, v) in rgba.chunks_exact_mut(4).zip(&selected.values) {
            if v.is_finite() {
                px.copy_from_slice(&custom.lookup(*v, min, inv));
            }
        }
        if let Some(f) = &formula {
            f.apply_buffer_in_place(&mut rgba, 4);
        }
        rgba
    } else {
        match &formula {
            Some(f) => paint.rgba_through(&selected, pixels, &paint::formula_levels(f)),
            None => paint.rgba(&selected, pixels),
        }
    };
    let shown = if grey { 1 } else { 3 };
    let out_planes = shown + usize::from(mask);
    let hdr = encode_npy_header("|u1", &[out_planes, height, width]);
    let mut out = Vec::with_capacity(hdr.len() + out_planes * pixels);
    out.extend_from_slice(&hdr);
    for band in 0..shown {
        out.extend(rgba.chunks_exact(4).map(|px| px[band]));
    }
    if mask {
        out.extend(rgba.chunks_exact(4).map(|px| if px[3] == 0 { 0 } else { 255 }));
    }
    Some(Bytes::from(out))
}

/// Apply [`ArrayAsked`] over already-opened `assets`.
pub fn apply_array_asked<Q, A: StacAssetLike>(
    asked: Option<ArrayAsked<Q>>,
    assets: &[A],
    expression_override: Option<&str>,
    data: Bytes,
    geotiff_opts: impl FnOnce(&Q) -> GeoTiffWriteOptions,
    paint_shown: impl FnOnce(&Q, Option<&cogzilla_io::OpenedCog>, &[u8]) -> Option<Bytes>,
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
            let rounding = kind.and_then(|k| rule.rounding(k));
            let nodata_fill = if matches!(rule, ArrayRule::Data { .. })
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
                geotiff_opts(&pq),
            )
        }
        ArrayAsked::Shown(pq) => {
            paint_shown(&pq, assets.first().and_then(StacAssetLike::asset_as_cog), &data)
                .unwrap_or(data)
        }
    }
}

/// Selection-driven fixed dtype override for mosaic pixel selections (`Stdev`, `Iqr`, `Count`).
pub fn mosaic_selection_override_type(
    selection: Selection,
    url_count: usize,
    data: &[u8],
) -> Option<SampleType> {
    match selection {
        Selection::Stdev => Some(SampleType::Float64),
        Selection::Iqr => Some(
            if data.starts_with(b"II*\0") || data.starts_with(b"II+\0") {
                SampleType::Float64
            } else {
                SampleType::Float32
            },
        ),
        Selection::Count => Some(if url_count.min(64) <= 255 {
            SampleType::Uint8
        } else {
            SampleType::Uint16
        }),
        _ => None,
    }
}

/// Apply mosaic array retyping, short-circuiting on selection-driven fixed dtypes before opening
/// any scene COGs.
#[allow(clippy::too_many_arguments)]
pub async fn apply_mosaic_array_asked<Q, A, F, Fut>(
    asked: Option<ArrayAsked<Q>>,
    urls: &[String],
    selection: Selection,
    data: Bytes,
    open_cogs: F,
    geotiff_opts: impl FnOnce(&Q) -> GeoTiffWriteOptions,
    paint_shown: impl FnOnce(&Q, Option<&cogzilla_io::OpenedCog>, &[u8]) -> Option<Bytes>,
) -> Bytes
where
    A: StacAssetLike,
    F: FnOnce(usize) -> Fut,
    Fut: Future<Output = Vec<A>>,
{
    let Some(asked) = asked.filter(|_| may_be_f32_array(&data)) else {
        return data;
    };
    if let ArrayAsked::Typed(_, _, _, mask, _, _, pq) = &asked
        && let Some(kind) = mosaic_selection_override_type(selection, urls.len(), &data)
    {
        return array_in_its_type(data, Some(kind), *mask, geotiff_opts(pq));
    }
    let cogs = open_cogs(urls.len().min(64)).await;
    apply_array_asked(Some(asked), &cogs, None, data, geotiff_opts, paint_shown)
}

/// Join and redact a list of URLs/asset names for `x-assets` / `x-failed-assets` response headers.
pub fn format_redacted_asset_header(items: &[String]) -> Option<String> {
    if items.is_empty() {
        return None;
    }
    Some(
        items
            .iter()
            .map(|u| cogzilla_io::redact_http_url(u))
            .collect::<Vec<_>>()
            .join(","),
    )
}
