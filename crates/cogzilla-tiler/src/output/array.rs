//! Pure array/band/dtype resolution and painted-array encoding shared across `/cog`,
//! `/stac`, and `/mosaicjson` route families (compatible with `wasm32`).

use std::future::Future;

use bytes::Bytes;
use cogzilla_kernel::pixel_selection::{Selected, Selection};
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormap, encode_npy_header, f32_npy_shape,
    safe_rescale_denom,
};
use cogzilla_raster::SampleType;

use crate::plan::RenderStyle;
use crate::array_type::{ArrayRule, ArrayRuleQuery};
use crate::output::select::{
    StacAssetLike, array_in_its_type, array_in_its_type_rounded, may_be_f32_array,
};
use crate::style::paint::{self, Paint};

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
    /// The picture's bytes, for a `.npy` asked with a rescale, a colour map or a colour
    /// formula: the request, which says how they are painted.
    Shown(Box<Q>),
}

impl<Q> ArrayAsked<Q> {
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
    Fut: Future<Output = Bytes>,
{
    let (data, ct, etag) = rendered.await?;
    Ok((retype(data).await, ct, etag))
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
    let shown = npy && pq.is_shown();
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
    resolve_custom: impl FnOnce(&RenderStyle) -> Option<Option<CustomColormap>>,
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
    let mut selected = Selected { bands, values };
    let grey = bands < 3 && spec.colormap == ColormapName::Grayscale && custom.is_none();
    let formula = match spec.color_formula {
        Some(s) => Some(ColorFormula::parse(s).ok()?),
        None => None,
    };
    let three = selected.bands >= 3;
    let paint = match (Paint::of(&request), &request) {
        (Some(p @ Paint::Gray { .. }), _) if !three => p,
        (_, RenderStyle::MultiBand { .. }) if three && spec.has_rescale => {
            let a = r0.unwrap_or((0.0, 255.0));
            let b = spec.rescale_ranges.get(1).copied().unwrap_or(a);
            let c = spec.rescale_ranges.get(2).copied().unwrap_or(a);
            Paint::Rgb { min: [a.0, b.0, c.0], max: [a.1, b.1, c.1] }
        }
        (_, RenderStyle::MultiBand { .. }) if !three && spec.has_rescale => {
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
            let nodata_fill = if matches!(rule, ArrayRule::Data { unscale: false, .. })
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
fn mosaic_selection_override_type(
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[derive(Debug, Clone, Default)]
    struct MockQuery {
        algorithm: Option<String>,
        cast_dtype: Option<String>,
        has_expr_raw: bool,
        has_asset_exprs: bool,
        unscale: bool,
        is_resampled: bool,
        is_shown: bool,
        expr: Option<String>,
        nodata: Option<f64>,
    }

    impl ArrayRuleQuery for MockQuery {
        fn algorithm(&self) -> Option<&str> {
            self.algorithm.as_deref()
        }
        fn cast_dtype(&self) -> Option<&str> {
            self.cast_dtype.as_deref()
        }
        fn has_expr_raw(&self) -> bool {
            self.has_expr_raw
        }
        fn has_asset_exprs(&self) -> bool {
            self.has_asset_exprs
        }
        fn unscale(&self) -> bool {
            self.unscale
        }
        fn is_resampled(&self) -> bool {
            self.is_resampled
        }
        fn is_shown(&self) -> bool {
            self.is_shown
        }
    }

    #[derive(Clone)]
    struct MockAsset {
        sample_type: SampleType,
        nodata: Option<f64>,
    }

    impl StacAssetLike for MockAsset {
        fn asset_band_count(&self) -> u16 {
            1
        }
        fn asset_sample_type(&self) -> SampleType {
            self.sample_type
        }
        fn asset_scale_offset(&self, _band_0based: usize) -> (f32, f32) {
            (1.0, 0.0)
        }
        fn asset_nodata_f64(&self) -> Option<f64> {
            self.nodata
        }
        fn asset_as_cog(&self) -> Option<&cogzilla_io::OpenedCog> {
            None
        }
    }

    fn make_f32_npy(planes: &[Vec<f32>], h: usize, w: usize) -> Bytes {
        let hdr = encode_npy_header("<f4", &[planes.len(), h, w]);
        let mut out = Vec::with_capacity(hdr.len() + planes.len() * h * w * 4);
        out.extend_from_slice(&hdr);
        for p in planes {
            for &v in p {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Bytes::from(out)
    }

    #[test]
    fn fold_asset_math_expr_folds_default_b1_and_explicit_expr() {
        let (folded, stages) = fold_asset_math_expr(vec![Some("b1*2".into()), None], None);
        assert_eq!(folded, "b1*2;b1");
        assert_eq!(stages.0, vec![Some("b1*2".into()), None]);
        assert_eq!(stages.1, "");

        let (folded2, stages2) =
            fold_asset_math_expr(vec![Some("b1+1".into()), Some("b2".into())], Some("b1-b2".into()));
        assert_eq!(folded2, "b1-b2");
        assert_eq!(stages2.1, "b1-b2");
    }

    #[test]
    fn build_array_asked_and_accessors_cover_typed_and_shown() {
        let q_data = MockQuery::default();
        let asked = build_array_asked(&q_data, Some(&"tile.npy"), vec![], None, true, None, Some(-9999.0), None);
        assert!(matches!(asked, Some(ArrayAsked::Typed(ArrayRule::Data { .. }, _, _, true, _, Some(-9999.0), _))));
        let asked = asked.unwrap();
        assert_eq!(asked.shown_nodata(|q| q.nodata), None);
        let (_, expr, nd) = asked.expr_and_nodata(|q| q.expr.clone(), |q| q.nodata);
        assert_eq!(expr, None);
        assert_eq!(nd, None);

        let q_shown = MockQuery {
            is_shown: true,
            expr: Some("b1+1".into()),
            nodata: Some(-1.0),
            ..MockQuery::default()
        };
        let shown = build_array_asked(&q_shown, Some(&"tile.npy"), vec![], None, false, None, None, None);
        assert!(matches!(shown, Some(ArrayAsked::Shown(_))));
        let shown = shown.unwrap();
        assert_eq!(shown.shown_nodata(|q| q.nodata), Some(-1.0));
        let (_, expr, nd) = shown.expr_and_nodata(|q| q.expr.clone(), |q| q.nodata);
        assert_eq!(expr.as_deref(), Some("b1+1"));
        assert_eq!(nd, Some(-1.0));

        // Non-npy with is_shown returns None
        assert!(build_array_asked(&q_shown, Some(&"tile.png"), vec![], None, false, None, None, None).is_none());
        // format_param == Some("npy") also activates Shown
        assert!(matches!(
            build_array_asked(&q_shown, None, vec![], None, false, None, None, Some("npy")),
            Some(ArrayAsked::Shown(_))
        ));
    }

    #[test]
    fn remap_staged_if_needed_reorders_duplicate_and_subset_entries() {
        let q = MockQuery { has_expr_raw: true, ..MockQuery::default() };
        let entries = vec!["a".into(), "b".into(), "a".into()];
        let own = vec![Some("b1+1".into()), Some("b2".into()), Some("b1+2".into())];
        let asked = build_array_asked(
            &q,
            Some(&"tile.npy"),
            entries,
            None,
            false,
            Some((own, "b1+b2".into())),
            None,
            None,
        )
        .unwrap();

        let remapped = asked.remap_staged_if_needed(&["a".into(), "a".into(), "a".into(), "c".into()]);
        match remapped {
            ArrayAsked::Typed(_, _, _, _, Some((mapped_own, req)), _, _) => {
                assert_eq!(req, "b1+b2");
                assert_eq!(
                    mapped_own,
                    vec![
                        Some("b1+1".into()),
                        Some("b1+2".into()),
                        Some("b1+2".into()),
                        None,
                    ]
                );
            }
            other => panic!("expected Typed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn tile_in_its_type_applies_async_retype_and_propagates_error() {
        let ok = tile_in_its_type(
            async { Ok::<_, &str>((Bytes::from_static(b"abc"), "application/x-binary", Some("e1".into()))) },
            |b| async move { Bytes::from([&b[..], b"!"].concat()) },
        )
        .await
        .unwrap();
        assert_eq!(ok.0, Bytes::from_static(b"abc!"));
        assert_eq!(ok.1, "application/x-binary");
        assert_eq!(ok.2.as_deref(), Some("e1"));

        let err = tile_in_its_type(
            async { Err::<(Bytes, &'static str, Option<String>), _>("boom") },
            |b| async move { b },
        )
        .await
        .unwrap_err();
        assert_eq!(err, "boom");
    }

    #[test]
    fn shown_array_bytes_paints_gray_colormap_rgb_multiband_and_mask() {
        // 1-band grayscale with mask plane (pixel 3 masked out -> 0)
        let npy_gray_mask = make_f32_npy(&[vec![0.0, 50.0, 100.0, 75.0], vec![255.0, 255.0, 255.0, 0.0]], 2, 2);
        let spec_gray = ShownPaintSpec {
            return_mask: true,
            colormap: ColormapName::Grayscale,
            has_expr: false,
            has_rescale: true,
            rescale_ranges: vec![(0.0, 100.0)],
            color_formula: None,
        };
        let out_gray = shown_array_bytes(&spec_gray, &npy_gray_mask, |_| Some(None)).unwrap();
        assert!(out_gray.windows(4).any(|w| w == b"|u1'"));
        let tail = &out_gray[out_gray.len() - 8..];
        assert_eq!(&tail[4..], &[255, 255, 255, 0]);
        assert_eq!(tail[0], 0);
        assert_eq!(tail[2], 255);
        assert_eq!(tail[3], 0);

        // 1-band with Viridis colormap -> 3 RGB planes
        let npy_1b = make_f32_npy(&[vec![0.0, 50.0, 100.0, 25.0]], 2, 2);
        let spec_viridis = ShownPaintSpec {
            return_mask: false,
            colormap: ColormapName::Viridis,
            has_expr: false,
            has_rescale: true,
            rescale_ranges: vec![(0.0, 100.0)],
            color_formula: None,
        };
        let out_rgb = shown_array_bytes(&spec_viridis, &npy_1b, |_| Some(None)).unwrap();
        assert!(out_rgb.windows(9).any(|w| w == b"(3, 2, 2)"));

        // 2-band grayscale passthrough (preserves both bands + mask)
        let npy_2b = make_f32_npy(&[vec![0.0, 100.0], vec![50.0, 200.0], vec![1.0, 0.0]], 1, 2);
        let spec_2b = ShownPaintSpec {
            return_mask: true,
            colormap: ColormapName::Grayscale,
            has_expr: false,
            has_rescale: true,
            rescale_ranges: vec![(0.0, 100.0), (0.0, 200.0)],
            color_formula: None,
        };
        let out_2b = shown_array_bytes(&spec_2b, &npy_2b, |_| Some(None)).unwrap();
        assert!(out_2b.windows(9).any(|w| w == b"(3, 1, 2)"));
        assert_eq!(&out_2b[out_2b.len() - 6..], &[0, 0, 63, 0, 255, 0]);

        // 3-band RGB with color formula
        let npy_3b = make_f32_npy(&[vec![10.0, 20.0], vec![30.0, 40.0], vec![50.0, 60.0]], 1, 2);
        let spec_3b = ShownPaintSpec {
            return_mask: false,
            colormap: ColormapName::Grayscale,
            has_expr: false,
            has_rescale: true,
            rescale_ranges: vec![(0.0, 100.0)],
            color_formula: Some("Gamma RGB 1.5"),
        };
        let out_3b = shown_array_bytes(&spec_3b, &npy_3b, |_| Some(None)).unwrap();
        assert!(out_3b.windows(9).any(|w| w == b"(3, 1, 2)"));
    }

    #[test]
    fn shown_array_bytes_rejects_invalid_or_truncated_npy() {
        let spec = ShownPaintSpec {
            return_mask: false,
            colormap: ColormapName::Grayscale,
            has_expr: false,
            has_rescale: false,
            rescale_ranges: vec![],
            color_formula: None,
        };
        assert!(shown_array_bytes(&spec, b"not-an-npy", |_| Some(None)).is_none());

        // 1 plane with return_mask = true leaves 0 data bands -> None
        let one_plane = make_f32_npy(&[vec![1.0, 2.0]], 1, 2);
        let spec_mask = ShownPaintSpec {
            return_mask: true,
            colormap: ColormapName::Grayscale,
            has_expr: false,
            has_rescale: false,
            rescale_ranges: vec![],
            color_formula: None,
        };
        assert!(shown_array_bytes(&spec_mask, &one_plane, |_| Some(None)).is_none());

        // Truncated payload -> None
        assert!(shown_array_bytes(&spec, &one_plane[..one_plane.len() - 2], |_| Some(None)).is_none());
    }

    #[test]
    fn apply_array_asked_handles_typed_shown_empty_and_non_f32() {
        let npy = make_f32_npy(&[vec![10.0, 20.0, f32::NAN, 40.0]], 2, 2);
        let assets = [MockAsset { sample_type: SampleType::Uint8, nodata: Some(0.0) }];

        // Non-f32 data passes through untouched
        let png = Bytes::from_static(b"\x89PNG\r\n\x1a\n");
        let q = MockQuery::default();
        let asked_typed = build_array_asked(&q, Some(&"a.npy"), vec![], None, false, None, None, None);
        assert_eq!(
            apply_array_asked(asked_typed.clone(), &assets, None, png.clone(), |_| GeoTiffWriteOptions::default(), |_, _, _| None),
            png
        );

        // Empty assets passes through untouched
        let empty_assets: [MockAsset; 0] = [];
        assert_eq!(
            apply_array_asked(asked_typed.clone(), &empty_assets, None, npy.clone(), |_| GeoTiffWriteOptions::default(), |_, _, _| None),
            npy
        );

        // Typed retypes float32 NPY -> uint8 with asset nodata fill
        let typed = apply_array_asked(
            asked_typed,
            &assets,
            None,
            npy.clone(),
            |_| GeoTiffWriteOptions::default(),
            |_, _, _| None,
        );
        assert!(typed.windows(4).any(|w| w == b"|u1'"));
        assert_eq!(&typed[typed.len() - 4..], &[10, 20, 0, 40]);

        // Shown delegates to paint_shown
        let q_shown = MockQuery { is_shown: true, ..MockQuery::default() };
        let asked_shown = build_array_asked(&q_shown, Some(&"a.npy"), vec![], None, false, None, None, None);
        let painted = apply_array_asked(
            asked_shown,
            &assets,
            None,
            npy,
            |_| GeoTiffWriteOptions::default(),
            |_, _, _| Some(Bytes::from_static(b"painted")),
        );
        assert_eq!(painted, Bytes::from_static(b"painted"));
    }

    #[test]
    fn apply_array_asked_unscale_return_mask_false_preserves_nan_nodata() {
        // When unscale=true and return_mask=false, invalid pixels must remain NaN instead of
        // being filled with the raw pre-unscale integer nodata sentinel.
        let npy = make_f32_npy(&[vec![1.5, f32::NAN, 3.25, 4.0]], 2, 2);
        let assets = [MockAsset { sample_type: SampleType::Int16, nodata: Some(-9999.0) }];

        let q_unscale = MockQuery { unscale: true, ..MockQuery::default() };
        let asked = build_array_asked(
            &q_unscale,
            Some(&"a.npy"),
            vec![],
            None,
            false,
            None,
            Some(-9999.0),
            None,
        );
        let out = apply_array_asked(
            asked,
            &assets,
            None,
            npy,
            |_| GeoTiffWriteOptions::default(),
            |_, _, _| None,
        );
        assert!(out.windows(4).any(|w| w == b"<f4'"), "unscaled Int16 promotes to float32");
        let tail = &out[out.len() - 16..];
        let vals: Vec<f32> = tail
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(vals[0], 1.5);
        assert!(vals[1].is_nan(), "expected NaN for invalid pixel under unscale=true, got {}", vals[1]);
        assert_eq!(vals[2], 3.25);
        assert_eq!(vals[3], 4.0);
    }

    #[tokio::test]
    async fn apply_mosaic_array_asked_short_circuits_on_count_stdev_iqr() {
        let npy = make_f32_npy(&[vec![1.0, 2.0, 3.0, 4.0]], 2, 2);
        let urls = vec!["mem://a.tif".to_string(), "mem://b.tif".to_string()];
        let q = MockQuery::default();

        // Selection::Count short-circuits to Uint8 without calling open_cogs
        let opened = AtomicBool::new(false);
        let asked = build_array_asked(&q, Some(&"t.npy"), vec![], None, false, None, None, None);
        let out = apply_mosaic_array_asked(
            asked,
            &urls,
            Selection::Count,
            npy.clone(),
            |_| async {
                opened.store(true, Ordering::SeqCst);
                Vec::<MockAsset>::new()
            },
            |_| GeoTiffWriteOptions::default(),
            |_, _, _| None,
        )
        .await;
        assert!(!opened.load(Ordering::SeqCst), "Count must short-circuit before opening COGs");
        assert!(out.windows(4).any(|w| w == b"|u1'"));

        // Selection::Stdev -> Float64, Selection::Iqr -> Float32 for NPY / Float64 for TIFF
        assert_eq!(mosaic_selection_override_type(Selection::Stdev, 2, &npy), Some(SampleType::Float64));
        assert_eq!(mosaic_selection_override_type(Selection::Iqr, 2, &npy), Some(SampleType::Float32));
        assert_eq!(mosaic_selection_override_type(Selection::Iqr, 2, b"II*\0"), Some(SampleType::Float64));
        assert_eq!(mosaic_selection_override_type(Selection::First, 2, &npy), None);
    }
}
