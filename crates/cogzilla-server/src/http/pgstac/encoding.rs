use super::*;

/// A NumPy array of `bands` planes of `width` by `height`, as TiTiler writes one: in the
/// type `kind`, a value that is not there as `absent` (the no-data value the request
/// named) or zero, and after the bands, with `mask`, one more that holds the type's
/// largest number where any band has a value and its smallest elsewhere.
pub(super) fn npy_array(
    values: &[f32],
    bands: usize,
    width: usize,
    height: usize,
    kind: SampleType,
    mask: bool,
    absent: Option<f32>,
) -> Bytes {
    cogzilla_kernel::encode_npy_typed(values, bands, height, width, kind, absent, mask)
}

/// Encode an RGBA buffer as a NumPy `|u1` array of shape `(C, H, W)` (or `(C + 1, H, W)` with mask),
/// where `C` is `1` when `grey` is true and `3` otherwise. Short buffers are zero-padded to `H * W`.
pub(super) fn rgba_to_npy_u8(rgba: &[u8], width: usize, height: usize, grey: bool, return_mask: bool) -> Bytes {
    let pixels = width.saturating_mul(height);
    let shown = if grey { 1 } else { 3 };
    let planes = shown + usize::from(return_mask);
    let hdr = cogzilla_kernel::encode_npy_header("|u1", &[planes, height, width]);
    let body = planes.saturating_mul(pixels);
    let mut out = Vec::with_capacity(hdr.len().saturating_add(body));
    out.extend_from_slice(&hdr);
    for band in 0..shown {
        out.extend(
            rgba.chunks_exact(4)
                .map(|px| px[band])
                .chain(std::iter::repeat(0u8))
                .take(pixels),
        );
    }
    if return_mask {
        out.extend(
            rgba.chunks_exact(4)
                .map(|px| if px[3] == 0 { 0 } else { 255 })
                .chain(std::iter::repeat(0u8))
                .take(pixels),
        );
    }
    Bytes::from(out)
}

/// A colour map given in the request as JSON, read the way rio-tiler applies one.
pub(super) struct MosaicColormap {
    pub(super) map: cogzilla_kernel::CustomColormap,
    /// Classes for every byte, 0 to 255: rio-tiler then takes the value as a byte and
    /// looks that up, where it otherwise looks for the value itself.
    pub(super) every_byte: bool,
}

/// The most intervals a colour map may have: each pixel is tried against them all.
pub(super) const MAX_COLORMAP_INTERVALS: usize = 256;

impl MosaicColormap {
    /// `None` for a map with nothing in it, which TiTiler takes as no map at all.
    pub(super) fn parse(json: &str) -> Result<Option<Self>, String> {
        let given: Value = serde_json::from_str(json).map_err(|e| format!("invalid colormap JSON: {e}"))?;
        let every_byte = match &given {
            Value::Object(classes) if classes.is_empty() => return Ok(None),
            Value::Array(spans) if spans.is_empty() => return Ok(None),
            Value::Array(spans) if spans.len() > MAX_COLORMAP_INTERVALS => {
                return Err(format!("a colormap takes at most {MAX_COLORMAP_INTERVALS} intervals"));
            }
            Value::Object(classes) => classes.len() == 256 && (0..256).all(|k| classes.contains_key(&k.to_string())),
            _ => false,
        };
        let map = cogzilla_kernel::CustomColormap::from_json_str(json, false)?;
        Ok(Some(Self { map, every_byte }))
    }

    /// The colour of a value, with the range `rescale` gave when it gave one. Nothing,
    /// which is transparent black, for a value the map does not name.
    pub(super) fn colour(&self, v: f32, scaled: Option<(f32, f32)>) -> [u8; 4] {
        const NOTHING: [u8; 4] = [0; 4];
        match &self.map {
            cogzilla_kernel::CustomColormap::Discrete { lut, extra, .. } => {
                let key = match scaled {
                    Some((min, max)) => i64::from(rescale_byte(v, min, max)),
                    // The value cast to a byte, as NumPy casts: towards zero, and round the clock.
                    None if self.every_byte => (v.trunc() as i64).rem_euclid(256),
                    // A class is for the value that equals it, not for those near it.
                    None if v.fract() == 0.0 => v as i64,
                    None => return NOTHING,
                };
                match usize::try_from(key) {
                    Ok(byte) if byte < 256 => lut.rgba_u32[byte].to_le_bytes(),
                    _ => extra.get(&key).copied().unwrap_or(NOTHING),
                }
            }
            cogzilla_kernel::CustomColormap::Intervals { intervals: spans, .. } => {
                let x = scaled.map_or(v, |(min, max)| f32::from(rescale_byte(v, min, max)));
                // Where intervals overlap, the one given last is the one that shows.
                spans.iter().rev().find(|(low, high, _)| x >= *low && x < *high).map_or(NOTHING, |span| span.2)
            }
            // A ramp between stops is made only for `colormap_type=linear`, which these
            // routes do not read: `parse` above never makes one.
            cogzilla_kernel::CustomColormap::Linear { .. } => NOTHING,
        }
    }
}

/// A colour formula on one band under a colour map, for a picture the renderer draws: the
/// band is drawn in grey, the formula works on that byte, and the colour map is looked up
/// with what it leaves, which is rio-tiler's order.
pub(super) struct MapAfterFormula {
    pub(super) levels: [u8; 256],
    pub(super) colormap: ColormapName,
}

impl MapAfterFormula {
    /// Takes the colour map out of `bands`, when they are one band under a map that is
    /// not grey. Otherwise nothing, and the formula is for the finished picture.
    pub(super) fn take(formula: &cogzilla_kernel::ColorFormula, bands: &mut BandRequest) -> Option<Self> {
        let colormap = match bands {
            BandRequest::Single { colormap, .. }
            | BandRequest::Complex { colormap, .. }
            | BandRequest::ComplexCoherence { colormap, .. }
            | BandRequest::Spectral { colormap, .. }
            | BandRequest::CustomExpr { colormap, .. } => colormap,
            BandRequest::Dem { algorithm, colormap, .. } if !algorithm.is_colorized_rgba() => colormap,
            BandRequest::Speckle {
                post,
                bands_1based,
                colormap,
                ..
            } if !matches!(post, Some(cogzilla_kernel::SpectralExpr::SarRgb))
                && (post.is_some() || bands_1based.len() < 3) =>
            {
                colormap
            }
            _ => return None,
        };
        if *colormap == ColormapName::Grayscale {
            return None;
        }
        let taken = std::mem::replace(colormap, ColormapName::Grayscale);
        Some(Self { levels: formula_levels(formula), colormap: taken })
    }

    /// The grey picture as the coloured one.
    pub(super) fn colour(&self, rgba: &mut [u8]) {
        let lut = self.colormap.lut();
        for px in rgba.chunks_exact_mut(4) {
            if px[3] != 0 {
                let level = self.levels[usize::from(px[0])];
                px[..3].copy_from_slice(&lut.rgb[usize::from(level)]);
            }
        }
    }
}

/// Whether the bands are one band's values shown in grey: what a colour formula works on
/// as a single byte. The renderer makes that byte in single precision, where rio-tiler's
/// is `linear_rescale`'s, so such a picture is painted here from the values.
pub(super) fn one_grey_band(bands: &BandRequest) -> bool {
    matches!(
        bands,
        BandRequest::Single { colormap: ColormapName::Grayscale, .. }
            | BandRequest::Complex { colormap: ColormapName::Grayscale, .. }
            | BandRequest::ComplexCoherence { colormap: ColormapName::Grayscale, .. }
            | BandRequest::Spectral { colormap: ColormapName::Grayscale, .. }
            | BandRequest::CustomExpr { colormap: ColormapName::Grayscale, .. }
            | BandRequest::Speckle {
                post: None,
                colormap: ColormapName::Grayscale,
                ..
            }
            | BandRequest::Speckle {
                post: Some(cogzilla_kernel::SpectralExpr::Db),
                colormap: ColormapName::Grayscale,
                ..
            }
    ) || matches!(
        bands,
        BandRequest::Dem { algorithm, colormap: ColormapName::Grayscale, .. }
            if !algorithm.is_colorized_rgba()
    )
}

/// Colours for the bands a mosaic of planes leaves, as TiTiler encodes them: one band
/// through the colour map, three as red, green and blue, and two as red and green with
/// the mask for blue (what GDAL makes of two bands and a mask). `Err` is a number of bands
/// no image format holds.
pub(super) fn paint_bands(
    selected: &Selected,
    pixels: usize,
    rescale: &[(f32, f32)],
    default: (f32, f32),
    colormap: ColormapName,
    custom: Option<&MosaicColormap>,
    before_map: Option<&cogzilla_kernel::ColorFormula>,
) -> Result<Vec<u8>, usize> {
    // One range for each band when there are as many of them; the first for all
    // otherwise, as TiTiler has it.
    let range = |band: usize| match rescale {
        [] => default,
        several if several.len() == selected.bands => several[band],
        several => several[0],
    };
    match selected.bands {
        1 => {
            let (min, max) = range(0);
            // A colour formula works on the band's byte, and the colour map is looked up
            // with what it leaves: rio-tiler's order.
            let levels = before_map.map(formula_levels);
            let Some(custom) = custom else {
                let Some(levels) = levels else {
                    return Ok(Paint::Gray { min, max, colormap }.rgba(selected, pixels));
                };
                let lut = colormap.lut();
                let mut out = vec![0u8; pixels * 4];
                for (px, v) in out.chunks_exact_mut(4).zip(&selected.values) {
                    if !v.is_nan() {
                        px[..3].copy_from_slice(&lut.rgb[usize::from(levels[usize::from(rescale_byte(*v, min, max))])]);
                        px[3] = 255;
                    }
                }
                return Ok(out);
            };
            // A colour map of the request's own: each value's class or interval, with
            // the transparency it names, and nothing where there is no value. With
            // `rescale` the map is over the byte the value becomes, the same byte a grey
            // picture would show; without, over the value itself.
            let scaled = (!rescale.is_empty()).then_some((min, max));
            let mut out = vec![0u8; pixels * 4];
            for (px, v) in out.chunks_exact_mut(4).zip(&selected.values) {
                if !v.is_nan() {
                    px.copy_from_slice(&match &levels {
                        // The map is over the byte, and the byte is the formula's: of the
                        // value over `rescale`, or over its type's range without one.
                        Some(levels) => custom.colour(f32::from(levels[usize::from(rescale_byte(*v, min, max))]), Some((0.0, 255.0))),
                        None => custom.colour(*v, scaled),
                    });
                }
            }
            Ok(out)
        }
        3 => {
            let (r, g, b) = (range(0), range(1), range(2));
            Ok(Paint::Rgb { min: [r.0, g.0, b.0], max: [r.1, g.1, b.1] }.rgba(selected, pixels))
        }
        2 => {
            let byte = |v: f32, (min, max): (f32, f32)| {
                if v.is_nan() { 0 } else { rescale_byte(v, min, max) }
            };
            let mut out = vec![255u8; pixels * 4];
            for (i, px) in out.chunks_exact_mut(4).enumerate() {
                let (a, b) = (selected.values[i], selected.values[pixels + i]);
                px[0] = byte(a, range(0));
                px[1] = byte(b, range(1));
                px[2] = if a.is_nan() && b.is_nan() { 0 } else { 255 };
            }
            Ok(out)
        }
        other => Err(other),
    }
}

/// A number as Python writes it, which is how the reference's headers carry bounds: the
/// shortest digits that read back the same, in powers of ten below 1e-4 and from 1e16.
pub(super) fn python_float(c: f64) -> String {
    let c = c + 0.0;
    let short = format!("{c:e}");
    let Some((digits, power)) = short.split_once('e') else { return short };
    match power.parse::<i32>() {
        Ok(power) if c.is_finite() && !(-4..16).contains(&power) => {
            format!("{digits}e{}{:02}", if power < 0 { '-' } else { '+' }, power.abs())
        }
        _ => format!("{c:?}"),
    }
}

/// A picture's answer with where the picture lies, as TiTiler says it: `Content-Bbox`,
/// the bounds as Python writes floats, and `Content-Crs`, the system they are in.
pub(super) fn placed(resp: Resp, bounds: [f64; 4], epsg: u16) -> Resp {
    placed_as(resp, bounds, epsg, None)
}

/// [`placed`], with the system named as the request spelled it: degrees asked for as
/// `CRS84` are TiTiler's `OGC/0/CRS84`, not `EPSG/0/4326`, though the picture is the same.
pub(super) fn placed_as(mut resp: Resp, bounds: [f64; 4], epsg: u16, spelled: Option<&str>) -> Resp {
    if resp.status() == StatusCode::OK {
        let bbox = bounds.map(python_float).join(",");
        let crs84 = epsg == 4326 && spelled.is_some_and(|s| s.to_ascii_lowercase().contains("crs84"));
        let crs = if crs84 {
            "<http://www.opengis.net/def/crs/OGC/0/CRS84>".to_string()
        } else {
            format!("<http://www.opengis.net/def/crs/EPSG/0/{epsg}>")
        };
        if let (Ok(bbox), Ok(crs)) = (HeaderValue::from_str(&bbox), HeaderValue::from_str(&crs)) {
            resp.headers_mut().insert("content-bbox", bbox);
            resp.headers_mut().insert("content-crs", crs);
        }
    }
    resp
}

/// The NumPy array these routes write, as a GeoTIFF of the same values in the same type:
/// Turn a planar NumPy array (any of the 10 numeric NumPy dtypes including `int64`/`uint64`)
/// into a GeoTIFF with `bounds`, `epsg`, and `options`. `None` when `npy` is invalid.
pub(super) fn npy_as_geotiff(
    npy: &[u8],
    bounds: [f64; 4],
    epsg: u16,
    mask: bool,
    options: cogzilla_kernel::geotiff::GeoTiffWriteOptions,
) -> Option<Bytes> {
    cogzilla_kernel::geotiff::encode_geotiff_from_npy_with_options(npy, bounds, epsg, mask, options)
}

/// [`npy_as_geotiff`] of a route's answer when a GeoTIFF was asked for: the one place a
/// tile, a `bbox` and a `feature` become one.
pub(super) fn as_geotiff(
    made: (Bytes, &'static str),
    tiff: bool,
    bounds: [f64; 4],
    epsg: u16,
    mask: bool,
    options: cogzilla_kernel::geotiff::GeoTiffWriteOptions,
) -> (Bytes, &'static str) {
    if tiff
        && made.1 != crate::http::GEOTIFF_CONTENT_TYPE
        && let Some(body) = npy_as_geotiff(&made.0, bounds, epsg, mask, options)
    {
        return (body, crate::http::GEOTIFF_CONTENT_TYPE);
    }
    made
}

/// An RGBA picture as the response's bytes and media type: the colour formula, then
/// the format asked for or, with none, TiTiler's choice of JPEG when every pixel is there
/// and PNG when not.
pub(super) fn encode_picture(
    mut rgba: Vec<u8>,
    width: usize,
    height: usize,
    formula: Option<&cogzilla_kernel::ColorFormula>,
    asked: Option<(OutputFormat, &'static str)>,
    jpeg_quality: u8,
    return_mask: bool,
    grey: bool,
) -> Result<(Bytes, &'static str), EngineError> {
    if let Some(formula) = formula {
        formula.apply_buffer_in_place(&mut rgba, 4);
        // One band is the formula's red, and the picture is of that band alone.
        if grey {
            rgba.chunks_exact_mut(4).for_each(|p| (p[1], p[2]) = (p[0], p[0]));
        }
    }
    let (format, content_type) = match asked {
        Some(asked) => asked,
        None => {
            let opaque = rgba.len() == width * height * 4 && rgba.chunks_exact(4).all(|p| p[3] == 255);
            parse_ext_format(if opaque { "jpg" } else { "png" }, None, jpeg_quality)?
        }
    };
    // A PNG whose every pixel is there needs no alpha: the same picture, and smaller and
    // quicker to write, which is what the renderer does for its own tiles.
    let alpha = return_mask
        && !(matches!(format, OutputFormat::Png) && rgba.chunks_exact(4).all(|p| p[3] == 255));
    // One band is a grey picture, as TiTiler writes it: a PNG of one channel, or two
    // with the mask, and a JPEG of one component. WebP has no such picture.
    if grey && rgba.len() == width * height * 4 {
        match format {
            OutputFormat::Png => return Ok((grey_png(&rgba, width, height, alpha), content_type)),
            OutputFormat::Jpeg { quality } => {
                let luma: Vec<u8> = rgba.chunks_exact(4).map(|p| if p[3] == 0 { 0 } else { p[0] }).collect();
                return Ok((cogzilla_kernel::jpeg_fast::encode_jpeg_gray(width as u32, height as u32, &luma, quality), content_type));
            }
            _ => {}
        }
    }
    Ok((encode_rgba_output_colour(width, height, &rgba, format, alpha), content_type))
}

/// A grey PNG of an RGBA picture whose red is the grey: one channel, or two with `alpha`.
/// Without it a pixel that is not there is black, as it is in the RGB the renderer writes.
/// Bands of 16-bit whole numbers as a PNG of 16 bits a sample, with `alpha` a last sample
pub(super) fn grey_png(rgba: &[u8], width: usize, height: usize, alpha: bool) -> Bytes {
    let channels = if alpha { 2 } else { 1 };
    let stride = 1 + width * channels;
    let mut filtered = vec![0u8; height * stride];
    for (row, out) in rgba.chunks_exact(width * 4).zip(filtered.chunks_exact_mut(stride)) {
        // PNG's Sub filter: each byte less the same channel of the pixel before.
        out[0] = 1;
        let mut before = [0u8; 2];
        for (p, o) in row.chunks_exact(4).zip(out[1..].chunks_exact_mut(channels)) {
            let now = [if p[3] == 0 && !alpha { 0 } else { p[0] }, p[3]];
            for c in 0..channels {
                o[c] = now[c].wrapping_sub(before[c]);
            }
            before = now;
        }
    }
    cogzilla_kernel::png_fast::encode_filtered_png(width as u32, height as u32, if alpha { 4 } else { 0 }, &filtered)
}

