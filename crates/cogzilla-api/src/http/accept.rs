//! Opt-in `Accept` negotiation for extensionless tile routes (`COGZILLA_ACCEPT_NEGOTIATION`).

use crate::api::parsing::parse_y_scale_ext;

/// Whether `segs` is a `.../tiles/[{tms}/]{z}/{x}/{y}` route with no format extension.
pub(super) fn is_extensionless_tile(segs: &[&str]) -> bool {
    let Some(i) = segs.iter().rposition(|s| *s == "tiles") else { return false };
    let rest = &segs[i + 1..];
    let n = rest.len();
    matches!(n, 3 | 4)
        && rest[n - 3].parse::<u32>().is_ok()
        && rest[n - 2].parse::<u32>().is_ok()
        && parse_y_scale_ext(rest[n - 1]).is_some_and(|(_, _, ext)| ext.is_none())
}

/// Whether `segs` is a tile route eligible for raster `Accept` negotiation. PMTiles routes are
/// excluded: their extensionless tiles may be MVT vector tiles passed through verbatim.
pub(super) fn is_negotiable_tile_path(segs: &[&str]) -> bool {
    segs.first() != Some(&"pmtiles") && is_extensionless_tile(segs)
}

/// Whether `segs` is a raster image route eligible for explicit `?format=auto` `Accept`
/// negotiation (extensionless tiles, `/preview`, or `/feature`).
pub(super) fn is_negotiable_auto_path(segs: &[&str]) -> bool {
    if is_negotiable_tile_path(segs) {
        return true;
    }
    if segs.first() == Some(&"pmtiles") {
        return false;
    }
    matches!(segs.last().copied(), Some("preview" | "feature"))
}

/// All `Accept` header lines joined with `", "` (RFC 9110 §5.3 list combination).
pub(super) fn joined_accept(headers: &hyper::HeaderMap) -> Option<String> {
    let parts: Vec<&str> =
        headers.get_all(hyper::header::ACCEPT).iter().filter_map(|v| v.to_str().ok()).collect();
    (!parts.is_empty()).then(|| parts.join(", "))
}

/// Pick `"avif"`, `"jxl"`, or `"webp"` when the client explicitly accepts it at least as strongly
/// as PNG (and any explicitly requested JPEG), or `"png"` when `image/png` is explicitly listed
/// and wins. Each type's quality comes from its most specific match (exact > `image/*` > `*/*`,
/// RFC 9110 §12.5.1); media ranges carrying non-`q` media parameters (before `;q=`) do not match
/// unconstrained representations. `None` keeps the default auto output; wildcards never select a
/// format on their own.
pub(super) fn negotiate(accept: &str) -> Option<&'static str> {
    // [exact avif, exact jxl, exact webp, exact png, exact jpeg, image/*, */*]
    let mut q: [Option<f32>; 7] = [None; 7];
    for item in accept.split(',') {
        let mut parts = item.split(';');
        let mime = parts.next().unwrap_or("").trim().to_ascii_lowercase();
        let mut qv: Option<f32> = None;
        let mut has_media_param = false;
        let mut seen_q = false;
        for p in parts {
            let p = p.trim();
            if p.is_empty() {
                continue;
            }
            let Some((k, v)) = p.split_once('=') else {
                if !seen_q {
                    has_media_param = true;
                }
                continue;
            };
            if !seen_q && k.trim().eq_ignore_ascii_case("q") {
                seen_q = true;
                qv = Some(
                    v.trim()
                        .parse::<f32>()
                        .ok()
                        .filter(|x| x.is_finite())
                        .map_or(0.0, |x| x.clamp(0.0, 1.0)),
                );
            } else if !seen_q {
                has_media_param = true;
            }
        }
        if has_media_param {
            continue;
        }
        let qv = qv.unwrap_or(1.0);
        let slot = match mime.as_str() {
            "image/avif" => 0,
            "image/jxl" => 1,
            "image/webp" => 2,
            "image/png" => 3,
            "image/jpeg" | "image/jpg" => 4,
            "image/*" => 5,
            "*/*" => 6,
            _ => continue,
        };
        q[slot] = Some(q[slot].map_or(qv, |o| o.max(qv)));
    }
    let wildcard = q[5].or(q[6]);
    let png_explicit = q[3].is_some();
    let png = q[3].or(wildcard).unwrap_or(0.0);
    let jpeg_is_explicit = q[4].is_some();
    let jpeg_explicit = q[4].unwrap_or(0.0);
    let baseline = png.max(jpeg_explicit);
    // Builds without the AVIF or JXL encoder never offer them.
    let avif = if cfg!(feature = "avif-encode") { q[0].unwrap_or(0.0) } else { 0.0 };
    let jxl = if cfg!(all(feature = "jxl-encode", not(target_arch = "wasm32"))) {
        q[1].unwrap_or(0.0)
    } else {
        0.0
    };
    let webp = q[2].unwrap_or(0.0);
    let best = [("avif", avif), ("jxl", jxl), ("webp", webp)]
        .into_iter()
        .filter(|&(_, v)| v > 0.0 && v >= baseline)
        .max_by(|a, b| a.1.total_cmp(&b.1).then(std::cmp::Ordering::Greater))
        .map(|(f, _)| f);
    if best.is_some() {
        best
    } else if png_explicit && png > 0.0 && png >= jpeg_explicit {
        Some("png")
    } else if jpeg_is_explicit && jpeg_explicit > 0.0 {
        Some("jpg")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "avif-encode")]
    #[test]
    fn negotiate_respects_explicit_types_and_q() {
        assert_eq!(negotiate("image/avif, image/webp, image/png"), Some("avif"));
        assert_eq!(negotiate("image/avif,image/webp,image/apng,image/*,*/*;q=0.8"), Some("avif"));
        assert_eq!(negotiate("image/avif;q=0.5, image/webp"), Some("webp"));
        assert_eq!(negotiate("image/webp;q=0.5, image/png"), Some("png"));
        assert_eq!(negotiate("image/avif;q=0, image/png"), Some("png"));
        assert_eq!(negotiate("image/avif;Q=0, image/webp;q=0.8"), Some("webp"));
    }

    #[cfg(all(feature = "jxl-encode", not(target_arch = "wasm32")))]
    #[test]
    fn negotiate_jxl_priority_and_q_values() {
        assert_eq!(negotiate("image/jxl, image/webp, image/png"), Some("jxl"));
        assert_eq!(negotiate("image/jxl,image/*;q=0.8,*/*;q=0.5"), Some("jxl"));
        assert_eq!(negotiate("image/jxl;q=0.7, image/webp;q=0.9"), Some("webp"));
        assert_eq!(negotiate("image/jxl;q=0, image/webp;q=0.8"), Some("webp"));
        assert_eq!(negotiate("image/jxl;q=0, image/*;q=0.8"), None);
        assert_eq!(negotiate("image/jxl;profile=foo;q=1, image/png;q=0.8"), Some("png"));
        assert_eq!(negotiate("image/jpeg;q=1, image/jxl;q=0.1"), Some("jpg"));
        assert_eq!(
            negotiate("image/jpeg, image/jxl;q=0.5, image/png;q=0"),
            Some("jpg")
        );
        assert_eq!(negotiate("image/jpeg;q=0, image/*;q=0.8"), None);
        #[cfg(feature = "avif-encode")]
        {
            assert_eq!(negotiate("image/avif, image/jxl, image/webp"), Some("avif"));
            assert_eq!(negotiate("image/avif;q=0.8, image/jxl;q=0.9"), Some("jxl"));
        }
    }

    #[test]
    fn negotiate_specificity_and_wildcards() {
        assert_eq!(negotiate("*/*"), None);
        assert_eq!(negotiate("image/*"), None);
        assert_eq!(negotiate("image/png, image/jpeg;q=0"), Some("png"));
        assert_eq!(negotiate("image/png;q=0, image/*;q=1, image/webp;q=0.5"), Some("webp"));
        assert_eq!(negotiate("image/png;q=0, */*"), None);
    }

    #[test]
    fn negotiable_paths() {
        assert!(is_negotiable_tile_path(&["cog", "tiles", "WebMercatorQuad", "1", "2", "3"]));
        assert!(is_negotiable_tile_path(&["cog", "tiles", "WebMercatorQuad", "1", "2", "3@2x"]));
        assert!(!is_negotiable_tile_path(&["cog", "tiles", "WebMercatorQuad", "1", "2", "3.png"]));
        assert!(!is_negotiable_tile_path(&["cog", "tiles", "WebMercatorQuad"]));
        assert!(!is_negotiable_tile_path(&["pmtiles", "tiles", "WebMercatorQuad", "1", "2", "3"]));
    }

    #[test]
    fn joins_multiple_accept_headers() {
        let mut h = hyper::HeaderMap::new();
        h.append(hyper::header::ACCEPT, "image/png;q=0.5".parse().unwrap());
        h.append(hyper::header::ACCEPT, "image/webp".parse().unwrap());
        assert_eq!(joined_accept(&h).as_deref(), Some("image/png;q=0.5, image/webp"));
        assert_eq!(negotiate(&joined_accept(&h).unwrap()), Some("webp"));
    }
}
