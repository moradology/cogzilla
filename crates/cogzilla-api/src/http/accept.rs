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

/// All `Accept` header lines joined with `", "` (RFC 9110 §5.3 list combination).
pub(super) fn joined_accept(headers: &hyper::HeaderMap) -> Option<String> {
    let parts: Vec<&str> =
        headers.get_all(hyper::header::ACCEPT).iter().filter_map(|v| v.to_str().ok()).collect();
    (!parts.is_empty()).then(|| parts.join(", "))
}

/// Pick `"avif"` or `"webp"` when the client explicitly accepts it at least as strongly as
/// PNG, or `"png"` when `image/png` is explicitly listed and wins. Each type's quality comes
/// from its most specific match (exact > `image/*` > `*/*`, RFC 9110 §12.5.1). `None` keeps the
/// default auto output; wildcards never select a format on their own.
pub(super) fn negotiate(accept: &str) -> Option<&'static str> {
    // [exact avif, exact webp, exact png, image/*, */*]
    let mut q: [Option<f32>; 5] = [None; 5];
    for item in accept.split(',') {
        let mut parts = item.split(';');
        let mime = parts.next().unwrap_or("").trim().to_ascii_lowercase();
        let qv = parts
            .filter_map(|p| {
                let (k, v) = p.split_once('=')?;
                k.trim().eq_ignore_ascii_case("q").then(|| v.trim().parse::<f32>().ok()).flatten()
            })
            .next()
            .unwrap_or(1.0)
            .clamp(0.0, 1.0);
        let slot = match mime.as_str() {
            "image/avif" => 0,
            "image/webp" => 1,
            "image/png" => 2,
            "image/*" => 3,
            "*/*" => 4,
            _ => continue,
        };
        q[slot] = Some(q[slot].map_or(qv, |o| o.max(qv)));
    }
    let wildcard = q[3].or(q[4]);
    let png_explicit = q[2].is_some();
    let png = q[2].or(wildcard).unwrap_or(0.0);
    // Builds without the AVIF encoder never offer it.
    let avif = if cfg!(feature = "avif-encode") { q[0].unwrap_or(0.0) } else { 0.0 };
    let webp = q[1].unwrap_or(0.0);
    let best = [("avif", avif), ("webp", webp)]
        .into_iter()
        .filter(|&(_, v)| v > 0.0 && v >= png)
        .max_by(|a, b| a.1.total_cmp(&b.1).then(std::cmp::Ordering::Greater))
        .map(|(f, _)| f);
    best.or_else(|| (png_explicit && png > 0.0).then_some("png"))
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
