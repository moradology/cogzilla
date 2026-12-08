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

/// Pick `"avif"` or `"webp"` when the client explicitly accepts it at least as strongly as
/// PNG (via `image/png`, `image/*` or `*/*`); `None` keeps the default PNG output. Wildcards
/// never select AVIF or WebP.
pub(super) fn negotiate(accept: &str) -> Option<&'static str> {
    let (mut avif, mut webp, mut png) = (0.0f32, 0.0f32, 0.0f32);
    for item in accept.split(',') {
        let mut parts = item.split(';');
        let mime = parts.next().unwrap_or("").trim().to_ascii_lowercase();
        let q = parts
            .filter_map(|p| p.trim().strip_prefix("q="))
            .find_map(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(1.0)
            .clamp(0.0, 1.0);
        match mime.as_str() {
            "image/avif" => avif = avif.max(q),
            "image/webp" => webp = webp.max(q),
            "image/png" | "image/*" | "*/*" => png = png.max(q),
            _ => {}
        }
    }
    // Builds without the AVIF encoder never offer it.
    let avif = if cfg!(feature = "avif-encode") { avif } else { 0.0 };
    [("avif", avif), ("webp", webp)]
        .into_iter()
        .filter(|&(_, q)| q > 0.0 && q >= png)
        .max_by(|a, b| a.1.total_cmp(&b.1).then(std::cmp::Ordering::Greater))
        .map(|(f, _)| f)
}

#[cfg(all(test, feature = "avif-encode"))]
mod tests {
    use super::*;

    #[test]
    fn negotiate_respects_explicit_types_and_q() {
        assert_eq!(negotiate("image/avif, image/webp, image/png"), Some("avif"));
        assert_eq!(negotiate("image/avif,image/webp,image/apng,image/*,*/*;q=0.8"), Some("avif"));
        assert_eq!(negotiate("image/avif;q=0.5, image/webp"), Some("webp"));
        assert_eq!(negotiate("image/webp;q=0.5, image/png"), None);
        assert_eq!(negotiate("image/avif;q=0, image/png"), None);
        assert_eq!(negotiate("*/*"), None);
        assert_eq!(negotiate("image/*"), None);
        assert!(is_extensionless_tile(&["cog", "tiles", "WebMercatorQuad", "1", "2", "3"]));
        assert!(is_extensionless_tile(&["cog", "tiles", "WebMercatorQuad", "1", "2", "3@2x"]));
        assert!(!is_extensionless_tile(&["cog", "tiles", "WebMercatorQuad", "1", "2", "3.png"]));
        assert!(!is_extensionless_tile(&["cog", "tiles", "WebMercatorQuad"]));
    }
}
