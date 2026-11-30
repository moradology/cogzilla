//! STAC expression scanning, asset-name / multi-epoch (`t1_`..`t4_`) rewriting,
//! temporal-window expression inspection/rewriting, and multi-epoch asset planning.

use std::sync::Arc;

use crate::error::TilerError;

use super::{MAX_STAC_EPOCHS, MAX_STAC_EXPR_SLOTS, StacItem};

/// Spatial footprint rule across multiple temporal epochs or mosaic windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpochFootprintMode {
    /// Standard change algebra (`t2_b1 - t1_b1`): require all referenced epochs to intersect.
    Intersection,
    /// `where(...)` (`Op::Where`) expression: evaluate over the union of referenced epochs.
    Union,
}

impl EpochFootprintMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Intersection => "intersection",
            Self::Union => "union",
        }
    }
}

impl std::fmt::Display for EpochFootprintMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for EpochFootprintMode {
    type Err = cogzilla_raster::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "intersection" => Ok(Self::Intersection),
            "union" => Ok(Self::Union),
            _ => Err(cogzilla_raster::ParseEnumError(format!(
                "unknown epoch footprint mode '{s}' (expected one of: intersection, union)"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EpochToken {
    Asset {
        epoch: usize,
        asset: String,
        band: Option<usize>,
    },
    Positional {
        epoch: usize,
        band: usize,
    },
}

#[inline]
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_ident_start(bytes: &[u8], i: usize) -> bool {
    let prev_is_ident = i > 0 && is_ident_byte(bytes[i - 1]);
    !prev_is_ident && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_')
}

#[inline]
fn scan_ident_end(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && is_ident_byte(bytes[i]) {
        i += 1;
    }
    i
}

#[inline]
fn is_call_at(bytes: &[u8], mut pos: usize) -> bool {
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    bytes.get(pos) == Some(&b'(')
}

fn is_known_expr_keyword(ident: &str) -> bool {
    matches!(
        ident.to_ascii_lowercase().as_str(),
        "pi" | "e" | "nan" | "inf" | "true" | "false" | "and" | "or" | "not"
    )
}

fn parse_bare_band_ident(ident: &str) -> Option<usize> {
    ident
        .strip_prefix(['b', 'B'])
        .filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|n| n.parse::<usize>().ok())
}

/// Parse `<digits>` starting at `start` followed by a non-identifier boundary, returning
/// `(digits_str, next_index)`.
fn scan_digits_boundary(expr: &str, start: usize) -> Option<(&str, usize)> {
    let bytes = expr.as_bytes();
    let mut j = start;
    while j < bytes.len() && bytes[j].is_ascii_digit() {
        j += 1;
    }
    (j > start && !bytes.get(j).is_some_and(|&c| is_ident_byte(c))).then_some((&expr[start..j], j))
}

#[inline]
fn starts_with_ignore_ascii_case(haystack: &str, needle: &str) -> bool {
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    hb.len() >= nb.len() && hb[..nb.len()].eq_ignore_ascii_case(nb)
}

/// Match longest-prefix `(idx, name)` from `sorted` (sorted by descending length) at `offset` in
/// `expr`, either as an exact identifier or followed by `_[bB]<digits>`.
///
/// Matches exact-case first (so distinct assets differing only in ASCII case remain unambiguous),
/// then falls back to ASCII case-insensitive matching (so `Red` / `RED` / `red` all match asset
/// `red`, consistently across single-epoch and multi-epoch STAC expressions). Returns
/// `(idx, canonical_name, Option<digits_str>, next_offset)`.
fn match_asset_or_band<'a>(
    expr: &'a str,
    offset: usize,
    sorted: &[(usize, &'a str)],
) -> Option<(usize, &'a str, Option<&'a str>, usize)> {
    let bytes = expr.as_bytes();
    let rest = &expr[offset..];
    for exact_case in [true, false] {
        let prefix_matches = |name: &str| {
            if exact_case {
                rest.starts_with(name)
            } else {
                starts_with_ignore_ascii_case(rest, name)
            }
        };
        if let Some(&(idx, name)) = sorted.iter().find(|&&(_, name)| {
            prefix_matches(name)
                && !bytes
                    .get(offset + name.len())
                    .is_some_and(|&c| is_ident_byte(c))
                && !is_call_at(bytes, offset + name.len())
        }) {
            return Some((idx, name, None, offset + name.len()));
        }
        for &(idx, name) in sorted {
            if !prefix_matches(name) {
                continue;
            }
            let b_off = offset + name.len();
            if bytes.get(b_off) == Some(&b'_')
                && matches!(bytes.get(b_off + 1), Some(b'b' | b'B'))
                && let Some((digits, next_i)) = scan_digits_boundary(expr, b_off + 2)
            {
                return Some((idx, name, Some(digits), next_i));
            }
        }
    }
    None
}

fn sorted_indexed_names<'a>(names: impl Iterator<Item = &'a str>) -> Vec<(usize, &'a str)> {
    let mut out: Vec<(usize, &str)> = names.enumerate().map(|(i, n)| (i + 1, n)).collect();
    out.sort_by_key(|&(_, s)| std::cmp::Reverse(s.len()));
    out
}

pub(crate) fn parse_epoch_prefix(s: &str) -> Option<(usize, usize)> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b't') {
        return None;
    }
    let mut j = 1usize;
    while j < bytes.len() && bytes[j].is_ascii_digit() {
        j += 1;
    }
    if j == 1 || bytes.get(j) != Some(&b'_') {
        return None;
    }
    let epoch = s[1..j].parse::<usize>().ok()?;
    Some((epoch, j + 1))
}

/// Resolve requested STAC asset names (expanding `:all:` or extracting asset names referenced in
/// `expr_raw`) without opening COGs.
pub fn select_stac_asset_names(
    item: &StacItem,
    requested_assets: &[String],
    expr_raw: Option<&str>,
) -> Result<Vec<String>, TilerError> {
    let mut names: Vec<String> = if requested_assets.iter().any(|a| a == ":all:") {
        item.assets.keys().take(16).cloned().collect()
    } else {
        requested_assets.to_vec()
    };

    if names.is_empty() {
        if let Some(expr) = expr_raw {
            let known = sorted_indexed_names(item.assets.keys().map(String::as_str));
            let mut seen = std::collections::HashSet::new();
            let bytes = expr.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                if is_ident_start(bytes, i)
                    && let Some((_, matched, _, next_i)) = match_asset_or_band(expr, i, &known)
                {
                    if seen.insert(matched) {
                        names.push(matched.to_string());
                    }
                    i = next_i;
                    continue;
                }
                i += 1;
            }
        }
        if names.is_empty() {
            return Err(TilerError::BadRequest(
                "missing ?assets= (or asset names in ?expression=)".into(),
            ));
        }
    }
    if names.is_empty() {
        return Err(TilerError::BadRequest(
            "STAC item has no raster COG assets".into(),
        ));
    }
    if names.len() > 16 {
        return Err(TilerError::BadRequest(format!(
            "too many STAC assets ({}; max 16)",
            names.len()
        )));
    }
    Ok(names)
}

/// Single-pass longest-prefix identifier-boundary replacement of STAC asset names with
/// `b1`, `b2`, ...
pub fn rewrite_stac_expr(expr: &str, names: &[String]) -> Result<String, TilerError> {
    let single_asset = names.len() == 1;
    rewrite_stac_expr_to(expr, names, |asset_1based, name, band_k| match band_k {
        None => Ok(asset_1based),
        Some(k) if single_asset => Ok(k),
        Some(1) => Ok(asset_1based),
        Some(k) => Err(TilerError::BadRequest(format!(
            "multi-asset STAC expression '{name}_b{k}' with band != 1 is not supported; use band 1 ({name}_b1) or a single multi-band asset"
        ))),
    })
}

pub fn rewrite_stac_expr_to(
    expr: &str,
    names: &[String],
    target: impl Fn(usize, &str, Option<usize>) -> Result<usize, TilerError>,
) -> Result<String, TilerError> {
    rewrite_stac_expr_with(expr, names, target, |_| Ok(None))
}

pub fn rewrite_stac_expr_with(
    expr: &str,
    names: &[String],
    target: impl Fn(usize, &str, Option<usize>) -> Result<usize, TilerError>,
    mut positional: impl FnMut(usize) -> Result<Option<usize>, TilerError>,
) -> Result<String, TilerError> {
    let ordered = sorted_indexed_names(names.iter().map(String::as_str));
    let bytes = expr.as_bytes();
    let mut out = String::with_capacity(expr.len());
    let mut i = 0;
    while i < bytes.len() {
        if is_ident_start(bytes, i) {
            if let Some((asset_1based, matched, digits, next_i)) =
                match_asset_or_band(expr, i, &ordered)
            {
                let band_k = match digits {
                    None => Some(None),
                    Some(d) => d.parse::<usize>().ok().map(Some),
                };
                if let Some(bk) = band_k {
                    out.push('b');
                    out.push_str(&target(asset_1based, matched, bk)?.to_string());
                    i = next_i;
                    continue;
                }
            }
            let j = scan_ident_end(bytes, i + 1);
            let ident = &expr[i..j];
            match parse_bare_band_ident(ident)
                .map(&mut positional)
                .transpose()?
                .flatten()
            {
                Some(to) => {
                    out.push('b');
                    out.push_str(&to.to_string());
                }
                None => out.push_str(ident),
            }
            i = j;
            continue;
        }
        let Some(ch) = expr[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok(out)
}

fn scan_epoch_expr(
    expr: &str,
    n_epochs: usize,
    epoch_range_label: &str,
    mut on_epoch: impl FnMut(usize, usize, usize) -> Result<(usize, usize), TilerError>,
    mut on_plain_ident: impl FnMut(&str) -> Result<(), TilerError>,
) -> Result<(String, Vec<usize>), TilerError> {
    let bytes = expr.as_bytes();
    let mut out = String::with_capacity(expr.len());
    let mut referenced_epochs: Vec<usize> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if is_ident_start(bytes, i) {
            if let Some((epoch, prefix_len)) = parse_epoch_prefix(&expr[i..]) {
                if epoch == 0 || epoch > n_epochs {
                    return Err(TilerError::BadRequest(format!(
                        "expression references {epoch_range_label} t{epoch}, but only {n_epochs} {} were provided",
                        if epoch_range_label == "epoch" { "STAC ?url= items" } else { "windows" }
                    )));
                }
                if !referenced_epochs.contains(&epoch) {
                    referenced_epochs.push(epoch);
                }
                let (slot, next_i) = on_epoch(epoch, i, i + prefix_len)?;
                out.push('b');
                out.push_str(&slot.to_string());
                i = next_i;
                continue;
            }
            let j = scan_ident_end(bytes, i + 1);
            let ident = &expr[i..j];
            if !is_call_at(bytes, j) && !is_known_expr_keyword(ident) {
                on_plain_ident(ident)?;
            }
            out.push_str(ident);
            i = j;
            continue;
        }
        let Some(ch) = expr[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok((out, referenced_epochs))
}

pub(crate) fn scan_and_rewrite_multi_epoch_expr(
    expr: &str,
    items: &[Arc<StacItem>],
    mut resolve_token: impl FnMut(&EpochToken) -> Result<usize, TilerError>,
) -> Result<(String, Vec<EpochToken>), TilerError> {
    let per_epoch_sorted: Vec<Vec<(usize, &str)>> = items
        .iter()
        .map(|it| sorted_indexed_names(it.assets.keys().map(String::as_str)))
        .collect();
    let bytes = expr.as_bytes();
    let mut tokens: Vec<EpochToken> = Vec::new();
    let (out, _) = scan_epoch_expr(
        expr,
        items.len(),
        "epoch",
        |epoch, _, after_off| {
            if let Some((_, asset, digits, next_i)) =
                match_asset_or_band(expr, after_off, &per_epoch_sorted[epoch - 1])
            {
                let band = match digits {
                    None => None,
                    Some(d) => {
                        let k = d.parse::<usize>().map_err(|_| {
                            TilerError::BadRequest(format!(
                                "invalid band index in 't{epoch}_{asset}_b{d}'"
                            ))
                        })?;
                        if k == 0 {
                            return Err(TilerError::BadRequest(format!(
                                "band index in 't{epoch}_{asset}_b0' must be >= 1"
                            )));
                        }
                        Some(k)
                    }
                };
                let tok = EpochToken::Asset {
                    epoch,
                    asset: asset.to_string(),
                    band,
                };
                let slot = resolve_token(&tok)?;
                tokens.push(tok);
                return Ok((slot, next_i));
            }
            if matches!(bytes.get(after_off), Some(b'b' | b'B'))
                && let Some((digits, next_i)) = scan_digits_boundary(expr, after_off + 1)
            {
                let band_k = digits.parse::<usize>().map_err(|_| {
                    TilerError::BadRequest(format!(
                        "invalid positional band index in 't{epoch}_{}'",
                        &expr[after_off..next_i]
                    ))
                })?;
                if band_k == 0 {
                    return Err(TilerError::BadRequest(format!(
                        "band index in 't{epoch}_b0' must be >= 1"
                    )));
                }
                let tok = EpochToken::Positional {
                    epoch,
                    band: band_k,
                };
                let slot = resolve_token(&tok)?;
                tokens.push(tok);
                return Ok((slot, next_i));
            }
            let missing = &expr[after_off..scan_ident_end(bytes, after_off)];
            Err(TilerError::NotFound(format!(
                "STAC asset '{missing}' not found in epoch t{epoch} (available: {:?})",
                items[epoch - 1].assets.keys().collect::<Vec<_>>()
            )))
        },
        |ident| {
            if parse_bare_band_ident(ident).is_some() {
                return Err(TilerError::BadRequest(format!(
                    "multi-epoch STAC expression must qualify band '{ident}' with an epoch prefix (e.g. t1_{ident}, t2_{ident})"
                )));
            }
            if items
                .iter()
                .any(|it| it.assets.keys().any(|k| k.eq_ignore_ascii_case(ident)))
            {
                return Err(TilerError::BadRequest(format!(
                    "multi-epoch STAC expression must qualify asset '{ident}' with an epoch prefix (e.g. t1_{ident}, t2_{ident})"
                )));
            }
            Ok(())
        },
    )?;
    Ok((out, tokens))
}

/// Detect whether any `;`-separated part of a rewritten expression uses `Op::Where` and validate syntax.
pub fn classify_footprint_mode_and_validate(
    rewritten_expr: &str,
) -> Result<EpochFootprintMode, TilerError> {
    let mut uses_where = false;
    for part in rewritten_expr
        .split(';')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let prog = cogzilla_kernel::ExprProgram::compile(part).map_err(TilerError::BadRequest)?;
        if prog.ops.contains(&cogzilla_kernel::expr_vm::Op::Where) {
            uses_where = true;
        }
    }
    Ok(if uses_where {
        EpochFootprintMode::Union
    } else {
        EpochFootprintMode::Intersection
    })
}

fn scan_temporal_window_expr(
    expr: &str,
    n_epochs: usize,
    resolve_after_prefix: impl FnMut(usize, usize, usize) -> Result<(usize, usize), TilerError>,
) -> Result<(String, EpochFootprintMode, Vec<usize>), TilerError> {
    if n_epochs == 0 || n_epochs > MAX_STAC_EPOCHS {
        return Err(TilerError::BadRequest(format!(
            "temporal window count ({n_epochs}) must be in 1..={MAX_STAC_EPOCHS}"
        )));
    }
    let (out, mut referenced_epochs) = scan_epoch_expr(
        expr,
        n_epochs,
        "temporal window",
        resolve_after_prefix,
        |ident| {
            if n_epochs > 1 && parse_bare_band_ident(ident).is_some() {
                return Err(TilerError::BadRequest(format!(
                    "dual-window mosaic expression must qualify band '{ident}' with a window prefix (e.g. t1_{ident}, t2_{ident})"
                )));
            }
            Ok(())
        },
    )?;
    if referenced_epochs.is_empty() {
        referenced_epochs = (1..=n_epochs).collect();
    } else {
        referenced_epochs.sort_unstable();
    }
    let mode = classify_footprint_mode_and_validate(&out)?;
    Ok((out, mode, referenced_epochs))
}

/// Pre-inspect a dual/multi-window mosaic expression before reading any scene rasters.
pub fn inspect_temporal_window_expr(
    expr: &str,
    n_epochs: usize,
) -> Result<(EpochFootprintMode, Vec<usize>), TilerError> {
    let bytes = expr.as_bytes();
    let (_, mode, refs) =
        scan_temporal_window_expr(expr, n_epochs, |_, _, after_off| {
            Ok((1, scan_ident_end(bytes, after_off)))
        })?;
    Ok((mode, refs))
}

/// Rewrite a dual/multi-window mosaic expression (`t{e}_b{k}`, or `t{e}_{asset}[_b{k}]`)
/// into flat `b1..bN` indices over the concatenated epoch composite planes.
pub fn rewrite_temporal_window_expr(
    expr: &str,
    window_bands: &[usize],
    asset_names: Option<&[String]>,
) -> Result<(String, EpochFootprintMode, Vec<usize>), TilerError> {
    let n_epochs = window_bands.len();
    let total_slots: usize = window_bands.iter().sum();
    if total_slots > MAX_STAC_EXPR_SLOTS {
        return Err(TilerError::BadRequest(format!(
            "{total_slots} bands across temporal windows exceed maximum {MAX_STAC_EXPR_SLOTS} slots"
        )));
    }
    let mut acc = 0usize;
    let offsets: Vec<usize> = window_bands
        .iter()
        .map(|&nb| {
            let off = acc;
            acc += nb;
            off
        })
        .collect();
    let sorted_assets =
        sorted_indexed_names(asset_names.unwrap_or(&[]).iter().map(String::as_str));
    let bytes = expr.as_bytes();

    scan_temporal_window_expr(expr, n_epochs, |epoch, tok_start, after_off| {
        let win_nb = window_bands[epoch - 1];
        if !sorted_assets.is_empty()
            && let Some((a_1based, name, digits, next_i)) =
                match_asset_or_band(expr, after_off, &sorted_assets)
        {
            let slot = match digits {
                None => {
                    if a_1based > win_nb {
                        return Err(TilerError::BadRequest(format!(
                            "asset 't{epoch}_{name}' band {a_1based} out of range for window t{epoch} ({win_nb} bands)"
                        )));
                    }
                    a_1based
                }
                Some(d) => {
                    let band_k = d.parse::<usize>().unwrap_or(0);
                    if band_k == 0 {
                        return Err(TilerError::BadRequest(format!(
                            "band index in 't{epoch}_{name}_b0' must be >= 1"
                        )));
                    }
                    let s = if sorted_assets.len() == 1 {
                        band_k
                    } else if band_k == 1 {
                        a_1based
                    } else {
                        return Err(TilerError::BadRequest(format!(
                            "multi-asset expression 't{epoch}_{name}_b{band_k}' with band != 1 is not supported"
                        )));
                    };
                    if s > win_nb {
                        return Err(TilerError::BadRequest(format!(
                            "band {s} of 't{epoch}_{name}' out of range for window t{epoch} ({win_nb} bands)"
                        )));
                    }
                    s
                }
            };
            return Ok((offsets[epoch - 1] + slot, next_i));
        }

        if matches!(bytes.get(after_off), Some(b'b' | b'B'))
            && let Some((digits, next_i)) = scan_digits_boundary(expr, after_off + 1)
        {
            let band_k = digits.parse::<usize>().unwrap_or(0);
            if band_k == 0 || band_k > win_nb {
                return Err(TilerError::BadRequest(format!(
                    "band 't{epoch}_b{band_k}' out of range for window t{epoch} (1..={win_nb})"
                )));
            }
            return Ok((offsets[epoch - 1] + band_k, next_i));
        }

        let end = scan_ident_end(bytes, after_off);
        Err(TilerError::BadRequest(format!(
            "unrecognized temporal window token '{}'",
            &expr[tok_start..end]
        )))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stac::item::stac_item_from_json;

    #[test]
    fn single_epoch_rewrite_is_case_insensitive() {
        let names = vec!["red".to_string(), "nir".to_string()];
        assert_eq!(
            rewrite_stac_expr("(NIR - Red) / (nir + RED)", &names).unwrap(),
            "(b2 - b1) / (b2 + b1)"
        );
        assert_eq!(
            rewrite_stac_expr("RED_B1 + Red_b1 + red_B1", &names).unwrap(),
            "b1 + b1 + b1"
        );
        // Single multi-band asset supports `_bK` and `_BK` case-insensitively.
        let single = vec!["visual".to_string()];
        assert_eq!(
            rewrite_stac_expr("VISUAL_B1;Visual_b2;visual_B3", &single).unwrap(),
            "b1;b2;b3"
        );
    }

    #[test]
    fn select_stac_asset_names_is_case_insensitive_and_deduplicates() {
        let item = stac_item_from_json(
            &serde_json::json!({
                "type": "Feature",
                "id": "test-item",
                "bbox": [0.0, 0.0, 1.0, 1.0],
                "assets": {
                    "red": { "href": "https://example.com/red.tif", "type": "image/tiff; application=geotiff" },
                    "nir": { "href": "https://example.com/nir.tif", "type": "image/tiff; application=geotiff" },
                    "max": { "href": "https://example.com/max.tif", "type": "image/tiff; application=geotiff" }
                }
            }),
            "https://example.com/item.json",
        );

        let selected =
            select_stac_asset_names(&item, &[], Some("max(NIR, Red) - RED + nir_B1")).unwrap();
        // `max(...)` is a function call, not the `max` asset; `Red`/`RED` and `NIR`/`nir_B1`
        // deduplicate to canonical asset keys.
        assert_eq!(selected, vec!["nir".to_string(), "red".to_string()]);
    }

    #[test]
    fn exact_case_match_wins_when_both_cases_exist() {
        let names = vec!["red".to_string(), "RED".to_string()];
        assert_eq!(rewrite_stac_expr("RED - red", &names).unwrap(), "b2 - b1");
    }
}
