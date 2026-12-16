//! Thin HTTP adapter over [`cogzilla_tiler::array_type`].

use cogzilla_tiler::ResampleMode;

#[cfg(any(feature = "pgstac", test))]
pub(super) use cogzilla_tiler::array_type::ArrayRule;

use crate::http::query::ParsedQuery;

/// Whether a request turns values into a picture's bytes: a rescale, a colour map, a colour
/// formula. TiTiler's array of such a request is those bytes.
pub(super) fn shown(pq: &ParsedQuery) -> bool {
    !pq.rescale.is_empty()
        || pq.colormap_explicit
        || pq.colormap_name_set
        || pq.custom_colormap_json.is_some()
        || pq.color_formula.is_some()
}

impl cogzilla_tiler::array_type::ArrayRuleQuery for ParsedQuery {
    fn algorithm(&self) -> Option<&str> {
        self.algorithm.as_deref()
    }
    fn cast_dtype(&self) -> Option<&str> {
        self.cast_dtype.as_deref()
    }
    fn has_expr_raw(&self) -> bool {
        self.expr_raw.is_some()
    }
    fn has_asset_exprs(&self) -> bool {
        !self.asset_exprs.is_empty()
    }
    fn unscale(&self) -> bool {
        self.unscale
    }
    fn bidx(&self) -> &[u16] {
        &self.bidx
    }
    fn is_resampled(&self) -> bool {
        self.resample != ResampleMode::Nearest || self.reproject != ResampleMode::Nearest
    }
    fn is_shown(&self) -> bool {
        shown(self)
    }
}
