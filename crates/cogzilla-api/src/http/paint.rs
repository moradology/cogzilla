//! Thin re-export over [`cogzilla_tiler::style::paint`].

#[cfg(all(test, feature = "pgstac"))]
pub(super) use cogzilla_tiler::style::paint::Paint;
#[cfg(test)]
pub(super) use cogzilla_tiler::style::paint::formula_levels;
