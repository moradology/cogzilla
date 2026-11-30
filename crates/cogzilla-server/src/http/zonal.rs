//! Thin re-export of [`cogzilla_tiler::zonal_grid`] for `/searches` polygon statistics.

pub(super) use cogzilla_tiler::zonal_grid::{
    Bins, GridShape, StatsOptions, band_statistics, shape_cover_counts,
};
