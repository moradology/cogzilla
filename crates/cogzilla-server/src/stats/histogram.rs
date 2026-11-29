//! Re-export shim for histogram utilities extracted to [`cogzilla_zonal::histogram`].

pub use cogzilla_zonal::histogram::{
    AscendingBins, Binner, HistDtype, bin_edges, bin_of, sorted_bin_ranges, unsorted_counts,
    unsorted_weighted_counts,
};
