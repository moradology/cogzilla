//! Lookup of projected EPSG codes in the generated table.

pub use crate::epsg_def::{EpsgDef, Method, unit_metres};
use crate::epsg_table::EPSG_TABLE;

/// The table entry for a projected EPSG code, if cogzilla can place it.
pub fn lookup(code: u16) -> Option<&'static EpsgDef> {
    EPSG_TABLE
        .binary_search_by_key(&code, |d| d.code)
        .ok()
        .map(|i| &EPSG_TABLE[i])
}
