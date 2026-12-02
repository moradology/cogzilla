//! Lookup of projected EPSG codes in the generated table.

pub use crate::epsg_def::{CompactEpsgDef, EpsgDef, Method, unit_metres};
use crate::epsg_table::{EPSG_TABLE, expand_entry};

/// The table entry for a projected EPSG code, if cogzilla can place it.
pub fn lookup(code: u16) -> Option<EpsgDef> {
    EPSG_TABLE
        .binary_search_by_key(&code, |d| d.code)
        .ok()
        .map(|i| expand_entry(EPSG_TABLE[i]))
}
