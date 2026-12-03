//! Output array retyping, band-stack naming, and target-grid selection helpers.

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod array;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod array;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod finalize;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod finalize;

pub(crate) mod product;
pub mod select;

pub use select::{
    array_in_its_type, array_in_its_type_rounded, data_band_count, item_stack_names,
    may_be_f32_array, target_grid_cog,
};
