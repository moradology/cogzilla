//! Output array retyping, band-stack naming, and target-grid selection helpers.

#[doc(hidden)]
pub mod array;

#[doc(hidden)]
pub mod finalize;

pub(crate) mod product;
pub mod select;

pub use select::{
    array_in_its_type, array_in_its_type_rounded, data_band_count, item_stack_names,
    may_be_f32_array, target_grid_cog,
};
