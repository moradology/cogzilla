//! [`MosaicReader<S, C>`] and 2..=4-window [`MosaicDiffReader<S, C>`] implementing [`DatasetReader`].

use std::sync::Arc;

use cogzilla_catalog::{CatalogQuery, SceneCatalog, SceneUris, wgs84_bbox_to_3857};
#[cfg(not(target_arch = "wasm32"))]
use cogzilla_tiff::geotiff::write_geotiff_typed_f32_chw_with_options;
use cogzilla_kernel::pixel_selection::{Fold, Selected, Selection};
use cogzilla_kernel::{OutputFormat};
use crate::ExprProgram;
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tms::GeoBox;
use futures_util::future::try_join_all;

use crate::array_type::{DtypeRule, SceneRounding};
use crate::bbox::{BboxRenderRequest, render_bbox_with_request};
use crate::block_store::CogBlockStore;
use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::cog::{TileDispatch, TilerContext, block_in_place_if_multithread};
use crate::cog_reader::CogReader;
#[cfg(feature = "zonal")]
use crate::cog_reader::raster_buffer_to_statistics;
use crate::encode::{encode_mosaic_rgba_format, raster_content_type};
use crate::error::TilerError;
use crate::mosaic::engine::{
    MOSAIC_SCENES_AHEAD, is_skippable_scene_error, on_one_grid,
};
use crate::mosaic::fold::{
    FirstAccumulator, FoldStep, OpenFold, SceneErrorTracker, initial_mosaic_ahead,
    ramp_mosaic_ahead,
};
use crate::mosaic::gpu::FoldGpuExt;
use crate::mosaic::loader::OrderedLoads;
use crate::plan::{
    BandSelection, DatasetInfo, EncodedOutput, PointOpts, PointResult, ReadOpts, RenderPath,
    RenderPlan, RenderStyle, TilerOutputFormat,
};
#[cfg(feature = "zonal")]
use crate::plan::{DatasetStatistics, DatasetStatsOpts};
#[cfg(not(target_arch = "wasm32"))]
use crate::reader::geobox_geotiff_epsg;
use crate::reader::{DatasetReader, render_via_read};
use crate::stac::item::{
    EpochFootprintMode, MAX_STAC_EPOCHS, inspect_temporal_window_expr, rewrite_temporal_window_expr,
};
use crate::stac::multi_asset::{eval_expr_on_planes, render_mixed_grid_bbox_with_ortho};

mod composite;
mod dataset;
mod diff;
mod encoding;
mod query;
mod render;

pub use composite::{MosaicAssetPoint, MosaicQuery, MosaicReader, MosaicRenderReport};
pub use diff::{MosaicDiffReader, MosaicWindowSpec};
use query::*;
use encoding::*;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
