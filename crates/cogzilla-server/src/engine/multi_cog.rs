//! Transitional server wrapper delegating multi-COG tile rendering to [`cogzilla_tiler::multi_cog`] (#854).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;

pub use cogzilla_tiler::multi_cog::{affines_match, cogs_share_base_grid, geo_keys_match};

use super::{EngineError, TileEngine, TileRequest};

pub(crate) fn validate_multi_cog_grid(
    cogs: &[Arc<OpenedCog>],
    ifd_idx: usize,
) -> Result<(), EngineError> {
    cogzilla_tiler::multi_cog::validate_multi_cog_grid(cogs, ifd_idx).map_err(Into::into)
}

impl TileEngine {
    /// Render a single XYZ tile across 1..=16 co-registered single-band COGs.
    pub async fn render_multi_cog_tile(
        &self,
        cogs: &[Arc<OpenedCog>],
        req: &TileRequest,
    ) -> Result<Bytes, EngineError> {
        Box::pin(self.tiler.render_multi_cog_tile(cogs, req))
            .await
            .map_err(Into::into)
    }

    /// Render a single XYZ tile across 1..=16 co-registered COGs with explicit RPC/DEM ortho options.
    pub async fn render_multi_cog_tile_with_ortho(
        &self,
        cogs: &[Arc<OpenedCog>],
        req: &TileRequest,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<Bytes, EngineError> {
        Box::pin(self.tiler.render_multi_cog_tile_with_ortho(cogs, req, ortho))
            .await
            .map_err(Into::into)
    }
}
