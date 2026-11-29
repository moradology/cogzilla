//! Thin `TileEngine` mosaic facade delegating to [`cogzilla_tiler::mosaic`] (#856).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;

use cogzilla_catalog::catalog::SceneCatalog;

use super::{BandRequest, EngineError, TileEngine, TileRequest};

impl TileEngine {
    pub const MAX_PLANES_PER_RASTER: usize = cogzilla_tiler::mosaic::MAX_PLANES_PER_RASTER;

    pub async fn render_mosaic_tile(
        &self,
        urls: &[String],
        req: &TileRequest,
    ) -> Result<Bytes, EngineError> {
        self.tiler
            .render_mosaic_tile(urls, req)
            .await
            .map_err(Into::into)
    }

    pub async fn render_mosaic_tile_with_report(
        &self,
        urls: &[String],
        req: &TileRequest,
    ) -> Result<(Bytes, Vec<String>), EngineError> {
        Box::pin(self.tiler.render_mosaic_tile_with_report(urls, req))
            .await
            .map_err(Into::into)
    }

    pub(crate) async fn render_mosaic_scenes_with_report(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
    ) -> Result<(Bytes, Vec<String>), EngineError> {
        Box::pin(self.tiler.render_mosaic_scenes_with_report(scenes, req))
            .await
            .map_err(Into::into)
    }

    pub fn on_one_grid(cogs: &[Arc<OpenedCog>]) -> bool {
        cogzilla_tiler::mosaic::on_one_grid(cogs)
    }

    pub fn wanted_bands(
        count: u16,
        extra: usize,
        bands_1based: &[u16],
    ) -> Result<Vec<u16>, EngineError> {
        cogzilla_tiler::mosaic::wanted_bands(count, extra, bands_1based).map_err(Into::into)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn raster_planes(
        &self,
        uri: &str,
        bands_1based: &[u16],
        req: &TileRequest,
        resampling: ResampleMode,
        reproject: ResampleMode,
        nodata: Option<f32>,
    ) -> Result<(Vec<Vec<f32>>, cogzilla_raster::SampleType), EngineError> {
        let cog = self.store.with_nodata(&self.store.open_uri(uri).await?, nodata);
        let full = cog.index.full_res();
        let sample_type = full.sample_type;
        let wanted =
            Self::wanted_bands(full.samples_per_pixel, full.extra_samples.len(), bands_1based)?;
        let mut one = req.clone();
        one.format = cogzilla_kernel::OutputFormat::RawF32;
        one.resample = match self.get_or_build_crs(&cog)? {
            cogzilla_proj::CrsModel::Epsg3857 => resampling,
            _ => reproject,
        };
        let pixels = (req.tile_size as usize).pow(2);
        let mut planes = Vec::with_capacity(wanted.len());
        for band in &wanted {
            one.bands = BandRequest::Single {
                band_1based: *band,
                rescale: (0.0, 255.0),
                colormap: cogzilla_kernel::ColormapName::Grayscale,
            };
            let values = self.render_tile(&cog, &one).await?;
            if values.len() != pixels * 4 {
                return Err(EngineError::BadRequest(
                    "unexpected plane size from the renderer".into(),
                ));
            }
            planes.push(
                values
                    .chunks_exact(4)
                    .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
                    .collect(),
            );
        }
        Ok((planes, sample_type))
    }

    pub fn value_bands(bands: &BandRequest) -> usize {
        cogzilla_tiler::mosaic::value_bands(bands)
    }

    pub async fn mosaic_scene_values(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
        each: impl FnMut(&[u8]),
    ) -> Result<(), EngineError> {
        self.tiler
            .mosaic_scene_values(scenes, req, each)
            .await
            .map_err(Into::into)
    }

    pub async fn render_mosaic_scenes(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
    ) -> Result<Bytes, EngineError> {
        Box::pin(self.tiler.render_mosaic_scenes(scenes, req))
            .await
            .map_err(Into::into)
    }

    pub async fn render_mosaic_scenes_ahead(
        &self,
        scenes: &[Vec<String>],
        req: &TileRequest,
        ahead: usize,
    ) -> Result<Bytes, EngineError> {
        Box::pin(self.tiler.render_mosaic_scenes_ahead(scenes, req, ahead))
            .await
            .map_err(Into::into)
    }

    pub async fn render_catalog_mosaic_tile(
        &self,
        catalog: &dyn SceneCatalog,
        req: &TileRequest,
    ) -> Result<Bytes, EngineError> {
        Box::pin(self.tiler.render_catalog_mosaic_tile(catalog, req))
            .await
            .map_err(Into::into)
    }
}
