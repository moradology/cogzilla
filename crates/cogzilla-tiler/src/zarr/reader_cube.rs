//! Spatiotemporal timeseries methods on [`ZarrReader<S>`].

use std::sync::Arc;

use cogzilla_zarr::ZarrStore;
use cogzilla_zonal::{PolygonMask, StatsOptions};

use crate::error::TilerError;

use super::reader::ZarrReader;
use super::render::resolve_temporal_axis_and_slices;
use super::store_adapter::{ZarrByteStore, zarr_err_to_tiler_err};
use super::timeseries::{
    TimeseriesPointsOutput, TimeseriesZonesOutput, ZarrPointsTimeseriesParams,
    ZarrZonesTimeseriesParams, timeseries_at_points, timeseries_over_zones,
};

impl<S: ZarrByteStore> ZarrReader<S> {
    /// Chunk-amortized timeseries at one or more WGS84 `(lon, lat)` points.
    pub async fn timeseries_at_points(
        &self,
        sel_params: &[String],
        decode_times: bool,
        points_lonlat: &[(f64, f64)],
        nodata: Option<f64>,
        unscale: bool,
    ) -> Result<TimeseriesPointsOutput, TilerError> {
        let grp = self
            .hierarchy
            .group(self.asset.group_path.as_deref())
            .map_err(zarr_err_to_tiler_err)?;
        let sel_var = self.asset.selected_variable();
        let resolved = resolve_temporal_axis_and_slices(
            &self.asset.store,
            &self.hierarchy,
            &grp,
            &sel_var,
            sel_params,
            decode_times,
            false,
        )
        .await
        .map_err(zarr_err_to_tiler_err)?;
        let store_arc: Arc<dyn ZarrStore> = Arc::new(self.asset.store.clone());
        timeseries_at_points(ZarrPointsTimeseriesParams {
            store: store_arc,
            caches: &self.asset.caches,
            store_prefix: self.asset.store_prefix.clone(),
            var_name: &self.asset.variable,
            meta: Arc::new(self.asset.meta.clone()),
            dims: &self.asset.dims,
            geo: &self.asset.geo,
            resolved: &resolved,
            points_lonlat,
            nodata,
            unscale,
        })
        .await
    }

    /// Chunk-amortized zonal statistics timeseries over one or more [`PolygonMask`] zones.
    #[allow(clippy::too_many_arguments)]
    pub async fn timeseries_over_zones(
        &self,
        sel_params: &[String],
        decode_times: bool,
        zones: &[PolygonMask],
        area_weighted: bool,
        nodata: Option<f64>,
        unscale: bool,
        stats_opts: &StatsOptions,
    ) -> Result<TimeseriesZonesOutput, TilerError> {
        let grp = self
            .hierarchy
            .group(self.asset.group_path.as_deref())
            .map_err(zarr_err_to_tiler_err)?;
        let sel_var = self.asset.selected_variable();
        let resolved = resolve_temporal_axis_and_slices(
            &self.asset.store,
            &self.hierarchy,
            &grp,
            &sel_var,
            sel_params,
            decode_times,
            false,
        )
        .await
        .map_err(zarr_err_to_tiler_err)?;
        let store_arc: Arc<dyn ZarrStore> = Arc::new(self.asset.store.clone());
        timeseries_over_zones(ZarrZonesTimeseriesParams {
            store: store_arc,
            caches: &self.asset.caches,
            store_prefix: self.asset.store_prefix.clone(),
            var_name: &self.asset.variable,
            meta: Arc::new(self.asset.meta.clone()),
            dims: &self.asset.dims,
            geo: &self.asset.geo,
            resolved: &resolved,
            zones,
            area_weighted,
            nodata,
            unscale,
            stats_opts,
        })
        .await
    }

}
