//! Spatiotemporal cube and timeseries methods on [`ZarrReader<S>`].

use std::sync::Arc;

use cogzilla_codec::AlignedF32Slab;
use cogzilla_tms::GeoBox;
use cogzilla_zarr::{ZarrCaps, ZarrStore, read_chunk_window_with_slices_and_caps};
use cogzilla_zonal::{PolygonMask, StatsOptions};

use crate::buffer::{RasterMask, RasterPlanes};
use crate::error::TilerError;
use crate::plan::ReadOpts;

use super::asset::TemporalRasterCube;
use super::grid::plan_zarr_rect_uv;
use super::reader::ZarrReader;
use super::render::resolve_temporal_axis_and_slices;
use super::store_adapter::{ZarrByteStore, zarr_err_to_tiler_err};
use super::timeseries::{
    TimeseriesPointsOutput, TimeseriesZonesOutput, slice_time_label, timeseries_at_points,
    timeseries_over_zones,
};

impl<S: ZarrByteStore> ZarrReader<S> {

    /// Read an aligned `(T, 1, H, W)` spatiotemporal cube across `sel_params` in one
    /// chunk-coalesced pass per time step.
    pub async fn read_cube(
        &self,
        geobox: &GeoBox,
        sel_params: &[String],
        decode_times: bool,
        opts: &ReadOpts,
    ) -> Result<TemporalRasterCube, TilerError> {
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

        let out_w = geobox.width;
        let out_h = geobox.height;
        let n_px = (out_w as usize) * (out_h as usize);
        let n_t = resolved.raw_slices.len();

        let Some(plan) = plan_zarr_rect_uv(
            &self.asset.geo,
            &geobox.crs,
            geobox.bounds(),
            out_w,
            out_h,
            0,
            None,
            false,
            2,
        ) else {
            let mut slab = AlignedF32Slab::new_uninit(n_t * n_px);
            slab.as_mut_slice().fill(f32::NAN);
            let times = resolved
                .raw_slices
                .iter()
                .map(|&(idx, _)| slice_time_label(&resolved.time_labels, idx))
                .collect();
            return Ok(TemporalRasterCube {
                geobox: geobox.clone(),
                time_dimension: resolved.time_dim_name,
                times,
                channels: 1,
                data: RasterPlanes::F32(slab),
                mask: RasterMask::AlphaU8(vec![0u8; n_px]),
                band_meta: vec![self.band_meta()],
            });
        };

        let (wx0, wy0, wx1, wy1) = plan.window_bounds();
        let caps = ZarrCaps::from_env();
        let mut slab = AlignedF32Slab::new_uninit(n_t * n_px);
        let dst = slab.as_mut_slice();
        let mut times = Vec::with_capacity(n_t);
        let mut any_valid = vec![0u8; n_px];

        for (t_i, &(slice_idx, _)) in resolved.raw_slices.iter().enumerate() {
            times.push(slice_time_label(&resolved.time_labels, slice_idx));
            let mut pinned = resolved.pinned.clone();
            pinned.push((resolved.time_axis, slice_idx as u64));
            let wb = read_chunk_window_with_slices_and_caps(
                &self.asset.store,
                &self.asset.store_prefix,
                &self.asset.meta,
                &self.asset.dims,
                &pinned,
                wx0,
                wy0,
                wx1,
                wy1,
                16,
                &caps,
            )
            .await
            .map_err(zarr_err_to_tiler_err)?;
            self.asset.caches.record_window_metrics(&wb);
            let refs = wb.block_refs();
            let mut src = wb.as_band_source(&refs);
            if !opts.unscale {
                src = src.without_scale_offset();
            }
            if let Some(nd) = opts.nodata_override {
                src = src.with_nodata_override(Some(nd as f32));
            }
            let plane = plan.sample_plane(&src, out_w as usize, out_h as usize, opts.resample);
            let off = t_i * n_px;
            dst[off..off + n_px].copy_from_slice(&plane);
            for (m, &v) in any_valid.iter_mut().zip(plane.iter()) {
                if v.is_finite() {
                    *m = 255;
                }
            }
        }

        let mask = if any_valid.iter().all(|&a| a == 255) {
            RasterMask::AllValid
        } else {
            RasterMask::AlphaU8(any_valid)
        };

        Ok(TemporalRasterCube {
            geobox: geobox.clone(),
            time_dimension: resolved.time_dim_name,
            times,
            channels: 1,
            data: RasterPlanes::F32(slab),
            mask,
            band_meta: vec![self.band_meta()],
        })
    }

    /// Chunk-amortized timeseries at one or more WGS84 `(lon, lat)` points.
    pub async fn timeseries_at_points(
        &self,
        sel_params: &[String],
        decode_times: bool,
        points_lonlat: &[(f64, f64)],
        nodata: Option<f32>,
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
        timeseries_at_points(
            store_arc,
            &self.asset.caches,
            self.asset.store_prefix.clone(),
            &self.asset.variable,
            Arc::new(self.asset.meta.clone()),
            &self.asset.dims,
            &self.asset.geo,
            &resolved,
            points_lonlat,
            nodata,
            unscale,
        )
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
        nodata: Option<f32>,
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
        timeseries_over_zones(
            store_arc,
            &self.asset.caches,
            self.asset.store_prefix.clone(),
            &self.asset.variable,
            Arc::new(self.asset.meta.clone()),
            &self.asset.dims,
            &self.asset.geo,
            &resolved,
            zones,
            area_weighted,
            nodata,
            unscale,
            stats_opts,
        )
        .await
    }

}
