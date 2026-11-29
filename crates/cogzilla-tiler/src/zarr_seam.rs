//! Parallel-unlock seam for Zarr STAC assets (#855 <-> #856).
//!
//! Allows `#856`'s `StacReader<S>` to delegate Zarr-backed STAC assets via a trait handle
//! registered on `TilerContext<S>` without importing `cogzilla_tiler::zarr` directly, so
//! `#855` (`ZarrReader<S>`) and `#856` (`StacReader<S>` / `MosaicReader<S, C>`) can land
//! 100% in parallel with zero merge collisions.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use cogzilla_io::{ByteStore, MaybeSend, MaybeSync};
use cogzilla_tms::GeoBox;

use crate::buffer::RasterBuffer;
use crate::error::TilerError;
use crate::plan::{
    DatasetInfo, DatasetStatistics, DatasetStatsOpts, EncodedOutput, PointOpts, PointResult,
    ReadOpts, RenderPlan,
};

/// Boxed future type for object-safe Zarr asset delegation across the `#855`/`#856` seam.
#[cfg(not(target_arch = "wasm32"))]
pub type BoxZarrFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
#[cfg(target_arch = "wasm32")]
pub type BoxZarrFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

/// Object-safe handle to an opened Zarr dataset asset (implemented by `#855`'s `ZarrReader<S>`).
pub trait ZarrAssetHandle: MaybeSend + MaybeSync {
    fn info(&self) -> DatasetInfo;

    fn read<'a>(
        &'a self,
        geobox: &'a GeoBox,
        opts: &'a ReadOpts,
    ) -> BoxZarrFuture<'a, Result<RasterBuffer, TilerError>>;

    fn render<'a>(
        &'a self,
        geobox: &'a GeoBox,
        plan: &'a RenderPlan,
    ) -> BoxZarrFuture<'a, Result<EncodedOutput, TilerError>>;

    fn point<'a>(
        &'a self,
        lon: f64,
        lat: f64,
        opts: &'a PointOpts,
    ) -> BoxZarrFuture<'a, Result<PointResult, TilerError>>;

    fn statistics<'a>(
        &'a self,
        opts: &'a DatasetStatsOpts,
    ) -> BoxZarrFuture<'a, Result<DatasetStatistics, TilerError>>;
}

/// Optional Zarr opener registered on [`crate::cog::TilerContext`] by `#855`.
pub trait ZarrAssetOpener<S: ByteStore>: MaybeSend + MaybeSync {
    fn open_zarr_asset<'a>(
        &'a self,
        store: &'a S,
        uri: &'a str,
        variable: Option<&'a str>,
        group: Option<&'a str>,
    ) -> BoxZarrFuture<'a, Result<Arc<dyn ZarrAssetHandle>, TilerError>>;
}
