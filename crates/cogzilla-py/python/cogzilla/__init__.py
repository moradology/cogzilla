"""GIL-free Python bindings for Cogzilla.

Multiprocessing & PyTorch ``DataLoader`` best practices:
- ``Context``, ``Catalog``, and all ``DatasetReader`` subclasses (``CogReader``,
  ``ZarrReader``, ``StacReader``, ``MosaicReader``) are ``os.fork()``-safe: forked
  child processes lazily rebuild a fresh Tokio runtime, HTTP connection pool, and
  store (with the shared tier-2 ``DiskBlockCache`` disabled to avoid cross-worker
  cache races and N× disk amplification), and readers opened before ``fork()``
  lazily re-open against the child's fresh context.
- For ``torch.utils.data.DataLoader(num_workers > 0)``, prefer
  ``multiprocessing_context="spawn"`` (or open ``Context`` / readers inside
  ``worker_init_fn``) so each worker starts with a clean address space and an
  independent cache budget.
"""

from cogzilla._cogzilla import (
    TMS,
    BadRequestError,
    Catalog,
    CogReader,
    CogzillaError,
    Context,
    DatasetReader,
    GeoBox,
    IoError,
    LimitError,
    MosaicReader,
    NotFoundError,
    OutOfBoundsError,
    RasterArray,
    StacReader,
    Table,
    TimeoutError as TimeoutError,
    UnsupportedError,
    ZarrReader,
    __version__,
    burn_zones,
    colormaps,
    open_catalog,
    open_cog,
    open_mosaic,
    open_stac,
    open_zarr,
    read_batch,
    resampling_modes,
    zonal_stats,
)

CogzillaTimeoutError = TimeoutError

__all__ = [
    "__version__",
    "CogzillaError",
    "OutOfBoundsError",
    "NotFoundError",
    "BadRequestError",
    "UnsupportedError",
    "IoError",
    "CogzillaTimeoutError",
    "LimitError",
    "Context",
    "GeoBox",
    "TMS",
    "RasterArray",
    "DatasetReader",
    "CogReader",
    "ZarrReader",
    "StacReader",
    "Catalog",
    "MosaicReader",
    "Table",
    "open_cog",
    "open_mosaic",
    "open_zarr",
    "open_stac",
    "open_catalog",
    "read_batch",
    "burn_zones",
    "zonal_stats",
    "colormaps",
    "resampling_modes",
]
