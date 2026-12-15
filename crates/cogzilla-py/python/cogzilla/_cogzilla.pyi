"""Type stubs for cogzilla._cogzilla native extension."""

from __future__ import annotations

import os
import sys
from typing import Any, Iterable, Literal, Mapping, NoReturn, Protocol, Sequence, overload

if sys.version_info >= (3, 11):
    from typing import Self
else:
    from typing_extensions import Self

import numpy as np
from numpy.typing import DTypeLike, NDArray

__version__: str

class _ArrowStream(Protocol):
    def __arrow_c_stream__(self) -> Any: ...

_Path = str | os.PathLike[str] | os.PathLike[bytes]
_Zones = _Path | bytes | bytearray | memoryview | Mapping[str, Any] | _ArrowStream

class CogzillaError(Exception): ...
class OutOfBoundsError(CogzillaError): ...
class NotFoundError(CogzillaError): ...
class BadRequestError(CogzillaError, ValueError): ...
class UnsupportedError(CogzillaError): ...
class IoError(CogzillaError): ...
class TimeoutError(CogzillaError): ...
class LimitError(CogzillaError): ...

class Context:
    """Shared execution context (block caches, HTTP pools, ``os.fork()``-safe Tokio runtime).

    In forked child processes, the Tokio runtime and HTTP pool are lazily rebuilt and any
    shared tier-2 ``DiskBlockCache`` is disabled to prevent cross-worker races. For PyTorch
    ``DataLoader(num_workers > 0)``, ``multiprocessing_context="spawn"`` is recommended.
    """

    def __init__(
        self,
        cache_mb: int = 512,
        disk_cache_dir: _Path | None = None,
        disk_cache_mb: int = 0,
        gpu: bool = False,
    ) -> None: ...
    @property
    def cache_mb(self) -> int: ...
    @property
    def gpu(self) -> bool: ...
    def close(self) -> None: ...
    def __enter__(self) -> Context: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: Any = None,
    ) -> Literal[False]: ...

class GeoBox:
    def __init__(
        self,
        crs: str,
        transform: tuple[float, float, float, float, float, float],
        width: int,
        height: int,
    ) -> None: ...
    @staticmethod
    def from_bbox(
        bbox: Sequence[float],
        crs: str = "EPSG:4326",
        width: int = 256,
        height: int = 256,
    ) -> GeoBox: ...
    @overload
    @staticmethod
    def from_bbox_resolution(
        bbox: Sequence[float],
        crs: str,
        resolution: float | tuple[float, float],
        snap_origin: bool = False,
    ) -> GeoBox: ...
    @overload
    @staticmethod
    def from_bbox_resolution(
        bbox: Sequence[float],
        *,
        resolution: float | tuple[float, float],
        crs: str = "EPSG:4326",
        snap_origin: bool = False,
    ) -> GeoBox: ...
    @staticmethod
    def centered_utm(
        lon: float,
        lat: float,
        width: int = 256,
        height: int = 256,
        resolution_m: float = 10.0,
    ) -> GeoBox: ...
    def pad(self, halo: int) -> GeoBox: ...
    def crop(self, halo: int) -> GeoBox: ...
    @property
    def crs(self) -> str: ...
    @property
    def transform(self) -> tuple[float, float, float, float, float, float]: ...
    @property
    def gdal_geotransform(self) -> tuple[float, float, float, float, float, float]: ...
    @property
    def shape(self) -> tuple[int, int]: ...
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def bounds(self) -> tuple[float, float, float, float]: ...
    @property
    def bounds_wgs84(self) -> tuple[float, float, float, float]: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

class TMS:
    def __init__(self, id: str = "WebMercatorQuad") -> None: ...
    def tile_geobox(
        self,
        z: int,
        x: int,
        y: int,
        tile_size: int | None = None,
    ) -> GeoBox: ...
    @property
    def id(self) -> str: ...
    @property
    def crs(self) -> str: ...
    @property
    def minzoom(self) -> int: ...
    @property
    def maxzoom(self) -> int: ...
    @staticmethod
    def list_all() -> list[str]: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

# A required uninhabited argument rejects direct construction, including empty calls.
class RasterArray:
    def __init__(self, _unconstructible: NoReturn, /) -> NoReturn: ...
    @classmethod
    def from_numpy(cls, data: NDArray[Any], geobox: GeoBox) -> RasterArray: ...
    @property
    def data(self) -> NDArray[Any]: ...
    def __array__(
        self, dtype: DTypeLike | None = None, copy: bool | None = None
    ) -> NDArray[Any]: ...
    @property
    def mask(self) -> NDArray[np.uint8]: ...
    def band(self, index: int) -> NDArray[Any]: ...
    @property
    def geobox(self) -> GeoBox: ...
    @property
    def crs(self) -> str: ...
    @property
    def transform(self) -> tuple[float, float, float, float, float, float]: ...
    @property
    def shape(self) -> tuple[int, int, int]: ...
    @property
    def dtype(self) -> str: ...
    @property
    def band_names(self) -> list[str]: ...
    @property
    def nodata(self) -> float | None: ...
    def to_cog_bytes(
        self,
        compression: str = "deflate",
        predictor: int = 2,
        tile_size: int | None = 256,
        overviews: bool = True,
    ) -> bytes: ...
    def __dlpack__(
        self,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...
    def to_torch(self, dtype: Any = None) -> Any: ...
    def to_xarray(self, mask: bool = False) -> Any: ...

class Table:
    def __init__(self, _unconstructible: NoReturn, /) -> NoReturn: ...
    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...
    def to_dicts(self) -> list[dict[str, Any]]: ...
    @property
    def column_names(self) -> list[str]: ...
    def __len__(self) -> int: ...

class DatasetReader:
    def __init__(self, _unconstructible: NoReturn, /) -> NoReturn: ...
    @property
    def crs(self) -> str | None: ...
    @property
    def bounds(self) -> tuple[float, float, float, float]: ...
    @property
    def bounds_wgs84(self) -> tuple[float, float, float, float]: ...
    @property
    def band_names(self) -> list[str]: ...
    @property
    def geobox(self) -> GeoBox: ...
    def info(self) -> dict[str, Any]: ...
    def read(
        self,
        geobox: GeoBox | None = None,
        bands: Sequence[int] | None = None,
        expression: str | None = None,
        resample: str | None = None,
        unscale: bool = False,
        nodata: float | None = None,
        ortho_dem: _Path | None = None,
        *,
        bidx: int | Sequence[int] | None = None,
        resampling: str | None = None,
        max_size: int = 1024,
    ) -> RasterArray: ...
    def read_tile(
        self,
        z: int,
        x: int,
        y: int,
        tms: str = "WebMercatorQuad",
        tile_size: int = 256,
        bands: Sequence[int] | None = None,
        expression: str | None = None,
        resample: str | None = None,
        unscale: bool = False,
        nodata: float | None = None,
        ortho_dem: _Path | None = None,
        *,
        bidx: int | Sequence[int] | None = None,
        resampling: str | None = None,
    ) -> RasterArray: ...
    def render(
        self,
        geobox: GeoBox | None = None,
        format: str = "png",
        bands: Sequence[int] | None = None,
        expression: str | None = None,
        resample: str | None = None,
        rescale: tuple[float, float] | None = None,
        colormap: str | None = None,
        unscale: bool = False,
        nodata: float | None = None,
        ortho_dem: _Path | None = None,
        *,
        bidx: int | Sequence[int] | None = None,
        resampling: str | None = None,
        colormap_name: str | None = None,
        return_mask: bool | None = None,
        max_size: int = 1024,
    ) -> bytes: ...
    def render_tile(
        self,
        z: int,
        x: int,
        y: int,
        tms: str = "WebMercatorQuad",
        tile_size: int = 256,
        format: str = "png",
        bands: Sequence[int] | None = None,
        expression: str | None = None,
        resample: str | None = None,
        rescale: tuple[float, float] | None = None,
        colormap: str | None = None,
        unscale: bool = False,
        nodata: float | None = None,
        ortho_dem: _Path | None = None,
        *,
        bidx: int | Sequence[int] | None = None,
        resampling: str | None = None,
        colormap_name: str | None = None,
        return_mask: bool | None = None,
    ) -> bytes: ...
    def read_batch(
        self,
        geoboxes: Sequence[GeoBox],
        max_concurrency: int = 32,
        bands: Sequence[int] | None = None,
        expression: str | None = None,
        resample: str | None = None,
        unscale: bool = False,
        nodata: float | None = None,
        ortho_dem: _Path | None = None,
        *,
        bidx: int | Sequence[int] | None = None,
        resampling: str | None = None,
    ) -> list[RasterArray]: ...
    def point(
        self,
        lon: float,
        lat: float,
        unscale: bool = False,
        nodata: float | None = None,
        ortho_dem: _Path | None = None,
    ) -> dict[str, Any]: ...
    def zonal_stats(
        self,
        zones: _Zones,
        stats: Sequence[str] | None = None,
        exact: bool = True,
        bands: Sequence[int] | None = None,
        expression: str | None = None,
        unscale: bool = False,
        nodata: float | None = None,
        max_size: int = 1024,
        id_field: str | None = None,
        ctx: Context | None = None,
        resample: str | None = None,
        *,
        bidx: int | Sequence[int] | None = None,
        resampling: str | None = None,
    ) -> Table: ...
    def statistics(
        self,
        bands: Sequence[int] | None = None,
        max_size: int = 1024,
        percentiles: Sequence[float] | None = None,
        histogram_bins: int | None = None,
        categorical: bool = False,
        resample: str | None = None,
        unscale: bool = False,
        nodata: float | None = None,
        ortho_dem: _Path | None = None,
        *,
        bidx: int | Sequence[int] | None = None,
        resampling: str | None = None,
    ) -> dict[str, dict[str, Any]]: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: Any = None,
    ) -> Literal[False]: ...

class CogReader(DatasetReader): ...

class ZarrReader(DatasetReader): ...

class StacReader(DatasetReader): ...

class Catalog:
    def __init__(self, _unconstructible: NoReturn, /) -> NoReturn: ...
    def mosaic(
        self,
        assets: Sequence[str] | None = None,
        pixel_selection: str = "first",
        filter: str | None = None,
        datetime: str | None = None,
        collections: Sequence[str] | None = None,
        max_scenes: int | None = None,
        ctx: Context | None = None,
        *,
        scan_limit: int | None = None,
    ) -> MosaicReader: ...
    def search(
        self,
        bbox: Sequence[float] | None = None,
        datetime: str | None = None,
        collections: Sequence[str] | None = None,
        filter: str | None = None,
        assets: Sequence[str] | None = None,
        limit: int | None = None,
        *,
        scan_limit: int | None = None,
    ) -> Table: ...

class MosaicReader(DatasetReader):
    def __init__(
        self,
        catalog: Catalog,
        assets: Sequence[str] | None = None,
        pixel_selection: str = "first",
        filter: str | None = None,
        datetime: str | None = None,
        collections: Sequence[str] | None = None,
        max_scenes: int | None = None,
        ctx: Context | None = None,
        *,
        scan_limit: int | None = None,
    ) -> None: ...

def open_cog(
    url_or_bytes: _Path | bytes | bytearray | memoryview,
    ctx: Context | None = None,
) -> CogReader: ...

def open_zarr(
    url: _Path,
    variable: str | None = None,
    group: str | None = None,
    sel: Sequence[str] | None = None,
    ctx: Context | None = None,
) -> ZarrReader: ...

def open_stac(
    item_url_or_dict: _Path | Mapping[str, Any],
    assets: Sequence[str] | None = None,
    expression: str | None = None,
    nodata: float | None = None,
    ctx: Context | None = None,
) -> StacReader: ...

def open_catalog(
    url: _Path,
    ctx: Context | None = None,
) -> Catalog: ...

def open_mosaic(
    url: _Path,
    assets: Sequence[str] | None = None,
    pixel_selection: str = "first",
    filter: str | None = None,
    datetime: str | None = None,
    collections: Sequence[str] | None = None,
    max_scenes: int | None = None,
    ctx: Context | None = None,
    *,
    scan_limit: int | None = None,
) -> MosaicReader: ...

@overload
def read_batch(
    reader: DatasetReader,
    geoboxes: Sequence[GeoBox],
    max_concurrency: int = 32,
    bands: Sequence[int] | None = None,
    expression: str | None = None,
    resample: str | None = None,
    unscale: bool = False,
    nodata: float | None = None,
    ortho_dem: _Path | None = None,
    *,
    bidx: int | Sequence[int] | None = None,
    resampling: str | None = None,
) -> list[RasterArray]: ...
@overload
def read_batch(
    reader: Iterable[tuple[DatasetReader, GeoBox]],
    geoboxes: None = None,
    max_concurrency: int = 32,
    bands: Sequence[int] | None = None,
    expression: str | None = None,
    resample: str | None = None,
    unscale: bool = False,
    nodata: float | None = None,
    ortho_dem: _Path | None = None,
    *,
    bidx: int | Sequence[int] | None = None,
    resampling: str | None = None,
) -> list[RasterArray]: ...

def burn_zones(
    geobox: GeoBox,
    zones: _Zones,
    attribute: str | None = None,
    mode: str = "class_id",
    all_touched: bool = False,
    background: int = 0,
    fill_value: int = 1,
    num_classes: int = 1,
    class_map: Mapping[str, int] | None = None,
    source_crs: str | None = None,
    ctx: Context | None = None,
) -> NDArray[Any]: ...

def zonal_stats(
    ds: DatasetReader,
    zones: _Zones,
    stats: Sequence[str] | None = None,
    exact: bool = True,
    bands: Sequence[int] | None = None,
    expression: str | None = None,
    unscale: bool = False,
    nodata: float | None = None,
    max_size: int = 1024,
    id_field: str | None = None,
    ctx: Context | None = None,
    resample: str | None = None,
    *,
    bidx: int | Sequence[int] | None = None,
    resampling: str | None = None,
) -> Table: ...

def colormaps() -> list[str]: ...

def resampling_modes() -> list[str]: ...
