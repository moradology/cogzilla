"""Type stubs for cogzilla._cogzilla native extension."""

from __future__ import annotations

from typing import Any, Mapping, Sequence, Union
import numpy as np
from numpy.typing import NDArray

__version__: str

ReaderType = Union["CogReader", "ZarrReader", "StacReader", "MosaicReader"]

class Context:
    def __init__(
        self,
        cache_mb: int = 512,
        disk_cache_dir: str | None = None,
        disk_cache_mb: int = 0,
        gpu: bool = False,
    ) -> None: ...
    @property
    def cache_mb(self) -> int: ...
    @property
    def gpu(self) -> bool: ...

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
    @staticmethod
    def from_bbox_resolution(
        bbox: Sequence[float],
        crs: str = "EPSG:4326",
        resolution: float | tuple[float, float] | None = None,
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

class RasterArray:
    @property
    def data(self) -> NDArray[Any]: ...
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
    def to_xarray(self) -> Any: ...

class Table:
    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...
    def to_dicts(self) -> list[dict[str, Any]]: ...
    @property
    def column_names(self) -> list[str]: ...
    def __len__(self) -> int: ...

class CogReader:
    def info(self) -> dict[str, Any]: ...
    def read(
        self,
        geobox: GeoBox,
        bands: Sequence[int] | None = None,
        expression: str | None = None,
        resample: str = "bilinear",
        unscale: bool = False,
        nodata: float | None = None,
        ortho_dem: str | None = None,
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
        resample: str = "bilinear",
        unscale: bool = False,
        nodata: float | None = None,
        ortho_dem: str | None = None,
    ) -> RasterArray: ...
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
        resample: str = "bilinear",
        rescale: tuple[float, float] | None = None,
        colormap: str | None = None,
        unscale: bool = False,
        nodata: float | None = None,
    ) -> bytes: ...
    def read_batch(
        self,
        geoboxes: Sequence[GeoBox],
        max_concurrency: int = 32,
        bands: Sequence[int] | None = None,
        expression: str | None = None,
        resample: str = "bilinear",
        unscale: bool = False,
        nodata: float | None = None,
        ortho_dem: str | None = None,
    ) -> list[RasterArray]: ...
    def point(
        self,
        lon: float,
        lat: float,
        unscale: bool = False,
        nodata: float | None = None,
    ) -> dict[str, Any]: ...

class ZarrReader:
    def info(self) -> dict[str, Any]: ...
    def read(
        self,
        geobox: GeoBox,
        bands: Sequence[int] | None = None,
        expression: str | None = None,
        resample: str = "bilinear",
        unscale: bool = False,
        nodata: float | None = None,
        ortho_dem: str | None = None,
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
        resample: str = "bilinear",
        unscale: bool = False,
        nodata: float | None = None,
    ) -> RasterArray: ...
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
        resample: str = "bilinear",
        rescale: tuple[float, float] | None = None,
        colormap: str | None = None,
        unscale: bool = False,
        nodata: float | None = None,
    ) -> bytes: ...
    def read_batch(
        self,
        geoboxes: Sequence[GeoBox],
        max_concurrency: int = 32,
        bands: Sequence[int] | None = None,
        expression: str | None = None,
        resample: str = "bilinear",
        unscale: bool = False,
        nodata: float | None = None,
    ) -> list[RasterArray]: ...

class StacReader:
    def info(self) -> dict[str, Any]: ...
    def read(
        self,
        geobox: GeoBox,
        bands: Sequence[int] | None = None,
        expression: str | None = None,
        resample: str = "bilinear",
        unscale: bool = False,
        nodata: float | None = None,
        ortho_dem: str | None = None,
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
        resample: str = "bilinear",
        unscale: bool = False,
        nodata: float | None = None,
    ) -> RasterArray: ...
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
        resample: str = "bilinear",
        rescale: tuple[float, float] | None = None,
        colormap: str | None = None,
        unscale: bool = False,
        nodata: float | None = None,
    ) -> bytes: ...
    def read_batch(
        self,
        geoboxes: Sequence[GeoBox],
        max_concurrency: int = 32,
        bands: Sequence[int] | None = None,
        expression: str | None = None,
        resample: str = "bilinear",
        unscale: bool = False,
        nodata: float | None = None,
    ) -> list[RasterArray]: ...

class Catalog:
    def search(
        self,
        bbox: Sequence[float] | None = None,
        datetime: str | None = None,
        collections: Sequence[str] | None = None,
        filter: str | None = None,
        assets: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> Table: ...

class MosaicReader:
    def __init__(
        self,
        catalog: Catalog,
        assets: Sequence[str] | None = None,
        pixel_selection: str = "first",
        filter: str | None = None,
        datetime: str | None = None,
        collections: Sequence[str] | None = None,
        max_scenes: int = 64,
        ctx: Context | None = None,
    ) -> None: ...
    def info(self) -> dict[str, Any]: ...
    def read(
        self,
        geobox: GeoBox,
        bands: Sequence[int] | None = None,
        expression: str | None = None,
        resample: str = "bilinear",
        unscale: bool = False,
        nodata: float | None = None,
        ortho_dem: str | None = None,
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
        resample: str = "bilinear",
        unscale: bool = False,
        nodata: float | None = None,
    ) -> RasterArray: ...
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
        resample: str = "bilinear",
        rescale: tuple[float, float] | None = None,
        colormap: str | None = None,
        unscale: bool = False,
        nodata: float | None = None,
    ) -> bytes: ...
    def read_batch(
        self,
        geoboxes: Sequence[GeoBox],
        max_concurrency: int = 32,
        bands: Sequence[int] | None = None,
        expression: str | None = None,
        resample: str = "bilinear",
        unscale: bool = False,
        nodata: float | None = None,
    ) -> list[RasterArray]: ...

def open_cog(
    url_or_bytes: str | bytes | bytearray | memoryview,
    ctx: Context | None = None,
) -> CogReader: ...

def open_zarr(
    url: str,
    variable: str | None = None,
    group: str | None = None,
    ctx: Context | None = None,
) -> ZarrReader: ...

def open_stac(
    item_url_or_dict: str | Mapping[str, Any],
    assets: Sequence[str] | None = None,
    expression: str | None = None,
    nodata: float | None = None,
    ctx: Context | None = None,
) -> StacReader: ...

def open_catalog(
    url: str,
    ctx: Context | None = None,
) -> Catalog: ...

def read_batch(
    reader: ReaderType,
    geoboxes: Sequence[GeoBox],
    max_concurrency: int = 32,
    bands: Sequence[int] | None = None,
    expression: str | None = None,
    resample: str = "bilinear",
    unscale: bool = False,
    nodata: float | None = None,
    ortho_dem: str | None = None,
) -> list[RasterArray]: ...

def burn_zones(
    geobox: GeoBox,
    zones: Any,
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
    ds: ReaderType,
    zones: Any,
    stats: Sequence[str] | None = None,
    exact: bool = True,
    bands: Sequence[int] | None = None,
    expression: str | None = None,
    unscale: bool = False,
    nodata: float | None = None,
    max_size: int = 1024,
    id_field: str | None = None,
    ctx: Context | None = None,
) -> Table: ...
