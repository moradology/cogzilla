"""Exercise Cogzilla's public Arrow C Stream import and export."""

import gc
import json
import struct

import numpy as np
import pytest

import cogzilla
from test_cogzilla import _make_minimal_geotiff_bytes, _make_wkb_polygon

pa = pytest.importorskip("pyarrow")

LEFT_WKB = _make_wkb_polygon([(1, 1), (7, 1), (7, 15), (1, 15), (1, 1)])
RIGHT_WKB = _make_wkb_polygon([(9, 1), (15, 1), (15, 15), (9, 15), (9, 1)])


@pytest.fixture(params=["zonal_stats", "Catalog.search"])
def export_table(request, tmp_path):
    raw = _make_minimal_geotiff_bytes()
    if request.param == "zonal_stats":
        zones = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "id": "zone",
                    "properties": {"name": "zone_a"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[2, 2], [14, 2], [14, 14], [2, 14], [2, 2]]],
                    },
                },
            ],
        }
        table = cogzilla.zonal_stats(
            cogzilla.open_cog(raw),
            zones,
            stats=["mean", "min", "max", "count"],
            exact=False,
            max_size=16,
        )
        expected = pa.table(
            {
                "count": [256],
                "id": ["zone"],
                "max": [42.0],
                "mean": [42.0],
                "min": [42.0],
                "name": ["zone_a"],
            }
        )
    else:
        tif = tmp_path / "sample.tif"
        tif.write_bytes(raw)
        catalog = tmp_path / "catalog.json"
        catalog.write_text(json.dumps([{"id": "scene", "href": str(tif), "bbox": [0, 0, 16, 16]}]))
        table = cogzilla.open_catalog(str(catalog)).search()
        expected = pa.table(
            {
                "assets_json": [json.dumps({"data": str(tif)}, separators=(",", ":"), ensure_ascii=False)],
                "collection": pa.array([None], type=pa.string()),
                "id": pa.array([None], type=pa.string()),
                "primary_href": [str(tif)],
            }
        )
    return table, expected


@pytest.fixture
def grid():
    return cogzilla.GeoBox.from_bbox([0.0, 0.0, 16.0, 16.0], crs="EPSG:4326", width=16, height=16)


def test_export_matches_expected_table(export_table):
    table, expected = export_table
    with pa.RecordBatchReader.from_stream(table) as reader:
        assert reader.read_all().equals(expected, check_metadata=True)


def test_export_lifetime(export_table):
    table, expected = export_table
    for _ in range(10_000):
        capsule = table.__arrow_c_stream__()
        del capsule
    gc.collect()

    reader = pa.RecordBatchReader.from_stream(table)
    batch = reader.read_next_batch()
    del reader
    gc.collect()
    assert pa.Table.from_batches([batch]).equals(expected, check_metadata=True)


def test_import_chunked_sliced_empty(grid):
    batch = pa.record_batch({"geometry": [b"", LEFT_WKB, None], "attr": [99, 4, None]})
    other = pa.record_batch({"geometry": [RIGHT_WKB], "attr": [8]})
    chunked = pa.Table.from_batches([batch, other]).slice(1)
    assert len(chunked.to_batches()) == 2
    assert chunked.column("geometry").chunk(0).offset == 1
    assert chunked.column("attr").chunk(0).offset == 1
    burned = cogzilla.burn_zones(grid, chunked, attribute="attr")
    assert (burned[8, 4], burned[8, 12], burned[0, 0]) == (4, 8, 0)
    assert np.all(cogzilla.burn_zones(grid, chunked.slice(0, 0), attribute="attr") == 0)


def test_import_polars_binary_and_string_views(grid):
    pl = pytest.importorskip("polars")
    values = {
        "geometry": [LEFT_WKB, RIGHT_WKB, None],
        "landcover": ["forest with a long name", "water", None],
    }
    frame = pl.DataFrame(values, schema={"geometry": pl.Binary, "landcover": pl.String})
    with pa.RecordBatchReader.from_stream(frame) as reader:
        assert reader.schema.field("geometry").type == pa.binary_view()
        assert reader.schema.field("landcover").type == pa.string_view()
    class_map = {"forest with a long name": 4, "water": 8}
    actual = cogzilla.burn_zones(grid, frame, attribute="landcover", class_map=class_map)
    expected = cogzilla.burn_zones(grid, pa.table(values), attribute="landcover", class_map=class_map)
    assert (expected[8, 4], expected[8, 12], expected[0, 0]) == (4, 8, 0)
    np.testing.assert_array_equal(actual, expected)


def test_import_geopandas_wkb(grid):
    gpd = pytest.importorskip("geopandas")
    from shapely import from_wkb

    wkb = [LEFT_WKB, RIGHT_WKB, None]
    values = {"class_id": [4, 8, 9]}
    frame = gpd.GeoDataFrame(values, geometry=from_wkb(wkb), crs="EPSG:4326")
    actual = cogzilla.burn_zones(
        grid, frame.to_arrow(geometry_encoding="WKB"), attribute="class_id"
    )
    expected = cogzilla.burn_zones(grid, pa.table({**values, "geometry": wkb}), attribute="class_id")
    assert (expected[8, 4], expected[8, 12], expected[0, 0]) == (4, 8, 0)
    np.testing.assert_array_equal(actual, expected)


def test_import_non_struct(grid):
    source = pa.chunked_array([pa.array([LEFT_WKB])])
    with pytest.raises(ValueError, match="struct"):
        cogzilla.burn_zones(grid, source)


@pytest.mark.parametrize("value_type", [pa.string(), pa.large_string()], ids=str)
@pytest.mark.parametrize("dictionary", [False, True], ids=["plain", "dictionary"])
def test_import_invalid_utf8(grid, value_type, dictionary):
    offset_format = "<2q" if pa.types.is_large_string(value_type) else "<2i"
    invalid = pa.Array.from_buffers(
        value_type, 1, [None, pa.py_buffer(struct.pack(offset_format, 0, 1)), pa.py_buffer(b"\xff")]
    )
    if dictionary:
        invalid = pa.DictionaryArray.from_arrays(pa.array([0], type=pa.int8()), invalid)
    source = pa.table({"geometry": [LEFT_WKB], "attr": invalid})
    with pytest.raises(ValueError, match="(?i)utf-8"):
        cogzilla.burn_zones(grid, source, attribute="attr")


@pytest.mark.parametrize("values", [pa.array([None], type=pa.null()), pa.array([1.0])])
def test_import_unsupported_dictionary_values(grid, values):
    keys = pa.array([0], type=pa.int8())
    source = pa.table(
        {"geometry": [LEFT_WKB], "attr": pa.DictionaryArray.from_arrays(keys, values)}
    )
    with pytest.raises(ValueError, match="unsupported value type"):
        cogzilla.burn_zones(grid, source, attribute="attr")


@pytest.mark.parametrize("exact", [True, False])
def test_zonal_stats_arrow_inputs_preserve_ids_order_and_values(exact):
    # Distinct left/right values catch reversed batches or geometries.
    data = bytearray(_make_minimal_geotiff_bytes())
    data[-256:] = (bytes([11]) * 8 + bytes([37]) * 8) * 16
    ds = cogzilla.open_cog(data, ctx=cogzilla.Context(cache_mb=8))
    zones = pa.table({
        "geometry": pa.chunked_array([[RIGHT_WKB], [LEFT_WKB]]),
        "parcel": pa.array(["east", "west"]).dictionary_encode(),
    })
    opts = dict(id_field="parcel", stats=["mean", "P50"], max_size=16, exact=exact)
    expected = [
        {"id": key, "parcel": key, "mean": pytest.approx(value), "percentile_50": value}
        for key, value in [("east", 37), ("west", 11)]
    ]
    assert cogzilla.zonal_stats(ds, zones, **opts).to_dicts() == expected
    assert ds.zonal_stats(zones.to_reader(), **opts).to_dicts() == expected
    assert [row["id"] for row in ds.zonal_stats(zones, stats=["count"]).to_dicts()] == [0, 1]
    assert len(ds.zonal_stats(zones.slice(0, 0))) == 0


def test_zonal_stats_arrow_crs_and_validation():
    ds = cogzilla.open_cog(_make_minimal_geotiff_bytes())
    # This polygon overlaps the raster only when interpreted in Web Mercator.
    poly = _make_wkb_polygon([
        (200000, 200000), (800000, 200000), (800000, 800000),
        (200000, 800000), (200000, 200000),
    ])
    geom = pa.field("shape", pa.binary(), metadata={
        "ARROW:extension:name": "geoarrow.wkb",
        "ARROW:extension:metadata": json.dumps({"crs": "EPSG:3857"}),
    })
    schema = pa.schema([pa.field("other", pa.binary()), geom, pa.field("key", pa.int32())])
    zones = pa.table([[b"ignore"], [poly], [123]], schema=schema)
    assert ds.zonal_stats(zones, stats=["mean"], id_field="key").to_dicts() == [
        {"id": 123, "key": 123, "mean": pytest.approx(42)}
    ]
    with pytest.raises(ValueError, match="missing"):
        ds.zonal_stats(zones, id_field="missing")
    with pytest.raises(ValueError, match="invalid WKB at row 1"):
        cogzilla.zonal_stats(ds, pa.table({"geometry": [LEFT_WKB, b"bad"]}))
    with pytest.raises(ValueError, match="WKB binary"):
        ds.zonal_stats(pa.table({"other": [1]}))
