use super::*;
#[cfg(feature = "zonal")]
use crate::plan::DatasetStatsOpts;
use crate::plan::{PointOpts, ReadOpts, RenderPlan, RenderStyle, TilerOutputFormat};
use crate::reader::DatasetReader;
use cogzilla_io::{ByteStore, MemoryByteStore};
use cogzilla_kernel::{ColormapName, OutputFormat};
use cogzilla_proj::CrsModel;
use cogzilla_tms::GeoBox;
use cogzilla_zarr::ZarrGrid;
use cogzilla_zarr::fixture::ZarrFixtureBuilder;
#[cfg(feature = "zonal")]
use cogzilla_zonal::{PolygonMask, StatCount, StatsOptions};
use serde_json::json;

pub(super) fn insert_fixture(mem: &MemoryByteStore, base: &str, builder: ZarrFixtureBuilder) {
    for (k, v) in builder.build_files() {
        mem.insert(format!("{base}/{k}"), v);
    }
}

pub(super) fn f32_le_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub(super) fn f64_le_bytes(vals: &[f64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Build a 2D Zarr v2 consolidated store in `MemoryByteStore`.
fn insert_v2_2d_store(mem: &MemoryByteStore, base: &str) {
    let grid: Vec<f32> = (0..16).map(|i| 10.0 + (i as f32) * 10.0).collect();
    let b = ZarrFixtureBuilder::v2()
        .consolidated(true)
        .lat_lon_f64(&[3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5])
        .array_meta(
            "temp",
            &[4, 4],
            &[4, 4],
            "<f4",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk("temp", &[0, 0], f32_le_bytes(&grid));
    insert_fixture(mem, base, b);
}

/// Build a 3D `(time, y=4, x=4)` Zarr v2 consolidated store of variable `temp`, `chunk_t` slices
/// per chunk, where every pixel of slice `t` is `slice_values[t]`.
pub(super) fn insert_v2_time_cube(
    mem: &MemoryByteStore,
    base: &str,
    times: &[f64],
    time_attrs: serde_json::Value,
    chunk_t: usize,
    slice_values: &[f32],
) {
    assert_eq!(times.len(), slice_values.len());
    let mut b = ZarrFixtureBuilder::v2()
        .consolidated(true)
        .coord_f64("time", times, time_attrs)
        .lat_lon_f64(&[3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5])
        .array_meta(
            "temp",
            &[times.len() as u64, 4, 4],
            &[chunk_t as u64, 4, 4],
            "<f4",
            &["time", "y", "x"],
            json!("NaN"),
            json!({}),
        );
    for (i, chunk) in slice_values.chunks(chunk_t).enumerate() {
        let vals: Vec<f32> = chunk.iter().flat_map(|&v| [v; 16]).collect();
        b = b.chunk("temp", &[i, 0, 0], f32_le_bytes(&vals));
    }
    insert_fixture(mem, base, b);
}

fn insert_v2_3d_temporal_store(mem: &MemoryByteStore, base: &str) {
    let units = json!({"units": "days since 2024-01-01"});
    let vals = [10.0, 20.0, 30.0, 40.0];
    insert_v2_time_cube(mem, base, &[0.0, 1.0, 2.0, 3.0], units, 2, &vals);
}

/// Build a 2D curvilinear `(y=4, x=4)` Zarr v2 store with 2D `lon` & `lat` coordinate arrays.
fn insert_v2_curvilinear_store(mem: &MemoryByteStore, base: &str) {
    let (mut lons, mut lats, mut vals) = (
        Vec::with_capacity(16),
        Vec::with_capacity(16),
        Vec::with_capacity(16),
    );
    for r in 0..4 {
        for c in 0..4 {
            lons.push(10.0 + (c as f64) * 1.0 + (r as f64) * 0.1);
            lats.push(23.0 - (r as f64) * 1.0 + (c as f64) * 0.05);
            vals.push(20.0 + (r * 4 + c) as f32);
        }
    }
    let b = ZarrFixtureBuilder::v2()
        .consolidated(true)
        .array_meta(
            "lon",
            &[4, 4],
            &[4, 4],
            "<f8",
            &["y", "x"],
            json!(null),
            json!({"standard_name": "longitude"}),
        )
        .chunk("lon", &[0, 0], f64_le_bytes(&lons))
        .array_meta(
            "lat",
            &[4, 4],
            &[4, 4],
            "<f8",
            &["y", "x"],
            json!(null),
            json!({"standard_name": "latitude"}),
        )
        .chunk("lat", &[0, 0], f64_le_bytes(&lats))
        .array_meta(
            "sst",
            &[4, 4],
            &[4, 4],
            "<f4",
            &["y", "x"],
            json!("NaN"),
            json!({"coordinates": "lat lon"}),
        )
        .chunk("sst", &[0, 0], f32_le_bytes(&vals));
    insert_fixture(mem, base, b);
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn zarr_reader_v2_read_render_point_stats_and_mvt_contours() {
    let mem = MemoryByteStore::new();
    insert_v2_2d_store(&mem, "mem://v2.zarr");
    let ctx = TilerContext::new(mem, 8 * 1024 * 1024);

    let reader = ctx
        .open_zarr(
            "mem://v2.zarr",
            Some("temp"),
            None,
            &ZarrOpenOpts::default_pinned(),
        )
        .await
        .expect("open v2 zarr");

    assert_eq!(reader.variables(), vec!["temp"]);
    let info = reader.info();
    assert_eq!((info.width, info.height, info.band_count), (4, 4, 1));

    let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::WGS84, 4, 4).expect("geobox");
    let buf = reader
        .read(&geobox, &ReadOpts::default())
        .await
        .expect("read");
    assert_eq!((buf.width(), buf.height(), buf.bands()), (4, 4, 1));
    let vals = buf.band_f32_slice(0).expect("f32 band");
    assert!((vals[0] - 10.0).abs() < 1e-3);
    assert!((vals[15] - 160.0).abs() < 1e-3);

    // Render PNG
    let png_plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 200.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let png = reader.render(&geobox, &png_plan).await.expect("render png");
    assert_eq!(png.content_type, "image/png");
    assert!(png.bytes.starts_with(b"\x89PNG"));

    // Render MVT contours (#813)
    let mvt_plan = RenderPlan::new(
        RenderStyle::Vector {
            band_1based: 1,
            math: None,
            mode: crate::plan::VectorExtractMode::Contours,
            spec: crate::plan::ContourExtractSpec {
                increment: 25.0,
                minz: Some(25.0),
                maxz: Some(150.0),
                max_levels: 32,
            },
            mvt_extent: 4096,
            mvt_buffer: 0,
            corner_lattice: false,
        },
        TilerOutputFormat::Mvt,
    );
    let mvt = reader.render(&geobox, &mvt_plan).await.expect("render mvt");
    assert_eq!(mvt.content_type, "application/vnd.mapbox-vector-tile");
    assert!(!mvt.bytes.is_empty());

    // Point query
    let pt = reader
        .point(0.5, 3.5, &PointOpts::default())
        .await
        .expect("point");
    assert_eq!(pt.values.len(), 1);
    assert!((pt.values[0].unwrap() - 10.0).abs() < 1e-3);

    // Typed DatasetStatistics
    let stats = reader
        .statistics(&DatasetStatsOpts::default())
        .await
        .expect("statistics");
    let b1 = stats.bands.get("b1").expect("b1 stats");
    assert!(matches!(b1.valid_pixels, StatCount::Int(16)));
    assert!((b1.mean.unwrap() - 85.0).abs() < 1e-3);
}

#[tokio::test]
async fn zarr_geo_cache_reuses_curvilinear_bvh_across_opens() {
    let mem = MemoryByteStore::new();
    insert_v2_curvilinear_store(&mem, "mem://curv.zarr");
    let ctx = TilerContext::new(mem, 8 * 1024 * 1024);

    let r1 = ctx
        .open_zarr(
            "mem://curv.zarr",
            Some("sst"),
            None,
            &ZarrOpenOpts::default_pinned(),
        )
        .await
        .expect("first open");
    assert!(matches!(r1.asset.geo.grid, ZarrGrid::Curvilinear2D(_)));
    assert!(r1.info().native_affine.is_none());
    let st1 = ctx.zarr_caches.stats();
    assert_eq!(st1.geo_cache_misses, 1);
    assert_eq!(st1.geo_cache_hits, 0);

    let r2 = ctx
        .open_zarr(
            "mem://curv.zarr",
            Some("sst"),
            None,
            &ZarrOpenOpts::default_pinned(),
        )
        .await
        .expect("second open");
    let st2 = ctx.zarr_caches.stats();
    assert_eq!(
        st2.geo_cache_misses, 1,
        "BVH must not be rebuilt on second open"
    );
    assert_eq!(
        st2.geo_cache_hits, 1,
        "ZarrGeoCache must serve cached Curvilinear2D BVH"
    );
    assert!(Arc::ptr_eq(&r1.asset.geo, &r2.asset.geo));

    // Clearing caches resets occupancy.
    clear_zarr_caches(&ctx);
    assert_eq!(ctx.zarr_caches.stats().hierarchy_cache_entries, 0);
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn zarr_reader_temporal_reducers_and_timeseries() {
    let mem = MemoryByteStore::new();
    insert_v2_3d_temporal_store(&mem, "mem://cube.zarr");
    let ctx = TilerContext::new(mem, 8 * 1024 * 1024);

    let reader = ctx
        .open_zarr(
            "mem://cube.zarr",
            Some("temp"),
            None,
            &ZarrOpenOpts::default_pinned(),
        )
        .await
        .expect("open 3d zarr");
    let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::WGS84, 4, 4).expect("geobox");

    // 1. Temporal reducer: mean (mean of 10, 20, 30, 40 = 25)
    let mean_opts = ZarrOpenOpts {
        temporal_op: Some("mean".into()),
        decode_times: true,
        require_pinned: true,
        ..ZarrOpenOpts::default()
    };
    let mean_reader = ctx
        .open_zarr("mem://cube.zarr", Some("temp"), None, &mean_opts)
        .await
        .expect("open temporal mean");
    let mean_buf = mean_reader
        .read(&geobox, &ReadOpts::default())
        .await
        .expect("read temporal mean");
    let mean_vals = mean_buf.band_f32_slice(0).expect("f32");
    assert!((mean_vals[0] - 25.0).abs() < 1e-3);

    // 3. Temporal reducer: theil_sen slope (+10.0 per day)
    let ts_opts = ZarrOpenOpts {
        temporal_op: Some("theil_sen".into()),
        trend_unit: Some("day".into()),
        decode_times: true,
        require_pinned: true,
        ..ZarrOpenOpts::default()
    };
    let ts_reader = ctx
        .open_zarr("mem://cube.zarr", Some("temp"), None, &ts_opts)
        .await
        .expect("open temporal theil_sen");
    let ts_buf = ts_reader
        .read(&geobox, &ReadOpts::default())
        .await
        .expect("read theil_sen");
    assert!((ts_buf.band_f32_slice(0).unwrap()[0] - 10.0).abs() < 1e-2);

    // 4. timeseries_at_points
    let pts = reader
        .timeseries_at_points(&[], true, &[(0.5, 3.5), (2.5, 1.5)], None, false)
        .await
        .expect("timeseries_at_points");
    assert_eq!(pts.times.len(), 4);
    assert_eq!(pts.series.len(), 2);
    assert_eq!(
        pts.series[0].values,
        vec![Some(10.0), Some(20.0), Some(30.0), Some(40.0)]
    );

    // 5. timeseries_over_zones
    let poly_json = json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
    });
    let (mask, _) = PolygonMask::from_geojson_in_crs(&poly_json, None).expect("mask");
    let zones = reader
        .timeseries_over_zones(
            &[],
            true,
            &[mask],
            false,
            None,
            false,
            &StatsOptions::default(),
        )
        .await
        .expect("timeseries_over_zones");
    assert_eq!(zones.times.len(), 4);
    assert_eq!(zones.zones.len(), 1);
    assert_eq!(zones.zones[0].len(), 4);
    assert!((zones.zones[0][0]["mean"].as_f64().unwrap() - 10.0).abs() < 1e-3);
    assert!((zones.zones[0][3]["mean"].as_f64().unwrap() - 40.0).abs() < 1e-3);
}

#[tokio::test]
async fn memory_byte_store_list_prefix_scans_sorted_relative_keys() {
    let mem = MemoryByteStore::new();
    mem.insert("mem://repo/refs/branch.main/0002.json", b"{}".as_slice());
    mem.insert("mem://repo/refs/branch.main/0001.json", b"{}".as_slice());
    mem.insert("mem://repo/refs/tag.v1/ref.json", b"{}".as_slice());
    let listed = mem
        .list_prefix("mem://repo/refs/branch.main/", 10)
        .await
        .expect("list_prefix");
    assert_eq!(listed, vec!["0001.json", "0002.json"]);
}

#[test]
fn zarr_alg_from_name_delegates_to_canonical_resolve_dem_spec() {
    let p = crate::algorithms::DemParams::default();
    for name in [
        "hillshade",
        "multidirectional_hillshade",
        "shaded_relief",
        "slope",
        "aspect",
        "curvature",
        "tri",
        "roughness",
        "tpi",
        "svf",
        "openness",
        "shadows",
        "terrarium",
        "terrainrgb",
        "contours",
        "ceil",
        "floor",
        "bitonal",
        "lee",
        "gamma_map",
        "refined_lee",
        "isobands",
        "polygonize",
    ] {
        assert!(
            ZarrAlg::from_name(name, &p, 0.5, 7, 1.0, false).is_ok(),
            "expected algorithm '{name}' to resolve"
        );
    }
}

fn insert_v2_utm_store(
    mem: &MemoryByteStore,
    base: &str,
    width: usize,
    height: usize,
    bbox: [f64; 4],
) {
    let dx = (bbox[2] - bbox[0]) / width as f64;
    let dy = (bbox[3] - bbox[1]) / height as f64;
    let xs: Vec<f64> = (0..width)
        .map(|c| bbox[0] + (c as f64 + 0.5) * dx)
        .collect();
    let ys: Vec<f64> = (0..height)
        .map(|r| bbox[3] - (r as f64 + 0.5) * dy)
        .collect();
    let vals = vec![42.0_f32; width * height];
    let b = ZarrFixtureBuilder::v2()
        .consolidated(true)
        .coord_f64(
            "x",
            &xs,
            json!({"standard_name": "projection_x_coordinate"}),
        )
        .coord_f64(
            "y",
            &ys,
            json!({"standard_name": "projection_y_coordinate"}),
        )
        .array_meta(
            "band",
            &[height as u64, width as u64],
            &[height as u64, width as u64],
            "<f4",
            &["y", "x"],
            json!("NaN"),
            json!({"proj:code": "EPSG:32610"}),
        )
        .chunk("band", &[0, 0], f32_le_bytes(&vals));
    insert_fixture(mem, base, b);
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn zarr_and_geotiff_line_length_is_physical_metres_and_resolution_invariant() {
    use crate::zonal_native::compute_native_exact_polygon_stats;
    use cogzilla_tiff::fixture::GeoTiffBuilder;

    let bbox = [500_000.0, 4_200_000.0, 500_600.0, 4_200_600.0];
    let utm = CrsModel::from_epsg(32610).expect("UTM 10N");
    let (lon0, lat0) = utm.to_lonlat_deg_raw(500_120.0, 4_200_300.0);
    let (lon1, lat1) = utm.to_lonlat_deg_raw(500_420.0, 4_200_300.0);
    let line_json = json!({
        "type": "LineString",
        "coordinates": [[lon0, lat0], [lon1, lat1]]
    });
    let (mask, _) = PolygonMask::from_geojson_in_crs(&line_json, None).expect("line mask");

    let mem = MemoryByteStore::new();
    insert_v2_utm_store(&mem, "mem://utm30.zarr", 20, 20, bbox);
    insert_v2_utm_store(&mem, "mem://utm60.zarr", 10, 10, bbox);

    let make_utm_cog = |w: u32, h: u32| -> Vec<u8> {
        GeoTiffBuilder::new(w, h)
            .bounds(bbox)
            .epsg(32610)
            .build_f32_const(&[42.0])
    };
    mem.insert("mem://utm30.tif", make_utm_cog(20, 20));
    mem.insert("mem://utm60.tif", make_utm_cog(10, 10));

    let ctx = TilerContext::new(mem, 8 * 1024 * 1024);
    let opts = StatsOptions::default();

    let zarr30 = ctx
        .open_zarr(
            "mem://utm30.zarr",
            Some("band"),
            None,
            &ZarrOpenOpts::default_pinned(),
        )
        .await
        .expect("open zarr 30m");
    let zarr60 = ctx
        .open_zarr(
            "mem://utm60.zarr",
            Some("band"),
            None,
            &ZarrOpenOpts::default_pinned(),
        )
        .await
        .expect("open zarr 60m");

    let z30_stats = zarr30
        .mask_statistics_json(&mask, true, false, None, &opts, false)
        .await
        .expect("zarr 30m stats");
    let z30_unweighted_stats = zarr30
        .mask_statistics_json(&mask, false, false, None, &opts, false)
        .await
        .expect("zarr 30m unweighted stats");
    let z60_stats = zarr60
        .mask_statistics_json(&mask, true, false, None, &opts, false)
        .await
        .expect("zarr 60m stats");

    let cog30 = ctx.open_cog("mem://utm30.tif").await.expect("open cog 30m");
    let cog60 = ctx.open_cog("mem://utm60.tif").await.expect("open cog 60m");
    let c30_stats =
        compute_native_exact_polygon_stats(&ctx, &cog30, &utm, &mask, 0, false, None, &opts)
            .await
            .expect("cog 30m stats")
            .expect("native cog 30m");
    let c60_stats =
        compute_native_exact_polygon_stats(&ctx, &cog60, &utm, &mask, 0, false, None, &opts)
            .await
            .expect("cog 60m stats")
            .expect("native cog 60m");

    let z30_len = z30_stats["b1"]["length"].as_f64().expect("zarr 30m length");
    let z30_unw_len = z30_unweighted_stats["b1"]["length"]
        .as_f64()
        .expect("zarr 30m unweighted length");
    let z60_len = z60_stats["b1"]["length"].as_f64().expect("zarr 60m length");
    let c30_len = c30_stats["b1"]["length"].as_f64().expect("cog 30m length");
    let c60_len = c60_stats["b1"]["length"].as_f64().expect("cog 60m length");

    for (label, len) in [
        ("zarr 30m", z30_len),
        ("zarr 30m unweighted", z30_unw_len),
        ("zarr 60m", z60_len),
        ("cog 30m", c30_len),
        ("cog 60m", c60_len),
    ] {
        assert!(
            (len - 300.0).abs() < 1.0,
            "{label} length expected ~300 m (physical metres, not pixels), got {len}"
        );
    }
    assert!(
        (z30_len - c30_len).abs() < 1e-6,
        "Zarr 30m ({z30_len}) must match GeoTIFF 30m ({c30_len})"
    );
    assert!(
        (z60_len - c60_len).abs() < 1e-6,
        "Zarr 60m ({z60_len}) must match GeoTIFF 60m ({c60_len})"
    );
    assert!(
        (z30_len - z60_len).abs() < 1e-2,
        "line length must stay invariant across 30m ({z30_len}) vs 60m ({z60_len}) grids"
    );
    assert!(
        (z30_len - z30_unw_len).abs() < 1e-9,
        "unweighted line length ({z30_unw_len}) must still report physical metres ({z30_len})"
    );
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn zarr_single_slice_and_streaming_timeseries_share_polygon_denominator() {
    let mem = MemoryByteStore::new();
    let base = "mem://poly_denom.zarr";
    // Pixel (col=0, row=0) covers x in [0, 1], y in [1, 2] -> valid (10.0)
    // Pixel (col=1, row=0) covers x in [1, 2], y in [1, 2] -> masked (NaN)
    let b = ZarrFixtureBuilder::v2()
        .consolidated(true)
        .array_meta(
            "time",
            &[1],
            &[1],
            "<i8",
            &["time"],
            json!(null),
            json!({"standard_name": "time", "units": "days since 2024-01-01"}),
        )
        .chunk("time", &[0], 0_i64.to_le_bytes().to_vec())
        .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
        .array_meta(
            "val",
            &[1, 2, 2],
            &[1, 2, 2],
            "<f4",
            &["time", "y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk(
            "val",
            &[0, 0, 0],
            f32_le_bytes(&[10.0, f32::NAN, 20.0, 30.0]),
        );
    insert_fixture(&mem, base, b);

    let ctx = TilerContext::new(mem, 8 * 1024 * 1024);
    let reader = ctx
        .open_zarr(base, Some("val"), None, &ZarrOpenOpts::default_pinned())
        .await
        .expect("open zarr");

    // Covers 1 whole valid pixel (1.0 px) + 1/4 of a masked pixel (0.25 px) = 1.25 px total.
    let poly_json = json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 1.0], [1.25, 1.0], [1.25, 2.0], [0.0, 2.0], [0.0, 1.0]]]
    });
    let (mask, _) = PolygonMask::from_geojson_in_crs(&poly_json, None).expect("poly mask");
    let opts = StatsOptions::default();

    let single = reader
        .mask_statistics_json(&mask, false, false, None, &opts, false)
        .await
        .expect("single-slice stats");
    let ts = reader
        .timeseries_over_zones(&[], true, &[mask], false, None, false, &opts)
        .await
        .expect("1-timestep streaming timeseries");

    assert_eq!(ts.times.len(), 1);
    assert_eq!(ts.zones.len(), 1);
    assert_eq!(ts.zones[0].len(), 1);

    let single_vp = single["b1"]["valid_percent"].as_f64().unwrap();
    let single_mp = single["b1"]["masked_pixels"].as_f64().unwrap();
    let ts_vp = ts.zones[0][0]["valid_percent"].as_f64().unwrap();
    let ts_mp = ts.zones[0][0]["masked_pixels"].as_f64().unwrap();

    assert!(
        (single_vp - 80.0).abs() < 1e-9,
        "single-slice valid_percent expected 80.0, got {single_vp}"
    );
    assert!(
        (single_mp - 0.25).abs() < 1e-9,
        "single-slice masked_pixels expected 0.25, got {single_mp}"
    );
    assert!(
        (ts_vp - 80.0).abs() < 1e-9,
        "streaming timeseries valid_percent expected 80.0, got {ts_vp}"
    );
    assert!(
        (ts_mp - 0.25).abs() < 1e-9,
        "streaming timeseries masked_pixels expected 0.25, got {ts_mp}"
    );
    assert_eq!(single_vp, ts_vp);
    assert_eq!(single_mp, ts_mp);
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn sharded_zarr_timeseries_uses_inner_chunk_coordinates() {
    // 2x4x4 sharded Zarr v3 array: outer shard [1, 4, 4], inner chunk [1, 2, 2].
    // Distinct values and NaN nodata across inner-chunk boundaries (col=2, row=0) and (col=3, row=3).
    let mem = MemoryByteStore::new();
    let base = "mem://sharded_ts.zarr";
    let bytes_codec = json!({ "name": "bytes", "configuration": { "endian": "little" } });

    // Coordinate arrays: time=[0, 1], x=[0.5, 1.5, 2.5, 3.5], y=[3.5, 2.5, 1.5, 0.5]
    let make_1d_v3 = |len: usize, dtype: &str, dim: &str, attrs: serde_json::Value| {
        json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [len],
            "data_type": dtype,
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [len] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "dimension_names": [dim],
            "fill_value": 0,
            "codecs": [bytes_codec],
            "attributes": attrs,
        })
    };
    let time_meta = make_1d_v3(
        2,
        "int64",
        "time",
        json!({ "standard_name": "time", "units": "days since 2024-01-01" }),
    );
    let x_meta = make_1d_v3(4, "float64", "x", json!({ "standard_name": "longitude" }));
    let y_meta = make_1d_v3(4, "float64", "y", json!({ "standard_name": "latitude" }));
    let val_meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 4, 4],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1, 4, 4] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "dimension_names": ["time", "y", "x"],
        "fill_value": "NaN",
        "codecs": [{
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [1, 2, 2],
                "codecs": [bytes_codec],
                "index_codecs": [bytes_codec],
                "index_location": "end"
            }
        }],
        "attributes": {}
    });
    let root_json = json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {},
        "consolidated_metadata": {
            "kind": "inline",
            "must_understand": false,
            "metadata": {
                "time": time_meta,
                "x": x_meta,
                "y": y_meta,
                "val": val_meta,
            }
        }
    });
    mem.insert(
        format!("{base}/zarr.json"),
        root_json.to_string().into_bytes(),
    );
    mem.insert(
        format!("{base}/time/zarr.json"),
        time_meta.to_string().into_bytes(),
    );
    let mut t_bytes = Vec::new();
    t_bytes.extend_from_slice(&0_i64.to_le_bytes());
    t_bytes.extend_from_slice(&1_i64.to_le_bytes());
    mem.insert(format!("{base}/time/c/0"), t_bytes);

    mem.insert(
        format!("{base}/x/zarr.json"),
        x_meta.to_string().into_bytes(),
    );
    mem.insert(format!("{base}/x/c/0"), f64_le_bytes(&[0.5, 1.5, 2.5, 3.5]));

    mem.insert(
        format!("{base}/y/zarr.json"),
        y_meta.to_string().into_bytes(),
    );
    mem.insert(format!("{base}/y/c/0"), f64_le_bytes(&[3.5, 2.5, 1.5, 0.5]));

    mem.insert(
        format!("{base}/val/zarr.json"),
        val_meta.to_string().into_bytes(),
    );

    // Build 2 temporal shards (t=0 and t=1), each containing 2x2 inner chunks of shape [1, 2, 2].
    // Grid layout (row 0..4, col 0..4):
    //   t=0:
    //     row 0: [  1,   2, 100, 101]
    //     row 1: [  3,   4, 102, 103]
    //     row 2: [200, 201, 300, 301]
    //     row 3: [202, 203, 302, NaN]  <- (col=3, row=3) is NaN at t=0
    //   t=1:
    //     row 0: [ 11,  12, NaN, 111]  <- (col=2, row=0) is NaN at t=1
    //     row 1: [ 13,  14, 112, 113]
    //     row 2: [210, 211, 310, 311]
    //     row 3: [212, 213, 312, 333]  <- (col=3, row=3) is 333 at t=1
    let grids: [[[f32; 4]; 4]; 2] = [
        [
            [1.0, 2.0, 100.0, 101.0],
            [3.0, 4.0, 102.0, 103.0],
            [200.0, 201.0, 300.0, 301.0],
            [202.0, 203.0, 302.0, f32::NAN],
        ],
        [
            [11.0, 12.0, f32::NAN, 111.0],
            [13.0, 14.0, 112.0, 113.0],
            [210.0, 211.0, 310.0, 311.0],
            [212.0, 213.0, 312.0, 333.0],
        ],
    ];
    for (t, grid) in grids.iter().enumerate() {
        let mut shard = Vec::new();
        let mut index = Vec::new();
        // Inner chunk grid inside shard [1, 4, 4] with inner [1, 2, 2] is [1, 2, 2] -> 4 chunks in C-order.
        for ity in 0..2 {
            for itx in 0..2 {
                let r0 = ity * 2;
                let c0 = itx * 2;
                let raw = f32_le_bytes(&[
                    grid[r0][c0],
                    grid[r0][c0 + 1],
                    grid[r0 + 1][c0],
                    grid[r0 + 1][c0 + 1],
                ]);
                let offset = shard.len() as u64;
                let len = raw.len() as u64;
                index.extend_from_slice(&offset.to_le_bytes());
                index.extend_from_slice(&len.to_le_bytes());
                shard.extend_from_slice(&raw);
            }
        }
        shard.extend_from_slice(&index);
        mem.insert(format!("{base}/val/c/{t}/0/0"), shard);
    }

    let ctx = TilerContext::new(mem, 8 * 1024 * 1024);
    let reader = ctx
        .open_zarr(base, Some("val"), None, &ZarrOpenOpts::default_pinned())
        .await
        .expect("open sharded zarr");

    // 1. Point timeseries at (col=2, row=0) -> (lon=2.5, lat=3.5) and (col=3, row=3) -> (lon=3.5, lat=0.5)
    let pts = reader
        .timeseries_at_points(&[], true, &[(2.5, 3.5), (3.5, 0.5)], None, false)
        .await
        .expect("sharded point timeseries");
    assert_eq!(pts.times.len(), 2);
    assert_eq!(pts.series[0].values, vec![Some(100.0), None]);
    assert_eq!(pts.series[1].values, vec![None, Some(333.0)]);

    // 2. Zone timeseries: single-cell polygons at (col=2, row=0) and (col=3, row=3),
    //    plus a zone spanning the inner-chunk boundary (col=1..3, row=0..1).
    let (z_20, _) = PolygonMask::from_geojson_in_crs(
        &json!({"type": "Polygon", "coordinates": [[[2.0, 3.0], [3.0, 3.0], [3.0, 4.0], [2.0, 4.0], [2.0, 3.0]]]}),
        None,
    )
    .unwrap();
    let (z_33, _) = PolygonMask::from_geojson_in_crs(
        &json!({"type": "Polygon", "coordinates": [[[3.0, 0.0], [4.0, 0.0], [4.0, 1.0], [3.0, 1.0], [3.0, 0.0]]]}),
        None,
    )
    .unwrap();
    let (z_span, _) = PolygonMask::from_geojson_in_crs(
        &json!({"type": "Polygon", "coordinates": [[[1.0, 3.0], [3.0, 3.0], [3.0, 4.0], [1.0, 4.0], [1.0, 3.0]]]}),
        None,
    )
    .unwrap();
    let opts = StatsOptions::default();
    let zones = reader
        .timeseries_over_zones(&[], true, &[z_20, z_33, z_span], false, None, false, &opts)
        .await
        .expect("sharded zone timeseries");

    // Zone (2,0): t=0 -> 100.0, t=1 -> masked (null)
    assert_eq!(zones.zones[0][0]["mean"].as_f64(), Some(100.0));
    assert!(zones.zones[0][1]["mean"].is_null());
    // Zone (3,3): t=0 -> masked (null), t=1 -> 333.0
    assert!(zones.zones[1][0]["mean"].is_null());
    assert_eq!(zones.zones[1][1]["mean"].as_f64(), Some(333.0));
    // Spanning zone (cols 1 & 2, row 0): t=0 -> mean(2, 100) = 51.0, t=1 -> mean(12, NaN) = 12.0
    assert!((zones.zones[2][0]["mean"].as_f64().unwrap() - 51.0).abs() < 1e-9);
    assert!((zones.zones[2][1]["mean"].as_f64().unwrap() - 12.0).abs() < 1e-9);
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn zarr_streaming_timeseries_line_valid_masked_and_off_raster() {
    let mem = MemoryByteStore::new();
    let base = "mem://line_ts.zarr";
    let t_bytes: Vec<u8> = [0_i64, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
    // t=0: all valid (10, 20, 30, 40); t=1: all NaN (masked)
    let b = ZarrFixtureBuilder::v2()
        .consolidated(true)
        .array_meta(
            "time",
            &[2],
            &[2],
            "<i8",
            &["time"],
            json!(null),
            json!({"standard_name": "time", "units": "days since 2024-01-01"}),
        )
        .chunk("time", &[0], t_bytes)
        .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
        .array_meta(
            "val",
            &[2, 2, 2],
            &[2, 2, 2],
            "<f4",
            &["time", "y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk(
            "val",
            &[0, 0, 0],
            f32_le_bytes(&[
                10.0,
                20.0,
                30.0,
                40.0,
                f32::NAN,
                f32::NAN,
                f32::NAN,
                f32::NAN,
            ]),
        );
    insert_fixture(&mem, base, b);

    let ctx = TilerContext::new(mem, 8 * 1024 * 1024);
    let reader = ctx
        .open_zarr(base, Some("val"), None, &ZarrOpenOpts::default_pinned())
        .await
        .expect("open zarr");

    let (in_line, _) = PolygonMask::from_geojson_in_crs(
        &json!({"type": "LineString", "coordinates": [[0.0, 1.5], [2.0, 1.5]]}),
        None,
    )
    .unwrap();
    let (off_line, _) = PolygonMask::from_geojson_in_crs(
        &json!({"type": "LineString", "coordinates": [[10.0, 10.0], [12.0, 10.0]]}),
        None,
    )
    .unwrap();
    let opts = StatsOptions::default();

    let single = reader
        .mask_statistics_json(&in_line, false, false, None, &opts, false)
        .await
        .expect("single-slice line stats");
    let single_len = single["b1"]["length"]
        .as_f64()
        .expect("single-slice length");

    for area_weighted in [false, true] {
        let ts = reader
            .timeseries_over_zones(
                &[],
                true,
                &[in_line.clone(), off_line.clone()],
                area_weighted,
                None,
                false,
                &opts,
            )
            .await
            .expect("streaming line timeseries");

        // In-bounds line at t=0 (all valid): must report physical length regardless of area_weighted
        let valid_st = &ts.zones[0][0];
        assert!(valid_st["area"].is_null(), "valid line must have area=null");
        let ts_len = valid_st["length"]
            .as_f64()
            .expect("valid line in streaming timeseries must report length");
        assert!(
            (ts_len - single_len).abs() < 1e-6,
            "area_weighted={area_weighted}: streaming length ({ts_len}) != single-slice ({single_len})"
        );

        // In-bounds line at t=1 (all masked): area=null, length=0.0
        let masked_st = &ts.zones[0][1];
        assert!(
            masked_st["area"].is_null(),
            "masked line must have area=null"
        );
        assert_eq!(masked_st["length"].as_f64(), Some(0.0));

        // Off-raster line: must preserve Line geom_kind (area=null, length=0.0), NOT Polygon (area=0.0)
        for t_idx in 0..2 {
            let off_st = &ts.zones[1][t_idx];
            assert!(
                off_st["area"].is_null(),
                "off-raster line must have area=null, got {:?}",
                off_st["area"]
            );
            assert_eq!(
                off_st["length"].as_f64(),
                Some(0.0),
                "off-raster line must report length=0.0"
            );
        }
    }
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn zarr_cf_valid_range_masks_tiles_point_stats_packed_and_timeseries_1857() {
    let mem = MemoryByteStore::new();
    let base = "mem://valid_range_1857.zarr";

    // 1. Issue #1857 minimal reproducer: 16x16 float32 with valid_range=[10.0, 50.0]
    //    cols 0..4 = -9999.0, cols 4..12 = 30.0, cols 12..16 = 9999.0.
    //    Plus a packed int16 array (`packed`) with valid_range=[100, 500], scale_factor=0.1, add_offset=20.0.
    //    Plus a 3D float32 array (`ts`) (time=3, y=4, x=4) with valid_range=[10.0, 50.0].
    // lat: 39.6875 down to 30.3125 (16 cells spanning 30..40)
    // lon: -119.6875 up to -110.3125 (16 cells spanning -120..-110)
    let lats: Vec<f64> = (0..16)
        .map(|i| 40.0 - (i as f64 + 0.5) * (10.0 / 16.0))
        .collect();
    let lons: Vec<f64> = (0..16)
        .map(|i| -120.0 + (i as f64 + 0.5) * (10.0 / 16.0))
        .collect();
    let time_b: Vec<u8> = (0i64..3).flat_map(i64::to_le_bytes).collect();
    let b = ZarrFixtureBuilder::v3()
        .consolidated(true)
        .array_meta(
            "vr",
            &[16, 16],
            &[16, 16],
            "float32",
            &["lat", "lon"],
            json!("NaN"),
            json!({"valid_range": [10.0, 50.0]}),
        )
        .array_meta(
            "packed",
            &[16, 16],
            &[16, 16],
            "int16",
            &["lat", "lon"],
            json!(-32768),
            json!({"valid_range": [100, 500], "scale_factor": 0.1, "add_offset": 20.0}),
        )
        .array_meta(
            "ts",
            &[3, 16, 16],
            &[3, 16, 16],
            "float32",
            &["time", "lat", "lon"],
            json!("NaN"),
            json!({"valid_range": [10.0, 50.0]}),
        )
        .coord_f64("lat", &lats, json!({"standard_name": "latitude"}))
        .coord_f64("lon", &lons, json!({"standard_name": "longitude"}))
        .array_meta(
            "time",
            &[3],
            &[3],
            "int64",
            &["time"],
            json!(0),
            json!({"units": "days since 2026-01-01"}),
        )
        .chunk("time", &[0], time_b);
    insert_fixture(&mem, base, b);

    let mut vr_b = Vec::with_capacity(16 * 16 * 4);
    let mut packed_b = Vec::with_capacity(16 * 16 * 2);
    for _r in 0..16 {
        for c in 0..16 {
            let (vf, vp) = if c < 4 {
                (-9999.0_f32, 50_i16)
            } else if c < 12 {
                (30.0_f32, 300_i16)
            } else {
                (9999.0_f32, 600_i16)
            };
            vr_b.extend_from_slice(&vf.to_le_bytes());
            packed_b.extend_from_slice(&vp.to_le_bytes());
        }
    }
    mem.insert(format!("{base}/vr/c/0/0"), vr_b);
    mem.insert(format!("{base}/packed/c/0/0"), packed_b);

    // 3D temporal array: t=0 -> -9999.0 (masked), t=1 -> 30.0 (valid), t=2 -> 9999.0 (masked)
    let mut ts_b = Vec::with_capacity(3 * 16 * 16 * 4);
    for t_val in [-9999.0_f32, 30.0_f32, 9999.0_f32] {
        for _ in 0..(16 * 16) {
            ts_b.extend_from_slice(&t_val.to_le_bytes());
        }
    }
    mem.insert(format!("{base}/ts/c/0/0/0"), ts_b);

    let ctx = TilerContext::new(mem, 8 * 1024 * 1024);

    // A. `vr` point, bbox/read, and statistics
    let vr_reader = ctx
        .open_zarr(base, Some("vr"), None, &ZarrOpenOpts::default_pinned())
        .await
        .unwrap();
    let lon_col1 = -120.0 + 1.5 * (10.0 / 16.0);
    let lon_col8 = -120.0 + 8.5 * (10.0 / 16.0);
    let lon_col14 = -120.0 + 14.5 * (10.0 / 16.0);
    let lat_row8 = 40.0 - 8.5 * (10.0 / 16.0);

    assert_eq!(
        vr_reader
            .point(lon_col1, lat_row8, &PointOpts::default())
            .await
            .unwrap()
            .values,
        vec![None],
        "col 1 (-9999.0 < valid_min 10.0) must be masked to None"
    );
    assert_eq!(
        vr_reader
            .point(lon_col8, lat_row8, &PointOpts::default())
            .await
            .unwrap()
            .values,
        vec![Some(30.0)],
        "col 8 (30.0 inside [10, 50]) must remain 30.0"
    );
    assert_eq!(
        vr_reader
            .point(lon_col14, lat_row8, &PointOpts::default())
            .await
            .unwrap()
            .values,
        vec![None],
        "col 14 (9999.0 > valid_max 50.0) must be masked to None"
    );

    let geobox = GeoBox::from_bbox([-120.0, 30.0, -110.0, 40.0], CrsModel::WGS84, 16, 16).unwrap();
    let buf = vr_reader.read(&geobox, &ReadOpts::default()).await.unwrap();
    let vals = buf.band_f32_slice(0).unwrap();
    let valid_vals: Vec<f32> = vals.iter().copied().filter(|v| !v.is_nan()).collect();
    assert_eq!(
        valid_vals.len(),
        128,
        "exactly half (128/256) pixels must be valid"
    );
    assert!(valid_vals.iter().all(|&v| (v - 30.0).abs() < 1e-4));

    let stats = vr_reader
        .statistics(&DatasetStatsOpts::default())
        .await
        .unwrap();
    let b1 = stats.bands.get("b1").unwrap();
    let scalar_f64 =
        |s: Option<cogzilla_zonal::StatScalar>| s.map(cogzilla_zonal::StatScalar::as_f64);
    assert_eq!(scalar_f64(b1.min), Some(30.0));
    assert_eq!(scalar_f64(b1.max), Some(30.0));
    assert_eq!(b1.mean, Some(30.0));
    assert!((b1.valid_percent - 50.0).abs() < 1e-3);

    // B. `packed` int16 evaluated in packed storage units [100, 500] BEFORE scale/offset
    let packed_reader = ctx
        .open_zarr(base, Some("packed"), None, &ZarrOpenOpts::default_pinned())
        .await
        .unwrap();
    let unscale_pt = PointOpts {
        unscale: true,
        ..PointOpts::default()
    };
    assert_eq!(
        packed_reader
            .point(lon_col1, lat_row8, &unscale_pt)
            .await
            .unwrap()
            .values,
        vec![None],
        "packed 50 < valid_min 100 must be masked before unscaling"
    );
    let mid_v = packed_reader
        .point(lon_col8, lat_row8, &unscale_pt)
        .await
        .unwrap()
        .values[0]
        .unwrap();
    assert!(
        (mid_v - 50.0).abs() < 1e-4,
        "packed 300 * 0.1 + 20.0 = 50.0, got {mid_v}"
    );
    assert_eq!(
        packed_reader
            .point(lon_col14, lat_row8, &unscale_pt)
            .await
            .unwrap()
            .values,
        vec![None],
        "packed 600 > valid_max 500 must be masked before unscaling"
    );

    // C. 3D temporal `ts`: temporal mean across [-9999, 30, 9999] must equal 30.0 (not 10.0)
    let temp_opts = ZarrOpenOpts {
        temporal_op: Some("mean".into()),
        ..ZarrOpenOpts::default()
    };
    let ts_reader = ctx
        .open_zarr(base, Some("ts"), None, &temp_opts)
        .await
        .unwrap();
    let ts_pt = ts_reader
        .point(lon_col8, lat_row8, &PointOpts::default())
        .await
        .unwrap();
    assert_eq!(ts_pt.values, vec![Some(30.0)]);
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn zarr_v3_unwritten_storage_fill_matches_written_fill_1878() {
    let u16_bytes =
        |vals: &[u16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

    let left = u16_bytes(&[1, 3, 2, 4]);
    let fill_right = u16_bytes(&[7, 7, 7, 7]);
    let x_bytes: Vec<u8> = [-1.5f64, -0.5, 0.5, 1.5]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let y_bytes: Vec<u8> = [0.5f64, -0.5]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let t_bytes: Vec<u8> = [0i64, 1].iter().flat_map(|v| v.to_le_bytes()).collect();

    let make_store = |base: &str, sharded: bool, write_fill: bool, attrs: serde_json::Value| {
        let mem = MemoryByteStore::new();
        let (chunk_shape_2d, codecs_2d) = if sharded {
            (
                serde_json::json!([2, 4]),
                serde_json::json!([{
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": [2, 2],
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "index_location": "end"
                    }
                }]),
            )
        } else {
            (
                serde_json::json!([2, 2]),
                serde_json::json!([{"name": "bytes", "configuration": {"endian": "little"}}]),
            )
        };
        let elev_meta = serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [2, 4], "data_type": "uint16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunk_shape_2d}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 7, "codecs": codecs_2d, "dimension_names": ["y", "x"], "attributes": attrs
        });
        let b = ZarrFixtureBuilder::v3()
            .consolidated(true)
            .meta_file("elev/zarr.json", elev_meta)
            .array_meta(
                "elev_t",
                &[2, 2, 4],
                &[1, 2, 2],
                "uint16",
                &["time", "y", "x"],
                json!(7),
                attrs,
            )
            .array_meta(
                "x",
                &[4],
                &[4],
                "float64",
                &["x"],
                json!("NaN"),
                json!({"standard_name": "longitude"}),
            )
            .array_meta(
                "y",
                &[2],
                &[2],
                "float64",
                &["y"],
                json!("NaN"),
                json!({"standard_name": "latitude"}),
            )
            .array_meta(
                "time",
                &[2],
                &[2],
                "int64",
                &["time"],
                json!(0),
                json!({"units": "days since 2026-01-01"}),
            )
            .chunk("x", &[0], x_bytes.clone())
            .chunk("y", &[0], y_bytes.clone())
            .chunk("time", &[0], t_bytes.clone());
        insert_fixture(&mem, base, b);

        if sharded {
            let shard = if write_fill {
                cogzilla_zarr::fixture::shard_bytes(&[Some(&left), Some(&fill_right)])
            } else {
                cogzilla_zarr::fixture::shard_bytes(&[Some(&left), None])
            };
            mem.insert(format!("{base}/elev/c/0/0"), shard);
        } else {
            mem.insert(format!("{base}/elev/c/0/0"), left.clone());
            if write_fill {
                mem.insert(format!("{base}/elev/c/0/1"), fill_right.clone());
            }
        }

        // 3D temporal variable: t=0 left chunk written; t=0 right & all t=1 fill-only
        // (unwritten in sparse store, physically written in explicit store).
        mem.insert(format!("{base}/elev_t/c/0/0/0"), left.clone());
        if write_fill {
            mem.insert(format!("{base}/elev_t/c/0/0/1"), fill_right.clone());
            mem.insert(format!("{base}/elev_t/c/1/0/0"), fill_right.clone());
            mem.insert(format!("{base}/elev_t/c/1/0/1"), fill_right.clone());
        }
        mem
    };

    let geobox = GeoBox::from_bbox([-2.0, -1.0, 2.0, 1.0], CrsModel::WGS84, 4, 2).unwrap();
    let temp_opts = ZarrOpenOpts {
        temporal_op: Some("mean".into()),
        ..ZarrOpenOpts::default_pinned()
    };

    for (sharded, label) in [(false, "unsharded"), (true, "sharded")] {
        // A. Empty CF attributes: sparse and explicit stores must agree on point, pixels,
        //    masks, statistics, and temporal reductions.
        let base_s = format!("mem://sparse_{label}_1878.zarr");
        let base_e = format!("mem://explicit_{label}_1878.zarr");
        let ctx_s = TilerContext::new(
            make_store(&base_s, sharded, false, serde_json::json!({})),
            8 * 1024 * 1024,
        );
        let ctx_e = TilerContext::new(
            make_store(&base_e, sharded, true, serde_json::json!({})),
            8 * 1024 * 1024,
        );

        let r_s = ctx_s
            .open_zarr(&base_s, Some("elev"), None, &ZarrOpenOpts::default_pinned())
            .await
            .unwrap();
        let r_e = ctx_e
            .open_zarr(&base_e, Some("elev"), None, &ZarrOpenOpts::default_pinned())
            .await
            .unwrap();

        // Point at (0.5, 0.5) in the right (unwritten in sparse) chunk -> [7.0] for both.
        assert_eq!(
            r_s.point(0.5, 0.5, &PointOpts::default())
                .await
                .unwrap()
                .values,
            vec![Some(7.0)],
            "{label} sparse point"
        );
        assert_eq!(
            r_e.point(0.5, 0.5, &PointOpts::default())
                .await
                .unwrap()
                .values,
            vec![Some(7.0)],
            "{label} explicit point"
        );

        // Numeric pixels and validity masks match identically.
        let buf_s = r_s.read(&geobox, &ReadOpts::default()).await.unwrap();
        let buf_e = r_e.read(&geobox, &ReadOpts::default()).await.unwrap();
        assert_eq!(
            buf_s.mask.to_alpha_vec(8),
            buf_e.mask.to_alpha_vec(8),
            "{label} mask parity"
        );
        assert!(buf_s.mask.is_all_valid(), "{label} all 8 pixels valid");
        assert_eq!(
            buf_s.band_f32_slice(0).unwrap(),
            buf_e.band_f32_slice(0).unwrap(),
            "{label} numeric pixel parity"
        );

        // Statistics: 8 valid pixels (100%), mean = (1+3+7+7+2+4+7+7)/8 = 4.75.
        let st_s = r_s.statistics(&DatasetStatsOpts::default()).await.unwrap();
        let st_e = r_e.statistics(&DatasetStatsOpts::default()).await.unwrap();
        let b1_s = st_s.bands.get("b1").unwrap();
        let b1_e = st_e.bands.get("b1").unwrap();
        assert_eq!(b1_s.valid_percent, 100.0, "{label} sparse valid_percent");
        assert_eq!(b1_e.valid_percent, 100.0, "{label} explicit valid_percent");
        assert_eq!(b1_s.mean, Some(4.75), "{label} sparse mean");
        assert_eq!(b1_e.mean, Some(4.75), "{label} explicit mean");

        // Temporal reduction: sparse vs explicit agree on pixels, mask, and point.
        let rt_s = ctx_s
            .open_zarr(&base_s, Some("elev_t"), None, &temp_opts)
            .await
            .unwrap();
        let rt_e = ctx_e
            .open_zarr(&base_e, Some("elev_t"), None, &temp_opts)
            .await
            .unwrap();
        assert_eq!(
            rt_s.point(-1.5, 0.5, &PointOpts::default())
                .await
                .unwrap()
                .values,
            vec![Some(4.0)],
            "{label} sparse temporal mean at (-1.5, 0.5)"
        );
        assert_eq!(
            rt_e.point(-1.5, 0.5, &PointOpts::default())
                .await
                .unwrap()
                .values,
            vec![Some(4.0)],
            "{label} explicit temporal mean at (-1.5, 0.5)"
        );
        assert_eq!(
            rt_s.point(0.5, 0.5, &PointOpts::default())
                .await
                .unwrap()
                .values,
            vec![Some(7.0)],
            "{label} sparse temporal mean at (0.5, 0.5)"
        );
        assert_eq!(
            rt_e.point(0.5, 0.5, &PointOpts::default())
                .await
                .unwrap()
                .values,
            vec![Some(7.0)],
            "{label} explicit temporal mean at (0.5, 0.5)"
        );
        let tbuf_s = rt_s.read(&geobox, &ReadOpts::default()).await.unwrap();
        let tbuf_e = rt_e.read(&geobox, &ReadOpts::default()).await.unwrap();
        assert_eq!(
            tbuf_s.mask.to_alpha_vec(8),
            tbuf_e.mask.to_alpha_vec(8),
            "{label} temporal mask parity"
        );
        assert_eq!(
            tbuf_s.band_f32_slice(0).unwrap(),
            tbuf_e.band_f32_slice(0).unwrap(),
            "{label} temporal pixel parity"
        );

        // B. Control: explicit CF `_FillValue: 7` masks the fill chunk in BOTH stores.
        let base_cs = format!("mem://cf_sparse_{label}_1878.zarr");
        let base_ce = format!("mem://cf_explicit_{label}_1878.zarr");
        let ctx_cs = TilerContext::new(
            make_store(
                &base_cs,
                sharded,
                false,
                serde_json::json!({"_FillValue": 7}),
            ),
            8 * 1024 * 1024,
        );
        let ctx_ce = TilerContext::new(
            make_store(
                &base_ce,
                sharded,
                true,
                serde_json::json!({"_FillValue": 7}),
            ),
            8 * 1024 * 1024,
        );
        let rc_s = ctx_cs
            .open_zarr(
                &base_cs,
                Some("elev"),
                None,
                &ZarrOpenOpts::default_pinned(),
            )
            .await
            .unwrap();
        let rc_e = ctx_ce
            .open_zarr(
                &base_ce,
                Some("elev"),
                None,
                &ZarrOpenOpts::default_pinned(),
            )
            .await
            .unwrap();
        assert_eq!(
            rc_s.point(0.5, 0.5, &PointOpts::default())
                .await
                .unwrap()
                .values,
            vec![None],
            "{label} CF sparse point must be masked"
        );
        assert_eq!(
            rc_e.point(0.5, 0.5, &PointOpts::default())
                .await
                .unwrap()
                .values,
            vec![None],
            "{label} CF explicit point must be masked"
        );
        let cbuf_s = rc_s.read(&geobox, &ReadOpts::default()).await.unwrap();
        let cbuf_e = rc_e.read(&geobox, &ReadOpts::default()).await.unwrap();
        let cmask_s = cbuf_s.mask.to_alpha_vec(8);
        let cmask_e = cbuf_e.mask.to_alpha_vec(8);
        assert_eq!(cmask_s, cmask_e, "{label} CF mask parity");
        assert_eq!(
            cmask_s.iter().filter(|&&m| m == 255).count(),
            4,
            "{label} CF exactly 4 valid pixels"
        );
        let cst_s = rc_s.statistics(&DatasetStatsOpts::default()).await.unwrap();
        let cst_e = rc_e.statistics(&DatasetStatsOpts::default()).await.unwrap();
        assert_eq!(cst_s.bands["b1"].valid_percent, 50.0);
        assert_eq!(cst_e.bands["b1"].valid_percent, 50.0);
        assert_eq!(cst_s.bands["b1"].mean, Some(2.5));
        assert_eq!(cst_e.bands["b1"].mean, Some(2.5));
    }
}

#[tokio::test]
async fn zarr_v2_null_fill_sparse_axes_and_data_3006() {
    // zarr-python 3.4.2, format 2, fill_value=None, compressors=None.
    // Default write_empty_chunks=False omits time/0, lat/0, lon/0 and temp/0.0.0.
    let mem = MemoryByteStore::new();
    let base = "mem://sparse.zarr";
    let fixture = ZarrFixtureBuilder::v2()
        .consolidated(true)
        .array_meta("time", &[3], &[1], "<f8", &["time"], json!(null), json!({}))
        .chunk("time", &[1], f64_le_bytes(&[12.0]))
        .chunk("time", &[2], f64_le_bytes(&[22.0]))
        .array_meta("lat", &[2], &[1], ">i2", &["lat"], json!(null), json!({}))
        .chunk("lat", &[1], 1i16.to_be_bytes().to_vec())
        .array_meta("lon", &[2], &[1], "<u8", &["lon"], json!(null), json!({}))
        .chunk("lon", &[1], 1u64.to_le_bytes().to_vec())
        .array_meta(
            "temp",
            &[3, 2, 2],
            &[1, 2, 2],
            "<f4",
            &["time", "lat", "lon"],
            json!(null),
            json!({}),
        )
        .chunk("temp", &[1, 0, 0], f32_le_bytes(&[12., 0., 12., 12.]))
        .chunk("temp", &[2, 0, 0], f32_le_bytes(&[24.; 4]));
    insert_fixture(&mem, base, fixture);
    let ctx = TilerContext::new(mem, 8 * 1024 * 1024);
    for (time, lon, expected) in [(0, 0., 0.), (12, 0., 12.), (12, 1., 0.), (22, 0., 24.)] {
        let opts = ZarrOpenOpts {
            sel: vec![format!("time={time}")],
            ..ZarrOpenOpts::default_pinned()
        };
        let reader = ctx
            .open_zarr(base, Some("temp"), None, &opts)
            .await
            .unwrap();
        let pt = reader.point(lon, 0., &PointOpts::default()).await.unwrap();
        assert_eq!(pt.values[0], Some(expected), "time={time} lon={lon}");
    }
    let reader = ctx
        .open_zarr(base, Some("temp"), None, &ZarrOpenOpts::default_pinned())
        .await
        .unwrap();
    let pts = reader
        .timeseries_at_points(&[], true, &[(0., 0.)], None, false)
        .await
        .unwrap();
    assert_eq!(pts.series[0].values, vec![Some(0.), Some(12.), Some(24.)]);
    let opts = ZarrOpenOpts {
        temporal_op: Some("mean".into()),
        ..ZarrOpenOpts::default_pinned()
    };
    let mean = ctx
        .open_zarr(base, Some("temp"), None, &opts)
        .await
        .unwrap();
    let geobox = GeoBox::from_bbox([-0.5, -0.5, 1.5, 1.5], CrsModel::WGS84, 2, 2).unwrap();
    let buf = mean.read(&geobox, &ReadOpts::default()).await.unwrap();
    assert_eq!(buf.band_f32_slice(0).unwrap(), &[12., 12., 12., 8.]);
}

#[cfg(feature = "vector")]
#[tokio::test]
async fn zarr_vector_float64_exact_contours_and_band_areas() {
    use crate::plan::{ContourExtractSpec, VectorExtractMode};
    use VectorExtractMode::{Contours, Isobands};

    async fn render(
        base: f64,
        high: f64,
        d: f64,
        min: f64,
        max: f64,
        mode: VectorExtractMode,
    ) -> Vec<serde_json::Value> {
        let mem = MemoryByteStore::new();
        let url = "mem://wide.zarr";
        insert_fixture(
            &mem,
            url,
            ZarrFixtureBuilder::v2()
                .consolidated(true)
                .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
                .array_meta(
                    "z",
                    &[2, 2],
                    &[2, 2],
                    "<f8",
                    &["y", "x"],
                    json!("NaN"),
                    json!({}),
                )
                .chunk("z", &[0, 0], f64_le_bytes(&[base, high, base, high])),
        );
        let ctx = TilerContext::new(mem, 8 * 1024 * 1024);
        let reader = ctx
            .open_zarr(url, Some("z"), None, &ZarrOpenOpts::default_pinned())
            .await
            .unwrap();
        let geobox = GeoBox::from_bbox([0., 0., 2., 2.], CrsModel::WGS84, 2, 2).unwrap();
        let plan = RenderPlan::new(
            RenderStyle::Vector {
                band_1based: 1,
                math: None,
                mode,
                spec: ContourExtractSpec::from_opts(Some(d), Some(min), Some(max)).unwrap(),
                mvt_extent: 4096,
                mvt_buffer: 0,
                corner_lattice: false,
            },
            TilerOutputFormat::GeoJson,
        );
        let output = reader.render(&geobox, &plan).await.unwrap();
        let fc: serde_json::Value = serde_json::from_slice(&output.bytes).unwrap();
        fc["features"].as_array().unwrap().clone()
    }

    let check_line = |lines: Vec<serde_json::Value>| {
        assert_eq!(lines.len(), 1);
        assert_eq!(
            lines[0]["geometry"]["coordinates"],
            json!([[[1., 0.5], [1., 1.5]]])
        );
    };
    let check_bands = |features: Vec<serde_json::Value>, count: usize, area: f64| {
        assert_eq!(features.len(), count);
        let mut total = 0.;
        for feature in features {
            let polygons: Vec<Vec<Vec<[f64; 2]>>> =
                serde_json::from_value(feature["geometry"]["coordinates"].clone()).unwrap();
            let ring = &polygons[0][0];
            total += ring
                .windows(2)
                .map(|p| p[0][0] * p[1][1] - p[1][0] * p[0][1])
                .sum::<f64>()
                .abs()
                / 2.;
        }
        assert!((total - area).abs() < 1e-9, "{total} != {area}");
    };

    for d in [1000.000000000001, 1.0000000000000003e-15] {
        check_line(render(0., 2. * d, d, d, d, Contours).await);
        let top = 256. * d;
        check_bands(render(0., top, d, 0., top, Isobands).await, 256, 1.);
    }
    let base = 1e9;
    check_line(render(base, base + 2., 1., base + 0.5, base + 1.5, Contours).await);
    check_bands(
        render(base, base + 2., 1., base + 0.5, base + 1.5, Isobands).await,
        2,
        0.5,
    );
}

#[cfg(feature = "vector")]
#[tokio::test]
async fn zarr_vector_complex128_projects_before_wide_math_3232() {
    use cogzilla_raster::ComplexMode;
    let mem = MemoryByteStore::new();
    let url = "mem://complex128.zarr";
    let samples = [(1e9, 1e5), (1e9 + 1., -1e5), (1e9 + 2., 3.), (1e9 + 3., 4.)];
    let components: Vec<_> = samples.iter().flat_map(|&(re, im)| [re, im]).collect();
    insert_fixture(
        &mem,
        url,
        ZarrFixtureBuilder::v2()
            .consolidated(true)
            .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
            .array_meta(
                "z",
                &[2, 2],
                &[2, 2],
                "<c16",
                &["y", "x"],
                json!(null),
                json!({}),
            )
            .chunk("z", &[0, 0], f64_le_bytes(&components)),
    );
    let ctx = TilerContext::new(mem, 8 * 1024 * 1024);
    let reader = ctx
        .open_zarr(url, Some("z"), None, &ZarrOpenOpts::default_pinned())
        .await
        .unwrap();
    for mode in [
        None,
        Some(ComplexMode::Amplitude),
        Some(ComplexMode::Intensity),
    ] {
        let opts = ZarrRenderOpts {
            complex_mode: mode,
            resample: cogzilla_kernel::ResampleMode::Nearest,
            ..Default::default()
        };
        let spec = ZarrRenderSpec {
            expr: Some(crate::ExprProgram::compile("b1 / 2").unwrap()),
            ..Default::default()
        };
        let grid = reader
            .render_scalar_values(&CrsModel::WGS84, [0., 0., 2., 2.], 2, 2, &opts, spec, None)
            .await
            .unwrap();
        let crate::vector::ScalarGridValues::F64(values) = grid else {
            panic!("narrowed complex plane")
        };
        let expected = samples.map(|(re, im)| {
            let scalar = if mode == Some(ComplexMode::Intensity) {
                re * re + im * im
            } else {
                re.hypot(im)
            };
            scalar / 2.
        });
        assert_eq!(values, expected);
    }
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn zarr_timeseries_over_zones_honors_stats_options() {
    let mem = MemoryByteStore::new();
    let base = "mem://ts_opts.zarr";
    let b = ZarrFixtureBuilder::v2()
        .consolidated(true)
        .coord_f64(
            "time",
            &[0.0, 1.0],
            json!({"standard_name": "time", "units": "days since 2024-01-01"}),
        )
        .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
        .array_meta(
            "val",
            &[2, 2, 2],
            &[1, 2, 2],
            "<f4",
            &["time", "y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk("val", &[0, 0, 0], f32_le_bytes(&[1.0, 1.0, 2.0, 7.0]))
        .chunk("val", &[1, 0, 0], f32_le_bytes(&[f32::NAN; 4]));
    insert_fixture(&mem, base, b);
    let ctx = TilerContext::new(mem, 8 * 1024 * 1024);
    let reader = ctx
        .open_zarr(base, Some("val"), None, &ZarrOpenOpts::default_pinned())
        .await
        .expect("open zarr");

    let zone = |x0: f64, x1: f64| {
        let poly = json!({"type": "Polygon", "coordinates":
            [[[x0, 0.0], [x1, 0.0], [x1, 2.0], [x0, 2.0], [x0, 0.0]]]});
        PolygonMask::from_geojson_in_crs(&poly, None)
            .expect("mask")
            .0
    };
    let zones = [zone(0.0, 2.0), zone(50.0, 52.0)];
    let run = async |opts: &StatsOptions| {
        reader
            .timeseries_over_zones(&[], true, &zones, false, None, false, opts)
            .await
    };

    let cases = [
        StatsOptions {
            percentiles: vec![25.0, 75.0],
            ..StatsOptions::default()
        },
        StatsOptions {
            histogram_bins: 4,
            histogram_range: Some((0.0, 8.0)),
            ..StatsOptions::default()
        },
        StatsOptions {
            histogram_edges: Some(vec![0.0, 1.5, 10.0]),
            ..StatsOptions::default()
        },
        StatsOptions {
            categorical: true,
            ..StatsOptions::default()
        },
        StatsOptions {
            categories: Some(vec![1.0, 7.0, 9.0]),
            ..StatsOptions::default()
        },
    ];
    for opts in &cases {
        // The explicit `area_weighted` argument wins over `opts.area_weighted`.
        let single = reader
            .mask_statistics_json(&zones[0], false, false, None, opts, false)
            .await
            .expect("single-slice stats");
        let ts = run(opts).await.expect("timeseries");
        assert_eq!(ts.zones[0][0], single["b1"], "{opts:?}");

        // Outside the grid and all-nodata slices share the layout of a populated slice.
        let keys = |v: &serde_json::Value| {
            let mut k: Vec<_> = v.as_object().unwrap().keys().cloned().collect();
            k.retain(|k| k != "category_areas");
            k
        };
        for empty in [&ts.zones[0][1], &ts.zones[1][0], &ts.zones[1][1]] {
            assert_eq!(keys(empty), keys(&ts.zones[0][0]), "{opts:?}");
            assert_eq!(empty["count"].as_f64(), Some(0.0));
            assert_eq!(empty["area"].as_f64(), Some(0.0));
        }
        assert_eq!(ts.zones[0][1]["histogram"], ts.zones[1][0]["histogram"]);

        // A request where every zone is outside takes the chunk-free path.
        let outside = reader
            .timeseries_over_zones(&[], true, &zones[1..], false, None, false, opts)
            .await
            .expect("all-outside timeseries");
        assert_eq!(outside.zones[0], ts.zones[1], "{opts:?}");
    }

    let ts = run(&cases[0]).await.unwrap();
    assert!(ts.zones[0][0].get("percentile_25").is_some());
    assert!(ts.zones[0][0].get("percentile_2").is_none());
    assert!(ts.zones[1][0]["percentile_75"].is_null());
    let ts = run(&cases[1]).await.unwrap();
    assert_eq!(
        ts.zones[0][0]["histogram"],
        json!([[2.0, 1.0, 0.0, 1.0], [0.0, 2.0, 4.0, 6.0, 8.0]])
    );
    let ts = run(&cases[3]).await.unwrap();
    assert_eq!(
        ts.zones[0][0]["histogram"],
        json!([[2.0, 1.0, 1.0], [1.0, 2.0, 7.0]])
    );

    // Options the native-grid timeseries cannot apply are rejected, not dropped.
    for opts in [
        StatsOptions {
            width: Some(1),
            ..StatsOptions::default()
        },
        StatsOptions {
            height: Some(1),
            ..StatsOptions::default()
        },
        StatsOptions {
            dst_crs: Some(CrsModel::from_epsg(3857).unwrap()),
            ..StatsOptions::default()
        },
        StatsOptions {
            bidx: Some(vec![2]),
            ..StatsOptions::default()
        },
        StatsOptions {
            expressions: Some(Vec::new()),
            ..StatsOptions::default()
        },
    ] {
        assert!(
            matches!(run(&opts).await, Err(TilerError::BadRequest(_))),
            "{opts:?}"
        );
    }
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn zarr_timeseries_over_zones_rejects_bad_histograms_before_reading_chunks() {
    let mem = MemoryByteStore::new();
    let base = "mem://ts_bad_hist.zarr";
    let b = ZarrFixtureBuilder::v2()
        .consolidated(true)
        .coord_f64(
            "time",
            &[0.0],
            json!({"standard_name": "time", "units": "days since 2024-01-01"}),
        )
        .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
        .array_meta(
            "val",
            &[1, 2, 2],
            &[1, 2, 2],
            "<f4",
            &["time", "y", "x"],
            json!("NaN"),
            json!({}),
        )
        // Truncated: any read of this chunk fails.
        .chunk("val", &[0, 0, 0], vec![0; 3]);
    insert_fixture(&mem, base, b);
    let ctx = TilerContext::new(mem, 8 * 1024 * 1024);
    let reader = ctx
        .open_zarr(base, Some("val"), None, &ZarrOpenOpts::default_pinned())
        .await
        .expect("open zarr");
    let poly = json!({"type": "Polygon", "coordinates":
        [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]});
    let zones = [PolygonMask::from_geojson_in_crs(&poly, None)
        .expect("mask")
        .0];
    let run = async |opts: &StatsOptions| {
        reader
            .timeseries_over_zones(&[], true, &zones, false, None, false, opts)
            .await
            .expect_err("timeseries must fail")
            .to_string()
    };

    let chunk_err = run(&StatsOptions::default()).await;
    assert!(!chunk_err.contains("histogram"), "{chunk_err}");
    for opts in [
        StatsOptions {
            histogram_range: Some((8.0, 0.0)),
            ..StatsOptions::default()
        },
        StatsOptions {
            histogram_edges: Some(vec![2.0, 1.0]),
            ..StatsOptions::default()
        },
    ] {
        let err = run(&opts).await;
        assert!(err.contains("histogram"), "{err}");
    }
}

#[tokio::test]
async fn zarr_v2_float32_tight_nonuniform_point_and_read_3092() {
    let step_ulp = 2.0_f32.powi(-17);
    let asc_f32: [f32; 3] = [
        -100.0_f32,
        -100.0_f32 + step_ulp,
        -100.0_f32 + 5.0 * step_ulp,
    ];
    let desc_f32: [f32; 3] = [asc_f32[2], asc_f32[1], asc_f32[0]];
    let target_x = asc_f32[1] as f64;
    let target_y = 1.0_f64;

    for (name, xs_f32, row0, row1) in [
        ("asc", asc_f32, [1.0_f32, 2.0, 3.0], [4.0_f32, 5.0, 6.0]),
        ("desc", desc_f32, [3.0_f32, 2.0, 1.0], [6.0_f32, 5.0, 4.0]),
    ] {
        let mem = MemoryByteStore::new();
        let base = format!("mem://nonuniform_f32_{name}_3092.zarr");
        let x_bytes: Vec<u8> = xs_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let data_bytes: Vec<u8> = row0
            .iter()
            .chain(row1.iter())
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let b = ZarrFixtureBuilder::v2()
            .consolidated(true)
            .array_meta("x", &[3], &[3], "<f4", &["x"], json!("NaN"), json!({}))
            .chunk("x", &[0], x_bytes)
            .coord_f64("y", &[1.0, 0.0], json!({}))
            .array_meta(
                "data",
                &[2, 3],
                &[2, 3],
                "<f4",
                &["y", "x"],
                json!("NaN"),
                json!({}),
            )
            .chunk("data", &[0, 0], data_bytes);
        insert_fixture(&mem, &base, b);

        let ctx = TilerContext::new(mem, 8 * 1024 * 1024);
        let reader = ctx
            .open_zarr(&base, Some("data"), None, &ZarrOpenOpts::default_pinned())
            .await
            .expect("open zarr");

        let pt = reader
            .point(target_x, target_y, &PointOpts::default())
            .await
            .expect("point");
        assert_eq!(pt.values, vec![Some(2.0)], "{name}: point mismatch");

        let half = (step_ulp as f64) * 0.25;
        let bbox = [
            target_x - half,
            target_y - 0.1,
            target_x + half,
            target_y + 0.1,
        ];
        let geobox = GeoBox::from_bbox(bbox, CrsModel::WGS84, 1, 1).expect("geobox");
        let buf = reader
            .read(&geobox, &ReadOpts::default())
            .await
            .expect("read");
        let vals = buf.band_f32_slice(0).expect("f32 band");
        assert!(
            (vals[0] as f64 - 2.0).abs() < 1e-5,
            "{name}: read mismatch: got {}",
            vals[0]
        );
    }
}
