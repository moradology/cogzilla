//! Automated heap-allocation count assertions and microbenchmark harness for hot
//! `SceneCatalog` queries on [`InMemoryCatalog`] and [`MosaicJsonCatalog`].

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker};
use std::time::Instant;

use cogzilla_catalog::{
    CatalogLookup, CatalogQuery, InMemoryCatalog, MosaicJsonCatalog, SceneCatalog, SceneEntry,
    SceneUris, tile_to_quadkey,
};
use cogzilla_proj::{ORIGIN_SHIFT, TileCoord, tile_bounds_3857};

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static MEASURE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

// SAFETY: Delegates directly to `System` allocator while atomically incrementing counters.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        // SAFETY: The caller supplies a valid nonzero layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The pointer came from System with this layout and is no longer in use.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        // SAFETY: The caller guarantees a live System allocation and a valid new size.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn poll_once<F: std::future::Future>(fut: F) -> F::Output {
    let mut cx = Context::from_waker(Waker::noop());
    let mut fut = std::pin::pin!(fut);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("expected synchronous CatalogLookup to resolve on first poll"),
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    let c0 = ALLOC_COUNT.load(Ordering::SeqCst);
    let b0 = ALLOC_BYTES.load(Ordering::SeqCst);
    let res = std::hint::black_box(f());
    let c1 = ALLOC_COUNT.load(Ordering::SeqCst);
    let b1 = ALLOC_BYTES.load(Ordering::SeqCst);
    (res, c1 - c0, b1 - b0)
}

fn tile_bbox(tile: TileCoord) -> [f64; 4] {
    tile_bounds_3857(tile).into()
}

fn build_in_memory_fixture(scene_count: usize) -> (InMemoryCatalog, [f64; 4], [f64; 4]) {
    let mut entries = Vec::with_capacity(scene_count);
    // 4 overlapping scenes covering tile (z=10, x=512, y=512)
    let hot_tile = tile_bbox(TileCoord {
        z: 10,
        x: 512,
        y: 512,
    });
    for p in 0..4 {
        entries.push(SceneEntry {
            uri: format!(
                "s3://sentinel-cogs/sentinel-s2-l2a-cogs/10/S/DG/2026/1/S2A_HOT_{p:02}/B04.tif"
            ),
            bbox_3857: [
                hot_tile[0] - 5_000.0,
                hot_tile[1] - 5_000.0,
                hot_tile[2] + 5_000.0,
                hot_tile[3] + 5_000.0,
            ],
            priority: 10_000 + p,
        });
    }
    // Fill remaining scenes across the world outside the miss region.
    let grid = 100usize;
    let step = (ORIGIN_SHIFT * 1.5) / grid as f64;
    for i in 4..scene_count {
        let gx = i % grid;
        let gy = (i / grid) % grid;
        let x0 = -ORIGIN_SHIFT * 0.5 + gx as f64 * step;
        let y0 = -ORIGIN_SHIFT * 0.5 + gy as f64 * step;
        entries.push(SceneEntry {
            uri: format!("s3://sentinel-cogs/sentinel-s2-l2a-cogs/world/scene_{i:06}/B04.tif"),
            bbox_3857: [x0, y0, x0 + step * 0.8, y0 + step * 0.8],
            priority: i as i64,
        });
    }
    let miss_tile = tile_bbox(TileCoord { z: 10, x: 1, y: 1 });
    (InMemoryCatalog::new(entries), hot_tile, miss_tile)
}

fn build_mosaicjson_fixture(
    qz: u8,
    grid_dim: u32,
    scenes_per_tile: usize,
) -> (MosaicJsonCatalog, [f64; 4], [f64; 4], [f64; 4]) {
    let mut tiles_map = serde_json::Map::with_capacity((grid_dim * grid_dim) as usize);
    let base_x = 100u32;
    let base_y = 100u32;
    for dy in 0..grid_dim {
        for dx in 0..grid_dim {
            let qk = tile_to_quadkey(qz, base_x + dx, base_y + dy);
            let mut arr = Vec::with_capacity(scenes_per_tile);
            for s in 0..scenes_per_tile {
                // Share URLs across neighboring tiles (realistic MosaicJSON overlap).
                let scene_id = ((dy / 2) * grid_dim + (dx / 2)) as usize * scenes_per_tile + s;
                arr.push(serde_json::Value::String(format!(
                    "s3://sentinel-cogs/sentinel-s2-l2a-cogs/mosaic/scene_{scene_id:05}/visual.tif"
                )));
            }
            tiles_map.insert(qk, serde_json::Value::Array(arr));
        }
    }
    let doc = serde_json::json!({
        "mosaicjson": "0.0.3",
        "minzoom": qz,
        "maxzoom": 16,
        "quadkey_zoom": qz,
        "bounds": [-180.0, -85.0, 180.0, 85.0],
        "tiles": tiles_map,
    });
    let catalog = MosaicJsonCatalog::from_json_str(&doc.to_string()).unwrap();

    // Single-quadkey query (z = qz + 2, inside base_x, base_y)
    let single_tile = tile_bbox(TileCoord {
        z: qz + 2,
        x: (base_x + 1) * 4,
        y: (base_y + 1) * 4,
    });
    // Multi-quadkey 4x4 query (z = qz - 2)
    let multi_tile = tile_bbox(TileCoord {
        z: qz - 2,
        x: base_x / 4,
        y: base_y / 4,
    });
    // Miss tile outside indexed region
    let miss_tile = tile_bbox(TileCoord {
        z: qz + 2,
        x: 0,
        y: 0,
    });
    (catalog, single_tile, multi_tile, miss_tile)
}

#[test]
fn in_memory_catalog_hot_query_allocations_and_interning() {
    let _guard = MEASURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (catalog, hot_bbox, miss_bbox) = build_in_memory_fixture(10_000);
    let dyn_cat: &dyn SceneCatalog = &catalog;
    let hot_q = CatalogQuery {
        bbox_3857: hot_bbox,
        ..Default::default()
    };
    let miss_q = CatalogQuery {
        bbox_3857: miss_bbox,
        ..Default::default()
    };

    // Warm up once
    let first = poll_once(dyn_cat.lookup_scene_uris_3857(&hot_q)).unwrap();
    assert!(first.len() >= 4);

    // 1. Hot lookup_scene_uris_3857: exactly 1 allocation (the output Vec<SceneUris>),
    //    zero Box::pin, zero SmallHits heap spill, zero String clones, zero BTreeMap!
    let (second, allocs_uris, _) =
        measure_allocs(|| poll_once(dyn_cat.lookup_scene_uris_3857(&hot_q)).unwrap());
    assert_eq!(second.len(), first.len());
    assert_eq!(
        allocs_uris, 1,
        "InMemoryCatalog::lookup_scene_uris_3857 should do exactly 1 allocation (output Vec), got {allocs_uris}"
    );
    // Verify Arc<str> interning (identical pointers across queries — zero String clones).
    for (a, b) in first.iter().zip(second.iter()) {
        assert!(
            Arc::ptr_eq(&a[0], &b[0]),
            "expected interned Arc<str> pointer equality"
        );
    }

    // 2. Miss query: 0 allocations!
    let (miss_res, allocs_miss, _) =
        measure_allocs(|| poll_once(dyn_cat.lookup_scene_uris_3857(&miss_q)).unwrap());
    assert!(miss_res.is_empty());
    assert_eq!(
        allocs_miss, 0,
        "InMemoryCatalog miss query should do 0 allocations, got {allocs_miss}"
    );

    // 3. query_bbox_3857_uris: exactly 1 allocation (the output Vec<Arc<str>>).
    let (bbox_res, allocs_bbox, _) = measure_allocs(|| {
        catalog.query_bbox_3857_uris(hot_bbox[0], hot_bbox[1], hot_bbox[2], hot_bbox[3])
    });
    assert_eq!(bbox_res.len(), first.len());
    assert_eq!(
        allocs_bbox, 1,
        "InMemoryCatalog::query_bbox_3857_uris should do exactly 1 allocation, got {allocs_bbox}"
    );
    let owned = catalog.query_bbox_3857(hot_bbox[0], hot_bbox[1], hot_bbox[2], hot_bbox[3]);
    assert!(
        bbox_res
            .iter()
            .map(|u| &**u)
            .eq(owned.iter().map(String::as_str))
    );

    // 4. Compare against legacy query_scenes_3857_async + resolve_hrefs (for regression tracking).
    let (_, legacy_allocs, _) = measure_allocs(|| {
        let scenes = poll_once(dyn_cat.query_scenes_3857_async(&hot_q)).unwrap();
        scenes
            .iter()
            .filter_map(|s| s.resolve_hrefs(&[], true))
            .collect::<Vec<_>>()
    });
    assert!(
        legacy_allocs >= 15,
        "expected legacy path to allocate >= 15 times, got {legacy_allocs}"
    );
}

#[test]
fn mosaicjson_catalog_hot_query_allocations_and_interning() {
    let _guard = MEASURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (catalog, single_bbox, multi_bbox, miss_bbox) = build_mosaicjson_fixture(8, 16, 4);
    let dyn_cat: &dyn SceneCatalog = &catalog;
    let single_q = CatalogQuery {
        bbox_3857: single_bbox,
        ..Default::default()
    };
    let multi_q = CatalogQuery {
        bbox_3857: multi_bbox,
        ..Default::default()
    };
    let miss_q = CatalogQuery {
        bbox_3857: miss_bbox,
        ..Default::default()
    };

    let first = poll_once(dyn_cat.lookup_scene_uris_3857(&single_q)).unwrap();
    assert_eq!(first.len(), 4);

    // 1. Single-quadkey hot lookup: exactly 1 allocation (output Vec<SceneUris>)!
    //    Zero Box::pin, zero tile_to_quadkey String, zero String clones, zero BTreeMap!
    let (second, allocs_single, _) =
        measure_allocs(|| poll_once(dyn_cat.lookup_scene_uris_3857(&single_q)).unwrap());
    assert_eq!(second.len(), 4);
    assert_eq!(
        allocs_single, 1,
        "MosaicJsonCatalog single-quadkey lookup_scene_uris_3857 should do exactly 1 allocation, got {allocs_single}"
    );
    for (a, b) in first.iter().zip(second.iter()) {
        assert!(
            Arc::ptr_eq(&a[0], &b[0]),
            "expected interned Arc<str> pointer equality"
        );
    }

    // 2. Single-quadkey miss: 0 allocations!
    let (miss_res, allocs_miss, _) =
        measure_allocs(|| poll_once(dyn_cat.lookup_scene_uris_3857(&miss_q)).unwrap());
    assert!(miss_res.is_empty());
    assert_eq!(
        allocs_miss, 0,
        "MosaicJsonCatalog miss query should do 0 allocations, got {allocs_miss}"
    );

    // 3. Multi-quadkey 4x4 overview: zero tile_to_quadkey Strings, zero HashSet, zero String clones!
    //    Only output Vec growth allocations (<= 5 for 16 unique URIs).
    let (multi_res, allocs_multi, _) =
        measure_allocs(|| poll_once(dyn_cat.lookup_scene_uris_3857(&multi_q)).unwrap());
    assert!(!multi_res.is_empty());
    assert!(
        allocs_multi <= 5,
        "MosaicJsonCatalog 4x4 overview should only allocate output Vec growth (<= 5), got {allocs_multi}"
    );

    // 4. Verify multi-quadkey order matches legacy query_bbox_3857 identically.
    let legacy_multi =
        dyn_cat.query_bbox_3857(multi_bbox[0], multi_bbox[1], multi_bbox[2], multi_bbox[3]);
    let fast_multi: Vec<String> = multi_res
        .iter()
        .map(|s| s.first_str().unwrap().to_owned())
        .collect();
    assert_eq!(fast_multi, legacy_multi);
}

#[test]
fn edge_cases_small_hits_spill_and_large_uri_pool_and_zoomed_out_order() {
    let _guard = MEASURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. InMemoryCatalog: >64 overlapping scenes forces SmallHits heap spill + unsorted multi-cell dedup.
    let mut entries = Vec::with_capacity(100);
    for i in 0..100 {
        entries.push(SceneEntry {
            uri: format!("s3://bucket/scene_{i:03}.tif"),
            bbox_3857: [-1_000_000.0, -1_000_000.0, 1_000_000.0, 1_000_000.0],
            priority: i as i64,
        });
    }
    let cat = InMemoryCatalog::new(entries);
    let q = CatalogQuery {
        bbox_3857: [-500_000.0, -500_000.0, 500_000.0, 500_000.0],
        ..Default::default()
    };
    let uris = poll_once(cat.lookup_scene_uris_3857(&q)).unwrap();
    assert_eq!(uris.len(), 100);
    assert_eq!(uris[0].first_str(), Some("s3://bucket/scene_099.tif"));
    assert_eq!(uris[99].first_str(), Some("s3://bucket/scene_000.tif"));

    // 2. MosaicJsonCatalog: >1024 unique URIs forces UriIdSet heap bitset + zoomed-out (>4096 span) Morton order.
    let qz = 8u8;
    let mut tiles_map = serde_json::Map::new();
    let mut expected_qks = Vec::new();
    for ty in 0..36u32 {
        for tx in 0..36u32 {
            let qk = tile_to_quadkey(qz, tx, ty);
            let idx = ty * 36 + tx;
            let url = format!("s3://bucket/unique_{idx:04}.tif");
            tiles_map.insert(qk.clone(), serde_json::json!([url]));
            expected_qks.push((qk, url));
        }
    }
    expected_qks.sort_by(|a, b| a.0.cmp(&b.0));
    let doc = serde_json::json!({
        "mosaicjson": "0.0.3",
        "minzoom": qz,
        "maxzoom": 16,
        "quadkey_zoom": qz,
        "bounds": [-180.0, -85.0, 180.0, 85.0],
        "tiles": tiles_map,
    });
    let mj = MosaicJsonCatalog::from_json_str(&doc.to_string()).unwrap();
    // Zoom-0 world bbox -> span_tiles = 65536 > 4096 -> exercises pre-sorted Morton path + heap bitset!
    let world_q = CatalogQuery {
        bbox_3857: [-ORIGIN_SHIFT, -ORIGIN_SHIFT, ORIGIN_SHIFT, ORIGIN_SHIFT],
        ..Default::default()
    };
    let zoomed_out = poll_once(mj.lookup_scene_uris_3857(&world_q)).unwrap();
    let got: Vec<&str> = zoomed_out.iter().filter_map(SceneUris::first_str).collect();
    let expected: Vec<&str> = expected_qks.iter().map(|(_, u)| u.as_str()).collect();
    assert_eq!(
        got, expected,
        "zoomed-out Morton order must match lexicographical quadkey order"
    );

    // 3. CatalogLookup & SceneUris API helpers.
    let ready = CatalogLookup::ok(42usize);
    assert!(ready.is_ready());
    assert!(format!("{ready:?}").contains("Ready"));
    assert_eq!(ready.into_ready().unwrap().unwrap(), 42);

    let single = SceneUris::from_vec(vec![Arc::from("s3://a.tif")]).unwrap();
    assert!(matches!(single, SceneUris::Single(_)));
    assert_eq!(single.len(), 1);
    assert_eq!(single.as_slice(), [Arc::from("s3://a.tif")]);

    let multi =
        SceneUris::from_vec(vec![Arc::from("s3://a.tif"), Arc::from("s3://b.tif")]).unwrap();
    assert!(matches!(multi, SceneUris::Multi(_)));
    assert_eq!(multi.len(), 2);
    assert_eq!(
        multi.as_slice(),
        [Arc::from("s3://a.tif"), Arc::from("s3://b.tif")]
    );
    assert!(SceneUris::from_vec(Vec::new()).is_none());
}

#[test]
fn release_benchmark_report() {
    let _guard = MEASURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let iters = 50_000usize;
    let (im_cat, im_hot, _) = build_in_memory_fixture(10_000);
    let im_dyn: &dyn SceneCatalog = &im_cat;
    let im_q = CatalogQuery {
        bbox_3857: im_hot,
        ..Default::default()
    };

    let (mj_cat, mj_single, mj_multi, _) = build_mosaicjson_fixture(8, 16, 4);
    let mj_dyn: &dyn SceneCatalog = &mj_cat;
    let mj_sq = CatalogQuery {
        bbox_3857: mj_single,
        ..Default::default()
    };
    let mj_mq = CatalogQuery {
        bbox_3857: mj_multi,
        ..Default::default()
    };

    // InMemoryCatalog: lookup_scene_uris_3857
    let t0 = Instant::now();
    let (_, im_new_allocs, im_new_bytes) = measure_allocs(|| {
        for _ in 0..iters {
            let res = poll_once(im_dyn.lookup_scene_uris_3857(&im_q)).unwrap();
            std::hint::black_box(res);
        }
    });
    let im_new_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

    // InMemoryCatalog: legacy query_scenes_3857_async + resolve_hrefs
    let t1 = Instant::now();
    let (_, im_old_allocs, im_old_bytes) = measure_allocs(|| {
        for _ in 0..iters {
            let scenes = poll_once(im_dyn.query_scenes_3857_async(&im_q)).unwrap();
            let hrefs: Vec<Vec<String>> = scenes
                .iter()
                .filter_map(|s| s.resolve_hrefs(&[], true))
                .collect();
            std::hint::black_box(hrefs);
        }
    });
    let im_old_ns = t1.elapsed().as_nanos() as f64 / iters as f64;

    // MosaicJsonCatalog single-quadkey: lookup_scene_uris_3857
    let t2 = Instant::now();
    let (_, mj_s_new_allocs, mj_s_new_bytes) = measure_allocs(|| {
        for _ in 0..iters {
            let res = poll_once(mj_dyn.lookup_scene_uris_3857(&mj_sq)).unwrap();
            std::hint::black_box(res);
        }
    });
    let mj_s_new_ns = t2.elapsed().as_nanos() as f64 / iters as f64;

    // MosaicJsonCatalog single-quadkey: legacy query_scenes_3857_async + resolve_hrefs
    let t3 = Instant::now();
    let (_, mj_s_old_allocs, mj_s_old_bytes) = measure_allocs(|| {
        for _ in 0..iters {
            let scenes = poll_once(mj_dyn.query_scenes_3857_async(&mj_sq)).unwrap();
            let hrefs: Vec<Vec<String>> = scenes
                .iter()
                .filter_map(|s| s.resolve_hrefs(&[], true))
                .collect();
            std::hint::black_box(hrefs);
        }
    });
    let mj_s_old_ns = t3.elapsed().as_nanos() as f64 / iters as f64;

    // MosaicJsonCatalog 4x4 overview: lookup_scene_uris_3857
    let t4 = Instant::now();
    let (_, mj_m_new_allocs, mj_m_new_bytes) = measure_allocs(|| {
        for _ in 0..iters {
            let res = poll_once(mj_dyn.lookup_scene_uris_3857(&mj_mq)).unwrap();
            std::hint::black_box(res);
        }
    });
    let mj_m_new_ns = t4.elapsed().as_nanos() as f64 / iters as f64;

    eprintln!(
        "\n=== SceneCatalog Hot-Path Benchmark ({iters} iters) ===\n\
         InMemoryCatalog (10k scenes, 4 hits):\n\
           lookup_scene_uris_3857: {im_new_ns:.1} ns/op | {:.2} allocs/op | {:.0} B/op\n\
           legacy async+resolve:   {im_old_ns:.1} ns/op | {:.2} allocs/op | {:.0} B/op\n\
         MosaicJsonCatalog (256 qks, 4 hits, single-qk):\n\
           lookup_scene_uris_3857: {mj_s_new_ns:.1} ns/op | {:.2} allocs/op | {:.0} B/op\n\
           legacy async+resolve:   {mj_s_old_ns:.1} ns/op | {:.2} allocs/op | {:.0} B/op\n\
         MosaicJsonCatalog (4x4 overview, 16 qks):\n\
           lookup_scene_uris_3857: {mj_m_new_ns:.1} ns/op | {:.2} allocs/op | {:.0} B/op\n",
        im_new_allocs as f64 / iters as f64,
        im_new_bytes as f64 / iters as f64,
        im_old_allocs as f64 / iters as f64,
        im_old_bytes as f64 / iters as f64,
        mj_s_new_allocs as f64 / iters as f64,
        mj_s_new_bytes as f64 / iters as f64,
        mj_s_old_allocs as f64 / iters as f64,
        mj_s_old_bytes as f64 / iters as f64,
        mj_m_new_allocs as f64 / iters as f64,
        mj_m_new_bytes as f64 / iters as f64,
    );
}
