use std::path::PathBuf;
use std::sync::Arc;

use cogzilla_io::CogStore;

fn require_fixture(rel: &str) -> Option<PathBuf> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benches/fixtures")
        .join(rel);
    if path.exists() {
        return Some(path);
    }
    let is_ci = matches!(
        std::env::var("CI").ok().as_deref(),
        Some("true" | "1" | "TRUE")
    );
    let allow_missing = matches!(
        std::env::var("COGZILLA_ALLOW_MISSING_FIXTURES").ok().as_deref(),
        Some("true" | "1" | "TRUE")
    );
    if is_ci && !allow_missing {
        panic!(
            "CI is set, but required fixture {} is missing (generate with benches/generate_landsat_sar_fixtures.py)",
            path.display()
        );
    }
    eprintln!("skipping: fixture {} not generated", path.display());
    None
}

/// A `?nodata=` view of an opened raster: the file itself when nothing changes, else one view
/// per value with an id of its own, its parent's source id, and the parent's IFD tables shared.
#[tokio::test]
async fn nodata_view_shares_the_parent_and_keeps_its_source() {
    let Some(path) = require_fixture("landsat_c2_B4.tif") else {
        return;
    };
    let uri = path.canonicalize().unwrap().to_string_lossy().to_string();
    let store = CogStore::new(16 * 1024 * 1024);
    let cog = store.open_uri(&uri).await.unwrap();
    assert_eq!(cog.index.nodata, Some(0.0), "the fixture's own nodata");
    assert_eq!(cog.source_id, cog.id);

    assert!(Arc::ptr_eq(&store.with_nodata(&cog, None), &cog), "no override");
    assert!(Arc::ptr_eq(&store.with_nodata(&cog, Some(0.0)), &cog), "the file's own value");

    let view = store.with_nodata(&cog, Some(1000.0));
    assert_ne!(view.id, cog.id, "decoded apart from the file's blocks");
    assert_eq!(view.source_id, cog.id, "a change found through the view evicts the parent");
    assert_eq!(view.index.nodata, Some(1000.0));
    assert_eq!(view.index.nodata_f64, Some(1000.0));
    assert!(Arc::ptr_eq(&view.index.ifds, &cog.index.ifds), "the tile tables are not copied");
    assert!(Arc::ptr_eq(&store.with_nodata(&cog, Some(1000.0)), &view), "one view per value");
    assert!(!Arc::ptr_eq(&store.with_nodata(&cog, Some(7.0)), &view));

    store.clear_open_uris();
    let after = store.with_nodata(&cog, Some(1000.0));
    assert!(!Arc::ptr_eq(&after, &view), "cleared with the open rasters");
    assert_eq!(after.source_id, cog.id);
}

/// A tiled uint16 TIFF of two 16x16 tiles with `GDAL_NODATA=0`: the first left unwritten
/// (`TileByteCounts` 0), the second all 7s.
fn write_sparse_u16(path: &std::path::Path) {
    let entries: [(u16, u16, u32, u32); 12] = [
        (256, 3, 1, 32),  // ImageWidth
        (257, 3, 1, 16),  // ImageLength
        (258, 3, 1, 16),  // BitsPerSample
        (259, 3, 1, 1),   // Compression: none
        (262, 3, 1, 1),   // MinIsBlack
        (277, 3, 1, 1),   // SamplesPerPixel
        (284, 3, 1, 1),   // PlanarConfiguration: chunky
        (322, 3, 1, 16),  // TileWidth
        (323, 3, 1, 16),  // TileLength
        (324, 4, 2, 0),   // TileOffsets (filled below)
        (325, 4, 2, 0),   // TileByteCounts (filled below)
        (42113, 2, 2, u32::from_le_bytes([b'0', 0, 0, 0])), // GDAL_NODATA "0"
    ];
    let ifd_len = 2 + entries.len() * 12 + 4;
    let offsets_at = 8 + ifd_len as u32;
    let counts_at = offsets_at + 8;
    let data_at = counts_at + 8;
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, ty, count, val) in entries {
        let val = match tag {
            324 => offsets_at,
            325 => counts_at,
            _ => val,
        };
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }
    buf.extend_from_slice(&0u32.to_le_bytes());
    for v in [0u32, data_at, 0, 16 * 16 * 2] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for _ in 0..16 * 16 {
        buf.extend_from_slice(&7u16.to_le_bytes());
    }
    std::fs::write(path, buf).unwrap();
}

/// GDAL reads an unwritten tile as the file's nodata; once `?nodata=` names another value that
/// is data, as the stored pixels equal to the file's nodata are.
#[tokio::test]
async fn nodata_view_reads_unwritten_tiles_as_the_files_nodata() {
    let dir = std::env::temp_dir().join(format!("cogzilla_sparse_view_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("sparse_u16.tif");
    write_sparse_u16(&path);
    let store = CogStore::new(16 * 1024 * 1024);
    let cog = store.register_local("sparse", &path).unwrap();
    let tiles = [Some(0), Some(1)];

    let own = store.get_blocks(&cog, 0, &tiles).await.unwrap();
    assert!(own[0].is_none(), "the file's read: the unwritten tile is no data");
    assert_eq!(own[1].as_ref().unwrap().bands[0].data.get_f32(0), 7.0);

    let view = store.with_nodata(&cog, Some(7.0));
    assert_eq!(view.sparse_fill, Some(0.0));
    let blocks = store.get_blocks(&view, 0, &tiles).await.unwrap();
    let fill = &blocks[0].as_ref().expect("the unwritten tile is the file's nodata, now data").bands[0];
    assert!(fill.stats.no_nodata && !fill.stats.all_nodata);
    assert_eq!((fill.width, fill.height, fill.data.get_f32(0), fill.data.get_f32(255)), (16, 16, 0.0, 0.0));
    let sevens = &blocks[1].as_ref().unwrap().bands[0];
    assert!(sevens.data.get_f32(0).is_nan(), "7 is the view's nodata");

    // A NaN nodata on integers masks nothing: the file's 0s, written or not, are data.
    assert_eq!(store.with_nodata(&cog, Some(f64::NAN)).sparse_fill, Some(0.0));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The fill tile of an unwritten tile is one per raster and IFD, shared by every view of it.
#[tokio::test]
async fn nodata_views_share_one_fill_tile() {
    let dir = std::env::temp_dir().join(format!("cogzilla_sparse_share_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("sparse_u16.tif");
    write_sparse_u16(&path);
    let store = CogStore::new(16 * 1024 * 1024);
    let cog = store.register_local("sparse", &path).unwrap();
    let a = store.get_blocks(&store.with_nodata(&cog, Some(7.0)), 0, &[Some(0)]).await.unwrap();
    let b = store.get_blocks(&store.with_nodata(&cog, Some(5.0)), 0, &[Some(0)]).await.unwrap();
    assert!(Arc::ptr_eq(a[0].as_ref().unwrap(), b[0].as_ref().unwrap()));
    assert!(store.cache.current_bytes() >= 16 * 16 * 4, "held in the block cache, under its budget");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Per GDAL `SPARSE_OK`, an unwritten sparse tile in a TIFF with NO `GDAL_NODATA` and no mask/alpha
/// must decode as valid `0.0` pixels (not masked), while `?nodata=0` masks it.
#[tokio::test]
async fn sparse_tiff_without_nodata_reads_unwritten_tiles_as_valid_zeros() {
    let dir = std::env::temp_dir().join(format!("cogzilla_sparse_no_nd_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("sparse_u16_no_nd.tif");
    let entries: [(u16, u16, u32, u32); 11] = [
        (256, 3, 1, 32), // ImageWidth
        (257, 3, 1, 16), // ImageLength
        (258, 3, 1, 16), // BitsPerSample
        (259, 3, 1, 1),  // Compression: none
        (262, 3, 1, 1),  // MinIsBlack
        (277, 3, 1, 1),  // SamplesPerPixel
        (284, 3, 1, 1),  // PlanarConfiguration: chunky
        (322, 3, 1, 16), // TileWidth
        (323, 3, 1, 16), // TileLength
        (324, 4, 2, 0),  // TileOffsets
        (325, 4, 2, 0),  // TileByteCounts
    ];
    let ifd_len = 2 + entries.len() * 12 + 4;
    let offsets_at = 8 + ifd_len as u32;
    let counts_at = offsets_at + 8;
    let data_at = counts_at + 8;
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, ty, count, val) in entries {
        let val = match tag {
            324 => offsets_at,
            325 => counts_at,
            _ => val,
        };
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }
    buf.extend_from_slice(&0u32.to_le_bytes());
    for v in [0u32, data_at, 0, 16 * 16 * 2] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for _ in 0..16 * 16 {
        buf.extend_from_slice(&7u16.to_le_bytes());
    }
    std::fs::write(&path, buf).unwrap();

    let store = CogStore::new(16 * 1024 * 1024);
    let cog = store.register_local("sparse_no_nd", &path).unwrap();
    assert_eq!(cog.sparse_fill, Some(0.0));

    let blocks = store.get_blocks(&cog, 0, &[Some(0), Some(1)]).await.unwrap();
    let fill = &blocks[0].as_ref().expect("unwritten tile without nodata must be valid 0s").bands[0];
    assert!(fill.stats.no_nodata && !fill.stats.all_nodata);
    assert_eq!((fill.data.get_f32(0), fill.data.get_f32(255)), (0.0, 0.0));
    assert_eq!(blocks[1].as_ref().unwrap().bands[0].data.get_f32(0), 7.0);

    let nd0 = store.with_nodata(&cog, Some(0.0));
    assert_eq!(nd0.sparse_fill, None);
    let masked = store.get_blocks(&nd0, 0, &[Some(0)]).await.unwrap();
    assert!(masked[0].is_none(), "?nodata=0 masks the unwritten 0-filled tile");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Write a single-tile 16x16 uncompressed 32-bit integer TIFF (sample_format=1 for UInt32,
/// sample_format=2 for Int32) with no GDAL_NODATA tag.
fn write_16x16_32bit_tiff(path: &std::path::Path, sample_format: u16, raw_pixels: &[u32; 256]) {
    let entries: [(u16, u16, u32, u32); 11] = [
        (256, 4, 1, 16),                  // ImageWidth
        (257, 4, 1, 16),                  // ImageLength
        (258, 3, 1, 32),                  // BitsPerSample = 32
        (259, 3, 1, 1),                   // Compression = None
        (262, 3, 1, 1),                   // Photometric = MinIsBlack
        (277, 3, 1, 1),                   // SamplesPerPixel = 1
        (322, 4, 1, 16),                  // TileWidth
        (323, 4, 1, 16),                  // TileLength
        (324, 4, 1, 0),                   // TileOffsets (patched)
        (325, 4, 1, 16 * 16 * 4),         // TileByteCounts
        (339, 3, 1, u32::from(sample_format)), // SampleFormat (1=uint, 2=int)
    ];
    let data_at = 8 + 2 + entries.len() as u32 * 12 + 4;
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, ty, count, val) in entries {
        let val = if tag == 324 { data_at } else { val };
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }
    buf.extend_from_slice(&0u32.to_le_bytes());
    for &px in raw_pixels {
        buf.extend_from_slice(&px.to_le_bytes());
    }
    std::fs::write(path, buf).unwrap();
}

/// Issue #933: `with_nodata` must preserve full f64 precision so large integer nodata overrides
/// (> 2^24, e.g. UInt32 `4294967295` and Int32 `16777217`) mask exact matches without rounding to
/// f32 or masking adjacent valid integers like `16777216`.
#[tokio::test]
async fn with_nodata_preserves_f64_precision_for_uint32_and_int32() {
    let dir = std::env::temp_dir().join(format!("cogzilla_nd_f64_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let store = CogStore::new(16 * 1024 * 1024);

    // 1. UInt32: left half = 4294967295 (nodata override), right half = 4294967294 (valid).
    let mut u32_px = [0u32; 256];
    for r in 0..16 {
        for c in 0..16 {
            u32_px[r * 16 + c] = if c < 8 { u32::MAX } else { u32::MAX - 1 };
        }
    }
    let u32_path = dir.join("u32_large_nd.tif");
    write_16x16_32bit_tiff(&u32_path, 1, &u32_px);
    let u32_cog = store.register_local("u32_nd", &u32_path).unwrap();
    let u32_view = store.with_nodata(&u32_cog, Some(f64::from(u32::MAX)));
    assert_eq!(u32_view.index.nodata_f64, Some(4294967295.0));
    let u32_blocks = store.get_blocks(&u32_view, 0, &[Some(0)]).await.unwrap();
    let u32_band = &u32_blocks[0].as_ref().unwrap().bands[0];
    assert!(u32_band.data.get_f64(0).is_nan(), "UInt32 4294967295 must be masked as nodata");
    assert_eq!(u32_band.data.get_f64(8), 4294967294.0, "UInt32 4294967294 must remain valid");

    // 2. Int32: left half = 16777217 (nodata override, > 2^24), right half = 16777216 (valid,
    //    equals 16777217.0 as f32 so f32 truncation would wrongly mask it!).
    let mut i32_px = [0u32; 256];
    for r in 0..16 {
        for c in 0..16 {
            let v: i32 = if c < 8 { 16_777_217 } else { 16_777_216 };
            i32_px[r * 16 + c] = v as u32;
        }
    }
    let i32_path = dir.join("i32_large_nd.tif");
    write_16x16_32bit_tiff(&i32_path, 2, &i32_px);
    let i32_cog = store.register_local("i32_nd", &i32_path).unwrap();
    let i32_view = store.with_nodata(&i32_cog, Some(16_777_217.0));
    assert_eq!(i32_view.index.nodata_f64, Some(16_777_217.0));
    let i32_blocks = store.get_blocks(&i32_view, 0, &[Some(0)]).await.unwrap();
    let i32_band = &i32_blocks[0].as_ref().unwrap().bands[0];
    assert!(i32_band.data.get_f64(0).is_nan(), "Int32 16777217 must be masked as nodata");
    assert_eq!(i32_band.data.get_f64(8), 16_777_216.0, "Int32 16777216 must remain valid");

    let _ = std::fs::remove_dir_all(&dir);
}
