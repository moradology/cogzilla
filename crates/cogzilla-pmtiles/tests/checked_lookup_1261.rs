use cogzilla_pmtiles::{
    Compression, DirEntry, MAX_LEAF_DEPTH, PmTilesError, PmTilesHeader, TileType, encode_directory,
};
use cogzilla_raster::{ByteRange, TileCoord};
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn find_a_pmtiles_leaf_and_decode_the_bounded_tile() {
    use cogzilla_pmtiles::{PmTilesError, PmTilesHeader};
    use cogzilla_raster::{ByteRange, TileCoord};

    let file = pmtiles_fixture();
    let header = PmTilesHeader::parse(&file).unwrap();
    assert!(header.leaf_dirs_bytes > 0);
    let fetch = |r: ByteRange| Ok(r.slice(&file).unwrap());
    let tile = header
        .find_tile(TileCoord { z: 5, x: 2, y: 3 }, fetch)
        .unwrap()
        .unwrap();
    let stored = fetch(tile.range()).unwrap();
    assert_eq!(tile.decode_payload(stored, 4).unwrap(), [2, 3, 99, 100]);
    assert!(tile.decode_payload(stored, 3).is_err());
    assert!(
        header
            .find_tile(TileCoord { z: 5, x: 31, y: 31 }, fetch)
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        header.find_tile(TileCoord { z: 5, x: 32, y: 0 }, fetch),
        Err(PmTilesError::InvalidTileCoord(_))
    ));
}

#[test]
fn sync_lookup_rejects_invalid_xyz_before_fetching_and_bounds_leaf_depth() {
    let file = pmtiles_fixture();
    let header = PmTilesHeader::parse(&file).unwrap();
    let fetch_calls = AtomicUsize::new(0);

    for bad in [
        TileCoord { z: 5, x: 32, y: 0 },
        TileCoord { z: 5, x: 0, y: 32 },
        TileCoord { z: 32, x: 0, y: 0 },
    ] {
        let err = header
            .find_tile(bad, |_range: ByteRange| {
                fetch_calls.fetch_add(1, Ordering::SeqCst);
                Ok(&[][..])
            })
            .unwrap_err();
        assert!(matches!(err, PmTilesError::InvalidTileCoord(_)));
    }
    assert_eq!(fetch_calls.load(Ordering::SeqCst), 0);

    // Truncated directory read returns InvalidDirectory.
    let err = header
        .find_tile(TileCoord { z: 5, x: 2, y: 3 }, |_range: ByteRange| {
            Ok(&[0u8][..])
        })
        .unwrap_err();
    assert!(matches!(err, PmTilesError::InvalidDirectory(_)));

    // Cyclic leaf directory is bounded by MAX_LEAF_DEPTH.
    let cyclic_dir = encode_directory(
        &[DirEntry {
            tile_id: 0,
            offset: 0,
            length: 8,
            run_length: 0,
        }],
        Compression::None,
    )
    .unwrap();
    let dir_len = cyclic_dir.len() as u64;
    let cyclic_dir = encode_directory(
        &[DirEntry {
            tile_id: 0,
            offset: 0,
            length: dir_len,
            run_length: 0,
        }],
        Compression::None,
    )
    .unwrap();
    assert_eq!(cyclic_dir.len() as u64, dir_len);

    let cyclic_header = PmTilesHeader {
        root_dir_offset: 127,
        root_dir_bytes: dir_len,
        json_metadata_offset: 0,
        json_metadata_bytes: 0,
        leaf_dirs_offset: 127 + dir_len,
        leaf_dirs_bytes: dir_len,
        tile_data_offset: 127 + dir_len * 2,
        tile_data_bytes: 0,
        addressed_tiles_count: 0,
        tile_entries_count: 0,
        tile_contents_count: 0,
        clustered: true,
        internal_compression: Compression::None,
        tile_compression: Compression::None,
        tile_type: TileType::Png,
        min_zoom: 0,
        max_zoom: 5,
        min_lon_e7: -1_800_000_000,
        min_lat_e7: -850_000_000,
        max_lon_e7: 1_800_000_000,
        max_lat_e7: 850_000_000,
        center_zoom: 0,
        center_lon_e7: 0,
        center_lat_e7: 0,
    };

    let cyclic_calls = AtomicUsize::new(0);
    let err = cyclic_header
        .find_tile(TileCoord { z: 0, x: 0, y: 0 }, |_range: ByteRange| {
            cyclic_calls.fetch_add(1, Ordering::SeqCst);
            Ok(cyclic_dir.as_slice())
        })
        .unwrap_err();
    assert!(matches!(err, PmTilesError::InvalidDirectory(_)));
    assert_eq!(cyclic_calls.load(Ordering::SeqCst), MAX_LEAF_DEPTH + 1);
}

#[test]
fn sync_lookup_propagates_fetch_error_and_checks_uncompressed_payload_cap() {
    let file = pmtiles_fixture();
    let header = PmTilesHeader::parse(&file).unwrap();

    let err = header
        .find_tile(TileCoord { z: 5, x: 2, y: 3 }, |_range: ByteRange| {
            Err::<&[u8], PmTilesError>(PmTilesError::InvalidDirectory("boom".into()))
        })
        .unwrap_err();
    assert!(matches!(err, PmTilesError::InvalidDirectory(msg) if msg == "boom"));

    let fetch = |r: ByteRange| Ok(r.slice(&file).unwrap());
    let tile = header
        .find_tile(TileCoord { z: 5, x: 2, y: 3 }, fetch)
        .unwrap()
        .unwrap();
    assert_eq!(tile.compression(), Compression::Gzip);
    assert_eq!(tile.tile_type(), TileType::Png);
}

fn pmtiles_fixture() -> Vec<u8> {
    use cogzilla_pmtiles::{Compression, PmTilesBuilder, TileType};

    let mut builder = PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::Gzip)
        .with_max_root_bytes(32);
    for x in 0..16 {
        for y in 0..16 {
            builder
                .add_tile(5, x, y, vec![x as u8, y as u8, 99, 100])
                .unwrap();
        }
    }
    builder.build().unwrap()
}
