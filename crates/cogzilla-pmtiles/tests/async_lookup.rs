use cogzilla_pmtiles::{
    Compression, DirEntry, LookupError, MAX_LEAF_DEPTH, PmTilesBuilder, PmTilesError,
    PmTilesHeader, TileType, encode_directory,
};
use cogzilla_raster::{ByteRange, TileCoord};
use std::error::Error as StdError;
use std::io::{Error, ErrorKind};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

#[tokio::test]
async fn leaf_fetch_failure_keeps_its_range_and_cause() {
    let archive = leaf_archive();
    let file = archive.as_slice();
    let header = PmTilesHeader::parse(file).unwrap();
    let leaves =
        ByteRange::from_offset_len(header.leaf_dirs_offset, header.leaf_dirs_bytes).unwrap();
    assert!(!leaves.is_empty());
    let present = TileCoord::new(5, 2, 3);
    let failed_read = &Mutex::new(None);
    let error = header
        .find_tile_async(present, |range: ByteRange| async move {
            if range.start >= leaves.start && range.end <= leaves.end {
                *failed_read.lock().unwrap() = Some(range);
                return Err(Error::new(ErrorKind::TimedOut, "leaf read timed out"));
            }
            fetch(file, range)
        })
        .await;
    let Err(LookupError::Fetch { range, source }) = error else {
        panic!("expected a fetch error for the leaf directory");
    };
    assert_eq!(Some(range), *failed_read.lock().unwrap());
    assert_eq!(source.kind(), ErrorKind::TimedOut);
    assert_eq!(source.to_string(), "leaf read timed out");

    let tile = header
        .find_tile_async(
            present,
            |range: ByteRange| async move { fetch(file, range) },
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        tile.decode_payload(fetch(file, tile.range()).unwrap(), 4)
            .unwrap(),
        [2, 3, 99, 100]
    );
    let missing = TileCoord::new(5, 31, 31);
    assert!(
        header
            .find_tile_async(
                missing,
                |range: ByteRange| async move { fetch(file, range) }
            )
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn invalid_xyz_fails_before_fetching() {
    let archive = leaf_archive();
    let header = PmTilesHeader::parse(&archive).unwrap();
    let fetch_calls = AtomicUsize::new(0);

    for bad in [
        TileCoord::new(5, 32, 0),
        TileCoord::new(5, 0, 32),
        TileCoord::new(32, 0, 0),
    ] {
        let err = header
            .find_tile_async(bad, |_range: ByteRange| {
                fetch_calls.fetch_add(1, Ordering::SeqCst);
                async { Ok::<&[u8], Error>(&[][..]) }
            })
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            LookupError::PmTiles(PmTilesError::InvalidTileCoord(_))
        ));
    }
    assert_eq!(fetch_calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn malformed_and_truncated_directories_are_identifiable() {
    let archive = leaf_archive();
    let header = PmTilesHeader::parse(&archive).unwrap();
    let present = TileCoord::new(5, 2, 3);

    // Truncated root directory read.
    let err = header
        .find_tile_async(present, |_range: ByteRange| async {
            Ok::<&[u8], Error>(&[0u8][..])
        })
        .await
        .unwrap_err();
    assert!(matches!(
        err,
        LookupError::PmTiles(PmTilesError::InvalidDirectory(_))
    ));

    // Corrupt root directory bytes of the expected length.
    let expected = header.root_dir_bytes as usize;
    let corrupt = vec![0xFFu8; expected];
    let err = header
        .find_tile_async(present, |_range: ByteRange| {
            let bytes = corrupt.clone();
            async move { Ok::<Vec<u8>, Error>(bytes) }
        })
        .await
        .unwrap_err();
    assert!(matches!(
        err,
        LookupError::PmTiles(PmTilesError::InvalidDirectory(_))
    ));
}

#[tokio::test]
async fn leaf_depth_limit_rejects_cyclic_directories() {
    // Construct a directory whose single entry is a leaf pointer back to offset 0 of leaf_dirs.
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
    // Patch the entry length to match the exact encoded directory length.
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

    let header = PmTilesHeader {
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

    let fetch_calls = AtomicUsize::new(0);
    let err = header
        .find_tile_async(TileCoord::new(0, 0, 0), |_range: ByteRange| {
            fetch_calls.fetch_add(1, Ordering::SeqCst);
            let bytes = cyclic_dir.clone();
            async move { Ok::<Vec<u8>, Error>(bytes) }
        })
        .await
        .unwrap_err();
    assert!(matches!(
        err,
        LookupError::PmTiles(PmTilesError::InvalidDirectory(_))
    ));
    // Root directory (depth 0) + MAX_LEAF_DEPTH leaf reads, then rejected without extra fetch.
    assert_eq!(fetch_calls.load(Ordering::SeqCst), MAX_LEAF_DEPTH + 1);
}

#[tokio::test]
async fn lookup_error_implements_display_and_std_error_source_and_decode_caps() {
    let archive = leaf_archive();
    let file = archive.as_slice();
    let header = PmTilesHeader::parse(file).unwrap();
    let present = TileCoord::new(5, 2, 3);

    let err = header
        .find_tile_async(present, |_range: ByteRange| async {
            Err::<&[u8], Error>(Error::new(ErrorKind::ConnectionReset, "connection reset"))
        })
        .await
        .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("connection reset"));
    assert!(msg.contains("bytes "));
    assert_eq!(
        err.source().map(ToString::to_string).as_deref(),
        Some("connection reset")
    );

    let tile = header
        .find_tile_async(
            present,
            |range: ByteRange| async move { fetch(file, range) },
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(tile.compression(), Compression::Gzip);
    assert_eq!(tile.tile_type(), TileType::Png);
    let stored = fetch(file, tile.range()).unwrap();
    assert!(tile.decode_payload(stored, 3).is_err());
}

fn fetch(file: &[u8], range: ByteRange) -> std::io::Result<&[u8]> {
    let start = usize::try_from(range.start).map_err(|e| Error::new(ErrorKind::InvalidInput, e))?;
    let end = usize::try_from(range.end).map_err(|e| Error::new(ErrorKind::InvalidInput, e))?;
    file.get(start..end)
        .ok_or_else(|| Error::new(ErrorKind::UnexpectedEof, "range outside archive"))
}

fn leaf_archive() -> Vec<u8> {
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
