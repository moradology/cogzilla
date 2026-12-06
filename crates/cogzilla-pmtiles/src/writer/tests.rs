use super::*;
use crate::metadata::PmTilesMetadata;
use cogzilla_raster::TileCoord;

#[test]
fn build_rejects_empty_archive_duplicate_tiles_and_invalid_coords() {
    assert!(matches!(
        PmTilesBuilder::new(TileType::Png).build(),
        Err(PmTilesError::InvalidHeader(_))
    ));

    let mut b = PmTilesBuilder::new(TileType::Png);
    assert!(matches!(
        b.add_tile(32, 0, 0, vec![1]),
        Err(PmTilesError::InvalidTileCoord(_))
    ));
    assert!(matches!(
        b.add_tile(1, 2, 0, vec![1]),
        Err(PmTilesError::InvalidTileCoord(_))
    ));

    b.add_tile(0, 0, 0, vec![1]).unwrap();
    b.add_tile(1, 0, 0, vec![1]).unwrap(); // merges into the run starting at ID 0
    b.add_tile(1, 0, 0, vec![2]).unwrap();
    assert!(matches!(b.build(), Err(PmTilesError::InvalidDirectory(msg))
        if msg.contains("duplicate tile_id 1")));
}

#[test]
fn build_rejects_empty_stored_payload() {
    let mut b = PmTilesBuilder::new(TileType::Mvt).with_tile_compression(Compression::None);
    b.add_tile(0, 0, 0, vec![]).unwrap();
    assert!(matches!(b.build(), Err(PmTilesError::InvalidDirectory(_))));

    let mut b = PmTilesBuilder::new(TileType::Mvt).with_tile_compression(Compression::Gzip);
    b.add_tile(0, 0, 0, vec![]).unwrap();
    let hdr = PmTilesHeader::parse(&b.build().unwrap()).unwrap();
    assert!(hdr.tile_data_bytes > 0);
}

#[test]
fn zoom_31_header_round_trips_and_accepts_its_tile() {
    let mut b = PmTilesBuilder::new(TileType::Png);
    b.add_tile(31, 0, 0, vec![1]).unwrap();
    let mut hdr = PmTilesHeader::parse(&b.build().unwrap()).unwrap();
    assert_eq!((hdr.min_zoom, hdr.max_zoom), (31, 31));
    assert!(hdr.tile_within_bounds(31, 0, 0));
    hdr.max_zoom = 32;
    assert!(matches!(
        PmTilesHeader::parse(&hdr.encode()),
        Err(PmTilesError::InvalidHeader(_))
    ));
    assert!(!hdr.tile_within_bounds(32, 0, 0));
}

#[test]
fn polar_tile_bounds_round_outwards_and_center_rounds_to_nearest_e7() {
    let mut b = PmTilesBuilder::new(TileType::Png);
    b.add_tile(30, 0, 0, vec![1]).unwrap();
    let hdr = PmTilesHeader::parse(&b.build().unwrap()).unwrap();
    assert_eq!((hdr.min_lon_e7, hdr.max_lon_e7), (-1_800_000_000, -1_799_999_996));
    assert_eq!((hdr.min_lat_e7, hdr.max_lat_e7), (850_511_287, 850_511_288));
    assert_eq!((hdr.center_lon_e7, hdr.center_lat_e7), (-1_799_999_998, 850_511_288));
}

#[test]
fn oversized_root_budget_still_keeps_root_in_first_16_kib() {
    let mut b = PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_deduplicate(false)
        .with_max_root_bytes(20_000);
    for id in 0..4096 {
        let (z, x, y) = crate::tile_id_to_zxy(id).unwrap();
        b.add_tile(z, x, y, vec![1]).unwrap();
    }
    let hdr = PmTilesHeader::parse(&b.build().unwrap()).unwrap();
    assert!(hdr.root_dir_offset + hdr.root_dir_bytes <= 16_384);
    assert!(hdr.leaf_dirs_bytes > 0);
}

#[test]
fn deduplicate_controls_content_sharing_and_run_length_merging() {
    let payload = b"uniform-ocean-tile".to_vec();

    // Deduplicated: 4 consecutive Hilbert tiles at z=1 collapse to 1 entry + 1 content blob.
    let mut dedup_builder = PmTilesBuilder::new(TileType::Webp)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None)
        .with_deduplicate(true);
    for (x, y) in [(0, 0), (0, 1), (1, 1), (1, 0)] {
        dedup_builder.add_tile(1, x, y, payload.clone()).unwrap();
    }
    let dedup_archive = dedup_builder.build().unwrap();
    let dedup_hdr = PmTilesHeader::parse(&dedup_archive).unwrap();
    assert_eq!(dedup_hdr.addressed_tiles_count, 4);
    assert_eq!(dedup_hdr.tile_contents_count, 1);
    assert_eq!(dedup_hdr.tile_entries_count, 1);
    assert_eq!(dedup_hdr.tile_data_bytes, payload.len() as u64);

    // Non-deduplicated: 4 distinct content blobs and 4 directory entries.
    let mut raw_builder = PmTilesBuilder::new(TileType::Webp)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None)
        .with_deduplicate(false);
    for (x, y) in [(0, 0), (0, 1), (1, 1), (1, 0)] {
        raw_builder.add_tile(1, x, y, payload.clone()).unwrap();
    }
    let raw_archive = raw_builder.build().unwrap();
    let raw_hdr = PmTilesHeader::parse(&raw_archive).unwrap();
    assert_eq!(raw_hdr.addressed_tiles_count, 4);
    assert_eq!(raw_hdr.tile_contents_count, 4);
    assert_eq!(raw_hdr.tile_entries_count, 4);
    assert_eq!(raw_hdr.tile_data_bytes, (payload.len() * 4) as u64);

    // Non-consecutive identical tiles with dedup=true share 1 content blob across 2 entries.
    let mut gap_builder = PmTilesBuilder::new(TileType::Webp)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None)
        .with_deduplicate(true);
    gap_builder.add_tile(1, 0, 0, payload.clone()).unwrap(); // tile_id = 1
    gap_builder.add_tile(1, 1, 0, payload.clone()).unwrap(); // tile_id = 4
    let gap_archive = gap_builder.build().unwrap();
    let gap_hdr = PmTilesHeader::parse(&gap_archive).unwrap();
    assert_eq!(gap_hdr.addressed_tiles_count, 2);
    assert_eq!(gap_hdr.tile_contents_count, 1);
    assert_eq!(gap_hdr.tile_entries_count, 2);
}

#[test]
fn unsorted_insertion_sorts_by_hilbert_and_populates_header_and_metadata() {
    let mut b = PmTilesBuilder::new(TileType::Mvt)
        .with_internal_compression(Compression::Gzip)
        .with_tile_compression(Compression::Gzip)
        .with_metadata(serde_json::json!({"name": "multi-zoom", "format": "pbf"}));

    let tiles = [
        (4u8, 10u32, 6u32, b"tile-4-10-6".to_vec()),
        (2u8, 1u32, 2u32, b"tile-2-1-2".to_vec()),
        (4u8, 2u32, 1u32, b"tile-4-2-1".to_vec()),
        (2u8, 0u32, 0u32, b"tile-2-0-0".to_vec()),
    ];
    for (z, x, y, data) in &tiles {
        b.add_tile(*z, *x, *y, data.clone()).unwrap();
    }
    let archive = b.build().unwrap();
    let hdr = PmTilesHeader::parse(&archive).unwrap();

    assert!(hdr.clustered);
    assert_eq!(hdr.min_zoom, 2);
    assert_eq!(hdr.max_zoom, 4);
    assert_eq!(hdr.center_zoom, 3);
    assert_eq!(hdr.addressed_tiles_count, 4);

    let meta_slice = &archive[hdr.json_metadata_offset as usize
        ..(hdr.json_metadata_offset + hdr.json_metadata_bytes) as usize];
    let meta = PmTilesMetadata::from_compressed(meta_slice, hdr.internal_compression).unwrap();
    assert_eq!(meta.name.as_deref(), Some("multi-zoom"));
    assert_eq!(meta.format.as_deref(), Some("pbf"));

    for (z, x, y, expected) in &tiles {
        let desc = hdr
            .find_tile(TileCoord { z: *z, x: *x, y: *y }, |r| {
                Ok(&archive[r.start as usize..r.end as usize])
            })
            .unwrap()
            .expect("inserted tile should be found");
        let stored = &archive[desc.range().start as usize..desc.range().end as usize];
        assert_eq!(&desc.decode_payload(stored, 1024).unwrap(), expected);
    }
}

#[test]
fn small_max_root_bytes_clamps_and_splits_into_valid_leaf_directories() {
    let mut b = PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None)
        .with_max_root_bytes(0); // clamps to 16

    for i in 0..32u32 {
        b.add_tile(5, i, i % 8, vec![i as u8, (i * 3) as u8]).unwrap();
    }
    let archive = b.build().unwrap();
    let hdr = PmTilesHeader::parse(&archive).unwrap();
    assert!(hdr.leaf_dirs_bytes > 0);

    for i in 0..32u32 {
        let desc = hdr
            .find_tile(TileCoord { z: 5, x: i, y: i % 8 }, |r| {
                Ok(&archive[r.start as usize..r.end as usize])
            })
            .unwrap()
            .expect("tile in leaf directory");
        let stored = &archive[desc.range().start as usize..desc.range().end as usize];
        assert_eq!(desc.decode_payload(stored, 64).unwrap(), vec![i as u8, (i * 3) as u8]);
    }
}
