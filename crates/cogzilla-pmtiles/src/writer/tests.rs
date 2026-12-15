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
    let mvt_meta = serde_json::json!({"vector_layers": [{"id": "test", "fields": {}}]});
    let mut b = PmTilesBuilder::new(TileType::Mvt)
        .with_tile_compression(Compression::None)
        .with_metadata(mvt_meta.clone());
    assert!(matches!(
        b.add_tile(0, 0, 0, vec![]),
        Err(PmTilesError::InvalidDirectory(_))
    ));

    let mut b = PmTilesBuilder::new(TileType::Mvt)
        .with_tile_compression(Compression::Gzip)
        .with_metadata(mvt_meta);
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
    assert_eq!(
        (hdr.min_lon_e7, hdr.max_lon_e7),
        (-1_800_000_000, -1_799_999_996)
    );
    assert_eq!((hdr.min_lat_e7, hdr.max_lat_e7), (850_511_287, 850_511_288));
    assert_eq!(
        (hdr.center_lon_e7, hdr.center_lat_e7),
        (-1_799_999_998, 850_511_288)
    );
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
        .with_metadata(serde_json::json!({
            "name": "multi-zoom",
            "format": "pbf",
            "vector_layers": [{"id": "roads", "fields": {}}]
        }));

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
            .find_tile(TileCoord::new(*z, *x, *y), |r| {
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
        b.add_tile(5, i, i % 8, vec![i as u8, (i * 3) as u8])
            .unwrap();
    }
    let archive = b.build().unwrap();
    let hdr = PmTilesHeader::parse(&archive).unwrap();
    assert!(hdr.leaf_dirs_bytes > 0);

    for i in 0..32u32 {
        let desc = hdr
            .find_tile(TileCoord::new(5, i, i % 8), |r| {
                Ok(&archive[r.start as usize..r.end as usize])
            })
            .unwrap()
            .expect("tile in leaf directory");
        let stored = &archive[desc.range().start as usize..desc.range().end as usize];
        assert_eq!(
            desc.decode_payload(stored, 64).unwrap(),
            vec![i as u8, (i * 3) as u8]
        );
    }
}

fn stream_archive(tiles: &[(u64, Vec<u8>)], max_root_bytes: usize) -> (Vec<u8>, PmTilesHeader) {
    let spill = std::io::Cursor::new(Vec::new());
    let mut w = PmTilesStreamWriter::new(Vec::new(), spill, TileType::Png)
        .with_max_root_bytes(max_root_bytes)
        .with_metadata(serde_json::json!({"name": "stream"}));
    for (id, data) in tiles {
        w.add_tile(*id, data).unwrap();
    }
    w.finish().unwrap()
}

#[test]
fn stream_writer_rejects_out_of_order_and_empty_archives() {
    let spill = std::io::Cursor::new(Vec::new());
    let mut w = PmTilesStreamWriter::new(Vec::new(), spill, TileType::Png);
    w.add_tile(5, b"a").unwrap();
    w.add_tile(6, b"a").unwrap(); // extends the run 5..=6
    for bad in [6, 5, 0] {
        assert!(matches!(
            w.add_tile(bad, b"b"),
            Err(PmTilesError::InvalidTileCoord(_))
        ));
    }
    w.add_tile(7, b"b").unwrap();
    assert_eq!(w.addressed_tiles(), 3);

    let empty =
        PmTilesStreamWriter::new(Vec::new(), std::io::Cursor::new(Vec::new()), TileType::Png);
    assert!(matches!(
        empty.finish(),
        Err(PmTilesError::InvalidHeader(_))
    ));
}

#[test]
fn stream_writer_matches_builder_byte_for_byte_with_dedup_and_leaf_dirs() {
    // Every 3rd tile repeats one payload so dedup and run merging both trigger.
    let tiles: Vec<(u64, Vec<u8>)> = (0..zoom_base_tile_id_for(6))
        .map(|id| {
            (
                id,
                if id % 3 == 0 {
                    b"same".to_vec()
                } else {
                    id.to_le_bytes().to_vec()
                },
            )
        })
        .collect();
    for max_root in [14_336, 64] {
        let mut b = PmTilesBuilder::new(TileType::Png)
            .with_max_root_bytes(max_root)
            .with_metadata(serde_json::json!({"name": "stream"}));
        for (id, data) in &tiles {
            let (z, x, y) = crate::hilbert::tile_id_to_zxy(*id).unwrap();
            b.add_tile(z, x, y, data.clone()).unwrap();
        }
        let expected = b.build().unwrap();
        let (archive, hdr) = stream_archive(&tiles, max_root);
        assert_eq!(archive, expected);
        assert_eq!(PmTilesHeader::parse(&archive).unwrap(), hdr);
        assert_eq!(hdr.leaf_dirs_bytes > 0, max_root == 64);
        assert_eq!(hdr.addressed_tiles_count, tiles.len() as u64);
        assert_eq!(
            hdr.tile_contents_count,
            tiles.len() as u64 - tiles.len().div_ceil(3) as u64 + 1
        );
        for (id, data) in &tiles {
            let (z, x, y) = crate::hilbert::tile_id_to_zxy(*id).unwrap();
            let t = hdr
                .find_tile(TileCoord::new(z, x, y), |r| {
                    Ok(&archive[r.start as usize..r.end as usize])
                })
                .unwrap()
                .unwrap();
            assert_eq!(
                &archive[t.range().start as usize..t.range().end as usize],
                data
            );
        }
    }
}

fn zoom_base_tile_id_for(z: u8) -> u64 {
    crate::hilbert::zoom_base_tile_id(z).unwrap()
}

#[test]
fn stream_writer_freezes_tile_compression_after_first_tile() {
    let w = PmTilesStreamWriter::new(Vec::new(), std::io::Cursor::new(Vec::new()), TileType::Png);
    let mut w = w.with_tile_compression(Compression::Gzip).unwrap();
    w.add_tile(0, b"a").unwrap();
    assert!(matches!(
        w.with_tile_compression(Compression::None),
        Err(PmTilesError::InvalidHeader(_))
    ));
}

/// Spill that fails its `fail_at`-th write.
struct FlakySpill {
    inner: std::io::Cursor<Vec<u8>>,
    writes: usize,
    fail_at: usize,
}

impl std::io::Write for FlakySpill {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.writes += 1;
        if self.writes == self.fail_at {
            return Err(std::io::Error::other("disk full"));
        }
        self.inner.write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl std::io::Read for FlakySpill {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.inner.read(buf)
    }
}

impl std::io::Seek for FlakySpill {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

#[test]
fn stream_writer_is_poisoned_by_a_spill_write_error() {
    let spill = FlakySpill {
        inner: std::io::Cursor::new(Vec::new()),
        writes: 0,
        fail_at: 2,
    };
    let mut w = PmTilesStreamWriter::new(Vec::new(), spill, TileType::Png);
    w.add_tile(0, b"a").unwrap();
    assert!(matches!(w.add_tile(1, b"b"), Err(PmTilesError::Io(_))));
    assert!(matches!(w.add_tile(2, b"c"), Err(PmTilesError::Io(_))));
    assert!(matches!(w.finish(), Err(PmTilesError::Io(_))));
}

#[test]
fn stream_writer_dedup_verifies_bytes_on_hash_hit() {
    let mut w =
        PmTilesStreamWriter::new(Vec::new(), std::io::Cursor::new(Vec::new()), TileType::Png);
    w.add_tile(0, b"aaaa").unwrap();
    // Forge a colliding key for different bytes of the same length: must not alias.
    let forged = (content_hash(b"bbbb"), 4);
    w.content.insert(forged, 0);
    w.add_tile(1, b"bbbb").unwrap();
    w.add_tile(2, b"aaaa").unwrap();
    let (archive, hdr) = w.finish().unwrap();
    assert_eq!(hdr.tile_contents_count, 2);
    let read = |id: u64| {
        let (z, x, y) = crate::hilbert::tile_id_to_zxy(id).unwrap();
        let t = hdr
            .find_tile(TileCoord::new(z, x, y), |r| {
                Ok(&archive[r.start as usize..r.end as usize])
            })
            .unwrap()
            .unwrap();
        archive[t.range().start as usize..t.range().end as usize].to_vec()
    };
    assert_eq!(
        (read(0), read(1), read(2)),
        (b"aaaa".to_vec(), b"bbbb".to_vec(), b"aaaa".to_vec())
    );
}

#[test]
fn writers_reject_non_object_metadata_and_invalid_mvt_vector_layers() {
    for bad_meta in [
        serde_json::json!([1, 2, 3]),
        serde_json::json!("not-an-object"),
        serde_json::json!(42),
        serde_json::json!(null),
    ] {
        let mut b = PmTilesBuilder::new(TileType::Png).with_metadata(bad_meta.clone());
        b.add_tile(0, 0, 0, vec![1]).unwrap();
        assert!(matches!(b.build(), Err(PmTilesError::InvalidMetadata(_))));

        let mut w =
            PmTilesStreamWriter::new(Vec::new(), std::io::Cursor::new(Vec::new()), TileType::Png)
                .with_metadata(bad_meta);
        w.add_tile(0, b"a").unwrap();
        assert!(matches!(w.finish(), Err(PmTilesError::InvalidMetadata(_))));
    }

    for bad_mvt_meta in [
        serde_json::json!({}),
        serde_json::json!({"vector_layers": null}),
        serde_json::json!({"vector_layers": "roads"}),
        serde_json::json!({"vector_layers": {}}),
    ] {
        let mut b = PmTilesBuilder::new(TileType::Mvt).with_metadata(bad_mvt_meta.clone());
        b.add_tile(0, 0, 0, vec![0x1a, 0x00]).unwrap();
        assert!(matches!(b.build(), Err(PmTilesError::InvalidMetadata(_))));

        let mut w =
            PmTilesStreamWriter::new(Vec::new(), std::io::Cursor::new(Vec::new()), TileType::Mvt)
                .with_metadata(bad_mvt_meta);
        w.add_tile(0, &[0x1a, 0x00]).unwrap();
        assert!(matches!(w.finish(), Err(PmTilesError::InvalidMetadata(_))));
    }
}

#[test]
fn empty_tile_is_rejected_at_add_tile_and_does_not_lose_archive() {
    let spill = std::io::Cursor::new(Vec::new());
    let mut w = PmTilesStreamWriter::new(Vec::new(), spill, TileType::Png)
        .with_tile_compression(Compression::None)
        .unwrap();
    for id in 0..10u64 {
        if id == 5 {
            assert!(matches!(
                w.add_tile(id, &[]),
                Err(PmTilesError::InvalidDirectory(_))
            ));
        } else {
            w.add_tile(id, &[id as u8 + 1, 9]).unwrap();
        }
    }
    let (out, hdr) = w.finish().unwrap();
    assert!(!out.is_empty());
    assert_eq!(hdr.addressed_tiles_count, 9);
}

#[test]
fn archive_above_directory_entry_limit_splits_into_leaves() {
    let entries: Vec<_> = (0..=MAX_DIR_ENTRIES as u64)
        .map(|tile_id| DirEntry {
            tile_id,
            offset: tile_id,
            length: 1,
            run_length: 1,
        })
        .collect();
    let count = entries.len() as u64;
    let layout = ArchiveLayout {
        internal_compression: Compression::None,
        tile_compression: Compression::None,
        tile_type: TileType::Png,
        max_root_bytes: MAX_ROOT_BYTES,
        addressed_tiles: count,
        tile_contents: count,
        min_zoom: 0,
        max_zoom: 10,
        bounds: [-180., -85., 180., 85.],
    };
    let (header, bytes) = layout
        .encode(&entries, &serde_json::json!({}), count)
        .unwrap();
    let root = crate::directory::parse_directory(
        &bytes[header.root_dir_offset as usize..header.json_metadata_offset as usize],
        Compression::None,
    )
    .unwrap();
    assert!(root.len() > 1);
    let mut seen = 0;
    for pointer in root {
        assert_eq!(pointer.run_length, 0);
        let start = (header.leaf_dirs_offset + pointer.offset) as usize;
        let leaf = crate::directory::parse_directory(
            &bytes[start..start + pointer.length as usize],
            Compression::None,
        )
        .unwrap();
        assert_eq!(pointer.tile_id, leaf[0].tile_id);
        assert_eq!(leaf, entries[seen..seen + leaf.len()]);
        seen += leaf.len();
    }
    assert_eq!(seen, entries.len());
}

#[test]
fn gzip_root_cannot_fit_in_sixteen_bytes() {
    let mut builder = PmTilesBuilder::new(TileType::Png).with_max_root_bytes(16);
    builder.add_tile(0, 0, 0, vec![1]).unwrap();
    builder.add_tile(1, 0, 0, vec![2]).unwrap();
    assert!(
        matches!(builder.build(), Err(PmTilesError::InvalidDirectory(msg)) if msg.contains("max_root_bytes=16"))
    );
}

#[test]
fn stream_bounds_are_checked_before_output() {
    for bounds in [
        [f64::NAN, 0., 1., 1.],
        [0., 0., 1., f64::INFINITY],
        [1., 0., 0., 1.],
        [0., 1., 1., 0.],
        [0., 0., 0., 1.],
        [181., 0., 182., 1.],
    ] {
        let mut out = Vec::new();
        let mut w =
            PmTilesStreamWriter::new(&mut out, std::io::Cursor::new(Vec::new()), TileType::Png)
                .with_bounds(bounds);
        w.add_tile(0, &[1]).unwrap();
        assert!(matches!(w.finish(), Err(PmTilesError::InvalidHeader(_))));
        assert!(out.is_empty());
    }
}
