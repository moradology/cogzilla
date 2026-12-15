use super::*;
use crate::writer::PmTilesBuilder;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

fn block_on_ready<F: Future>(fut: F) -> F::Output {
    let mut cx = Context::from_waker(Waker::noop());
    let mut fut = Box::pin(fut);
    match Pin::as_mut(&mut fut).poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("expected synchronous ready future"),
    }
}

fn test_header() -> PmTilesHeader {
    PmTilesHeader {
        root_dir_offset: 127,
        root_dir_bytes: 32,
        json_metadata_offset: 0,
        json_metadata_bytes: 0,
        leaf_dirs_offset: 500,
        leaf_dirs_bytes: 200,
        tile_data_offset: 1000,
        tile_data_bytes: 500,
        addressed_tiles_count: 1,
        tile_entries_count: 1,
        tile_contents_count: 1,
        clustered: true,
        internal_compression: Compression::None,
        tile_compression: Compression::None,
        tile_type: TileType::Png,
        min_zoom: 0,
        max_zoom: 4,
        min_lon_e7: -180_0000000,
        min_lat_e7: -85_0000000,
        max_lon_e7: 180_0000000,
        max_lat_e7: 85_0000000,
        center_zoom: 2,
        center_lon_e7: 0,
        center_lat_e7: 0,
    }
}

#[test]
fn encode_and_parse_contiguous_and_noncontiguous_directories() {
    assert!(matches!(
        encode_uncompressed_directory(&[]),
        Err(PmTilesError::InvalidDirectory(_))
    ));
    assert!(matches!(
        parse_uncompressed_directory(&[0]),
        Err(PmTilesError::InvalidDirectory(_))
    ));

    let entries = vec![
        DirEntry {
            tile_id: 0,
            offset: 0,
            length: 100,
            run_length: 1,
        },
        // Contiguous with previous (offset == 0 + 100): encoded as 0
        DirEntry {
            tile_id: 1,
            offset: 100,
            length: 50,
            run_length: 3,
        },
        // Deduplicated non-contiguous offset (reuses offset 0)
        DirEntry {
            tile_id: 10,
            offset: 0,
            length: 100,
            run_length: 1,
        },
        // Leaf directory pointer
        DirEntry {
            tile_id: 25,
            offset: 12,
            length: 40,
            run_length: 0,
        },
    ];

    let raw = encode_uncompressed_directory(&entries).unwrap();
    let decoded = parse_uncompressed_directory(&raw).unwrap();
    assert_eq!(decoded, entries);

    for comp in [
        Compression::None,
        Compression::Gzip,
        Compression::Brotli,
        #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
        Compression::Zstd,
    ] {
        let encoded = encode_directory(&entries, comp).unwrap();
        assert_eq!(parse_directory(&encoded, comp).unwrap(), entries);
    }
}

#[test]
fn encode_uncompressed_directory_rejects_unsorted_and_offset_overflow() {
    let unsorted = [
        DirEntry {
            tile_id: 5,
            offset: 0,
            length: 10,
            run_length: 1,
        },
        DirEntry {
            tile_id: 3,
            offset: 10,
            length: 10,
            run_length: 1,
        },
    ];
    assert!(matches!(
        encode_uncompressed_directory(&unsorted),
        Err(PmTilesError::InvalidDirectory(_))
    ));

    let overflow = [DirEntry {
        tile_id: 0,
        offset: u64::MAX,
        length: 1,
        run_length: 1,
    }];
    assert!(matches!(
        encode_uncompressed_directory(&overflow),
        Err(PmTilesError::InvalidDirectory(_))
    ));
}

#[test]
fn only_tile_runs_may_be_empty_on_read() {
    for run_length in [0, 1] {
        let entry = DirEntry {
            tile_id: 0,
            offset: 0,
            length: 0,
            run_length,
        };
        assert!(matches!(
            encode_uncompressed_directory(&[entry]),
            Err(PmTilesError::InvalidDirectory(_))
        ));
        let raw = [1, 0, run_length as u8, 0, 1];
        if run_length > 0 {
            assert_eq!(parse_uncompressed_directory(&raw).unwrap(), [entry]);
            continue;
        }
        assert!(matches!(
            parse_uncompressed_directory(&raw),
            Err(PmTilesError::InvalidDirectory(_))
        ));
    }
}

#[test]
fn parse_uncompressed_directory_rejects_corrupt_and_overflow_inputs() {
    // Empty input (truncated count varint)
    assert!(matches!(
        parse_uncompressed_directory(&[]),
        Err(PmTilesError::InvalidDirectory(_))
    ));

    // Varint overflow (> 64 bits)
    let bad_varint = [0x80u8, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02];
    assert!(matches!(
        parse_uncompressed_directory(&bad_varint),
        Err(PmTilesError::InvalidDirectory(_))
    ));

    // Entry count > MAX_DIR_ENTRIES
    let mut too_many = Vec::new();
    write_varint(&mut too_many, (MAX_DIR_ENTRIES + 1) as u64);
    assert!(matches!(
        parse_uncompressed_directory(&too_many),
        Err(PmTilesError::SizeCapExceeded { .. })
    ));

    // Declared count exceeds remaining bytes (count * 4 > remaining)
    let mut short_buf = Vec::new();
    write_varint(&mut short_buf, 2);
    short_buf.extend_from_slice(&[0, 1, 2]);
    assert!(matches!(
        parse_uncompressed_directory(&short_buf),
        Err(PmTilesError::InvalidDirectory(_))
    ));

    // First entry with encoded offset 0 is invalid
    let mut zero_first_offset = Vec::new();
    write_varint(&mut zero_first_offset, 1); // count
    write_varint(&mut zero_first_offset, 0); // tile_id delta
    write_varint(&mut zero_first_offset, 1); // run_length
    write_varint(&mut zero_first_offset, 10); // length
    write_varint(&mut zero_first_offset, 0); // invalid offset=0 for i==0
    assert!(matches!(
        parse_uncompressed_directory(&zero_first_offset),
        Err(PmTilesError::InvalidDirectory(_))
    ));

    // tile_id delta overflow (u64::MAX + 1)
    let mut id_overflow = Vec::new();
    write_varint(&mut id_overflow, 2);
    write_varint(&mut id_overflow, u64::MAX);
    write_varint(&mut id_overflow, 1);
    id_overflow.extend_from_slice(&[1, 1, 1, 1, 1, 1]);
    assert!(matches!(
        parse_uncompressed_directory(&id_overflow),
        Err(PmTilesError::InvalidDirectory(_))
    ));

    // Duplicate tile_id (delta == 0 after first entry) is rejected on read.
    let mut dup_ids = Vec::new();
    write_varint(&mut dup_ids, 2); // count
    write_varint(&mut dup_ids, 5); // tile_id[0] = 5
    write_varint(&mut dup_ids, 0); // tile_id[1] = 5 (duplicate)
    write_varint(&mut dup_ids, 1); // run_length[0]
    write_varint(&mut dup_ids, 1); // run_length[1]
    write_varint(&mut dup_ids, 4); // length[0]
    write_varint(&mut dup_ids, 4); // length[1]
    write_varint(&mut dup_ids, 1); // offset[0] = 0
    write_varint(&mut dup_ids, 0); // offset[1] = contiguous
    assert!(matches!(
        parse_uncompressed_directory(&dup_ids),
        Err(PmTilesError::InvalidDirectory(_))
    ));

    // offset + length overflow
    let mut span_overflow = Vec::new();
    write_varint(&mut span_overflow, 1);
    write_varint(&mut span_overflow, 0); // tile_id
    write_varint(&mut span_overflow, 1); // run_length
    write_varint(&mut span_overflow, 10); // length
    write_varint(&mut span_overflow, u64::MAX); // offset = u64::MAX - 1 -> + 10 overflows
    assert!(matches!(
        parse_uncompressed_directory(&span_overflow),
        Err(PmTilesError::InvalidDirectory(_))
    ));
}

#[test]
fn compression_helpers_enforce_size_caps_and_reject_corrupt_or_unsupported() {
    assert!(matches!(
        decompress_pmtiles_bytes(b"12345", Compression::None, 4),
        Err(PmTilesError::SizeCapExceeded {
            limit: 4,
            actual: 5
        })
    ));
    assert!(matches!(
        decompress_pmtiles_bytes(b"abc", Compression::Unknown, 16),
        Err(PmTilesError::UnsupportedCompression(Compression::Unknown))
    ));
    assert!(matches!(
        compress_pmtiles_bytes(b"abc", Compression::Other(42)),
        Err(PmTilesError::UnsupportedCompression(Compression::Other(42)))
    ));

    let payload = vec![b'A'; 128];
    for comp in [Compression::Gzip, Compression::Brotli, Compression::Zstd] {
        let compressed = if comp == Compression::Zstd {
            zstd_raw_frame(&payload)
        } else {
            compress_pmtiles_bytes(&payload, comp).unwrap()
        };
        assert!(matches!(
            decompress_pmtiles_bytes(&compressed, comp, 32),
            Err(PmTilesError::SizeCapExceeded { limit: 32, .. })
        ));
        assert!(matches!(
            decompress_pmtiles_bytes(b"not-a-valid-stream", comp, 1024),
            Err(PmTilesError::Decompress(_))
        ));
    }
}

/// Encoder-independent RFC 8878 Zstd frame using raw blocks, so tests run even without `c-codecs`.
fn zstd_raw_frame(payload: &[u8]) -> Vec<u8> {
    let mut frame = vec![0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x50];
    if payload.is_empty() {
        frame.extend_from_slice(&[0x01, 0x00, 0x00]);
        return frame;
    }
    let chunks: Vec<&[u8]> = payload.chunks(3_000).collect();
    for (i, chunk) in chunks.iter().enumerate() {
        let last = u32::from(i + 1 == chunks.len());
        let header = ((chunk.len() as u32) << 3) | last;
        frame.extend_from_slice(&header.to_le_bytes()[..3]);
        frame.extend_from_slice(chunk);
    }
    frame
}

#[test]
fn decompress_keeps_limit_and_corrupt_error_kinds_for_every_compression_2767() {
    use cogzilla_codec::ErrorKind;
    let payload: Vec<u8> = (0..20_000u32).map(|i| (i % 251) as u8).collect();
    let len = payload.len();
    for comp in [
        Compression::None,
        Compression::Gzip,
        Compression::Brotli,
        Compression::Zstd,
    ] {
        let (stored, empty_stored) = if comp == Compression::Zstd {
            (zstd_raw_frame(&payload), zstd_raw_frame(&[]))
        } else {
            (
                compress_pmtiles_bytes(&payload, comp).unwrap(),
                compress_pmtiles_bytes(&[], comp).unwrap(),
            )
        };
        assert_eq!(
            decompress_pmtiles_bytes(&stored, comp, len).unwrap(),
            payload,
            "{comp:?}"
        );
        assert!(
            decompress_pmtiles_bytes(&empty_stored, comp, 0)
                .unwrap()
                .is_empty(),
            "{comp:?} empty max=0"
        );
        for max in [len - 1, 0] {
            let err = decompress_pmtiles_bytes(&stored, comp, max).unwrap_err();
            assert!(
                matches!(err, PmTilesError::SizeCapExceeded { limit, actual } if limit == max && actual > max),
                "{comp:?} max={max}: {err:?}"
            );
            assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{comp:?} max={max}");
        }
        if comp == Compression::None {
            continue; // stored bytes are the payload: nothing to corrupt
        }
        for bytes in [&b"not-a-valid-stream"[..], &stored[..stored.len() / 2]] {
            let err = decompress_pmtiles_bytes(bytes, comp, len).unwrap_err();
            assert!(
                matches!(err, PmTilesError::Decompress(_)),
                "{comp:?}: {err:?}"
            );
            assert_eq!(err.kind(), ErrorKind::Corrupt, "{comp:?}");
        }
        let err0 = decompress_pmtiles_bytes(b"not-a-valid-stream", comp, 0).unwrap_err();
        assert!(
            matches!(err0, PmTilesError::Decompress(_)),
            "{comp:?} max=0: {err0:?}"
        );
        assert_eq!(err0.kind(), ErrorKind::Corrupt, "{comp:?} max=0");
    }
}

#[test]
fn lookup_entry_handles_empty_runs_gaps_zero_length_and_leaves() {
    assert_eq!(lookup_entry(&[], 0), DirLookup::Missing);

    let entries = [
        DirEntry {
            tile_id: 5,
            offset: 10,
            length: 20,
            run_length: 3, // covers 5, 6, 7
        },
        DirEntry {
            tile_id: 10,
            offset: 30,
            length: 0,
            run_length: 1, // zero-length tile -> Missing
        },
        DirEntry {
            tile_id: 20,
            offset: 40,
            length: 64,
            run_length: 0, // leaf covering >= 20
        },
    ];

    assert_eq!(lookup_entry(&entries, 4), DirLookup::Missing);
    assert_eq!(
        lookup_entry(&entries, 5),
        DirLookup::Tile {
            offset: 10,
            length: 20
        }
    );
    assert_eq!(
        lookup_entry(&entries, 7),
        DirLookup::Tile {
            offset: 10,
            length: 20
        }
    );
    assert_eq!(lookup_entry(&entries, 8), DirLookup::Missing);
    assert_eq!(lookup_entry(&entries, 10), DirLookup::Missing);
    assert_eq!(
        lookup_entry(&entries, 20),
        DirLookup::Leaf {
            offset: 40,
            length: 64
        }
    );
    assert_eq!(
        lookup_entry(&entries, 999),
        DirLookup::Leaf {
            offset: 40,
            length: 64
        }
    );
}

#[test]
fn resolve_dir_lookup_validates_leaf_length_bounds_and_overflows() {
    let mut hdr = test_header();
    assert_eq!(
        resolve_dir_lookup(&hdr, DirLookup::Missing).unwrap(),
        TileLookupStep::Missing
    );
    assert_eq!(
        resolve_dir_lookup(
            &hdr,
            DirLookup::Tile {
                offset: 0,
                length: 0
            }
        )
        .unwrap(),
        TileLookupStep::Missing
    );
    assert!(matches!(
        resolve_dir_lookup(
            &hdr,
            DirLookup::Leaf {
                offset: 0,
                length: 0
            }
        ),
        Err(PmTilesError::InvalidDirectory(_))
    ));
    assert!(matches!(
        resolve_dir_lookup(
            &hdr,
            DirLookup::Leaf {
                offset: 180,
                length: 30
            }
        ),
        Err(PmTilesError::InvalidDirectory(_))
    ));
    assert!(matches!(
        resolve_dir_lookup(
            &hdr,
            DirLookup::Leaf {
                offset: u64::MAX - 5,
                length: 10
            }
        ),
        Err(PmTilesError::InvalidDirectory(_))
    ));

    hdr.leaf_dirs_offset = u64::MAX - 5;
    assert!(matches!(
        resolve_dir_lookup(
            &hdr,
            DirLookup::Leaf {
                offset: 10,
                length: 4
            }
        ),
        Err(PmTilesError::InvalidDirectory(_))
    ));
}

#[test]
fn empty_sections_reject_one_byte_entries() {
    let mut hdr = test_header();
    hdr.tile_data_bytes = 0;
    hdr.leaf_dirs_bytes = 0;
    for entry in [
        DirLookup::Tile {
            offset: 0,
            length: 1,
        },
        DirLookup::Leaf {
            offset: 0,
            length: 1,
        },
    ] {
        assert!(matches!(
            resolve_dir_lookup(&hdr, entry),
            Err(PmTilesError::InvalidDirectory(_))
        ));
    }
}

#[test]
fn find_tile_and_find_tile_async_cover_hits_misses_errors_and_leaf_depth() {
    let mut b = PmTilesBuilder::new(TileType::Mvt)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::Gzip)
        .with_metadata(serde_json::json!({
            "vector_layers": [{"id": "test", "fields": {}}]
        }))
        .with_max_root_bytes(16);
    for x in 0..8u32 {
        for y in 0..4u32 {
            b.add_tile(4, x, y, vec![x as u8, y as u8, 7]).unwrap();
        }
    }
    let archive = b.build().unwrap();
    let hdr = PmTilesHeader::parse(&archive).unwrap();
    assert!(hdr.leaf_dirs_bytes > 0);

    // Hit via sync find_tile
    let desc = hdr
        .find_tile(TileCoord::new(4, 5, 2), |r| {
            Ok(&archive[r.start as usize..r.end as usize])
        })
        .unwrap()
        .expect("tile should exist");
    assert_eq!(desc.tile_type(), TileType::Mvt);
    assert_eq!(desc.compression(), Compression::Gzip);
    let stored = &archive[desc.range().start as usize..desc.range().end as usize];
    assert_eq!(desc.decode_payload(stored, 1024).unwrap(), vec![5, 2, 7]);

    // Miss via sync find_tile
    let missing = hdr
        .find_tile(TileCoord::new(4, 15, 15), |r| {
            Ok(&archive[r.start as usize..r.end as usize])
        })
        .unwrap();
    assert!(missing.is_none());

    // Invalid coordinate rejected without invoking fetch
    let mut fetched = false;
    let bad_coord = hdr.find_tile(TileCoord::new(32, 0, 0), |_| {
        fetched = true;
        Ok(&archive[..0])
    });
    assert!(matches!(bad_coord, Err(PmTilesError::InvalidTileCoord(_))));
    assert!(!fetched);

    // Truncated directory read rejected
    let truncated = hdr.find_tile(TileCoord::new(4, 0, 0), |_| Ok(&[][..]));
    assert!(matches!(truncated, Err(PmTilesError::InvalidDirectory(_))));

    // Async hit, miss, and Fetch error preservation
    let async_desc = block_on_ready(hdr.find_tile_async(TileCoord::new(4, 5, 2), |r| {
        core::future::ready(Ok::<_, &'static str>(
            &archive[r.start as usize..r.end as usize],
        ))
    }))
    .unwrap()
    .expect("async tile should exist");
    assert_eq!(async_desc, desc);

    let async_miss = block_on_ready(hdr.find_tile_async(TileCoord::new(4, 15, 15), |r| {
        core::future::ready(Ok::<_, &'static str>(
            &archive[r.start as usize..r.end as usize],
        ))
    }))
    .unwrap();
    assert!(async_miss.is_none());

    let async_err = block_on_ready(hdr.find_tile_async(TileCoord::new(4, 0, 0), |_| {
        core::future::ready(Err::<&[u8], _>("io timeout"))
    }));
    assert!(matches!(
        async_err,
        Err(LookupError::Fetch {
            range,
            source: "io timeout"
        }) if range.start == hdr.root_dir_offset && range.len() == hdr.root_dir_bytes
    ));

    // Leaf directory cycle exceeds MAX_LEAF_DEPTH
    let self_leaf = encode_uncompressed_directory(&[DirEntry {
        tile_id: 0,
        offset: 0,
        length: 16,
        run_length: 0,
    }])
    .unwrap();
    let leaf_len = self_leaf.len() as u64;
    let cyclic_dir = encode_uncompressed_directory(&[DirEntry {
        tile_id: 0,
        offset: 0,
        length: leaf_len,
        run_length: 0,
    }])
    .unwrap();
    let mut cyclic_hdr = test_header();
    cyclic_hdr.root_dir_offset = 127;
    cyclic_hdr.root_dir_bytes = cyclic_dir.len() as u64;
    cyclic_hdr.leaf_dirs_offset = 500;
    cyclic_hdr.leaf_dirs_bytes = cyclic_dir.len() as u64;

    let mut hops = 0usize;
    let cycle_err = cyclic_hdr.find_tile(TileCoord::new(0, 0, 0), |_| {
        hops += 1;
        Ok(cyclic_dir.as_slice())
    });
    assert!(matches!(cycle_err, Err(PmTilesError::InvalidDirectory(_))));
    assert_eq!(hops, MAX_LEAF_DEPTH + 1);
}

#[test]
fn empty_root_and_sparse_tile_runs_are_missing() {
    let mut header = test_header();
    header.addressed_tiles_count = 0;
    header.tile_entries_count = 0;
    header.tile_contents_count = 0;
    header.root_dir_bytes = 1;
    assert_eq!(
        header
            .find_tile(TileCoord::new(0, 0, 0), |_| Ok([0]))
            .unwrap(),
        None
    );
    // Three contiguous runs, IDs 0,1,2 with the middle payload empty.
    let entries =
        parse_directory(&[3, 0, 1, 1, 1, 1, 1, 4, 0, 7, 1, 0, 0], Compression::None).unwrap();
    assert_eq!(
        lookup_entry(&entries, 0),
        DirLookup::Tile {
            offset: 0,
            length: 4
        }
    );
    assert_eq!(lookup_entry(&entries, 1), DirLookup::Missing);
    assert_eq!(
        lookup_entry(&entries, 2),
        DirLookup::Tile {
            offset: 4,
            length: 7
        }
    );
}

#[test]
fn zstd_encoding_reflects_codec_availability() {
    // Another workspace member can enable native encoding on cogzilla-codec.
    let payload = b"hello";
    let result = compress_pmtiles_bytes(payload, Compression::Zstd);
    match cogzilla_codec::compress_zstd(payload, 3) {
        Err(cogzilla_codec::CodecError::Unsupported(_)) => {
            assert!(matches!(result, Err(PmTilesError::Compress(_))));
        }
        Ok(_) => assert_eq!(
            decompress_pmtiles_bytes(&result.unwrap(), Compression::Zstd, payload.len()).unwrap(),
            payload
        ),
        Err(err) => panic!("unexpected Zstd encoder failure: {err}"),
    }
}
