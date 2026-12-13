//! Ignored differential oracle cases surfacing #2809 and #2810 (`cogzilla-pmtiles`).

use cogzilla_pmtiles::{
    DirEntry, DirLookup, PmTilesBuilder, PmTilesError, PmTilesHeader, TileType,
    encode_uncompressed_directory, lookup_entry, parse_uncompressed_directory,
};

fn minimal_header_bytes(root_dir_offset: u64, root_dir_bytes: u64) -> [u8; 127] {
    let mut buf = [0u8; 127];
    buf[0..7].copy_from_slice(b"PMTiles");
    buf[7] = 3;
    buf[8..16].copy_from_slice(&root_dir_offset.to_le_bytes());
    buf[16..24].copy_from_slice(&root_dir_bytes.to_le_bytes());
    buf[97] = 1; // Compression::None
    buf[98] = 1; // Compression::None
    buf[99] = 2; // TileType::Png
    buf
}

#[test]
#[ignore = "tracks #2809: PmTilesHeader::parse accepts root directory extending past 16 KiB window"]
fn header_rejects_root_dir_past_16kib_2809() {
    let buf = minimal_header_bytes(127, 16_258);
    let err = PmTilesHeader::parse(&buf);
    assert!(
        err.is_err(),
        "root_dir_offset(127) + root_dir_bytes(16258) = 16385 > 16384 must be rejected"
    );
}

#[test]
#[ignore = "tracks #2809: directory parser and encoder accept 0-entry directories"]
fn directory_rejects_empty_entries_2809() {
    assert!(
        parse_uncompressed_directory(&[0]).is_err(),
        "0-entry directory must be rejected by parser"
    );
    assert!(
        encode_uncompressed_directory(&[]).is_err(),
        "0-entry directory must be rejected by encoder"
    );
}

#[test]
#[ignore = "tracks #2809: directory parser and encoder accept duplicate tile_id entries"]
fn directory_rejects_duplicate_tile_ids_2809() {
    let dup = [
        DirEntry {
            tile_id: 5,
            offset: 0,
            length: 4,
            run_length: 1,
        },
        DirEntry {
            tile_id: 5,
            offset: 4,
            length: 4,
            run_length: 1,
        },
    ];
    let enc = encode_uncompressed_directory(&dup);
    assert!(
        enc.is_err(),
        "duplicate tile_id must be rejected by encoder"
    );
}

#[test]
#[ignore = "tracks #2809: lookup_entry misses tile_id == u64::MAX due to saturating_add comparison"]
fn lookup_entry_finds_u64_max_tile_id_2809() {
    let entries = [DirEntry {
        tile_id: u64::MAX,
        offset: 12,
        length: 34,
        run_length: 1,
    }];
    assert_eq!(
        lookup_entry(&entries, u64::MAX),
        DirLookup::Tile {
            offset: 12,
            length: 34,
        }
    );
}

#[test]
#[ignore = "tracks #2810: PmTilesBuilder accepts non-object JSON metadata"]
fn builder_rejects_non_object_metadata_2810() {
    let mut b = PmTilesBuilder::new(TileType::Png).with_metadata(serde_json::json!([1, 2, 3]));
    b.add_tile(0, 0, 0, vec![0x89, 0x50, 0x4e, 0x47]).unwrap();
    let res = b.build();
    assert!(
        matches!(res, Err(PmTilesError::InvalidMetadata(_))),
        "non-object metadata must fail with InvalidMetadata, got {res:?}"
    );
}

#[test]
#[ignore = "tracks #2810: PmTilesBuilder allows MVT archive without required vector_layers metadata"]
fn builder_rejects_mvt_without_vector_layers_2810() {
    let mut b = PmTilesBuilder::new(TileType::Mvt);
    b.add_tile(0, 0, 0, vec![0x1a, 0x00]).unwrap();
    let res = b.build();
    assert!(
        matches!(res, Err(PmTilesError::InvalidMetadata(_))),
        "MVT archive missing vector_layers must fail with InvalidMetadata, got {res:?}"
    );
}
