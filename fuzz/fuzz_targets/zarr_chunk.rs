#![no_main]
//! Zarr array metadata (v2 and v3) and chunk decode through the codec chain it declares,
//! including sharding indexes.
//!
//! Input: `[flags u8][metadata length u16 LE][metadata JSON][chunk bytes]`.
use cogzilla_zarr::*;
use libfuzzer_sys::fuzz_target;
// [flags u8][meta_len u16 LE][metadata json][chunk bytes]
fuzz_target!(|data: &[u8]| {
    if data.len() < 3 { return; }
    let flags = data[0];
    let ml = (u16::from_le_bytes([data[1], data[2]]) as usize).min(data.len() - 3);
    let (mj, chunk) = data[3..].split_at(ml);
    let meta = if flags & 1 == 0 { ArrayMeta::from_v2(mj, None) } else { ArrayMeta::from_v3(mj) };
    let Ok(meta) = meta else { return; };
    let _ = meta.require_readable();
    let _ = codecs::max_decoded_bytes_per_sample(&meta);
    if meta.is_string() {
        let _ = codecs::decode_string_chunk(&meta, chunk, "0", meta.chunk_shape.iter().product::<u64>().min(4096) as usize);
    } else {
        let _ = codecs::decode_chunk_bytes(&meta, chunk, "0");
    }
    if let Ok(Some(cfg)) = ShardingConfig::from_meta(&meta) {
        let _ = cfg.checked_inner_chunk_count();
        let _ = ShardIndex::parse(&cfg, chunk, "c/0");
        if let Ok(n) = cfg.index_encoded_bytes("c/0") {
            let n = n as usize;
            if n <= chunk.len() {
                let _ = ShardIndex::parse(&cfg, &chunk[chunk.len() - n..], "c/0");
                let _ = ShardIndex::parse(&cfg, &chunk[..n], "c/0");
            }
        }
    }
});
