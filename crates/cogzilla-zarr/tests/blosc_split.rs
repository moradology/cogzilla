//! Blosc 1.x chunks written by c-blosc (through numcodecs) for every combination of
//! compressor and shuffle mode that can split a block into `typesize` streams.
//! Regenerate with `tests/fixtures/blosc_split/generate.py`.

use std::path::PathBuf;

use cogzilla_zarr::blosc::decompress_blosc;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/blosc_split")
}

#[test]
fn decodes_every_compressor_and_shuffle_mode() {
    let dir = fixtures();
    let mut failures = Vec::new();
    let mut decoded_count = 0;
    for source in ["smooth_f32", "steps_i32"] {
        let raw = std::fs::read(dir.join(format!("{source}.raw.bin"))).unwrap();
        for cname in ["lz4", "lz4hc", "blosclz"] {
            for shuffle in ["noshuffle", "shuffle", "bitshuffle"] {
                let name = format!("{source}.{cname}_{shuffle}.blosc");
                let encoded = std::fs::read(dir.join(&name)).unwrap();
                match decompress_blosc(&encoded, raw.len(), &name) {
                    Ok(decoded) if decoded == raw => decoded_count += 1,
                    Ok(_) => failures.push(format!("{name}: decoded bytes differ")),
                    Err(err) => failures.push(format!("{name}: {err}")),
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} of 18 failed:\n{}", failures.len(), failures.join("\n"));
    assert_eq!(decoded_count, 18);
}
