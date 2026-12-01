use std::{env, error::Error, fs, hint::black_box, io, path::Path, sync::Arc, time::Instant};

use cogzilla_zarr::{
    ArrayMeta, MemoryStore as CogzillaStore, ShardIndexCache, ShardingConfig, ZarrWindowBlocks,
    decode_chunk_bytes, read_chunk_window_for_band, sharding::read_sharded_inner_chunk,
};
use tokio::runtime::{Builder, Runtime};
use zarrs::{
    array::{Array, ArrayBytes, ArrayToBytesCodecTraits, CodecOptions},
    storage::{StoreKey, WritableStorageTraits, store::MemoryStore as ZarrsStore},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const BATCHES: usize = 9;
const MIN_BATCH_BYTES: usize = 512 * 1024 * 1024;
const WHOLE_ARRAY: &str = "f32_smooth__whole_array.zarr";

fn batch_mbps<T, E: Into<Box<dyn Error>>>(
    output_bytes: usize,
    repeats: usize,
    decode: impl Fn() -> std::result::Result<T, E>,
) -> Result<f64> {
    let start = Instant::now();
    for _ in 0..repeats {
        black_box(decode().map_err(Into::into)?);
    }
    let elapsed = start.elapsed().as_secs_f64();
    Ok((output_bytes * repeats) as f64 / 1_000_000.0 / elapsed)
}

fn rotated_medians<const N: usize>(run_batch: impl Fn(usize) -> Result<f64>) -> Result<[f64; N]> {
    let mut rates = [[0.0; BATCHES]; N];
    // `batch` indexes the inner arrays and sets the rotation, so it is not a plain iteration.
    #[allow(clippy::needless_range_loop)]
    for batch in 0..BATCHES {
        for offset in 0..N {
            let mode = (batch + offset) % N;
            rates[mode][batch] = run_batch(mode)?;
        }
    }
    Ok(rates.map(|mut samples| {
        samples.sort_by(f64::total_cmp);
        samples[BATCHES / 2]
    }))
}

fn same_output(name: &str, modes: &str, expected: &[u8], actual: &[u8]) -> bool {
    if expected == actual {
        return true;
    }
    let offset = expected
        .iter()
        .zip(actual)
        .position(|(a, b)| a != b)
        .unwrap_or(expected.len().min(actual.len()));
    println!(
        "mismatch\t{name}\t{modes} at byte {offset} ({:?} vs {:?}, {} vs {} bytes)",
        expected.get(offset),
        actual.get(offset),
        expected.len(),
        actual.len(),
    );
    false
}

fn place_chunk(
    array: &mut [u8],
    array_row_bytes: usize,
    chunk: &[u8],
    chunk_side: usize,
    [y, x]: [usize; 2],
) {
    let chunk_row_bytes = chunk.len() / chunk_side;
    for (row, bytes) in chunk.chunks_exact(chunk_row_bytes).enumerate() {
        let start = (y * chunk_side + row) * array_row_bytes + x * chunk_row_bytes;
        array[start..start + chunk_row_bytes].copy_from_slice(bytes);
    }
}

async fn read_shard(
    store: &CogzillaStore,
    meta: &ArrayMeta,
    config: &ShardingConfig,
    mut consume: impl FnMut([usize; 2], Vec<u8>),
) -> Result<()> {
    let cache = ShardIndexCache::new();
    for y in 0..config.chunks_per_shard[0] {
        for x in 0..config.chunks_per_shard[1] {
            let bytes = read_sharded_inner_chunk(store, "", meta, config, &cache, &[y, x])
                .await?
                .ok_or_else(|| io::Error::other(format!("missing inner chunk [{y}, {x}]")))?;
            consume([y as usize, x as usize], bytes);
        }
    }
    Ok(())
}

fn bench_chunk(
    name: &str,
    dir: &Path,
    runtime: &Runtime,
    zarrs_options: &[CodecOptions; 2],
) -> Result<()> {
    let metadata = fs::read(dir.join("zarr.json"))?;
    let meta = ArrayMeta::from_v3(&metadata)?;
    if meta.shape != [1024, 1024] || meta.chunk_shape != meta.shape {
        return Err("expected one 1024×1024 chunk or shard".into());
    }
    let key = meta.chunk_key(&[0, 0]);
    let encoded = fs::read(dir.join(&key))?;
    let sample_bytes = meta.numeric_dtype()?.bytes_per_sample() as usize;
    let output_bytes = 1024 * 1024 * sample_bytes;
    println!("fixture\t{name}\t{output_bytes}\t{}", encoded.len());

    let zarrs_store = Arc::new(ZarrsStore::new());
    zarrs_store.set(&StoreKey::new("zarr.json")?, metadata.into())?;
    let array = Array::open(zarrs_store, "/")?;
    let chain = array.codecs();
    let shape = array.chunk_shape(&[0, 0])?;
    let decode_zarrs = |options: &CodecOptions| {
        chain.decode(
            black_box(encoded.as_slice()).into(),
            &shape,
            array.data_type(),
            array.fill_value(),
            options,
        )
    };
    let decode_cogzilla = || decode_chunk_bytes(&meta, black_box(encoded.as_slice()), &key);
    let mut cogzilla_store = CogzillaStore::new();
    let sharding = ShardingConfig::from_meta(&meta)?;
    let cogzilla_bytes = if let Some(config) = &sharding {
        if config.inner_chunk_shape != [256, 256] {
            return Err("expected 256×256 inner chunks".into());
        }
        cogzilla_store.insert(&key, encoded.clone());
        let mut assembled = vec![0; output_bytes];
        runtime.block_on(read_shard(
            &cogzilla_store,
            &meta,
            config,
            |index, bytes| place_chunk(&mut assembled, 1024 * sample_bytes, &bytes, 256, index),
        ))?;
        assembled
    } else {
        decode_cogzilla()?
    };

    let mut matches = true;
    for (mode, options) in ["zarrs-1", "zarrs-default"].into_iter().zip(zarrs_options) {
        let output = decode_zarrs(options)?.into_fixed()?;
        matches &= same_output(
            name,
            &format!("cogzilla versus {mode}"),
            &cogzilla_bytes,
            &output,
        );
    }
    if !matches {
        return Ok(());
    }
    drop(cogzilla_bytes);

    let repeats = MIN_BATCH_BYTES.div_ceil(output_bytes);
    let [cogzilla, zarrs_one, zarrs_default] = rotated_medians(|mode| {
        if mode == 0 {
            if let Some(config) = &sharding {
                batch_mbps(output_bytes, repeats, || {
                    runtime.block_on(read_shard(
                        black_box(&cogzilla_store),
                        &meta,
                        config,
                        |_, bytes| drop(black_box(bytes)),
                    ))
                })
            } else {
                batch_mbps(output_bytes, repeats, decode_cogzilla)
            }
        } else {
            batch_mbps(output_bytes, repeats, || {
                decode_zarrs(&zarrs_options[mode - 1])
            })
        }
    })?;
    println!("chunk\t{name}\t{cogzilla:.6}\t{zarrs_one:.6}\t{zarrs_default:.6}");
    Ok(())
}

fn window_bytes(window: &ZarrWindowBlocks, side: usize, chunk_side: usize) -> Result<Vec<u8>> {
    let chunks_per_axis = side / chunk_side;
    if window.blocks.len() != chunks_per_axis * chunks_per_axis {
        return Err("unexpected number of window blocks".into());
    }
    let mut bytes = vec![0; side * side * size_of::<f32>()];
    for (index, block) in window.blocks.iter().enumerate() {
        let samples = block
            .as_ref()
            .and_then(|block| block.data.as_f32_slice())
            .ok_or("missing float32 window block")?;
        if samples.len() != chunk_side * chunk_side {
            return Err("unexpected window block size".into());
        }
        let chunk: Vec<u8> = samples
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        place_chunk(
            &mut bytes,
            side * size_of::<f32>(),
            &chunk,
            chunk_side,
            [index / chunks_per_axis, index % chunks_per_axis],
        );
    }
    Ok(bytes)
}

fn bench_whole_array(
    name: &str,
    dir: &Path,
    runtime: &Runtime,
    single: &CodecOptions,
) -> Result<()> {
    let metadata = fs::read(dir.join("zarr.json"))?;
    let meta = ArrayMeta::from_v3(&metadata)?;
    if meta.shape != [4096, 4096] || meta.chunk_shape != [512, 512] {
        return Err("expected a 4096×4096 array with 512×512 chunks".into());
    }

    let mut cogzilla_store = CogzillaStore::new();
    let zarrs_store = Arc::new(ZarrsStore::new());
    zarrs_store.set(&StoreKey::new("zarr.json")?, metadata.into())?;
    let mut encoded_bytes = 0;
    for y in 0..8 {
        for x in 0..8 {
            let key = meta.chunk_key(&[y, x]);
            let encoded = fs::read(dir.join(&key))?;
            encoded_bytes += encoded.len();
            zarrs_store.set(&StoreKey::new(&key)?, encoded.clone().into())?;
            cogzilla_store.insert(key, encoded);
        }
    }
    let output_bytes = 4096 * 4096 * size_of::<f32>();
    println!("fixture\t{name}\t{output_bytes}\t{encoded_bytes}");

    let array = Array::open(zarrs_store, "/")?;
    let subset = array.subset_all();
    let cogzilla = |concurrency| {
        runtime.block_on(read_chunk_window_for_band(
            black_box(&cogzilla_store),
            "",
            &meta,
            None,
            0,
            0,
            4096,
            4096,
            concurrency,
        ))
    };
    let zarrs_one = || black_box(&array).retrieve_array_subset_opt::<ArrayBytes>(&subset, single);
    let zarrs_default = || black_box(&array).retrieve_array_subset::<ArrayBytes>(&subset);

    let reference = zarrs_default()?.into_fixed()?;
    let mut matches = same_output(
        name,
        "zarrs-default versus zarrs-1",
        &reference,
        &zarrs_one()?.into_fixed()?,
    );
    for concurrency in [1, 8] {
        let bytes = window_bytes(&cogzilla(concurrency)?, 4096, 512)?;
        matches &= same_output(
            name,
            &format!("zarrs-default versus cogzilla-{concurrency}"),
            &reference,
            &bytes,
        );
    }
    if !matches {
        return Ok(());
    }
    drop(reference);

    let [cogzilla_one, cogzilla_eight, zarrs_one, zarrs_default] =
        rotated_medians(|mode| match mode {
            0 => batch_mbps(output_bytes, 1, || cogzilla(1)),
            1 => batch_mbps(output_bytes, 1, || cogzilla(8)),
            2 => batch_mbps(output_bytes, 1, zarrs_one),
            _ => batch_mbps(output_bytes, 1, zarrs_default),
        })?;
    println!(
        "whole\t{name}\t{cogzilla_one:.6}\t{cogzilla_eight:.6}\t{zarrs_one:.6}\t{zarrs_default:.6}"
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let directory = args.next().ok_or("usage: bench <fixtures> [filters]")?;
    let filters = args
        .next()
        .map(|arg| arg.into_string().map_err(|_| "non-UTF-8 filters"))
        .transpose()?;
    let mut fixtures = fs::read_dir(directory)?.collect::<io::Result<Vec<_>>>()?;
    fixtures.sort_by_key(|entry| entry.file_name());

    let runtime = Builder::new_current_thread().build()?;
    let default = CodecOptions::default();
    let single = default
        .with_concurrent_target(1)
        .with_chunk_concurrent_minimum(1);
    println!(
        "options\tzarrs-1={}/{}\tzarrs-default={}/{}",
        single.concurrent_target(),
        single.chunk_concurrent_minimum(),
        default.concurrent_target(),
        default.chunk_concurrent_minimum(),
    );

    let mut blocked = false;
    for entry in fixtures {
        let dir = entry.path();
        if !dir.join("zarr.json").is_file() {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_str().ok_or("non-UTF-8 fixture name")?;
        if let Some(filters) = &filters {
            let selected = filters
                .split(',')
                .filter(|part| !part.is_empty())
                .any(|part| {
                    if name == WHOLE_ARRAY {
                        part == "whole_array"
                    } else {
                        name.contains(part)
                    }
                });
            if !selected {
                continue;
            }
        }
        let result = if name == WHOLE_ARRAY {
            bench_whole_array(name, &dir, &runtime, &single)
        } else {
            bench_chunk(name, &dir, &runtime, &[single, default])
        };
        if let Err(error) = result {
            println!("blocked\t{name}\t{error}");
            blocked = true;
        }
    }
    if blocked {
        return Err("one or more fixture benchmarks were blocked".into());
    }
    Ok(())
}
