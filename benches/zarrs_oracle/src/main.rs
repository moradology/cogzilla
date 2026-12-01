use std::{env, error::Error, fs, io, path::Path, sync::Arc};

use cogzilla_zarr::{
    ArrayMeta, FsStore, SampleType, ShardIndexCache, ShardingConfig, ZarrError, ZarrHierarchy,
    ZarrStore, decode_chunk_bytes, sharding::read_sharded_inner_chunk,
};
use serde_json::Value;
use zarrs::{
    array::{
        Array, ArrayBytes, ArrayShardedReadableExt, ArrayShardedReadableExtCache, CodecOptions,
    },
    filesystem::FilesystemStore,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Fixture {
    path: String,
    version: u64,
    codecs: String,
    grid: Vec<u64>,
    sharded: bool,
}

fn codec_list(value: &Value) -> impl Iterator<Item = &Value> {
    value.as_array().into_iter().flatten()
}

fn codec_name(codec: &Value) -> &str {
    codec["name"]
        .as_str()
        .or_else(|| codec["id"].as_str())
        .or_else(|| codec.as_str())
        .unwrap_or("<unnamed>")
}

fn describe_codec(codec: &Value) -> String {
    let name = codec_name(codec);
    let cfg = codec.get("configuration").unwrap_or(codec);
    match name {
        "bytes" => format!("bytes({})", cfg["endian"].as_str().unwrap_or("native")),
        "blosc" => {
            let shuffle = match cfg["shuffle"].as_u64() {
                Some(0) => "noshuffle",
                Some(1) => "shuffle",
                Some(2) => "bitshuffle",
                _ => cfg["shuffle"].as_str().unwrap_or("auto"),
            };
            let cname = cfg["cname"].as_str().unwrap_or("default");
            format!("blosc({cname}, {shuffle}, level={})", cfg["clevel"])
        }
        "sharding_indexed" => {
            let inner = codec_list(&cfg["codecs"])
                .map(describe_codec)
                .collect::<Vec<_>>();
            let index = codec_list(&cfg["index_codecs"])
                .map(describe_codec)
                .collect::<Vec<_>>();
            let location = cfg["index_location"].as_str().unwrap_or("end");
            format!(
                "sharding_indexed(inner {}: {}, index {location}: {})",
                cfg["chunk_shape"],
                inner.join(" → "),
                index.join(" → ")
            )
        }
        "gzip" | "zstd" | "zlib" => format!("{name}(level={})", cfg["level"]),
        "lz4" => format!("lz4(acceleration={})", cfg["acceleration"]),
        "shuffle" => format!("shuffle(elementsize={})", cfg["elementsize"]),
        "delta" => format!(
            "delta(dtype={}, astype={})",
            cfg["dtype"].as_str().unwrap_or("default"),
            cfg["astype"].as_str().unwrap_or("default")
        ),
        "transpose" => format!("transpose(order={})", cfg["order"]),
        _ => name.to_owned(),
    }
}

impl Fixture {
    fn from_metadata(path: String, metadata: &Value) -> Result<Self> {
        let version = metadata["zarr_format"]
            .as_u64()
            .ok_or_else(|| io::Error::other("array metadata has no zarr_format"))?;
        let shape: Vec<u64> = serde_json::from_value(metadata["shape"].clone())?;
        let sharding =
            codec_list(&metadata["codecs"]).find(|codec| codec_name(codec) == "sharding_indexed");
        let (chunks, codecs) = if version == 2 {
            let dtype = metadata["dtype"]
                .as_str()
                .ok_or_else(|| io::Error::other("missing v2 dtype"))?;
            let mut codecs = vec![format!("bytes({dtype}, implicit)")];
            codecs.extend(codec_list(&metadata["filters"]).map(describe_codec));
            if let Some(compressor) = metadata.get("compressor").filter(|value| !value.is_null()) {
                codecs.push(describe_codec(compressor));
            }
            (&metadata["chunks"], codecs)
        } else {
            let chunks = sharding.map_or(
                &metadata["chunk_grid"]["configuration"]["chunk_shape"],
                |codec| &codec["configuration"]["chunk_shape"],
            );
            let codecs = codec_list(&metadata["codecs"])
                .map(describe_codec)
                .collect();
            (chunks, codecs)
        };
        let chunks: Vec<u64> = serde_json::from_value(chunks.clone())?;
        if shape.len() != chunks.len() || chunks.contains(&0) {
            return Err(io::Error::other(format!("invalid chunk grid at {path:?}")).into());
        }
        let grid = shape
            .iter()
            .zip(chunks)
            .map(|(&size, chunk)| size.div_ceil(chunk))
            .collect();
        Ok(Self {
            path,
            version,
            codecs: codecs.join(" → "),
            grid,
            sharded: sharding.is_some(),
        })
    }

    fn chunk_indices(&self) -> impl Iterator<Item = Vec<u64>> + '_ {
        (0..self.grid.iter().product::<u64>()).map(|mut flat| {
            let mut indices = vec![0; self.grid.len()];
            for (index, &count) in indices.iter_mut().zip(&self.grid).rev() {
                *index = flat % count;
                flat /= count;
            }
            indices
        })
    }
}

fn discover(store: &Path, relative: &Path, fixtures: &mut Vec<Fixture>) -> Result<()> {
    let dir = store.join(relative);
    let v2 = dir.join(".zarray");
    let v3 = dir.join("zarr.json");
    let metadata = if v2.is_file() {
        Some(serde_json::from_slice(&fs::read(v2)?)?)
    } else if v3.is_file() {
        let metadata: Value = serde_json::from_slice(&fs::read(v3)?)?;
        (metadata["node_type"] == "array").then_some(metadata)
    } else {
        None
    };
    if let Some(metadata) = metadata {
        fixtures.push(Fixture::from_metadata(
            relative.to_str().ok_or("non-UTF-8 array path")?.to_owned(),
            &metadata,
        )?);
    } else {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                discover(store, &relative.join(entry.file_name()), fixtures)?;
            }
        }
    }
    Ok(())
}

struct CogzillaArray<'a> {
    store: &'a FsStore,
    prefix: &'a str,
    meta: &'a ArrayMeta,
    shard: Option<(ShardingConfig, ShardIndexCache)>,
}

impl<'a> CogzillaArray<'a> {
    fn open(store: &'a FsStore, hierarchy: &'a ZarrHierarchy, prefix: &'a str) -> Result<Self> {
        let meta = hierarchy
            .array(prefix)
            .ok_or_else(|| io::Error::other(format!("array {prefix:?} missing from hierarchy")))?;
        let shard = ShardingConfig::from_meta(meta)?.map(|config| (config, ShardIndexCache::new()));
        Ok(Self {
            store,
            prefix,
            meta,
            shard,
        })
    }

    async fn chunk(&self, index: &[u64]) -> Result<Vec<u8>> {
        let relative_key = self.meta.chunk_key(index);
        let key = if self.prefix.is_empty() {
            relative_key
        } else {
            format!("{}/{relative_key}", self.prefix)
        };
        let (decoded, shape) = if let Some((config, cache)) = &self.shard {
            let bytes =
                read_sharded_inner_chunk(self.store, self.prefix, self.meta, config, cache, index)
                    .await?;
            (bytes, &config.inner_chunk_shape)
        } else {
            let bytes = self
                .store
                .get(&key)
                .await?
                .map(|bytes| decode_chunk_bytes(self.meta, &bytes, &key))
                .transpose()?;
            (bytes, &self.meta.chunk_shape)
        };
        if let Some(bytes) = decoded {
            return Ok(bytes);
        }

        // The cogzilla chunk readers expose holes. Materialize the metadata fill for comparison.
        let fill = self
            .meta
            .fill_value
            .ok_or(ZarrError::MissingChunk { chunk_key: key })?;
        let sample = match self.meta.numeric_dtype()? {
            SampleType::Int16 => (fill as i16).to_ne_bytes().to_vec(),
            SampleType::Int32 => (fill as i32).to_ne_bytes().to_vec(),
            SampleType::Int64 => (fill as i64).to_ne_bytes().to_vec(),
            SampleType::Float32 => (fill as f32).to_ne_bytes().to_vec(),
            SampleType::Float64 => fill.to_ne_bytes().to_vec(),
            _ => return Err(ZarrError::UnsupportedSampleType(self.meta.dtype_label()).into()),
        };
        let elements = usize::try_from(shape.iter().product::<u64>())?;
        Ok(sample.repeat(elements))
    }
}

fn zarrs_chunk(
    array: &Array<FilesystemStore>,
    cache: Option<&ArrayShardedReadableExtCache>,
    index: &[u64],
) -> Result<Vec<u8>> {
    let bytes: ArrayBytes = match cache {
        Some(cache) => array.retrieve_subchunk_opt(cache, index, &CodecOptions::default())?,
        None => array.retrieve_chunk(index)?,
    };
    Ok(bytes.into_fixed()?.into_owned())
}

fn first_difference(index: &[u64], left: &[u8], right: &[u8]) -> String {
    let offset = left
        .iter()
        .zip(right)
        .position(|(a, b)| a != b)
        .unwrap_or(left.len().min(right.len()));
    let byte_at = |bytes: &[u8]| {
        bytes
            .get(offset)
            .map_or_else(|| "end of chunk".to_owned(), |byte| format!("0x{byte:02x}"))
    };
    format!(
        "differ at chunk {index:?}, byte {offset} (cogzilla {}, zarrs {})",
        byte_at(left),
        byte_at(right)
    )
}

async fn compare(
    fixture: &Fixture,
    cogzilla: std::result::Result<CogzillaArray<'_>, String>,
    zarrs: std::result::Result<Array<FilesystemStore>, String>,
) -> (usize, String) {
    let zarr_cache = zarrs
        .as_ref()
        .ok()
        .filter(|_| fixture.sharded)
        .map(ArrayShardedReadableExtCache::new);
    let mut cog_error = cogzilla.as_ref().err().cloned();
    let mut zarr_error = zarrs.as_ref().err().cloned();
    let mut difference = None;
    let mut compared = 0;
    for index in fixture.chunk_indices() {
        let cog_bytes = match &cogzilla {
            Ok(array) => match array.chunk(&index).await {
                Ok(bytes) => Some(bytes),
                Err(error) => {
                    cog_error.get_or_insert_with(|| error.to_string());
                    None
                }
            },
            Err(_) => None,
        };
        let zarr_bytes = zarrs.as_ref().ok().and_then(|array| {
            match zarrs_chunk(array, zarr_cache.as_ref(), &index) {
                Ok(bytes) => Some(bytes),
                Err(error) => {
                    zarr_error.get_or_insert_with(|| error.to_string());
                    None
                }
            }
        });
        if let (Some(left), Some(right)) = (cog_bytes, zarr_bytes) {
            compared += 1;
            if left != right {
                difference.get_or_insert_with(|| first_difference(&index, &left, &right));
            }
        }
    }

    let outcome = match (cog_error, zarr_error) {
        (Some(left), Some(right)) => format!("both error (cogzilla: {left}, zarrs: {right})"),
        (Some(error), None) => format!("cogzilla error: {error}"),
        (None, Some(error)) => format!("zarrs error: {error}"),
        (None, None) => difference.unwrap_or_else(|| "equal".to_owned()),
    };
    (compared, outcome)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let root = env::args_os().nth(1).ok_or("missing fixtures directory")?;
    let mut stores = fs::read_dir(root)?.collect::<std::result::Result<Vec<_>, _>>()?;
    stores.sort_by_key(|entry| entry.file_name());
    for entry in stores {
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let path = entry.path();
        let mut fixtures = Vec::new();
        discover(&path, Path::new(""), &mut fixtures)?;
        fixtures.sort_by(|a, b| a.path.cmp(&b.path));

        let cog_store = FsStore::new(&path);
        let hierarchy = ZarrHierarchy::open(&cog_store)
            .await
            .map_err(|error| error.to_string());
        let zarr_store = FilesystemStore::new(&path)
            .map(Arc::new)
            .map_err(|error| error.to_string());
        for fixture in fixtures {
            let cogzilla = hierarchy
                .as_ref()
                .map_err(Clone::clone)
                .and_then(|hierarchy| {
                    CogzillaArray::open(&cog_store, hierarchy, &fixture.path)
                        .map_err(|error| error.to_string())
                });
            let zarrs = zarr_store.as_ref().map_err(Clone::clone).and_then(|store| {
                Array::open(Arc::clone(store), &format!("/{}", fixture.path))
                    .map_err(|error| error.to_string())
            });
            let (compared, result) = compare(&fixture, cogzilla, zarrs).await;
            let result = result.replace('\n', "\\n").replace('\t', "\\t");
            println!(
                "{}/{}\t{}\t{}\t{compared}\t{result}",
                entry.file_name().to_string_lossy(),
                fixture.path,
                fixture.version,
                fixture.codecs
            );
        }
    }
    Ok(())
}
