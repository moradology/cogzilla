//! Fluent Zarr v2/v3 test-fixture store builder for unit and integration tests.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Map, Value, json};

use crate::MemoryStore;

/// Zarr metadata format for [`ZarrFixtureBuilder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZarrFormat {
    /// Zarr v2 (`.zgroup`, `.zarray`, `.zattrs`, optional `.zmetadata`).
    V2,
    /// Zarr v3 (`zarr.json`, `c/...` chunks, optional inline `consolidated_metadata`).
    V3,
}

/// Fluent builder for synthetic Zarr v2/v3 stores in unit and integration tests.
#[derive(Debug, Clone)]
pub struct ZarrFixtureBuilder {
    format: ZarrFormat,
    consolidated: bool,
    group_attrs: Value,
    meta_files: BTreeMap<String, Value>,
    raw_files: BTreeMap<String, Vec<u8>>,
}

impl ZarrFixtureBuilder {
    /// Create a Zarr v3 fixture builder.
    #[must_use]
    pub fn v3() -> Self {
        Self {
            format: ZarrFormat::V3,
            consolidated: false,
            group_attrs: json!({}),
            meta_files: BTreeMap::new(),
            raw_files: BTreeMap::new(),
        }
    }

    /// Create a Zarr v2 fixture builder.
    #[must_use]
    pub fn v2() -> Self {
        Self {
            format: ZarrFormat::V2,
            consolidated: false,
            group_attrs: json!({}),
            meta_files: BTreeMap::new(),
            raw_files: BTreeMap::new(),
        }
    }

    /// Toggle consolidated metadata (`.zmetadata` for v2, root `consolidated_metadata` for v3).
    #[must_use]
    pub fn consolidated(mut self, consolidated: bool) -> Self {
        self.consolidated = consolidated;
        self
    }

    /// Set root group attributes.
    #[must_use]
    pub fn group_attrs(mut self, attrs: Value) -> Self {
        self.group_attrs = attrs;
        self
    }

    /// Add a subgroup at `path` with `attrs`.
    #[must_use]
    pub fn group(mut self, path: &str, attrs: Value) -> Self {
        match self.format {
            ZarrFormat::V3 => {
                self.meta_files.insert(
                    format!("{path}/zarr.json"),
                    json!({ "zarr_format": 3, "node_type": "group", "attributes": attrs }),
                );
            }
            ZarrFormat::V2 => {
                self.meta_files
                    .insert(format!("{path}/.zgroup"), json!({ "zarr_format": 2 }));
                self.meta_files.insert(format!("{path}/.zattrs"), attrs);
            }
        }
        self
    }

    /// Add a 1D `float64` coordinate array and write its single chunk.
    #[must_use]
    pub fn coord_f64(self, name: &str, values: &[f64], extra_attrs: Value) -> Self {
        let dtype = match self.format {
            ZarrFormat::V2 => "<f8",
            ZarrFormat::V3 => "float64",
        };
        let fill = match self.format {
            ZarrFormat::V2 => Value::Null,
            ZarrFormat::V3 => json!("NaN"),
        };
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let len = values.len() as u64;
        self.array_meta(name, &[len], &[len], dtype, &[name], fill, extra_attrs)
            .chunk(name, &[0], raw)
    }

    /// Add standard 1D `y` (latitude, `degrees_north`) and `x` (longitude, `degrees_east`) coords.
    #[must_use]
    pub fn lat_lon_f64(self, y: &[f64], x: &[f64]) -> Self {
        self.coord_f64(
            "y",
            y,
            json!({"standard_name": "latitude", "units": "degrees_north"}),
        )
        .coord_f64(
            "x",
            x,
            json!({"standard_name": "longitude", "units": "degrees_east"}),
        )
    }

    /// Add an array's metadata (`zarr.json` for v3, or `.zarray` + `.zattrs` for v2).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn array_meta(
        mut self,
        path: &str,
        shape: &[u64],
        chunk_shape: &[u64],
        dtype: &str,
        dims: &[&str],
        fill_value: Value,
        attrs: Value,
    ) -> Self {
        let mut merged_attrs = match attrs {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        let prefix = if path.is_empty() {
            String::new()
        } else {
            format!("{path}/")
        };
        match self.format {
            ZarrFormat::V3 => {
                let meta = json!({
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": shape,
                    "data_type": dtype,
                    "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": chunk_shape } },
                    "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
                    "fill_value": fill_value,
                    "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
                    "dimension_names": dims,
                    "attributes": Value::Object(merged_attrs),
                });
                self.meta_files.insert(format!("{prefix}zarr.json"), meta);
            }
            ZarrFormat::V2 => {
                merged_attrs
                    .entry("_ARRAY_DIMENSIONS".to_string())
                    .or_insert_with(|| json!(dims));
                let zarray = json!({
                    "zarr_format": 2,
                    "shape": shape,
                    "chunks": chunk_shape,
                    "dtype": dtype,
                    "compressor": Value::Null,
                    "fill_value": fill_value,
                    "order": "C",
                    "filters": Value::Null,
                });
                self.meta_files.insert(format!("{prefix}.zarray"), zarray);
                self.meta_files
                    .insert(format!("{prefix}.zattrs"), Value::Object(merged_attrs));
            }
        }
        self
    }

    /// Add a raw chunk at `coords` under `array_path` (`c/i/j` for v3, `i.j` for v2).
    #[must_use]
    pub fn chunk(mut self, array_path: &str, coords: &[usize], bytes: impl Into<Vec<u8>>) -> Self {
        let prefix = if array_path.is_empty() {
            String::new()
        } else {
            format!("{array_path}/")
        };
        let key = match self.format {
            ZarrFormat::V3 => {
                let suffix = coords
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join("/");
                format!("{prefix}c/{suffix}")
            }
            ZarrFormat::V2 => {
                let suffix = coords
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(".");
                format!("{prefix}{suffix}")
            }
        };
        self.raw_files.insert(key, bytes.into());
        self
    }

    /// Insert an arbitrary JSON metadata document (included in consolidated metadata when enabled).
    #[must_use]
    pub fn meta_file(mut self, key: impl Into<String>, value: Value) -> Self {
        self.meta_files.insert(key.into(), value);
        self
    }

    /// Insert an arbitrary raw file key/payload into the store.
    #[must_use]
    pub fn raw_file(mut self, key: impl Into<String>, bytes: impl Into<Vec<u8>>) -> Self {
        self.raw_files.insert(key.into(), bytes.into());
        self
    }

    /// Materialize all files as `(relative_key, bytes)` pairs.
    #[must_use]
    pub fn build_files(mut self) -> Vec<(String, Vec<u8>)> {
        let mut out = BTreeMap::new();
        match self.format {
            ZarrFormat::V3 => {
                if !self.meta_files.contains_key("zarr.json") {
                    let mut root = json!({
                        "zarr_format": 3,
                        "node_type": "group",
                        "attributes": self.group_attrs,
                    });
                    if self.consolidated {
                        let mut meta_map = Map::new();
                        for (k, v) in &self.meta_files {
                            if let Some(node) = k.strip_suffix("/zarr.json") {
                                meta_map.insert(node.to_string(), v.clone());
                            }
                        }
                        root["consolidated_metadata"] = json!({
                            "kind": "inline",
                            "must_understand": false,
                            "metadata": Value::Object(meta_map),
                        });
                    }
                    out.insert("zarr.json".to_string(), serde_json::to_vec(&root).unwrap());
                }
                for (k, v) in self.meta_files {
                    out.insert(k, serde_json::to_vec(&v).unwrap());
                }
            }
            ZarrFormat::V2 => {
                if !self.meta_files.contains_key(".zarray") {
                    self.meta_files
                        .insert(".zgroup".to_string(), json!({ "zarr_format": 2 }));
                    self.meta_files
                        .entry(".zattrs".to_string())
                        .or_insert(self.group_attrs);
                }
                if self.consolidated {
                    let zmeta = json!({
                        "zarr_consolidated_format": 1,
                        "metadata": self.meta_files,
                    });
                    out.insert(
                        ".zmetadata".to_string(),
                        serde_json::to_vec(&zmeta).unwrap(),
                    );
                } else {
                    for (k, v) in self.meta_files {
                        out.insert(k, serde_json::to_vec(&v).unwrap());
                    }
                }
            }
        }
        out.extend(self.raw_files);
        out.into_iter().collect()
    }

    /// Materialize the fixture into an in-memory [`MemoryStore`].
    #[must_use]
    pub fn build_memory(self) -> MemoryStore {
        let mut store = MemoryStore::new();
        for (k, v) in self.build_files() {
            store.insert(k, v);
        }
        store
    }

    /// Write the fixture to `dir` on the local filesystem.
    pub fn write_to_dir(self, dir: &Path) {
        for (k, v) in self.build_files() {
            let p = dir.join(k);
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(p, v).unwrap();
        }
    }
}

/// Chunk reference entry for [`build_icechunk_manifest`].
#[derive(Debug, Clone)]
pub enum IcechunkTestChunk {
    /// Inline chunk payload stored directly in the manifest.
    Inline(Vec<u32>, Vec<u8>),
    /// Native chunk object stored under `chunks/<crockford-id>`.
    Native(Vec<u32>, [u8; 12], u64, u64),
    /// Virtual chunk reference pointing at an external URI + byte range.
    Virtual(Vec<u32>, String, u64, u64),
    /// External reference carrying an Icechunk checksum_etag.
    VirtualEtag(Vec<u32>, String, u64, u64, String),
}

/// Manifest reference entry for [`IcechunkArraySpec`]: `(manifest_id, chunk_index_ranges)`.
pub type IcechunkManifestRef = ([u8; 12], Vec<(u32, u32)>);

/// Array node specification for [`build_icechunk_snapshot`].
#[derive(Debug, Clone)]
pub struct IcechunkArraySpec {
    /// 8-byte Icechunk node identifier.
    pub node_id: [u8; 8],
    /// Leading-slash path within the repository (e.g. `"/elev"`).
    pub path: String,
    /// Raw Zarr v3 `zarr.json` user-data payload.
    pub zarr_json: Vec<u8>,
    /// Per-axis `(array_len, num_chunks)` pairs.
    pub shape: Vec<(u64, u32)>,
    /// Per-axis dimension names.
    pub dim_names: Vec<String>,
    /// Manifest references covering this array's chunk grid.
    pub manifests: Vec<IcechunkManifestRef>,
}

impl IcechunkArraySpec {
    /// Convenience constructor for a single-chunk-per-axis array pointing at one manifest.
    #[must_use]
    pub fn single_chunk(
        node_id: [u8; 8],
        path: &str,
        shape: &[u64],
        dim_names: &[&str],
        zarr_json: &[u8],
        manifest_id: [u8; 12],
    ) -> Self {
        Self {
            node_id,
            path: path.to_string(),
            zarr_json: zarr_json.to_vec(),
            shape: shape.iter().map(|&s| (s, 1)).collect(),
            dim_names: dim_names.iter().map(|s| (*s).to_string()).collect(),
            manifests: vec![(manifest_id, shape.iter().map(|_| (0, 1)).collect())],
        }
    }
}

/// Metadata of a `[1, cols]` float32 array in `[1, 4]` shards of two `[1, 2]` inner chunks, whose
/// index has no checksum.
#[cfg(test)]
pub(crate) fn sharded_row_meta(cols: u64, index_location: &str) -> crate::ArrayMeta {
    let bytes_codec = json!([{ "name": "bytes", "configuration": { "endian": "little" } }]);
    crate::ArrayMeta::from_v3_value(&json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [1, cols],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1, 4] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": "NaN",
        "codecs": [{
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [1, 2],
                "codecs": bytes_codec,
                "index_codecs": bytes_codec,
                "index_location": index_location
            }
        }],
        "dimension_names": ["y", "x"]
    }))
    .unwrap()
}

/// Concatenate inner chunks and append a little-endian `(offset, nbytes)` index without a
/// checksum, marking `None` entries as unwritten.
#[must_use]
pub fn shard_bytes(inner_chunks: &[Option<&[u8]>]) -> Vec<u8> {
    let mut shard = Vec::new();
    let mut index = Vec::new();
    for chunk in inner_chunks {
        let entry = chunk.map_or([u64::MAX; 2], |raw| [shard.len() as u64, raw.len() as u64]);
        index.extend(entry.into_iter().flat_map(u64::to_le_bytes));
        shard.extend_from_slice(chunk.unwrap_or_default());
    }
    shard.extend_from_slice(&index);
    shard
}

const ICECHUNK_MAGIC: &[u8] = "ICE\u{1f9ca}CHUNK".as_bytes();
const IMPL_NAME_LEN: usize = 24;
const HEADER_LEN: usize = ICECHUNK_MAGIC.len() + IMPL_NAME_LEN + 3;
const FILE_TYPE_SNAPSHOT: u8 = 1;
const FILE_TYPE_MANIFEST: u8 = 2;
const FILE_TYPE_REPO: u8 = 6;
const COMP_NONE: u8 = 0;
const COMP_ZSTD: u8 = 1;

/// Wrap a FlatBuffers payload in an Icechunk v1 binary header (with optional zstd compression).
#[must_use]
pub fn wrap_icechunk_binary(file_type: u8, zstd: bool, fb_payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_LEN + fb_payload.len());
    out.extend_from_slice(ICECHUNK_MAGIC);
    let mut impl_name = [b' '; IMPL_NAME_LEN];
    let tag = b"cogzilla-test-1.0";
    impl_name[..tag.len()].copy_from_slice(tag);
    out.extend_from_slice(&impl_name);
    out.push(1); // spec_version = V1
    out.push(file_type);
    let use_zstd = zstd && cfg!(all(feature = "c-codecs", not(target_arch = "wasm32")));
    out.push(if use_zstd { COMP_ZSTD } else { COMP_NONE });
    if use_zstd {
        let comp = cogzilla_codec::compress_zstd(fb_payload, 3).unwrap();
        out.extend_from_slice(&comp);
    } else {
        out.extend_from_slice(fb_payload);
    }
    out
}

/// Build an Icechunk binary manifest containing one or more `(node_id, chunks)` entries.
#[must_use]
pub fn build_icechunk_manifest(
    id: [u8; 12],
    arrays: &[([u8; 8], &[IcechunkTestChunk])],
) -> Vec<u8> {
    use cogzilla_raster::flatbuffers::{FbBuilder, FbField};
    let mut fb = FbBuilder::new();
    let arr_tabs: Vec<usize> = arrays
        .iter()
        .map(|(node_id, chunks)| {
            let cref_tabs: Vec<usize> = chunks
                .iter()
                .map(|ch| match ch {
                    IcechunkTestChunk::Inline(idx, data) => {
                        let ip = fb.push_u32_vec(idx);
                        let dp = fb.push_bytes(data);
                        fb.push_table(2, &[(0, FbField::Offset(ip)), (1, FbField::Offset(dp))])
                    }
                    IcechunkTestChunk::Native(idx, cid, off, len) => {
                        let ip = fb.push_u32_vec(idx);
                        fb.push_table(
                            5,
                            &[
                                (0, FbField::Offset(ip)),
                                (2, FbField::U64(*off)),
                                (3, FbField::U64(*len)),
                                (4, FbField::Inline(cid)),
                            ],
                        )
                    }
                    IcechunkTestChunk::Virtual(idx, loc, off, len)
                    | IcechunkTestChunk::VirtualEtag(idx, loc, off, len, _) => {
                        let ip = fb.push_u32_vec(idx);
                        let lp = fb.push_str(loc);
                        let mut fields = vec![
                            (0, FbField::Offset(ip)),
                            (2, FbField::U64(*off)),
                            (3, FbField::U64(*len)),
                            (5, FbField::Offset(lp)),
                        ];
                        if let IcechunkTestChunk::VirtualEtag(_, _, _, _, etag) = ch {
                            fields.push((6, FbField::Offset(fb.push_str(etag))));
                        }
                        fb.push_table(7, &fields)
                    }
                })
                .collect();
            let crefs_vec = fb.push_offset_vec(&cref_tabs);
            fb.push_table(
                2,
                &[
                    (0, FbField::Inline(node_id)),
                    (1, FbField::Offset(crefs_vec)),
                ],
            )
        })
        .collect();
    let arrs_vec = fb.push_offset_vec(&arr_tabs);
    let root = fb.push_table(
        2,
        &[(0, FbField::Inline(&id)), (1, FbField::Offset(arrs_vec))],
    );
    wrap_icechunk_binary(FILE_TYPE_MANIFEST, true, &fb.finish(root))
}

/// Build an Icechunk binary snapshot containing a root group and the given arrays.
#[must_use]
pub fn build_icechunk_snapshot(
    snap_id: [u8; 12],
    root_attrs_json: &[u8],
    arrays: &[IcechunkArraySpec],
) -> Vec<u8> {
    use cogzilla_raster::flatbuffers::{FbBuilder, FbField};
    let mut fb = FbBuilder::new();
    let (rp, rud, gt) = (
        fb.push_str("/"),
        fb.push_bytes(root_attrs_json),
        fb.push_table(1, &[]),
    );
    let mut node_tabs = vec![fb.push_table(
        5,
        &[
            (0, FbField::Inline(&[0u8; 8])),
            (1, FbField::Offset(rp)),
            (2, FbField::Offset(rud)),
            (3, FbField::U8(2)), // Group = 2
            (4, FbField::Offset(gt)),
        ],
    )];

    for arr in arrays {
        let dim_bytes: Vec<[u8; 16]> = arr
            .shape
            .iter()
            .map(|&(len, nc)| {
                let mut b = [0u8; 16];
                b[0..8].copy_from_slice(&len.to_le_bytes());
                b[8..12].copy_from_slice(&nc.to_le_bytes());
                b
            })
            .collect();
        let dim_slices: Vec<&[u8]> = dim_bytes.iter().map(|b| b.as_slice()).collect();
        let shape_vec = fb.push_struct_vec(&dim_slices);

        let dn_tabs: Vec<usize> = arr
            .dim_names
            .iter()
            .map(|name| {
                let np = fb.push_str(name);
                fb.push_table(1, &[(0, FbField::Offset(np))])
            })
            .collect();
        let dn_vec = fb.push_offset_vec(&dn_tabs);

        let mr_tabs: Vec<usize> = arr
            .manifests
            .iter()
            .map(|(mid, extents)| {
                let ex_bytes: Vec<[u8; 8]> = extents
                    .iter()
                    .map(|&(from, to)| {
                        let mut b = [0u8; 8];
                        b[0..4].copy_from_slice(&from.to_le_bytes());
                        b[4..8].copy_from_slice(&to.to_le_bytes());
                        b
                    })
                    .collect();
                let ex_slices: Vec<&[u8]> = ex_bytes.iter().map(|b| b.as_slice()).collect();
                let ex_vec = fb.push_struct_vec(&ex_slices);
                fb.push_table(
                    2,
                    &[(0, FbField::Inline(mid)), (1, FbField::Offset(ex_vec))],
                )
            })
            .collect();
        let mr_vec = fb.push_offset_vec(&mr_tabs);

        let arr_data = fb.push_table(
            3,
            &[
                (0, FbField::Offset(shape_vec)),
                (1, FbField::Offset(dn_vec)),
                (2, FbField::Offset(mr_vec)),
            ],
        );
        let (p_str, ud) = (fb.push_str(&arr.path), fb.push_bytes(&arr.zarr_json));
        node_tabs.push(fb.push_table(
            5,
            &[
                (0, FbField::Inline(&arr.node_id)),
                (1, FbField::Offset(p_str)),
                (2, FbField::Offset(ud)),
                (3, FbField::U8(1)), // Array = 1
                (4, FbField::Offset(arr_data)),
            ],
        ));
    }

    let nodes_vec = fb.push_offset_vec(&node_tabs);
    let snap_tab = fb.push_table(
        3,
        &[
            (0, FbField::Inline(&snap_id)),
            (2, FbField::Offset(nodes_vec)),
        ],
    );
    wrap_icechunk_binary(FILE_TYPE_SNAPSHOT, true, &fb.finish(snap_tab))
}

/// Build an Icechunk v2 `repo` metadata file referencing `snaps` and `branches`.
#[must_use]
pub fn build_icechunk_repo_v2(snaps: &[[u8; 12]], branches: &[(&str, u32)]) -> Vec<u8> {
    use cogzilla_raster::flatbuffers::{FbBuilder, FbField};
    let mut fb = FbBuilder::new();
    let snap_tabs: Vec<usize> = snaps
        .iter()
        .map(|sid| fb.push_table(1, &[(0, FbField::Inline(sid))]))
        .collect();
    let snap_vec = fb.push_offset_vec(&snap_tabs);
    let branch_tabs: Vec<usize> = branches
        .iter()
        .map(|(name, idx)| {
            let np = fb.push_str(name);
            fb.push_table(
                2,
                &[
                    (0, FbField::Offset(np)),
                    (1, FbField::Inline(&idx.to_le_bytes())),
                ],
            )
        })
        .collect();
    let branch_vec = fb.push_offset_vec(&branch_tabs);
    let root = fb.push_table(
        5,
        &[
            (2, FbField::Offset(branch_vec)),
            (4, FbField::Offset(snap_vec)),
        ],
    );
    wrap_icechunk_binary(FILE_TYPE_REPO, true, &fb.finish(root))
}

#[cfg(test)]
pub(crate) fn codec(name: &str, configuration: serde_json::Value) -> crate::CodecSpec {
    crate::CodecSpec {
        name: name.into(),
        configuration,
    }
}

#[cfg(test)]
pub(crate) fn little_endian_bytes() -> crate::CodecSpec {
    codec("bytes", serde_json::json!({"endian":"little"}))
}
