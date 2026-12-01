use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use cogzilla_zarr::ZarrError;
use cogzilla_zarr::hierarchy::{FsStore, ZarrStore};
use cogzilla_zarr::icechunk::{IcechunkRef, IcechunkStore};
use icechunk::config::Credentials;
use icechunk::format::{ByteRange, SnapshotId};
use icechunk::repository::VersionInfo;
use icechunk::store::StoreErrorKind;
use icechunk::{Repository, Store, new_local_filesystem_storage};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::RwLock;

type AnyResult<T> = Result<T, Box<dyn Error>>;
type Cogzilla = Result<Arc<IcechunkStore>, ZarrError>;

struct Official {
    store: Store,
    snapshot_id: String,
}

async fn open_official(
    path: &Path,
    reference: &IcechunkRef,
    prefix: Option<&str>,
) -> AnyResult<Official> {
    let storage = new_local_filesystem_storage(path).await?;
    let mut builder = Repository::open(storage);
    if let Some(prefix) = prefix {
        builder = builder.authorize_virtual_chunk_access(
            [(prefix.to_owned(), Some(Credentials::LocalFileSystemAccess))].into(),
        );
    }
    let repo = builder.execute().await?;
    let version = match reference {
        IcechunkRef::Default => VersionInfo::BranchTipRef("main".into()),
        IcechunkRef::Branch(name) => VersionInfo::BranchTipRef(name.clone()),
        IcechunkRef::Tag(name) => VersionInfo::TagRef(name.clone()),
        IcechunkRef::Snapshot(id) => VersionInfo::SnapshotId(SnapshotId::try_from(id.as_str())?),
    };
    let session = repo.readonly_session(&version).await?;
    let snapshot_id = session.snapshot_id().to_string();
    let store = Store::from_session(Arc::new(RwLock::new(session))).await;
    Ok(Official { store, snapshot_id })
}

enum Read {
    Found { bytes: Vec<u8>, sha256: String },
    Missing(String),
    Error { phase: &'static str, text: String },
}

impl Read {
    fn found(bytes: Vec<u8>) -> Self {
        let mut sha256 = String::with_capacity(64);
        for byte in Sha256::digest(&bytes) {
            write!(sha256, "{byte:02x}").unwrap();
        }
        Self::Found { bytes, sha256 }
    }

    fn bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Found { bytes, .. } => Some(bytes),
            _ => None,
        }
    }

    fn sha256(&self) -> Option<&str> {
        match self {
            Self::Found { sha256, .. } => Some(sha256),
            _ => None,
        }
    }

    fn describe(&self, metadata: bool) -> Value {
        match self {
            Self::Found { bytes, sha256 } => json!({
                "state": "found", "length": bytes.len(), "sha256": sha256,
                "raw_metadata": metadata.then(|| String::from_utf8_lossy(bytes)),
            }),
            Self::Missing(text) => json!({"state": "not found", "text": text}),
            Self::Error { phase, text } => json!({"state": "error", "phase": phase, "text": text}),
        }
    }
}

async fn read_cogzilla(opened: &Cogzilla, key: &str) -> Read {
    let store = match opened {
        Ok(store) => store,
        Err(error) => {
            return Read::Error {
                phase: "open",
                text: error.to_string(),
            };
        }
    };
    match store.get(key).await {
        Ok(Some(bytes)) => Read::found(bytes),
        Ok(None) => Read::Missing("Ok(None)".into()),
        Err(error @ ZarrError::NotFound { .. }) => Read::Missing(error.to_string()),
        Err(error) => Read::Error {
            phase: "get",
            text: error.to_string(),
        },
    }
}

async fn read_official(opened: &AnyResult<Official>, key: &str) -> Read {
    let store = match opened {
        Ok(official) => &official.store,
        Err(error) => {
            return Read::Error {
                phase: "open",
                text: error.to_string(),
            };
        }
    };
    match store.get(key, &ByteRange::ALL).await {
        Ok(bytes) => Read::found(bytes.to_vec()),
        Err(error) if matches!(error.kind(), StoreErrorKind::NotFound(_)) => {
            Read::Missing(error.to_string())
        }
        Err(error) => Read::Error {
            phase: "get",
            text: error.to_string(),
        },
    }
}

#[derive(Clone, Copy)]
enum ExpectedKey<'a> {
    Metadata { sha256: &'a str, json: &'a Value },
    Chunk(&'a str),
    Absent,
}

impl ExpectedKey<'_> {
    fn matches(self, read: &Read, parsed: Option<&Value>) -> bool {
        match self {
            Self::Metadata { json, .. } => parsed == Some(json),
            Self::Chunk(sha256) => read.sha256() == Some(sha256),
            Self::Absent => matches!(read, Read::Missing(_)),
        }
    }

    fn describe(self) -> Value {
        match self {
            Self::Metadata { sha256, json } => json!({"sha256": sha256, "json": json}),
            Self::Chunk(sha256) => json!({"sha256": sha256}),
            Self::Absent => json!({"state": "absent"}),
        }
    }
}

fn string_field<'a>(row: &'a Value, name: &str) -> AnyResult<&'a str> {
    row[name]
        .as_str()
        .ok_or_else(|| format!("expected string field {name:?}").into())
}

fn dimensions(value: &Value) -> AnyResult<Vec<u64>> {
    value
        .as_array()
        .ok_or("expected a dimension list")?
        .iter()
        .map(|dim| {
            dim.as_u64()
                .ok_or_else(|| "expected an unsigned dimension".into())
        })
        .collect()
}

fn expected_keys(reference: &Value) -> AnyResult<BTreeMap<String, ExpectedKey<'_>>> {
    let mut keys = BTreeMap::new();
    for (key, expected) in reference["metadata"]
        .as_object()
        .ok_or("expected metadata object")?
    {
        keys.insert(
            key.clone(),
            ExpectedKey::Metadata {
                sha256: string_field(expected, "sha256")?,
                json: expected.get("json").ok_or("expected parsed metadata")?,
            },
        );
    }
    for array in reference["arrays"]
        .as_array()
        .ok_or("expected array list")?
    {
        let path = string_field(array, "path")?;
        for (key, expected) in array["chunks"].as_object().ok_or("expected chunk object")? {
            keys.insert(
                key.clone(),
                ExpectedKey::Chunk(string_field(expected, "sha256")?),
            );
        }
        let shape = dimensions(&array["shape"])?;
        let chunk_shape = dimensions(array.get("shard_shape").unwrap_or(&array["chunk_shape"]))?;
        if shape.len() != chunk_shape.len() || chunk_shape.contains(&0) {
            return Err(format!("invalid chunk grid for {path:?}").into());
        }
        let grid: Vec<_> = shape
            .iter()
            .zip(chunk_shape)
            .map(|(dim, chunk)| dim.div_ceil(chunk))
            .collect();
        let size = grid
            .iter()
            .try_fold(1_u64, |total, axis| total.checked_mul(*axis))
            .ok_or("chunk grid size overflow")?;
        let mut coords = vec![0; grid.len()];
        let prefix = if path.is_empty() {
            "c".to_owned()
        } else {
            format!("{path}/c")
        };
        for mut index in 0..size {
            for (coord, axis) in coords.iter_mut().zip(&grid).rev() {
                *coord = index % axis;
                index /= axis;
            }
            let mut key = prefix.clone();
            for coord in &coords {
                key.push('/');
                key.push_str(&coord.to_string());
            }
            keys.entry(key).or_insert(ExpectedKey::Absent);
        }
    }
    Ok(keys)
}

fn byte_offset(left: &[u8], right: &[u8]) -> Option<usize> {
    left.iter()
        .zip(right)
        .position(|(a, b)| a != b)
        .or_else(|| (left.len() != right.len()).then(|| left.len().min(right.len())))
}

#[derive(Default)]
struct Counts {
    equal: usize,
    differ: usize,
    only_cogzilla: usize,
    only_icechunk: usize,
    absent_equal: usize,
    metadata_raw_equal: usize,
    metadata_raw_differ: usize,
    metadata_raw_unavailable: usize,
    cogzilla_metadata_hash_differ: usize,
    icechunk_metadata_hash_differ: usize,
}

async fn compare_ref(
    path: &Path,
    case: &str,
    row: &Value,
    prefix: Option<&str>,
) -> AnyResult<bool> {
    let kind = string_field(row, "kind")?;
    let name = string_field(row, "name")?;
    let reference = match kind {
        "branch" => IcechunkRef::Branch(name.into()),
        "tag" => IcechunkRef::Tag(name.into()),
        "snapshot_id" => IcechunkRef::Snapshot(name.into()),
        _ => return Err(format!("unexpected ref kind {kind:?}").into()),
    };
    let expected_id = string_field(row, "snapshot_id")?;
    let mut keys = expected_keys(row)?;
    let cogzilla = IcechunkStore::open(Arc::new(FsStore::new(path)), &reference).await;
    let icechunk = open_official(path, &reference, prefix).await;
    let cog_id = cogzilla.as_ref().ok().map(|store| store.snapshot_id());
    let ice_id = icechunk
        .as_ref()
        .ok()
        .map(|official| official.snapshot_id.as_str());
    let snapshot_id_equal = cog_id == Some(expected_id) && ice_id == Some(expected_id);
    let mut unexpected_nodes = Vec::new();
    let mut missing_nodes = Vec::new();
    if let Ok(store) = &cogzilla {
        let hierarchy = store.hierarchy();
        let metadata_keys = hierarchy
            .nodes
            .keys()
            .map(|node| {
                if node.is_empty() {
                    "zarr.json".into()
                } else {
                    format!("{node}/zarr.json")
                }
            })
            .collect::<std::collections::BTreeSet<_>>();
        for (key, expected) in &keys {
            if matches!(expected, ExpectedKey::Metadata { .. }) && !metadata_keys.contains(key) {
                missing_nodes.push(key.clone());
            }
        }
        for key in metadata_keys {
            if !keys.contains_key(&key) {
                unexpected_nodes.push(key.clone());
                keys.insert(key, ExpectedKey::Absent);
            }
        }
    }

    let mut counts = Counts::default();
    let mut details = Vec::new();
    for (key, expected) in &keys {
        let cog = read_cogzilla(&cogzilla, key).await;
        let ice = read_official(&icechunk, key).await;
        let metadata = *key == "zarr.json" || key.ends_with("/zarr.json");
        let both_bytes = cog.bytes().zip(ice.bytes());
        let raw_equal = both_bytes.map(|(left, right)| left == right);
        let mut metadata_hash_differ = false;
        let mut parse = (None, None);
        if metadata {
            match raw_equal {
                Some(true) => counts.metadata_raw_equal += 1,
                Some(false) => counts.metadata_raw_differ += 1,
                None => counts.metadata_raw_unavailable += 1,
            }
            if let ExpectedKey::Metadata { sha256, .. } = expected {
                if cog.sha256().is_some_and(|digest| digest != *sha256) {
                    counts.cogzilla_metadata_hash_differ += 1;
                    metadata_hash_differ = true;
                }
                if ice.sha256().is_some_and(|digest| digest != *sha256) {
                    counts.icechunk_metadata_hash_differ += 1;
                    metadata_hash_differ = true;
                }
            }
            parse = (
                cog.bytes().map(serde_json::from_slice::<Value>),
                ice.bytes().map(serde_json::from_slice::<Value>),
            );
        }
        let parsed_cog = parse.0.as_ref().and_then(|value| value.as_ref().ok());
        let parsed_ice = parse.1.as_ref().and_then(|value| value.as_ref().ok());
        let cog_match = expected.matches(&cog, parsed_cog);
        let ice_match = expected.matches(&ice, parsed_ice);
        let readers_equal = if both_bytes.is_some() && metadata {
            parsed_cog.is_some() && parsed_cog == parsed_ice
        } else {
            raw_equal == Some(true) || matches!((&cog, &ice), (Read::Missing(_), Read::Missing(_)))
        };
        let difference = match (cog.bytes().is_some(), ice.bytes().is_some()) {
            (true, false) => {
                counts.only_cogzilla += 1;
                Some("only cogzilla")
            }
            (false, true) => {
                counts.only_icechunk += 1;
                Some("only icechunk")
            }
            _ if readers_equal && cog_match && ice_match => {
                counts.equal += 1;
                if matches!(expected, ExpectedKey::Absent) {
                    counts.absent_equal += 1;
                }
                // Formatting-only metadata differences (key order, whitespace) are counted in
                // the RESULT line but are not reported as a difference.
                let _ = metadata_hash_differ;
                None
            }
            _ => {
                counts.differ += 1;
                Some("differ")
            }
        };
        if let Some(difference) = difference {
            let offset = both_bytes.and_then(|(left, right)| byte_offset(left, right));
            details.push(json!({
                "case": case, "kind": kind, "ref": name, "key": key, "difference": difference,
                "byte_offset": offset,
                "cogzilla_byte": offset.and_then(|i| cog.bytes()?.get(i)).copied(),
                "icechunk_byte": offset.and_then(|i| ice.bytes()?.get(i)).copied(),
                "cogzilla": cog.describe(metadata), "icechunk": ice.describe(metadata),
                "python": expected.describe(),
                "cogzilla_matches_python": cog_match, "icechunk_matches_python": ice_match,
                "cogzilla_json_error": parse.0.and_then(Result::err).map(|e| e.to_string()),
                "icechunk_json_error": parse.1.and_then(Result::err).map(|e| e.to_string()),
            }));
        }
    }
    let first: Vec<_> = details
        .iter()
        .take(3)
        .map(|detail| json!({"key": detail["key"], "byte_offset": detail["byte_offset"]}))
        .collect();
    println!(
        "RESULT {}",
        json!({
            "case": case, "kind": kind, "ref": name, "commit": row["commit"],
            "keys": keys.len(), "equal": counts.equal, "differ": counts.differ,
            "only_cogzilla": counts.only_cogzilla, "only_icechunk": counts.only_icechunk,
            "absent_equal": counts.absent_equal, "first_differences": first,
            "metadata_raw_equal": counts.metadata_raw_equal,
            "metadata_raw_differ": counts.metadata_raw_differ,
            "metadata_raw_unavailable": counts.metadata_raw_unavailable,
            "cogzilla_metadata_hash_differ": counts.cogzilla_metadata_hash_differ,
            "icechunk_metadata_hash_differ": counts.icechunk_metadata_hash_differ,
            "snapshot_id_equal": snapshot_id_equal,
            "python_snapshot_id": expected_id, "cogzilla_snapshot_id": cog_id, "icechunk_snapshot_id": ice_id,
            "cogzilla_open_error": cogzilla.as_ref().err().map(ToString::to_string),
            "icechunk_open_error": icechunk.as_ref().err().map(ToString::to_string),
            "unexpected_cogzilla_nodes": unexpected_nodes,
        "missing_cogzilla_nodes": missing_nodes,
        })
    );
    for detail in &details {
        println!("KEY {detail}");
    }
    Ok(details.is_empty()
        && snapshot_id_equal
        && unexpected_nodes.is_empty()
        && missing_nodes.is_empty())
}

async fn negative_probe(path: &Path, check: &str, reference: IcechunkRef, key: Option<&str>) {
    let cog = IcechunkStore::open(Arc::new(FsStore::new(path)), &reference).await;
    let ice = open_official(path, &reference, None).await;
    let cog_open = match &cog {
        Ok(store) => json!({"state": "success", "snapshot_id": store.snapshot_id()}),
        Err(error) => json!({"state": "error", "text": error.to_string()}),
    };
    let ice_open = match &ice {
        Ok(official) => json!({"state": "success", "snapshot_id": official.snapshot_id}),
        Err(error) => json!({"state": "error", "text": error.to_string()}),
    };
    let (cog_read, ice_read) = match key {
        Some(key) => (
            read_cogzilla(&cog, key).await.describe(false),
            read_official(&ice, key).await.describe(false),
        ),
        None => (Value::Null, Value::Null),
    };
    println!(
        "NEGATIVE {}",
        json!({
            "check": check, "ref": reference.cache_key_suffix(), "key": key,
            "cogzilla_open": cog_open, "icechunk_open": ice_open,
            "cogzilla_get": cog_read, "icechunk_get": ice_read,
        })
    );
}

fn copy_tree(source: &Path, destination: &Path) -> std::io::Result<()> {
    fs::create_dir(destination)?;
    for item in fs::read_dir(source)? {
        let item = item?;
        let copied = destination.join(item.file_name());
        if item.file_type()?.is_dir() {
            copy_tree(&item.path(), &copied)?;
        } else {
            fs::copy(item.path(), copied)?;
        }
    }
    Ok(())
}

async fn truncated_manifest(root: &Path, copy: &Path) -> AnyResult<()> {
    copy_tree(&root.join("sharded"), copy)?;
    let manifests = fs::read_dir(copy.join("manifests"))?.collect::<Result<Vec<_>, _>>()?;
    let [entry] = manifests.as_slice() else {
        return Err(
            "truncation probe requires the sharded case to have exactly one manifest".into(),
        );
    };
    let file = fs::OpenOptions::new().write(true).open(entry.path())?;
    let length = file.metadata()?.len();
    file.set_len(length / 2)?;
    println!(
        "TRUNCATE {}",
        json!({
            "case": "sharded", "file": entry.file_name().to_string_lossy(),
            "original_length": length, "truncated_length": length / 2,
        })
    );
    negative_probe(
        copy,
        "truncated manifest",
        IcechunkRef::Branch("main".into()),
        Some("sharded/c/0/0"),
    )
    .await;
    Ok(())
}

async fn negative_checks(root: &Path) -> AnyResult<()> {
    let basic = root.join("basic");
    let absent = "00000000000000000000";
    if basic.join("snapshots").join(absent).try_exists()? {
        return Err("negative-check snapshot ID exists".into());
    }
    for (check, reference) in [
        (
            "missing branch",
            IcechunkRef::Branch("does-not-exist".into()),
        ),
        ("missing tag", IcechunkRef::Tag("does-not-exist".into())),
        ("missing snapshot", IcechunkRef::Snapshot(absent.into())),
    ] {
        negative_probe(&basic, check, reference, None).await;
    }
    let temp = std::env::temp_dir().join(format!("icechunk-oracle-{}", std::process::id()));
    fs::create_dir(&temp)?;
    let result = truncated_manifest(root, &temp.join("sharded")).await;
    fs::remove_dir_all(temp)?;
    result
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> AnyResult<ExitCode> {
    let mut args = std::env::args_os().skip(1);
    let out_dir = args
        .next()
        .filter(|_| args.next().is_none())
        .ok_or("usage: icechunk-oracle <out_dir>")?;
    let root = Path::new(&out_dir);
    let mut paths = Vec::new();
    for dir in fs::read_dir(root)? {
        let dir = dir?;
        if dir.file_type()?.is_dir() && dir.path().join("expected.json").try_exists()? {
            paths.push(dir.path());
        }
    }
    if paths.is_empty() {
        return Err(format!("no cases with expected.json in {}", root.display()).into());
    }
    paths.sort();
    let mut all_equal = true;
    for path in paths {
        let case = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or("expected UTF-8 case name")?;
        let expectation: Value =
            serde_json::from_reader(fs::File::open(path.join("expected.json"))?)?;
        let prefix = expectation["virtual_url_prefix"].as_str();
        for reference in expectation["refs"].as_array().ok_or("expected ref list")? {
            all_equal &= compare_ref(&path, case, reference, prefix).await?;
        }
    }
    negative_checks(root).await?;
    Ok(if all_equal {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
