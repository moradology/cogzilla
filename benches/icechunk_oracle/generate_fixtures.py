#!/usr/bin/env python3
"""Write Icechunk fixtures and hash the encoded keys from read-only Python sessions."""

import argparse
import asyncio
import hashlib
import itertools
import json
from importlib.metadata import version
from pathlib import Path

import icechunk as ic
import numpy as np
import zarr
from zarr.core.buffer import default_buffer_prototype


def create_repo(path, **options):
    path.mkdir()
    return ic.Repository.create(ic.local_filesystem_storage(str(path)), **options)


def array(group, name, shape, chunks, dtype, *, compressors=None, **options):
    return group.create_array(
        name, shape=shape, chunks=chunks, dtype=dtype, compressors=compressors, **options
    )


def basic(path):
    repo = create_repo(path)
    session = repo.writable_session("main")
    root = zarr.group(store=session.store, zarr_format=3)
    rng = np.random.default_rng(10601)
    array(
        root, "floats", (64, 64), (16, 16), "float32",
        compressors=[zarr.codecs.ZstdCodec(level=3)],
    )[:] = rng.random((64, 64), dtype=np.float32)
    array(root, "ints", (32, 32), (16, 16), "int16")[:] = rng.integers(
        1, 30000, size=(32, 32), dtype=np.int16
    )
    session.commit("basic")
    return repo


def history(path):
    repo = create_repo(path)
    session = repo.writable_session("main")
    root = zarr.group(store=session.store, zarr_format=3)
    array(root, "updated", (32, 32), (16, 16), "int16")[:] = 1
    array(root, "removed", (16, 16), (16, 16), "int16")[:] = 2
    commit1 = session.commit("main 1")

    session = repo.writable_session("main")
    root = zarr.open_group(store=session.store, mode="r+", zarr_format=3)
    root["updated"][:16, :] = 3
    commit2 = session.commit("main 2")
    repo.create_tag("second", commit2)

    session = repo.writable_session("main")
    root = zarr.open_group(store=session.store, mode="r+", zarr_format=3)
    del root["removed"]
    array(root, "added", (16, 16), (16, 16), "int16")[:] = 4
    session.commit("main 3")

    repo.create_branch("side", commit1)
    session = repo.writable_session("side")
    root = zarr.open_group(store=session.store, mode="r+", zarr_format=3)
    root["updated"][16:, :] = 5
    session.commit("side 1")
    return repo


def inline_and_stored(path):
    repo = create_repo(path, config=ic.RepositoryConfig(inline_chunk_threshold_bytes=384))
    session = repo.writable_session("main")
    root = zarr.group(store=session.store, zarr_format=3)
    array(root, "inline", (32, 32), (16, 16), "uint8")[:] = 17
    array(root, "stored", (32, 32), (16, 16), "int16")[:] = 1700
    session.commit("inline and stored")
    return repo


def nested(path):
    repo = create_repo(path)
    session = repo.writable_session("main")
    root = zarr.group(store=session.store, zarr_format=3)
    level1 = root.create_group("level1")
    level2 = level1.create_group("level2")
    level3 = level2.create_group("level3")
    array(level1, "line", (64,), (16,), "int16")[:] = np.arange(1, 65, dtype=np.int16)
    array(level2, "cube", (2, 32, 32), (1, 16, 16), "int16")[:] = 6
    array(
        level3, "tensor", (2, 2, 16, 32), (1, 1, 16, 16), "int16",
        attributes={"título": "café 雪", "labels": ["東京", "🧊"]},
    )[:] = 7
    array(level3, "empty", (32, 32), (16, 16), "int16", fill_value=-9)
    session.commit("nested")
    return repo


def split_manifest(path):
    from icechunk.config import ManifestConfig, ManifestSplitCondition
    from icechunk.config import ManifestSplitDimCondition, ManifestSplittingConfig

    splitting = ManifestSplittingConfig.from_dict(
        {ManifestSplitCondition.AnyArray(): {ManifestSplitDimCondition.Any(): 16}}
    )
    repo = create_repo(path, config=ic.RepositoryConfig(manifest=ManifestConfig(splitting=splitting)))
    session = repo.writable_session("main")
    root = zarr.group(store=session.store, zarr_format=3)
    array(root, "tiles", (128, 128), (2, 2), "int16")[:] = np.arange(
        1, 128 * 128 + 1, dtype=np.int16
    ).reshape(128, 128)
    session.commit("split manifest")
    return repo


def virtual(path):
    from icechunk import credentials, storage

    data_dir = path.with_name("virtual_files")
    data_dir.mkdir()
    prefix = data_dir.as_uri() + "/"
    config = ic.RepositoryConfig()
    config.set_virtual_chunk_container(
        ic.VirtualChunkContainer(prefix, storage.local_filesystem_store(str(data_dir)))
    )
    repo = create_repo(
        path, config=config, authorize_virtual_chunk_access={prefix: credentials.LocalFileSystemAccess}
    )
    session = repo.writable_session("main")
    root = zarr.group(store=session.store, zarr_format=3)
    array(
        root, "ranged", (32, 32), (16, 16), "int16",
        serializer=zarr.codecs.BytesCodec(endian="little"),
    )
    data_path = data_dir / "chunks.bin"
    specs = []
    with data_path.open("xb") as data:
        for number, index in enumerate(itertools.product(range(2), repeat=2), 1):
            data.write(b"between chunks\n")
            offset = data.tell()
            chunk = np.full((16, 16), number, dtype="<i2").tobytes()
            data.write(chunk)
            specs.append(ic.VirtualChunkSpec(list(index), data_path.as_uri(), offset, len(chunk)))
    failures = session.store.set_virtual_refs("/ranged", specs, validate_containers=True)
    if failures is not None:
        raise RuntimeError(f"virtual references rejected: {failures}")
    session.commit("virtual ranges")
    return repo


def sharded(path):
    repo = create_repo(path)
    session = repo.writable_session("main")
    root = zarr.group(store=session.store, zarr_format=3)
    array(root, "sharded", (64, 64), (16, 16), "int16", shards=(32, 32))[:] = np.arange(
        1, 64 * 64 + 1, dtype=np.int16
    ).reshape(64, 64)
    session.commit("sharded")
    return repo


def array_summary(path, metadata):
    encoding = metadata["chunk_key_encoding"]
    if encoding != {"name": "default", "configuration": {"separator": "/"}}:
        raise ValueError(f"unexpected chunk key encoding for {path}: {encoding}")
    grid = metadata["chunk_grid"]
    if grid["name"] != "regular":
        raise ValueError(f"unexpected chunk grid for {path}: {grid}")
    summary = {
        "path": path,
        "shape": metadata["shape"],
        "chunk_shape": grid["configuration"]["chunk_shape"],
        "dtype": metadata["data_type"],
        "chunks": {},
    }
    for codec in metadata["codecs"]:
        if codec["name"] == "sharding_indexed":
            summary["shard_shape"] = summary["chunk_shape"]
            summary["chunk_shape"] = codec["configuration"]["chunk_shape"]
    return summary


async def capture_ref(repo, kind, name, snapshot):
    session = await repo.readonly_session_async(**{kind: name})
    if session.snapshot_id != snapshot.id:
        raise RuntimeError(f"{kind} {name} resolved to {session.snapshot_id}, expected {snapshot.id}")
    store = session.store
    keys = sorted([key async for key in store.list()])
    metadata = {}
    arrays = {}
    chunk_keys = []
    prototype = default_buffer_prototype()
    for key in keys:
        if key != "zarr.json" and not key.endswith("/zarr.json"):
            chunk_keys.append(key)
            continue
        raw = (await store.get(key, prototype)).to_bytes()
        doc = json.loads(raw)
        metadata[key] = {"sha256": hashlib.sha256(raw).hexdigest(), "json": doc}
        if doc["node_type"] == "array":
            path = key.removesuffix("zarr.json").rstrip("/")
            arrays[path] = array_summary(path, doc)

    for key in chunk_keys:
        path, separator, coords = key.rpartition("/c/")
        if not separator:
            raise ValueError(f"unexpected chunk key: {key}")
        raw = (await store.get(key, prototype)).to_bytes()
        indices = tuple(int(index) for index in coords.split("/"))
        chunk_type = await session.chunk_type_async("/" + path, indices)
        # The Python 1.x enum names are uppercase and 2.x uses lowercase.
        placement = str(chunk_type).rsplit(".", 1)[-1].lower()
        placement = {"inline": "inline", "native": "stored", "virtual": "virtual"}[placement]
        arrays[path]["chunks"][key] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "kind": placement,
        }

    return {
        "kind": kind,
        "name": name,
        "snapshot_id": session.snapshot_id,
        "parent_snapshot_id": snapshot.parent_id,
        "commit": snapshot.message,
        "written_at": snapshot.written_at.isoformat(),
        "metadata": metadata,
        "arrays": list(arrays.values()),
    }


async def capture_refs(repo):
    refs = []
    snapshots = {}
    for kind, names in (("branch", repo.list_branches()), ("tag", repo.list_tags())):
        for name in sorted(names):
            ancestry = list(repo.ancestry(**{kind: name}))
            snapshots.update((snapshot.id, snapshot) for snapshot in ancestry)
            refs.append(await capture_ref(repo, kind, name, ancestry[0]))
    for snapshot in sorted(snapshots.values(), key=lambda item: item.written_at):
        refs.append(await capture_ref(repo, "snapshot_id", snapshot.id, snapshot))
    return refs


def write_case(out_dir, writer, package_version, major):
    name = writer.__name__ + ("_v1" if major == 1 else "")
    path = out_dir / name
    repo = writer(path)
    refs = asyncio.run(capture_refs(repo))
    manifests = sorted(file for file in (path / "manifests").iterdir() if file.is_file())
    snapshots = sorted(file for file in (path / "snapshots").iterdir() if file.is_file())
    for file in snapshots + manifests:
        with file.open("rb") as handle:
            header = handle.read(39)
        if not header.startswith("ICE🧊CHUNK".encode()) or header[36] != major:
            raise ValueError(f"unexpected Icechunk format header in {file}")
    if writer is split_manifest and len(manifests) <= 1:
        raise RuntimeError(f"split_manifest wrote only {len(manifests)} manifest files")
    if writer in (inline_and_stored, virtual):
        expected_kinds = (
            {"inline": "inline", "stored": "stored"}
            if writer is inline_and_stored else {"ranged": "virtual"}
        )
        main = next(ref for ref in refs if ref["kind"] == "branch" and ref["name"] == "main")
        for item in main["arrays"]:
            observed = {chunk["kind"] for chunk in item["chunks"].values()}
            if len(item["chunks"]) != 4 or observed != {expected_kinds[item["path"]]}:
                raise RuntimeError(f"unexpected chunk placement for {item['path']}: {observed}")
    expected = {
        "icechunk_version": package_version,
        "format_version": major,
        "manifest_files": len(manifests),
        "refs": refs,
    }
    if writer is virtual:
        expected["virtual_url_prefix"] = (out_dir / "virtual_files").as_uri() + "/"
    with (path / "expected.json").open("x", encoding="utf-8") as handle:
        json.dump(expected, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
    print(f"{name}: format {major}, {len(refs)} refs, {len(manifests)} manifest files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    out_dir = parser.parse_args().out_dir.resolve()
    package_version = version("icechunk")
    major = int(package_version.split(".")[0])
    if major not in (1, 2):
        parser.error(f"Icechunk 1.x or 2.x is required, found {package_version}")
    out_dir.mkdir(parents=True, exist_ok=True)
    writers = [basic, history, inline_and_stored, nested]
    if major == 2:
        writers.extend([split_manifest, virtual, sharded])
    print(f"icechunk={package_version} zarr={version('zarr')} numpy={version('numpy')}", flush=True)
    for writer in writers:
        write_case(out_dir, writer, package_version, major)


if __name__ == "__main__":
    main()
