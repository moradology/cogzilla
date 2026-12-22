#!/usr/bin/env python3
"""Exercise independent Cargo feature sets and a downstream public API consumer."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def matrix():
    metadata = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]
        )
    )
    wave = metadata["metadata"]["publish"]["waves"]["standalone"]
    for package in metadata["packages"]:
        name = package["name"]
        if name not in wave:
            continue
        run("check", "--lib", "-p", name)
        if package["features"].get("default"):
            run("check", "--lib", "-p", name, "--no-default-features")
    for suffix, features in [
        ("raster", "geojson"),
        ("proj", "projjson"),
        ("codec", "all-pure"),
        ("kernel", "jpeg-encode"),
        ("kernel", "full-codecs,vector,expr-vm"),
        ("tiff", "full-codecs,writer"),
        ("zarr", "brotli,pcodec"),
        ("catalog", "brotli"),
        ("catalog", "parquet,brotli,native-io"),
    ]:
        run(
            "check",
            "--lib",
            "-p",
            "cogzilla-" + suffix,
            "--no-default-features",
            "--features",
            features,
        )
    for package, features, forbidden in [
        ("catalog", "brotli", {"parqour"}),
        (
            "tiler",
            "native-io",
            {"cogzilla-zarr", "cogzilla-pmtiles", "cogzilla-catalog", "parqour"},
        ),
        ("kernel", "jpeg-encode", {"mozjpeg"}),
    ]:
        output = subprocess.check_output(
            [
                "cargo",
                "tree",
                "--locked",
                "--edges",
                "normal",
                "--prefix",
                "none",
                "-p",
                "cogzilla-" + package,
                "--no-default-features",
                "--features",
                features,
            ],
            text=True,
        )
        unexpected = forbidden.intersection(
            line.split()[0] for line in output.splitlines() if line
        )
        if unexpected:
            raise SystemExit(f"{package}/{features} pulled in {sorted(unexpected)}")


def run(*args):
    cmd = ["cargo", *args, "--locked"]
    print("+", *cmd, flush=True)
    subprocess.run(cmd, check=True)


def consumer(root):
    # Keep the smoke test outside the workspace, including its dev-dependencies.
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copyfile(root / "Cargo.lock", work / "Cargo.lock")
        shutil.copyfile(ROOT / "scripts/breakout_consumer.rs", work / "main.rs")
        deps = []
        for name in ("raster", "kernel", "zonal"):
            crate = "cogzilla-" + name
            path = json.dumps(str(root / "crates" / crate))
            features = '["vector", "expr-vm"]' if name == "kernel" else "[]"
            deps.append(
                f"{crate} = {{ path = {path}, default-features = false, features = {features} }}"
            )
        manifest = work / "Cargo.toml"
        manifest.write_text(
            """[workspace]
[package]
name = "breakout-consumer"
version = "0.0.0"
edition = "2024"
[[bin]]
name = "consumer"
path = "main.rs"
[dependencies]
"""
            + "\n".join(deps)
            + "\n"
        )
        # Cargo prunes unused workspace entries and adds the synthetic root.
        subprocess.run(
            ["cargo", "run", "--offline", "--manifest-path", str(manifest)],
            cwd=root,
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--consumer-only",
        type=Path,
        metavar="CHECKOUT",
        help="run just the application against a prefetched checkout",
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.consumer_only is None:
        matrix()
        # The matrix does not build every dependency of the offline consumer.
        run("fetch")
    consumer((args.consumer_only or ROOT).resolve())
