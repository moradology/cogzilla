#!/usr/bin/env python3
"""v0.15 real-cloud I/O benchmark: cogzilla (coalesce 0 / 3 ms) vs TiTiler 2.5 on public anonymous S3/HTTPS data.

Per workload, per trial, per variant (variant order rotated each trial), a FRESH server process with every cache off
(--tile-cache-mb 0 --disk-cache-mb 0, empty disk-cache dir) serves a cold 4x4 viewport (16 concurrent tiles, HTTP 200
required) and then an 8-tile pan (the two columns to the right of the viewport). Records wall-clock ms, cogzilla /stats
deltas (remote_range_requests, remote_bytes_fetched), process-tree RSS (idle, peak, post-pan) and CPU-seconds under load.
No credentials: AWS_NO_SIGN_REQUEST=YES. Needs network on the benchmark box; run on thales, not the Mac.
Requires the v015_bench_suite.py deps: mercantile psutil numpy httpx titiler.core titiler.xarray uvicorn.
"""
from __future__ import annotations

import argparse, json, os, shutil, sys, tempfile, time
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v015_bench_suite import ROOT, Server, RssSampler, burst, order, summarize, tile_url  # noqa: E402

S2 = "s3://sentinel-cogs/sentinel-s2-l2a-cogs/13/T/EE/2024/9/S2A_13TEE_20240929_0_L2A"
S2_BBOX, DEM_BBOX = (-104.90, 39.75, -103.85, 40.55), (-105.90, 39.10, -105.10, 39.90)
DEM_RESCALE = "rescale=1500,4300&colormap_name=terrain"
ERA5 = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/1959-2022-full_37-1h-0p25deg-chunk-1.zarr-v2"
GFS = "https://data.dynamical.org/noaa/gfs/forecast/latest.zarr"
AEF = "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/tge-labs/aef-mosaic"
ERA5_SEL = quote("time=nearest::2020-01-01T00:00:00", safe="")
GFS_SEL = "&".join(f"sel={quote(s, safe='')}" for s in ("init_time=nearest::2026-12-06T00:00:00", "lead_time=0"))
AEF_SEL = "sel=time=2024&sel=band=A00"

# name -> (source, ext, query, bbox, zoom, route, titiler_runs)
WORKLOADS = {
    "s2_b08": (f"{S2}/B08.tif", "png", "rescale=0,5000&colormap_name=viridis", S2_BBOX, 11, "cog", True),
    "s2_tci": (f"{S2}/TCI.tif", "jpg", "", S2_BBOX, 11, "cog", True),
    "dem_3dep": ("s3://prd-tnm/StagedProducts/Elevation/13/TIFF/current/n40w106/USGS_13_n40w106.tif", "png",
                 DEM_RESCALE, DEM_BBOX, 11, "cog", True),
    "dem_cop30": ("s3://copernicus-dem-30m/Copernicus_DSM_COG_10_N39_00_W106_00_DEM/"
                  "Copernicus_DSM_COG_10_N39_00_W106_00_DEM.tif", "png", DEM_RESCALE + "&resampling=bilinear",
                  DEM_BBOX, 11, "cog", True),
    "zarr_v2_arco_era5": (ERA5, "png", f"variable=2m_temperature&sel={ERA5_SEL}&rescale=240,315&colormap_name=viridis",
                          (-115.0, 28.0, -75.0, 48.0), 4, "zarr", True),
    "zarr_v3_aef": (AEF, "png", f"variable=embeddings&{AEF_SEL}&rescale=-127,127&colormap_name=viridis",
                    S2_BBOX, 12, "zarr", True),
    "zarr_v3_gfs": (GFS, "png", f"variable=temperature_2m&{GFS_SEL}&rescale=-25,40&colormap_name=rdylbu_r",
                    (-115.0, 28.0, -75.0, 48.0), 4, "zarr", False),
}
# Shared by every server: anonymous access only.
CLOUD_ENV = {"AWS_NO_SIGN_REQUEST": "YES", "AWS_REGION": "us-west-2", "AWS_EC2_METADATA_DISABLED": "true"}
VARIANTS = [("cogzilla_c0", "cogzilla", {"COGZILLA_RANGE_COALESCE_MS": "0", "COGZILLA_GPU_POLICY": "never", "COGZILLA_ZARR_MAX_CHUNKS_PER_REQUEST": "2048"}),
            ("cogzilla_c3", "cogzilla", {"COGZILLA_RANGE_COALESCE_MS": "3", "COGZILLA_GPU_POLICY": "never", "COGZILLA_ZARR_MAX_CHUNKS_PER_REQUEST": "2048"}),
            ("titiler", "titiler", {})]


def blocks(bbox, z: int):
    """(4x4 viewport, 8-tile pan): a 6x4 block centred on the bbox centre; pan = its two right-hand columns."""
    import mercantile
    c = mercantile.tile((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2, z)
    x0, y0 = c.x - 3, c.y - 2
    blk = [mercantile.Tile(x0 + i, y0 + j, z) for i in range(6) for j in range(4)]
    return [t for t in blk if t.x < x0 + 4], [t for t in blk if t.x >= x0 + 4]


def stats(base: str) -> dict:
    import httpx
    return httpx.get(f"{base}/stats", timeout=5).json()


def run_one(args, kind: str, env: dict, urls) -> dict:
    """One fresh server -> viewport burst then pan burst; returns the raw measurements."""
    disk = tempfile.mkdtemp(prefix="cogzilla-disk-")  # wiped disk-cache dir, in case the tier is ever enabled
    try:
        srv = Server(kind, args, workers=10, env={**CLOUD_ENV, **env, "COGZILLA_DISK_CACHE_DIR": disk})
        if kind == "cogzilla": srv.cmd += ["--disk-cache-mb", "0"]
        with srv:
            view, pan = urls(srv.base)
            rss_idle, cpu0 = srv.rss_mib(), srv.cpu_s()
            st = [stats(srv.base)] if kind == "cogzilla" else None
            out = {}
            with RssSampler(srv) as rs:
                for phase, batch in (("viewport", view), ("pan", pan)):
                    out[f"{phase}_ms"] = burst(batch)  # raises unless all 16/8 are HTTP 200 with a body
                    if st is not None:
                        st.append(stats(srv.base))
                        out[f"{phase}_range_requests"] = st[-1]["remote_range_requests"] - st[-2]["remote_range_requests"]
                        out[f"{phase}_bytes"] = st[-1]["remote_bytes_fetched"] - st[-2]["remote_bytes_fetched"]
            out.update(rss_idle_mib=rss_idle, rss_peak_mib=rs.peak, rss_post_pan_mib=srv.rss_mib(), cpu_s=srv.cpu_s() - cpu0)
            return out
    finally:
        shutil.rmtree(disk, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--out", type=Path, default=ROOT / "benches/results/v0.15-thales/real_cloud_io.json")
    ap.add_argument("--cogzilla-bin", type=Path, default=ROOT / "target/release/cogzilla-server")
    ap.add_argument("--python", type=Path, default=ROOT / "benches/.venv/bin/python")
    ap.add_argument("--workloads", default="all", help=f"all or comma-separated of: {','.join(WORKLOADS)}")
    args = ap.parse_args()
    names = list(WORKLOADS) if args.workloads == "all" else [w.strip() for w in args.workloads.split(",")]
    if bad := [w for w in names if w not in WORKLOADS]: ap.error(f"unknown workload(s): {bad}")
    if not args.cogzilla_bin.exists(): ap.error(f"cogzilla binary not found: {args.cogzilla_bin}")
    jpath, args.out = args.out, args.out.parent  # Server wants a directory for logs / the titiler app
    args.out.mkdir(parents=True, exist_ok=True)

    result: dict = {"_meta": {"trials": args.trials, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                              "env": CLOUD_ENV, "variants": {v[0]: v[2] for v in VARIANTS}}}
    for name in names:
        src, ext, q, bbox, z, route, with_titiler = WORKLOADS[name]
        variants = [v for v in VARIANTS if with_titiler or v[1] != "titiler"]
        view, pan = blocks(bbox, z)
        urls = lambda base: ([tile_url(base, t, src, ext, q, route) for t in view],
                             [tile_url(base, t, src, ext, q, route) for t in pan])
        raw: dict[str, dict[str, list]] = {v[0]: {} for v in variants}
        errors: dict[str, list] = {v[0]: [] for v in variants}
        for trial in range(args.trials):
            for vname, kind, env in order(variants, trial):
                try:
                    m = run_one(args, kind, env, urls)
                except Exception as e:  # a failed trial is recorded, never silently averaged in
                    errors[vname].append({"trial": trial, "error": f"{type(e).__name__}: {e}"[:300]})
                    print(f"[{name}] {vname} trial {trial} FAILED: {e}", file=sys.stderr, flush=True)
                    continue
                for k, x in m.items(): raw[vname].setdefault(k, []).append(x)
                print(f"[{name}] {vname} t{trial}: viewport {m['viewport_ms']:.0f} ms, pan {m['pan_ms']:.0f} ms, "
                      f"cpu {m['cpu_s']:.1f}s", flush=True)
        result[name] = {"source": src, "zoom": z, "route": route, "viewport_tiles": len(view), "pan_tiles": len(pan),
                        "variants": {v: {k: summarize(x) for k, x in m.items()} for v, m in raw.items()},
                        "errors": {v: e for v, e in errors.items() if e}}
        jpath.write_text(json.dumps(result, indent=2))  # checkpoint after every workload
    print(f"wrote {jpath}")


if __name__ == "__main__":
    main()
