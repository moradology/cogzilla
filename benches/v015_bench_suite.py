#!/usr/bin/env python3
"""v0.15 benchmark suite: cogzilla-server vs TiTiler 2.5 (+ titiler.xarray), controlled and interleaved.

Suites: io (cold remote, 25 ms RTT), cpu (core scaling, CPU-s/1k tiles, RSS), aimd (overload),
knobs (cache / working-mem / coalesce), gpu (Vulkan vs CPU). Every metric is summarised with
`summarize()` (median, IQR, `noisy` when IQR > 5% of the median). Fixtures come from
benches/generate_fixtures.py and benches/generate_zarr_fixtures.py. A fresh server process is
started for every trial; variant order rotates per trial to counterbalance drift.

Requires: rasterio mercantile psutil numpy httpx titiler.core titiler.xarray uvicorn, and `oha`.
"""
from __future__ import annotations

import argparse, asyncio, json, os, platform, random, shutil, socket
import statistics, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "benches" / "fixtures"
SAT, MERC, ALB = "satellite_utm10n_rgb_zstd_p3.tif", "mercator_4k_zstd_p3.tif", "albers5070_2k_zstd_p3.tif"
ZARR_BOUNDS = (-123.0, 37.0, -121.5, 38.5)  # benches/generate_zarr_fixtures.py WGS84_BOUNDS
RTT_S = 0.025
SUITES = ["io", "cpu", "aimd", "knobs", "gpu"]

# TiTiler/GDAL tuning from benches/s3_bench.py, with the fair cache sizes this suite pins.
TITILER_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MULTIPLEX": "YES", "GDAL_HTTP_VERSION": "2", "GDAL_INGESTED_BYTES_AT_OPEN": "32768",
    "GDAL_CACHEMAX": "200", "GDAL_BAND_BLOCK_CACHE": "HASHSET", "CPL_VSIL_CURL_CACHE_SIZE": "200000000",
    "VSI_CACHE": "TRUE", "VSI_CACHE_SIZE": "5000000",
}
TITILER_APP = '''\
from fastapi import FastAPI
from titiler.core.factory import TilerFactory
app = FastAPI()
app.include_router(TilerFactory().router, prefix="/cog")
try:
    import obstore.store as _obs_store
    _orig_from_url = _obs_store.from_url
    def _from_url_local_http(url, *a, **kw):
        if isinstance(url, str) and url.startswith("http://127.0.0.1"):
            kw = {**kw, "client_options": {**(kw.get("client_options") or {}), "allow_http": True}}
        return _orig_from_url(url, *a, **kw)
    _obs_store.from_url = _from_url_local_http
    from titiler.xarray.factory import TilerFactory as XarrayTilerFactory
    app.include_router(XarrayTilerFactory().router, prefix="/zarr")
except ImportError:
    pass
@app.get("/healthz")
def healthz():
    return {"ok": True}
'''


# ---------------------------------------------------------------- statistics / manifest
def summarize(values: list[float]) -> dict:
    """Raw trial values plus robust spread; `noisy` flags IQR > 5% of the median."""
    import numpy as np
    v = [float(x) for x in values]
    if not v:
        return {"raw": [], "n": 0, "median": None, "p25": None, "p75": None, "iqr": None, "rel_iqr_pct": None, "noisy": True}
    p25, p75 = (float(q) for q in np.percentile(v, [25, 75]))
    med = statistics.median(v)
    rel = (p75 - p25) / med * 100 if med else 0.0
    return {"raw": v, "n": len(v), "median": med, "p25": p25, "p75": p75, "iqr": p75 - p25,
            "rel_iqr_pct": rel, "noisy": rel > 5.0}


def sh(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20, cwd=ROOT).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def write_manifest(args, suites: list[str]) -> None:
    from importlib import metadata
    def ver(pkg: str) -> str | None:
        try: return metadata.version(pkg)
        except metadata.PackageNotFoundError: return None
    cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")), platform.processor()) if Path("/proc/cpuinfo").exists() else sh("sysctl", "-n", "machdep.cpu.brand_string")
    manifest = {
        "git_commit": sh("git", "rev-parse", "HEAD"), "utc": datetime.now(timezone.utc).isoformat(),
        "cpu_model": cpu, "cpu_cores": os.cpu_count(), "gpu": sh("nvidia-smi", "--query-gpu=name", "--format=csv,noheader") or None,
        "kernel": " ".join(platform.uname()), "rustc": sh("rustc", "--version"), "oha": sh(args.oha, "--version"),
        "python": sys.version.split()[0], "titiler.core": ver("titiler.core"), "titiler.xarray": ver("titiler.xarray"),
        "rasterio": ver("rasterio"), "zarr": ver("zarr"), "trials": args.trials, "io_trials": args.io_trials, "suites": suites,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))


# ---------------------------------------------------------------- 25 ms-RTT origin
class Origin:
    """HTTP/1.1 static server over FIX with fixed per-request latency, Range/suffix/HEAD/ETag, atomic counters."""

    def __init__(self, delay_s: float = RTT_S):
        origin = self
        self._lock, self.reqs, self.bytes = threading.Lock(), 0, 0
        self._file_cache: dict[Path, tuple[memoryview, str]] = {}

        def load_cached(p: Path) -> tuple[memoryview, str]:
            hit = origin._file_cache.get(p)
            if hit is not None:
                return hit
            st = p.stat()
            val = (memoryview(p.read_bytes()), '"%x-%x"' % (st.st_mtime_ns, st.st_size))
            origin._file_cache[p] = val
            return val

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *a): pass
            def do_HEAD(self): self._serve(False)
            def do_GET(self): self._serve(True)
            def _serve(self, body: bool):
                time.sleep(delay_s)
                p = (FIX / self.path.split("?")[0].lstrip("/")).resolve()
                if FIX.resolve() not in p.parents or not p.is_file():
                    return self._send(404, b"", {}, body)
                buf, etag = load_cached(p); n = len(buf)
                hdr = {"ETag": etag, "Accept-Ranges": "bytes"}
                code, rng = 200, self.headers.get("Range", "")
                if rng.startswith("bytes="):
                    a, _, b = rng[6:].partition("-")
                    lo, hi = (max(n - int(b), 0), n - 1) if not a else (int(a), min(int(b) if b else n - 1, n - 1))
                    if lo >= n or lo > hi:
                        return self._send(416, b"", {"Content-Range": f"bytes */{n}"}, body)
                    data, code = buf[lo:hi + 1], 206
                    hdr["Content-Range"] = f"bytes {lo}-{hi}/{n}"
                else:
                    data = buf
                self._send(code, data, hdr, body)
            def _send(self, code, data, hdr, body):
                self.send_response(code)
                for k, v in {**hdr, "Content-Length": str(len(data))}.items():
                    self.send_header(k, v)
                self.end_headers()
                with origin._lock:
                    origin.reqs += 1; origin.bytes += len(data) if body else 0
                if body: self.wfile.write(data)

        ThreadingHTTPServer.handle_error = lambda *a: None  # clients (oha) reset connections at shutdown
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def reset(self) -> None:
        with self._lock: self.reqs = self.bytes = 0

    def snap(self) -> tuple[int, int]:
        with self._lock: return self.reqs, self.bytes

    def url(self, rel: str) -> str:
        return f"http://127.0.0.1:{self.port}/{rel}"


# ---------------------------------------------------------------- server processes
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


class Server:
    """cogzilla-server or TiTiler (uvicorn) child process, optionally pinned with taskset."""

    def __init__(self, kind: str, args, *, cores: int | None = None, workers: int = 1, env: dict | None = None,
                 cache_mb: int | None = None, tile_cache_mb: int = 0):
        self.kind, self.port, self.args = kind, free_port(), args
        pin = ["taskset", "-c", f"0-{cores - 1}"] if cores and sys.platform == "linux" else []
        if kind == "cogzilla":
            cmd = [str(args.cogzilla_bin), "--bind", f"127.0.0.1:{self.port}", "--tile-cache-mb", str(tile_cache_mb)]
            if cache_mb is not None: cmd += ["--cache-mb", str(cache_mb)]
            self.env, self.cwd = {"RUST_LOG": "warn", **(env or {})}, ROOT
        else:
            (args.out / "_apps").mkdir(exist_ok=True)
            (args.out / "_apps" / "titiler_app.py").write_text(TITILER_APP)
            cmd = [str(args.python), "-m", "uvicorn", "titiler_app:app", "--host", "127.0.0.1", "--port", str(self.port),
                   "--workers", str(workers), "--no-access-log", "--log-level", "warning"]
            self.env, self.cwd = {**TITILER_ENV, **(env or {})}, args.out / "_apps"
        self.workers, self.cmd = workers if kind == "titiler" else 1, pin + cmd

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.log = open(self.args.out / f"{self.kind}.log", "ab")
        self.proc = subprocess.Popen(self.cmd, cwd=self.cwd, env={**os.environ, **self.env}, stdout=self.log, stderr=subprocess.STDOUT)
        import httpx
        t0 = time.time()
        need_procs = (self.workers + 1) if (self.kind == "titiler" and self.workers > 1) else 1
        while time.time() - t0 < 90:
            try:
                if httpx.get(self.base + "/healthz", timeout=1).status_code == 200 and len(self.procs()) >= need_procs: break
            except httpx.HTTPError: pass
            if self.proc.poll() is not None: raise RuntimeError(f"{self.kind} exited during startup (see {self.log.name})")
            time.sleep(0.2)
        else:
            raise RuntimeError(f"{self.kind} not ready")
        time.sleep(1.0)
        return self

    def __exit__(self, *exc):
        for p in self.procs()[::-1]:
            try: p.terminate()
            except Exception: pass
        try: self.proc.wait(10)
        except subprocess.TimeoutExpired: self.proc.kill()
        self.log.close()

    def procs(self):
        import psutil
        try:
            root = psutil.Process(self.proc.pid)
            ps = [root, *root.children(recursive=True)]
        except psutil.NoSuchProcess:
            return []
        return ps

    def rss_mib(self, pss: bool = False) -> float:
        tot = 0
        for p in self.procs():
            try:
                tot += (p.memory_full_info().pss if pss and hasattr(p.memory_full_info(), "pss") else p.memory_info().rss)
            except Exception: pass
        return tot / 2**20

    def cpu_s(self) -> float:
        tot = 0.0
        for p in self.procs():
            try:
                t = p.cpu_times(); tot += t.user + t.system
            except Exception: pass
        return tot


class RssSampler:
    """Polls tree RSS every 100 ms while a load runs; exposes peak and steady (median of second half)."""

    def __init__(self, srv: Server): self.srv, self.s, self._stop = srv, [], threading.Event()
    def __enter__(self):
        def run():
            while not self._stop.is_set():
                self.s.append(self.srv.rss_mib()); time.sleep(0.1)
        self.t = threading.Thread(target=run, daemon=True); self.t.start(); return self
    def __exit__(self, *e): self._stop.set(); self.t.join()
    @property
    def peak(self): return max(self.s, default=0.0)
    @property
    def steady(self): return statistics.median(self.s[len(self.s) // 2:] or [0.0])


# ---------------------------------------------------------------- URL pools
def inside(tile, crs, bounds) -> bool:
    """True if the whole web-mercator tile lies inside `bounds` (given in `crs`)."""
    import mercantile
    from rasterio.warp import transform_bounds
    b = mercantile.xy_bounds(tile)
    l, bo, r, t = transform_bounds("EPSG:3857", crs, *b, densify_pts=21)
    return l >= bounds[0] and bo >= bounds[1] and r <= bounds[2] and t <= bounds[3]


def raster_info(name: str):
    import rasterio
    with rasterio.open(FIX / name) as ds:
        return ds.crs, tuple(ds.bounds)


def tile_pool(crs, bounds, zooms) -> list:
    """Every web-mercator tile at `zooms` fully inside the raster (valid data only, no edge tiles)."""
    import mercantile
    from rasterio.warp import transform_bounds
    ll = transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21)
    return [t for z in zooms for t in mercantile.tiles(*ll, zooms=[z]) if inside(t, crs, bounds)]


def viewport(crs, bounds):
    """Lowest zoom with a fully-inside 6x4 tile block nearest the raster centre -> (4x4 viewport, 8-tile pan)."""
    import mercantile
    from rasterio.warp import transform_bounds
    ll = transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21)
    for z in range(4, 19):
        ok = {(t.x, t.y) for t in mercantile.tiles(*ll, zooms=[z]) if inside(t, crs, bounds)}
        cands = [(x, y) for x, y in ok if all((x + i, y + j) in ok for i in range(6) for j in range(4))]
        if cands:
            c = mercantile.tile((ll[0] + ll[2]) / 2, (ll[1] + ll[3]) / 2, z)
            x0, y0 = min(cands, key=lambda p: abs(p[0] + 2.5 - c.x) + abs(p[1] + 1.5 - c.y))
            blk = [mercantile.Tile(x0 + i, y0 + j, z) for i in range(6) for j in range(4)]
            return [t for t in blk if t.x < x0 + 4], [t for t in blk if t.x >= x0 + 4]
    raise RuntimeError(f"no 6x4 fully-inside tile block for {bounds}")


def tile_url(base: str, t, src: str, ext: str, q: str, route: str = "cog") -> str:
    return f"{base}/{route}/tiles/WebMercatorQuad/{t.z}/{t.x}/{t.y}.{ext}?url={quote(src, safe='')}&{q}"


def bbox_urls(base: str, src: str, crs, bounds, n: int, size: int, q: str, seed: int = 7) -> list[str]:
    """`n` seeded size x size bbox requests with windows (half the raster width) fully inside the raster."""
    from rasterio.warp import transform_bounds
    l, b, r, t = transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21)
    rng, w, h = random.Random(seed), (r - l) * 0.25, (t - b) * 0.25  # conservative: skewed footprints
    out = []
    for _ in range(n):
        x, y = l + (r - l) * (0.25 + 0.5 * rng.random()) - w / 2, b + (t - b) * (0.25 + 0.5 * rng.random()) - h / 2
        out.append(f"{base}/cog/bbox/{x:.6f},{y:.6f},{x + w:.6f},{y + h:.6f}/{size}x{size}.jpg?url={quote(src, safe='')}&{q}")
    return out


# ---------------------------------------------------------------- load generation
def oha(args, urls: list[str], seconds: int, conc: int, workdir: Path) -> dict:
    f = workdir / "_urls.txt"; f.write_text("\n".join(urls))
    r = subprocess.run([args.oha, "-z", f"{seconds}s", "-c", str(conc), "--urls-from-file", str(f), "--output-format", "json",
                        "--no-tui"], capture_output=True, text=True)
    j = json.loads(r.stdout)
    codes = {int(k): v for k, v in j["statusCodeDistribution"].items()}
    ok = codes.get(200, 0); lp = j["latencyPercentiles"]
    return {"codes": codes, "ok": ok, "rps": ok / j["summary"]["total"], "total": j["summary"]["total"],
            "p50_ms": lp["p50"] * 1e3, "p95_ms": lp["p95"] * 1e3, "p99_ms": lp["p99"] * 1e3}


def tile_check(url: str) -> bytes:
    import httpx
    r = httpx.get(url, timeout=120)
    if r.status_code != 200 or not r.content: raise RuntimeError(f"HTTP {r.status_code} / {len(r.content)}B for {url}")
    return r.content


def burst(urls: list[str]) -> float:
    """Fetch all urls concurrently, require 200 + non-empty body; return wall ms."""
    t0 = time.perf_counter()
    with ThreadPoolExecutor(len(urls)) as ex: list(ex.map(tile_check, urls))
    return (time.perf_counter() - t0) * 1e3


def warm(urls: list[str], seconds: float = 2.0) -> None:
    import httpx
    t0 = time.time()
    with httpx.Client(timeout=60) as c:
        for u in urls:
            if time.time() - t0 > seconds: break
            c.get(u)


async def _aimd_load(base: str, urls: list[str], conc: int, seconds: float) -> dict:
    """Closed-loop keep-alive client recording per-status latencies, plus 100 ms /healthz probes."""
    lat: dict[int, list[float]] = {}; health: list[float] = []; end = time.time() + seconds

    async def req(r, w, path):
        w.write(f"GET {path} HTTP/1.1\r\nHost: x\r\n\r\n".encode()); await w.drain()
        head = await r.readuntil(b"\r\n\r\n"); lines = head.decode().split("\r\n")
        hd = {k.lower(): v.strip() for k, v in (l.split(":", 1) for l in lines[1:] if ":" in l)}
        await r.readexactly(int(hd.get("content-length", 0)))
        return int(lines[0].split()[1]), hd.get("connection", "").lower() == "close"

    async def conn():
        return await asyncio.open_connection("127.0.0.1", int(base.rsplit(":", 1)[1]))

    async def worker(i):
        r, w = await conn(); k = i
        while time.time() < end:
            t0 = time.perf_counter(); path = urls[k % len(urls)].removeprefix(base); k += conc
            try:
                code, close = await req(r, w, path)
            except (asyncio.IncompleteReadError, ConnectionError):
                code, close = 0, True
            lat.setdefault(code, []).append((time.perf_counter() - t0) * 1e3)
            if close: w.close(); r, w = await conn()
        w.close()

    async def probe():
        r, w = await conn()
        while time.time() < end:
            t0 = time.perf_counter()
            try: await req(r, w, "/healthz"); health.append((time.perf_counter() - t0) * 1e3)
            except (asyncio.IncompleteReadError, ConnectionError): r, w = await conn()
            await asyncio.sleep(0.1)
        w.close()

    await asyncio.gather(probe(), *(worker(i) for i in range(conc)))
    return {"lat": lat, "health": health, "elapsed": time.time() - (end - seconds)}


def pct(v: list[float], q: float) -> float:
    import numpy as np
    return float(np.percentile(v, q)) if v else float("nan")


# ---------------------------------------------------------------- suites
def order(variants: list, trial: int) -> list:
    k = trial % len(variants); return variants[k:] + variants[:k]


def suite_io(args) -> dict:
    origin, res = Origin(), {}
    rgb, dem = "bidx=1&bidx=2&bidx=3&rescale=0,0.35", "rescale=0,1000&colormap_name=viridis"
    zq = "variable=temp&rescale=100,900&colormap_name=viridis"
    zview = viewport("EPSG:4326", ZARR_BOUNDS)
    # (label, fixture, (viewport, pan) tiles, query, route)
    cases = [(MERC, MERC, viewport(*raster_info(MERC)), dem, "cog"), (SAT, SAT, viewport(*raster_info(SAT)), rgb, "cog"),
             (ALB, ALB, viewport(*raster_info(ALB)), dem, "cog"),
             ("zarr_v2", "zarr/v2_consolidated.zarr", zview, zq, "zarr"), ("zarr_v3", "zarr/v3_consolidated.zarr", zview, zq, "zarr")]
    for label, rel, (view, pan), q, route in cases:
        if not (FIX / rel).exists():
            print(f"[io] skip {rel}: fixture missing", file=sys.stderr); continue
        variants = [("cogzilla_coalesce0", "cogzilla", {"COGZILLA_RANGE_COALESCE_MS": "0"}),
                    ("cogzilla_coalesce1", "cogzilla", {"COGZILLA_RANGE_COALESCE_MS": "1"}),
                    ("titiler", "titiler", {})]
        if label == "zarr_v3": variants = variants[:2]  # titiler.xarray reference covers Zarr v2
        acc: dict[str, dict[str, list]] = {v[0]: {} for v in variants}
        for trial in range(args.io_trials):
            for vname, kind, env in order(variants, trial):
                with Server(kind, args, workers=10, env=env) as srv:  # fresh process: nothing cached
                    src = origin.url(rel)
                    origin.reset(); v_ms = burst([tile_url(srv.base, t, src, "png", q, route) for t in view]); vr, vb = origin.snap()
                    origin.reset(); p_ms = burst([tile_url(srv.base, t, src, "png", q, route) for t in pan]); pr, pb = origin.snap()
                for k, x in dict(viewport_ms=v_ms, viewport_reqs=vr, viewport_bytes=vb, pan_ms=p_ms, pan_reqs=pr, pan_bytes=pb).items():
                    acc[vname].setdefault(k, []).append(x)
        res[label] = {v: {k: summarize(x) for k, x in m.items()} for v, m in acc.items()}
    return res


def _cpu_workload(name: str, base: str, src: str, tiles) -> list[str]:
    q = "bidx=1&bidx=2&bidx=3&rescale=0,0.35&"
    if name == "png256_bilinear": return [tile_url(base, t, src, "png", q + "resampling=bilinear") for t in tiles]
    return [tile_url(base, t, src, "jpg", q + "tilesize=512&resampling=lanczos") for t in tiles]


def suite_cpu(args) -> dict:
    crs, bounds = raster_info(SAT); src = str((FIX / SAT).resolve())
    tiles = tile_pool(crs, bounds, (11, 12, 13)); random.Random(1).shuffle(tiles)
    cores = sorted({min(c, os.cpu_count() or 1) for c in (1, 4, 16, 48)})
    res: dict = {}
    for wl in ("png256_bilinear", "jpeg512_lanczos3"):
        for c in cores:
            conc = 4 if c == 1 else 32
            variants = [("cogzilla", "cogzilla", {"COGZILLA_GPU_POLICY": "never"}), ("titiler", "titiler", {})]
            acc: dict[str, dict[str, list]] = {v[0]: {} for v in variants}
            for trial in range(args.trials):
                for vname, kind, env in order(variants, trial):
                    with Server(kind, args, cores=c, workers=c, env=env) as srv:
                        urls = _cpu_workload(wl, srv.base, src, tiles); warm(urls)
                        idle = srv.rss_mib(); cpu0 = srv.cpu_s()
                        with RssSampler(srv) as rs: m = oha(args, urls, 8, conc, args.out)
                        cpu, pss = srv.cpu_s() - cpu0, srv.rss_mib(pss=True)  # PSS summed over the whole process tree
                    m = {"req_per_s": m["rps"], "p50_ms": m["p50_ms"], "p99_ms": m["p99_ms"], "idle_rss_mib": idle,
                         "steady_rss_mib": rs.steady, "steady_pss_mib": pss,
                         "cpu_s_per_1k_tiles": cpu / m["ok"] * 1000 if m["ok"] else float("nan")}
                    for k, x in m.items(): acc[vname].setdefault(k, []).append(x)
            res[f"{wl}/cores={c}"] = {v: {k: summarize(x) for k, x in m.items()} for v, m in acc.items()}
    return res


def suite_aimd(args) -> dict:
    crs, bounds = raster_info(SAT); src = str((FIX / SAT).resolve())
    q = "bidx=1&bidx=2&bidx=3&rescale=0,0.35&tilesize=512&resampling=lanczos"
    tiles = tile_pool(crs, bounds, (11, 12, 13)); random.Random(2).shuffle(tiles)
    base_env = {"COGZILLA_GPU_POLICY": "never"}
    variants = [("aimd_off", {**base_env, "COGZILLA_AIMD": "off"}),
                ("aimd_on", {**base_env, "COGZILLA_AIMD": "on", "COGZILLA_AIMD_TARGET_MS": "80", "COGZILLA_AIMD_MIN_LIMIT": "4"})]
    res = {}
    for c in (4, 16, 64, 128, 256):
        acc: dict[str, dict[str, list]] = {v[0]: {} for v in variants}
        for trial in range(args.trials):
            for vname, env in order(variants, trial):
                with Server("cogzilla", args, cores=4, env=env) as srv:
                    urls = [tile_url(srv.base, t, src, "jpg", q) for t in tiles]; warm(urls)
                    with RssSampler(srv) as rs: out = asyncio.run(_aimd_load(srv.base, urls, c, 6.0))
                n_all = sum(len(v) for v in out["lat"].values()); ok = out["lat"].get(200, [])
                shed = sum(len(out["lat"].get(k, [])) for k in (429, 503))
                m = {"accepted_rps": len(ok) / out["elapsed"], "shed_pct": 100 * shed / max(n_all, 1), "p50_ms": pct(ok, 50),
                     "p95_ms": pct(ok, 95), "p99_ms": pct(ok, 99), "healthz_p99_ms": pct(out["health"], 99), "peak_rss_mib": rs.peak}
                for k, x in m.items(): acc[vname].setdefault(k, []).append(x)
        res[f"c={c}"] = {v: {k: summarize(x) for k, x in m.items()} for v, m in acc.items()}
    return res


def suite_knobs(args) -> dict:
    crs, bounds = raster_info(SAT); src = str((FIX / SAT).resolve())
    q = "bidx=1&bidx=2&bidx=3&rescale=0,0.35&resampling=bilinear"
    tiles = tile_pool(crs, bounds, (11, 12, 13)); random.Random(3).shuffle(tiles)
    res: dict = {"cache_mb": {}, "working_mem_mb": {}, "coalesce_ms": {}}
    cores = min(8, os.cpu_count() or 1)

    def run(section, values, one):
        for trial in range(args.trials):
            for v in order(values, trial):
                for k, x in one(v).items(): res[section].setdefault(str(v), {}).setdefault(k, []).append(x)
        res[section] = {v: {k: summarize(x) for k, x in m.items()} for v, m in res[section].items()}

    def cache(mb):
        with Server("cogzilla", args, cores=cores, cache_mb=mb, env={"COGZILLA_GPU_POLICY": "never"}) as srv:
            urls = [tile_url(srv.base, t, src, "png", q) for t in tiles]; warm(urls)
            with RssSampler(srv) as rs: m = oha(args, urls, 6, 32, args.out)
        return {"req_per_s": m["rps"], "p50_ms": m["p50_ms"], "steady_rss_mib": rs.steady}

    def wmem(mb):
        with Server("cogzilla", args, cores=cores, env={"COGZILLA_GPU_POLICY": "never", "COGZILLA_MAX_WORKING_MEM_MB": str(mb)}) as srv:
            urls = bbox_urls(srv.base, src, crs, bounds, 64, 2048, "bidx=1&bidx=2&bidx=3&rescale=0,0.35&resampling=lanczos")
            with RssSampler(srv) as rs: m = oha(args, urls, 6, 8, args.out)
        return {"ok_200": m["ok"], "backpressure_413_503": m["codes"].get(413, 0) + m["codes"].get(503, 0), "peak_rss_mib": rs.peak}

    origin = Origin()
    vp, _ = viewport(crs, bounds)

    def coalesce(ms):
        with Server("cogzilla", args, env={"COGZILLA_RANGE_COALESCE_MS": str(ms)}) as srv:
            origin.reset(); t = burst([tile_url(srv.base, x, origin.url(SAT), "png", q) for x in vp]); reqs, nbytes = origin.snap()
        return {"viewport_ms": t, "origin_reqs": reqs, "egress_kib": nbytes / 1024}

    run("cache_mb", [0, 16, 64, 256], cache)
    run("working_mem_mb", [64, 256, 1024], wmem)
    run("coalesce_ms", [0, 1, 2, 5], coalesce)
    return res


def suite_gpu(args) -> dict:
    crs, bounds = raster_info(SAT); src = str((FIX / SAT).resolve())
    rgb = "bidx=1&bidx=2&bidx=3&rescale=0,0.35&resampling=lanczos"
    expr = f"expression={quote('(b1-b2)/(b1+b2)', safe='')}&rescale=-1,1&colormap_name=viridis"
    tiles = tile_pool(crs, bounds, (11, 12, 13)); random.Random(4).shuffle(tiles)
    workloads = {
        "rgb512_lanczos3_jpeg": (32, lambda b: [tile_url(b, t, src, "jpg", rgb + "&tilesize=512") for t in tiles]),
        "expr512_viridis_png": (32, lambda b: [tile_url(b, t, src, "png", expr + "&tilesize=512") for t in tiles]),
        "bbox2048_lanczos3_jpeg": (8, lambda b: bbox_urls(b, src, crs, bounds, 64, 2048, rgb)),
    }
    variants = [("gpu_never", {"COGZILLA_GPU_POLICY": "never"}), ("gpu_auto", {"COGZILLA_GPU_POLICY": "auto"})]
    res = {}
    for wl, (conc, mk) in workloads.items():
        acc: dict[str, dict[str, list]] = {v[0]: {} for v in variants}
        for trial in range(args.trials):
            for vname, env in order(variants, trial):
                with Server("cogzilla", args, env=env) as srv:
                    urls = mk(srv.base); warm(urls)
                    with RssSampler(srv) as rs: m = oha(args, urls, 8, conc, args.out)
                for k, x in {"req_per_s": m["rps"], "p50_ms": m["p50_ms"], "p95_ms": m["p95_ms"], "p99_ms": m["p99_ms"],
                             "steady_rss_mib": rs.steady, "non200": sum(v for c, v in m["codes"].items() if c != 200)}.items():
                    acc[vname].setdefault(k, []).append(x)
        res[wl] = {v: {k: summarize(x) for k, x in m.items()} for v, m in acc.items()}
    return res


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suite", default="all", help="all|io|cpu|aimd|knobs|gpu (comma-separated)")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--io-trials", type=int, default=None, help="trials for io (default 7, or --trials if set explicitly)")
    ap.add_argument("--out", type=Path, default=ROOT / "benches/results/v0.15-thales")
    ap.add_argument("--cogzilla-bin", type=Path, default=ROOT / "target/release/cogzilla-server")
    ap.add_argument("--python", type=Path, default=ROOT / "benches/.venv/bin/python")
    ap.add_argument("--oha", default="oha")
    args = ap.parse_args()
    if args.io_trials is None:
        args.io_trials = 7 if "--trials" not in sys.argv else args.trials
    suites = SUITES if args.suite == "all" else [s.strip() for s in args.suite.split(",")]
    if bad := [s for s in suites if s not in SUITES]: ap.error(f"unknown suite(s): {bad}")
    if not args.cogzilla_bin.exists(): ap.error(f"cogzilla binary not found: {args.cogzilla_bin}")
    if not shutil.which(args.oha) and set(suites) & {"cpu", "knobs", "gpu"}: ap.error("oha not found")
    args.out.mkdir(parents=True, exist_ok=True)
    write_manifest(args, suites)
    for s in suites:
        print(f"== suite {s}", flush=True)
        t0 = time.time()
        (args.out / f"{s}.json").write_text(json.dumps(globals()[f"suite_{s}"](args), indent=2))
        print(f"   done in {time.time() - t0:.0f}s -> {args.out / (s + '.json')}", flush=True)


if __name__ == "__main__":
    main()
