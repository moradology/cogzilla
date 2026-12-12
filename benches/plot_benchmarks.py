#!/usr/bin/env python3
"""Plot the v0.15 benchmark charts straight from benches/v015_bench_suite.py JSON output.

Nothing here is hardcoded benchmark data: every number, provenance string and takeaway comes from
manifest.json / io.json / cpu.json / aimd.json / knobs.json / gpu.json. Charts whose JSON file is
missing are skipped with a message, so partial runs still plot cleanly.

Every point is the median of the raw trials with asymmetric IQR whiskers ([median-p25, p75-median]).
Points whose IQR exceeds 5% of the median (`noisy`) are marked with '*' and called out in the footer.

Usage: python3 benches/plot_benchmarks.py [--results benches/results/v0.15-thales] [--out assets]
"""
from __future__ import annotations

import argparse
import json
import math
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
DPI = 220

# Palette: cogzilla primary / opt-in (GPU, coalescing) / TiTiler / neutral.
BLUE, TEAL, AMBER, RED, SLATE = "#1D4ED8", "#0D9488", "#D97706", "#DC2626", "#475569"
GRID, INK, MUTED = "#E2E8F0", "#0F172A", "#64748B"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9.5,
    "axes.edgecolor": "#94A3B8", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": SLATE, "axes.labelsize": 9,
    "xtick.color": SLATE, "ytick.color": SLATE, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "legend.frameon": False, "legend.fontsize": 8.5,
    "savefig.facecolor": "white", "figure.facecolor": "white",
})

# Friendly names for known fixtures / workloads; unknown keys fall back to the raw key.
IO_NAMES = {
    "mercator_4k_zstd_p3.tif": "Mercator 4K COG", "satellite_utm10n_rgb_zstd_p3.tif": "UTM RGB COG",
    "albers5070_2k_zstd_p3.tif": "Albers 2K COG", "zarr_v2": "Zarr v2", "zarr_v3": "Zarr v3",
}
CPU_NAMES = {"png256_bilinear": "256² RGB Bilinear PNG", "jpeg512_lanczos3": "512² RGB Lanczos3 JPEG"}
GPU_NAMES = {
    "rgb512_lanczos3_jpeg": "512² RGB Lanczos3 JPEG", "expr512_viridis_png": "512² Band-Math Expression PNG",
    "bbox2048_lanczos3_jpeg": "2048² bbox JPEG",
}
CLOUD_NAMES = {
    "s2_b08": "Sentinel-2 B08", "s2_tci": "Sentinel-2 TCI", "dem_3dep": "USGS 3DEP DEM", "dem_cop30": "Copernicus GLO-30",
    "zarr_v2_arco_era5": "ARCO-ERA5\nZarr v2", "zarr_v3_aef": "AlphaEarth\nS3 Zarr v3", "zarr_v3_gfs": "NOAA GFS\nZarr v3",
}


# ---------------------------------------------------------------- data access
class Run:
    """Loaded results directory plus bookkeeping for the footer (noisy points, trial counts)."""

    def __init__(self, results: Path):
        self.dir = results
        self.manifest = self.load("manifest") or {}
        self.noisy = 0
        self.ns: list[int] = []

    def load(self, name: str):
        p = self.dir / f"{name}.json"
        if not p.exists():
            return None
        return json.loads(p.read_text())

    def use(self, s) -> dict | None:
        """Register a summary for footer stats; return None if it has no data."""
        if not s or s.get("median") is None:
            return None
        self.ns.append(int(s.get("n") or 0))
        self.noisy += bool(s.get("noisy"))
        return s

    def provenance(self, gpu: bool = False) -> str:
        m = self.manifest
        if not m:
            return "manifest.json not found - provenance unavailable"
        parts = []
        cpu = m.get("cpu_model")
        if cpu:
            parts.append(f"CPU: {cpu}" + (f" ({m['cpu_cores']} threads)" if m.get("cpu_cores") else ""))
        if m.get("gpu") and gpu:
            parts.append("GPU: " + ", ".join(dict.fromkeys(m["gpu"].splitlines())))
        if m.get("git_commit"):
            parts.append(f"commit {m['git_commit'][:8]}")
        n = min((x for x in self.ns if x), default=m.get("trials"))
        if n:
            parts.append(f"N={n} trials")
        if m.get("titiler.core"):
            parts.append(f"TiTiler {m['titiler.core']}")
        if m.get("utc"):
            parts.append(str(m["utc"])[:10])
        return " · ".join(parts)


def S(d, *path):
    """Nested lookup tolerant of missing keys."""
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def med(s):
    return s["median"] if s else float("nan")


def ratio(a, b):
    """a/b of two summaries' medians, or None."""
    if not a or not b or not b["median"] or a["median"] is None:
        return None
    return a["median"] / b["median"]


def fx(r):
    return "n/a" if r is None else f"{r:.1f}×"


def rng(v):
    lo, hi = min(v), max(v)
    return f"{lo:.1f}×" if f"{lo:.1f}" == f"{hi:.1f}" else f"{lo:.1f}–{hi:.1f}×"


def err(s):
    return [[max(s["median"] - s["p25"], 0.0)], [max(s["p75"] - s["median"], 0.0)]]


def num_key(k: str) -> float:
    digits = "".join(c for c in k if c.isdigit() or c == ".")
    return float(digits) if digits else math.inf


# ---------------------------------------------------------------- drawing helpers
def new_fig(nrows, ncols, w, h, head_in=1.75, foot_in=0.65):
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), layout="constrained", squeeze=False)
    fig.get_layout_engine().set(rect=(0, foot_in / h, 1, 1 - head_in / h), w_pad=0.15, h_pad=0.12)
    fig._head_in, fig._foot_in, fig._h = head_in, foot_in, h
    return fig, axes


def finish(fig, run: Run, name: str, out: Path, title: str, subtitle: str, gpu=False):
    h = fig._h
    fig.text(0.012, 1 - 0.28 / h, title, fontsize=15, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 1 - 0.62 / h, textwrap.fill(subtitle, 135), fontsize=10, color=SLATE, va="top")
    foot = run.provenance(gpu) + "\nBars/points = median of trials; whiskers = IQR (p25–p75)."
    if run.noisy:
        foot += f"  * = noisy point (IQR > 5% of median), {run.noisy} in this chart."
    else:
        foot += "  No points exceeded the 5% IQR noise threshold."
    fig.text(0.012, 0.18 / h, "\n".join(textwrap.fill(l, 190) for l in foot.split("\n")),
             fontsize=7.5, color=MUTED, va="bottom", linespacing=1.4)
    path = out / name
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"wrote {path}")


def top_legend(ax, handles, labels, title, ncol=2):
    rows = math.ceil(len(handles) / ncol)
    ax.set_title(title, pad=10 + 14 * rows)
    ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=ncol, borderaxespad=0.2,
              handlelength=1.8, columnspacing=1.4)


def star(ax, x, y, s):
    if s and s.get("noisy"):
        ax.annotate("*", (x, y), xytext=(0, 1), textcoords="offset points", ha="center", va="bottom",
                    fontsize=12, fontweight="bold", color=RED)


def line(ax, xs, sums, color, label=None, ls="-", marker="o", run: Run | None = None):
    pts = [(x, run.use(s) if run else s) for x, s in zip(xs, sums)]
    pts = [(x, s) for x, s in pts if s]
    if not pts:
        return None
    x = np.array([p[0] for p in pts], float)
    m = np.array([p[1]["median"] for p in pts])
    lo = np.maximum(m - np.array([p[1]["p25"] for p in pts]), 0)
    hi = np.maximum(np.array([p[1]["p75"] for p in pts]) - m, 0)
    ax.errorbar(x, m, yerr=[lo, hi], color=color, ls=ls, marker=marker, ms=5.5, lw=2, capsize=3, elinewidth=1.2,
                mec="white", mew=0.8, label=label, zorder=3)
    for xi, mi, (_, s) in zip(x, m + hi, pts):
        star(ax, xi, mi, s)
    return Line2D([], [], color=color, ls=ls, marker=marker, lw=2, ms=5.5, mec="white")


def bars(ax, gx, width, offset, sums, color, fmt, run: Run):
    for x, s in zip(gx, sums):
        s = run.use(s)
        if not s:
            continue
        ax.bar(x + offset, s["median"], width, color=color, zorder=3)
        ax.errorbar(x + offset, s["median"], yerr=err(s), color=INK, capsize=2.5, lw=1, capthick=1, zorder=4)
        ax.annotate(fmt(s["median"]) + ("*" if s.get("noisy") else ""),
                    (x + offset, s["median"] + err(s)[1][0]), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.5, color=RED if s.get("noisy") else INK)


def grouped(ax, keys, variants, getter, run: Run, fmt, ylabel, ticklabels):
    """variants: [(id, label, color)] -> grouped bars over keys."""
    width = 0.8 / len(variants)
    gx = np.arange(len(keys))
    for i, (vid, _, color) in enumerate(variants):
        off = (i - (len(variants) - 1) / 2) * width
        bars(ax, gx, width, off, [getter(k, vid) for k in keys], color, fmt, run)
    ax.set_xticks(gx, ticklabels, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.margins(y=0.16)
    ax.set_ylim(bottom=0)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.6, len(keys) - 0.4)


def swatches(variants):
    return [Line2D([], [], marker="s", ls="", ms=9, color=c) for _, _, c in variants], [l for _, l, _ in variants]


def callout(ax, text, loc):
    x, y, ha, va = {"ul": (0.02, 0.97, "left", "top"), "ur": (0.98, 0.97, "right", "top")}[loc]
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=8.5, color=INK, linespacing=1.4,
            bbox=dict(boxstyle="round,pad=0.4", fc="#F1F5F9", ec="#CBD5E1", lw=0.7), zorder=6)


# ---------------------------------------------------------------- chart 1: cold remote IO
def fmt_mem(v):
    return f"{v / 1024:.1f} GiB" if v >= 1024 else f"{v:.0f} MiB"


def chart_io(run: Run, out: Path):
    if run.load("real_cloud_io"):
        return chart_io_cloud(run, out)
    return chart_io_synthetic(run, out)


def chart_io_cloud(run: Run, out: Path):
    """Real S3/GCS workloads: 0-based linear latency (row 1) and linear CPU-seconds + peak RSS (row 2)."""
    d = run.load("real_cloud_io")
    keys = [k for k in d if not k.startswith("_") and S(d, k, "variants", "cogzilla_c0", "viewport_ms") and S(d, k, "variants", "titiler", "viewport_ms")]
    if not keys:
        keys = [k for k in d if not k.startswith("_") and S(d, k, "variants", "cogzilla_c0", "viewport_ms")]
    if not keys:
        return print("skip bench-io-cold-remote.png: real_cloud_io.json has no viewport data")
    variants = [("cogzilla_c0", "cogzilla (default, 0 ms coalesce)", BLUE),
                ("cogzilla_c3", "cogzilla (3 ms coalesce)", TEAL),
                ("titiler", f"TiTiler {run.manifest.get('titiler.core') or ''} (10 workers)".replace("  ", " "), AMBER)]
    get = lambda k, v, m: S(d, k, "variants", v, m)
    # Split heavy multi-hundred-MiB workloads onto their own 0-based linear axis instead of using a log bar axis.
    heavy = [k for k in keys if med(get(k, "titiler", "viewport_ms")) >= 10_000]
    std = [k for k in keys if k not in heavy]
    cpu_x, rss_x, lat_x = [], [], []
    lat_lbl, res_lbl = {}, {}
    for k in keys:
        name = CLOUD_NAMES.get(k, k)
        t_cpu, c_cpu = get(k, "titiler", "cpu_s"), get(k, "cogzilla_c0", "cpu_s")
        t_rss, c_rss = get(k, "titiler", "rss_peak_mib"), get(k, "cogzilla_c0", "rss_peak_mib")
        r_cpu, r_rss, r_lat = ratio(t_cpu, c_cpu), ratio(t_rss, c_rss), ratio(get(k, "titiler", "viewport_ms"), get(k, "cogzilla_c0", "viewport_ms"))
        for lst, r in ((cpu_x, r_cpu), (rss_x, r_rss), (lat_x, r_lat)):
            if r:
                lst.append(r)
        lat_lbl[k] = f"{name}\n{fx(r_lat)} faster" if r_lat else f"{name}\nno TiTiler run"
        if t_rss and c_rss:
            res_lbl[k] = f"{name}\n{fmt_mem(med(c_rss))} vs {fmt_mem(med(t_rss))}\n{fx(r_cpu)} CPU · {fx(r_rss)} RAM"
        else:
            res_lbl[k] = f"{name}\n{fmt_mem(med(c_rss))} peak RSS"

    h_in, head_in, foot_in = 9.8, 1.75, 0.65
    ncols = 2 if heavy else 1
    ratios = [max(len(std), 1), max(len(heavy) * 1.45, 1.45)] if heavy else [1]
    fig, axes = plt.subplots(2, ncols, figsize=(15.5, h_in), layout="constrained", squeeze=False,
                             gridspec_kw={"width_ratios": ratios})
    fig.get_layout_engine().set(rect=(0, foot_in / h_in, 1, 1 - head_in / h_in), w_pad=0.18, h_pad=0.18)
    fig._head_in, fig._foot_in, fig._h = head_in, foot_in, h_in
    h_sw, l_sw = swatches(variants)

    # Row 0: Cold 4x4 viewport latency (linear)
    grouped(axes[0, 0], std, variants, lambda k, v: get(k, v, "viewport_ms"), run, lambda v: f"{v:.0f}",
            "Cold 4×4 viewport latency (ms)", [lat_lbl[k] for k in std])
    top_legend(axes[0, 0], h_sw, l_sw, "A · Cold 4×4 viewport latency — COGs & Zarr v2 (linear ms)", ncol=3)
    if heavy:
        def sec_sum(k, v):
            s = get(k, v, "viewport_ms")
            if not s:
                return None
            return {**s, "median": s["median"] / 1000.0, "p25": s["p25"] / 1000.0, "p75": s["p75"] / 1000.0}
        grouped(axes[0, 1], heavy, variants, sec_sum, run, lambda v: f"{v:.1f}s",
                "Latency (seconds)", [lat_lbl[k] for k in heavy])
        axes[0, 1].set_title("B · 64-band S3 Zarr v3 (linear s)", pad=10 + 14)

    # Row 1: Total server CPU-seconds (linear) + peak RSS below
    grouped(axes[1, 0], std, variants, lambda k, v: get(k, v, "cpu_s"), run, lambda v: f"{v:.2f}",
            "Total server CPU-seconds", [res_lbl[k] for k in std])
    axes[1, 0].set_title("C · Total server CPU-seconds (view + pan, linear) · peak RSS below", pad=10)
    if heavy:
        grouped(axes[1, 1], heavy, variants, lambda k, v: get(k, v, "cpu_s"), run, lambda v: f"{v:.1f}",
                "CPU-seconds", [res_lbl[k] for k in heavy])
        axes[1, 1].set_title("D · 64-band S3 Zarr v3 CPU", pad=10)

    sub = "All bars start at 0 on linear axes (AlphaEarth 64-band Zarr v3 fetches 542 MiB and gets its own linear scale). Cold 4×4 viewport + 8-tile pan, fresh process per trial."
    if cpu_x and rss_x:
        sub = f"Real cloud data: cogzilla uses {rng(cpu_x)} less CPU and {rng(rss_x)} less peak RSS than TiTiler. " + sub
    finish(fig, run, "bench-io-cold-remote.png", out, "Cold remote reads on real S3/GCS data", sub)


def chart_io_synthetic(run: Run, out: Path):
    io = run.load("io")
    if not io:
        return print("skip bench-io-cold-remote.png: io.json not found")
    keys = [k for k in io if S(io, k, "cogzilla_coalesce0", "viewport_ms")]
    if not keys:
        return print("skip bench-io-cold-remote.png: io.json has no viewport data")
    variants = [("cogzilla_coalesce0", "cogzilla (default)", BLUE),
                ("cogzilla_coalesce1", "cogzilla COGZILLA_RANGE_COALESCE_MS=1", TEAL),
                ("titiler", f"TiTiler {run.manifest.get('titiler.core') or ''}".strip(), AMBER)]
    fig, axes = new_fig(1, 2, 14, 6.4)
    sp, rq = [], []  # per-key (default speedup, opt-in speedup) / request reduction
    for metric, ax, ylabel, fmt, lst in (("viewport_ms", axes[0, 0], "Cold 4×4 viewport latency (ms)", lambda v: f"{v:.0f}", sp),
                                          ("viewport_reqs", axes[0, 1], "Origin HTTP requests (exact count)", lambda v: f"{v:.0f}", rq)):
        get = lambda k, v, m=metric: S(io, k, v, m)
        tl = []
        for k in keys:
            t = S(io, k, "titiler", metric)
            r0, r1 = ratio(t, get(k, "cogzilla_coalesce0")), ratio(t, get(k, "cogzilla_coalesce1"))
            lst.append((r0, r1))
            word = "faster" if metric == "viewport_ms" else "fewer"
            tl.append(f"{IO_NAMES.get(k, k)}\n{fx(r0)} {word}\n({fx(r1)} opt-in)" if t else f"{IO_NAMES.get(k, k)}\nno TiTiler ref")
        grouped(ax, keys, variants, get, run, fmt, ylabel, tl)
        h, l = swatches(variants)
        top_legend(ax, h, l, ylabel, ncol=1)
    r_ms = [r[0] for r in sp if r[0]]
    r_rq = [r[0] for r in rq if r[0]]
    sub = "cogzilla vs TiTiler on a cold start (fresh process, 25 ms RTT origin, nothing cached)."
    if r_ms:
        sub = (f"Cold 4×4 viewport is {rng(r_ms)} faster than TiTiler"
               + (f" with {rng(r_rq)} fewer origin requests" if r_rq else "")
               + " (fresh process, 25 ms RTT origin, nothing cached).")
    finish(fig, run, "bench-io-cold-remote.png", out, "Cold remote reads: fewer round-trips, faster first paint", sub)


# ---------------------------------------------------------------- chart 2: core scaling
def chart_cpu(run: Run, out: Path):
    cpu = run.load("cpu")
    if not cpu:
        return print("skip bench-concurrency-overload.png: cpu.json not found")
    wls = list(dict.fromkeys(k.split("/")[0] for k in cpu))
    fig, axes = new_fig(len(wls), 2, 13, 4.9 * len(wls) + 1.3)
    variants = [("cogzilla", "cogzilla", BLUE), ("titiler", "TiTiler", AMBER)]
    speed_txt = []
    for r, wl in enumerate(wls):
        cores = sorted({int(k.split("=")[1]) for k in cpu if k.startswith(wl + "/")})
        key = lambda c: f"{wl}/cores={c}"
        cmax = cores[-1]
        for ci, (metric, ylabel) in enumerate((("req_per_s", "Throughput (req/s)"), ("p50_ms", "p50 latency (ms)"))):
            ax = axes[r, ci]
            hs, ls = [], []
            for vid, name, color in variants:
                h = line(ax, range(len(cores)), [S(cpu, key(c), vid, metric) for c in cores], color, run=run,
                         marker="o" if vid == "cogzilla" else "s")
                rss, cs = S(cpu, key(cmax), vid, "steady_rss_mib"), S(cpu, key(cmax), vid, "cpu_s_per_1k_tiles")
                if h:
                    hs.append(h)
                    stats = (f"{med(rss):.0f} MiB RSS, {med(cs):.1f} CPU-s/1k" if rss and cs else "")
                    ls.append(f"{name} @ {cmax} cores: {stats}" if stats else name)
            ax.set_xticks(range(len(cores)), [str(c) for c in cores])
            ax.set_xlabel("Cores pinned (taskset) · TiTiler workers = cores")
            ax.set_ylabel(ylabel)
            ax.margins(x=0.06, y=0.18)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.4)  # headroom so the callout never covers the 1..48-core curves
            top_legend(ax, hs, ls, f"{CPU_NAMES.get(wl, wl)} — {ylabel.split(' (')[0].lower()}", ncol=1)
            rr = ratio(S(cpu, key(cmax), "cogzilla", metric), S(cpu, key(cmax), "titiler", metric))
            if rr:
                if metric == "req_per_s":
                    callout(ax, f"{cmax} cores: {fx(rr)} TiTiler throughput", "ul")
                    speed_txt.append(rr)
                else:
                    callout(ax, f"{cmax} cores: {fx(1 / rr)} lower p50 vs TiTiler" if rr < 1 else f"{cmax} cores: {fx(rr)} TiTiler p50", "ul")
    sub = "Throughput and p50 latency as cores scale, cogzilla vs TiTiler (uvicorn workers = cores), warm tiles, closed-loop load."
    if speed_txt:
        sub = f"At the largest core count cogzilla serves {rng(speed_txt)} TiTiler's throughput. " + sub
    finish(fig, run, "bench-concurrency-overload.png", out, "Core scaling: throughput, latency, memory and CPU cost", sub)


# ---------------------------------------------------------------- chart 3: AIMD + knobs
def chart_aimd_knobs(run: Run, out: Path):
    aimd, knobs = run.load("aimd"), run.load("knobs")
    if not aimd and not knobs:
        return print("skip bench-aimd-knobs.png: aimd.json and knobs.json not found")
    fig, axes = new_fig(2, 2, 13, 9.2)
    missing = []
    variants = [("aimd_off", "AIMD off", SLATE), ("aimd_on", "AIMD on", BLUE)]

    if aimd:
        ks = sorted([k for k in aimd if k.startswith(("rps=", "c="))], key=num_key)
        is_open = any(k.startswith("rps=") for k in ks)
        xs = list(range(len(ks)))
        xl = [k.split("=")[-1] for k in ks]

        def aimd_panel(ax, left, right, ttl, yl, yr, logy):
            hs, ls = [], []
            for vid, name, c in variants:
                h = line(ax, xs, [S(aimd, k, vid, left) for k in ks], c, run=run, marker="o")
                if h:
                    hs.append(h); ls.append(f"{name} · {yl.split(' (')[0]}")
            ax2 = ax.twinx()
            ax2.spines["right"].set_visible(True)
            ax2.grid(False)
            for vid, name, c in variants:
                h = line(ax2, xs, [S(aimd, k, vid, right) for k in ks], c, ls="--", marker="s", run=run)
                if h:
                    hs.append(h); ls.append(f"{name} · {yr.split(' (')[0]}")
            ax.set_xticks(xs, xl)
            ax.set_xlabel("Offered arrival rate (open-loop req/s)" if is_open else "Offered concurrency (closed-loop clients)")
            ax.set_ylabel(yl + "  (solid)")
            ax2.set_ylabel(yr + "  (dashed)")
            if logy:
                ax.set_yscale("log"); ax2.set_yscale("log")
                for a in (ax, ax2):
                    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            else:
                ax.set_ylim(bottom=0); ax2.set_ylim(bottom=0)
            ax.margins(x=0.06, y=0.15); ax2.margins(y=0.15)
            top_legend(ax, hs, ls, ttl, ncol=2)

        aimd_panel(axes[0, 0], "p99_ms", "healthz_p99_ms", "A · Tail latency under overload", "Accepted-200 p99 (ms)", "/healthz p99 (ms)", True)
        aimd_panel(axes[0, 1], "accepted_rps", "shed_pct", "B · Goodput vs load shedding", "Accepted 200 (req/s)", "429/503 shed (%)", False)
    else:
        missing.append("aimd.json")
        for ax in axes[0]:
            ax.axis("off")

    cache, wmem = S(knobs, "cache_mb"), S(knobs, "working_mem_mb")

    def cap_overlay(ax, xs, ks):
        for x, k in zip(xs, ks):
            pk, ok = S(wmem, k, "peak_rss_mib"), S(wmem, k, "ok_200")
            if not pk:
                continue
            rejected = ok and med(ok) == 0
            note = f"{med(pk):.0f} MiB" + ("\nrejected pre-alloc" if rejected else "")
            ax.annotate(note, (x, med(pk)), xytext=(8, 12) if rejected else (0, -16), textcoords="offset points",
                        ha="left" if rejected else "center", va="bottom" if rejected else "top", fontsize=7.5, color=INK)
        return []

    def knob_panel(ax, section, left, right, ttl, xlabel, yl, yr, lc, rc, xfmt, extra=None):
        ks = sorted(section, key=num_key)
        xs = list(range(len(ks)))
        h1 = line(ax, xs, [S(section, k, *left) for k in ks], lc, run=run, marker="o")
        ax2 = ax.twinx()
        ax2.spines["right"].set_visible(True)
        ax2.grid(False)
        h2 = line(ax2, xs, [S(section, k, *right) for k in ks], rc, ls="--", marker="s", run=run)
        ax.set_xticks(xs, [xfmt(k) for k in ks])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(yl + "  (solid)", color=lc)
        ax2.set_ylabel(yr + "  (dashed)", color=rc)
        ax.set_ylim(bottom=0); ax2.set_ylim(bottom=0)
        ax.margins(x=0.08, y=0.15); ax2.margins(y=0.15)
        if extra:
            extra(ax, xs, ks)
        top_legend(ax, [h for h in (h1, h2) if h], [l for h, l in ((h1, yl), (h2, yr)) if h], ttl, ncol=2)
        return ax2

    if cache:
        knob_panel(axes[1, 0], cache, ("req_per_s",), ("steady_rss_mib",), "C · --cache-mb sweep", "--cache-mb",
                   "Throughput (req/s)", "Steady RSS (MiB)", BLUE, SLATE, lambda k: "off" if num_key(k) == 0 else k)
    else:
        missing.append("knobs.json[cache_mb]"); axes[1, 0].axis("off")
    if wmem:
        ax2 = knob_panel(axes[1, 1], wmem, ("peak_rss_mib",), ("backpressure_413_503",), "D · working-memory cap vs peak RSS under bulk flood",
                         "Working-memory cap (MiB)", "Peak RSS (MiB)", "Rejected 413/503 (requests)", BLUE, RED,
                         lambda k: f"{k} MiB", extra=cap_overlay)
        ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
    else:
        missing.append("knobs.json[working_mem_mb]"); axes[1, 1].axis("off")
    if missing:
        print(f"note: bench-aimd-knobs.png missing {', '.join(missing)} - those panels left blank")

    sub = "Adaptive concurrency limiting (A, B) and the cache and working-memory knobs (C, D), cogzilla only, 4-core pin for AIMD."
    if aimd:
        ks = sorted([k for k in aimd if k.startswith(("rps=", "c="))], key=num_key)
        if ks:
            hi = ks[-1]
            off, on = S(aimd, hi, "aimd_off", "p99_ms"), S(aimd, hi, "aimd_on", "p99_ms")
            r = ratio(off, on)
            unit = "req/s" if hi.startswith("rps=") else "offered clients"
            if r and r > 1:
                sub = f"At {hi.split('=')[-1]} {unit} AIMD keeps 200 OK p99 {fx(r)} lower ({med(on):.0f} vs {med(off):.0f} ms). " + sub
    finish(fig, run, "bench-aimd-knobs.png", out, "Overload control and tuning knobs", sub)


# ---------------------------------------------------------------- chart 4: GPU vs CPU
def chart_gpu(run: Run, out: Path):
    gpu = run.load("gpu")
    if not gpu:
        return print("skip bench-gpu-vs-cpu.png: gpu.json not found")
    # Drop degenerate workloads (e.g. a bad bbox URL returning an error page in <0.5 ms).
    keys = [k for k, v in gpu.items()
            if min((med(S(v, vid, "p50_ms")) for vid in v), default=0) >= 0.5]
    if not keys:
        return print("skip bench-gpu-vs-cpu.png: no workload with median p50 >= 0.5 ms")
    gname = (run.manifest.get("gpu") or "GPU").splitlines()[0]
    cname = (run.manifest.get("cpu_model") or "CPU").replace("AMD ", "").replace(" 24-Core Processor", "").replace("-Core Processor", "")
    variants = [("gpu_never", f"CPU ({cname})", SLATE), ("gpu_auto", f"{gname} (Vulkan)", TEAL)]
    fig, axes = new_fig(1, 2, 13, 6.2)
    sp = []
    for ax, metric, ylabel, fmt, up in ((axes[0, 0], "req_per_s", "Throughput (req/s)", lambda v: f"{v:.0f}", True),
                                         (axes[0, 1], "p99_ms", "p99 latency (ms)", lambda v: f"{v:.0f}", False)):
        get = lambda k, v, m=metric: S(gpu, k, v, m)
        tl = []
        for k in keys:
            g, c = get(k, "gpu_auto"), get(k, "gpu_never")
            r = ratio(g, c) if up else ratio(c, g)
            if up and r:
                sp.append(r)
            tl.append(f"{GPU_NAMES.get(k, k)}\n{fx(r)} {'throughput' if up else 'lower p99'}")
        grouped(ax, keys, variants, get, run, fmt, ylabel, tl)
        h, l = swatches(variants)
        top_legend(ax, h, l, ylabel, ncol=1)
    sub = "cogzilla-server with COGZILLA_GPU_POLICY=auto vs never on the same host, warm tiles."
    if sp:
        sub = f"GPU delivers {rng(sp)} the CPU throughput across these workloads. " + sub
    finish(fig, run, "bench-gpu-vs-cpu.png", out, "GPU (Vulkan) vs CPU rendering", sub, gpu=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "benches/results/v0.15-thales")
    ap.add_argument("--out", type=Path, default=ROOT / "assets")
    a = ap.parse_args()
    if not a.results.is_dir():
        ap.error(f"results directory not found: {a.results}")
    a.out.mkdir(parents=True, exist_ok=True)
    if not (a.results / "manifest.json").exists():
        print("warning: manifest.json missing; footers will lack provenance")
    for fn in (chart_io, chart_cpu, chart_aimd_knobs, chart_gpu):
        run = Run(a.results)  # fresh counters per chart
        fn(run, a.out)


if __name__ == "__main__":
    main()
