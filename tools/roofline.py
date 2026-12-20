#!/usr/bin/env python3
"""Roofline of GraphMat and our variants: arithmetic intensity against GFLOP/s.

    roofline.py results/machines/lab-i7-14700 --peak 1=86,16=960 --bw 89.6

Reads from the machine's results folder:
  benchmarks.csv  median seconds per iteration (bench/run_bench.sh)
  perf.csv        cache misses per iteration (bench/run_perf.sh)
  bandwidth.csv   measured triad bandwidth per thread count (bench/bandwidth.cpp),
                  unless --bw gives one bandwidth for every thread count (for
                  example the processor's published maximum)
and writes roofline-<graph>.png there, plus a table on stdout.

FLOPs per iteration are the algorithm's, the same for every code:
    E adds in the SpMV, plus 5 per vertex (1 divide in send, a multiply and
    an add in apply, a subtract and an add in the L1 difference).
Bytes per iteration from DRAM are estimated as cache-misses x 64 B (one
64-byte line per last-level-cache miss). Prefetched lines that never miss
and dirty write-backs are not counted, so this is an approximation; the
script also prints the bounds a simple model gives for our CSR loop:
    every array streamed once and the gathers hit in cache: 4E + 72N bytes
    every gather of contrib[] goes to memory:               12E + 72N bytes

--peak is the theoretical FP64 peak in GFLOP/s per thread count, which no
file records: cores x clock (GHz) x FLOP per cycle. An AVX2 core with two
FMA units does 16 FP64 FLOP per cycle.
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt

# Same categorical order as plot_bench.py (dataviz reference palette, light mode).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK = "#191919"
MUTED = "#666666"
GRID = "#e4e4e4"
LINE = 64  # bytes per cache line


def name(variant):
    return variant.split("/")[-1].removeprefix("pagerank_")


def per_threads(text):
    """"1=85,16=950" -> {1: 85.0, 16: 950.0}"""
    out = {}
    for item in text.split(","):
        t, v = item.split("=")
        out[int(t)] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("machine_dir", help="folder with benchmarks.csv, perf.csv and bandwidth.csv")
    ap.add_argument("--peak", required=True, help="theoretical FP64 GFLOP/s per thread count, e.g. 1=85,16=950")
    ap.add_argument("--bw", type=float, help="GB/s for every thread count, instead of bandwidth.csv")
    ap.add_argument("--graph", default="soc-LiveJournal1")
    ap.add_argument("-o", "--output-dir", help="default: machine_dir")
    args = ap.parse_args()
    out_dir = args.output_dir or args.machine_dir
    peak = per_threads(args.peak)

    def rows(fname):
        with open(os.path.join(args.machine_dir, fname), newline="") as f:
            return list(csv.DictReader(f))

    if args.bw:
        bw = {t: args.bw for t in peak}
    else:
        bw = {int(r["threads"]): float(r["triad_gb_per_s"]) for r in rows("bandwidth.csv")}
    secs = {(name(r["variant"]), int(r["threads"])): float(r["median_s_per_iter"])
            for r in rows("benchmarks.csv") if r["graph"] == args.graph}

    points = []  # (code, threads, intensity, gflops, dram GB/s)
    n = e = None
    for r in rows("perf.csv"):
        if r["graph"] != args.graph or r["cache-misses"] in ("", "NA"):
            continue
        code, t = name(r["variant"]), int(r["threads"])
        if (code, t) not in secs:
            continue
        n, e = int(r["vertices"]), int(r["edges"])
        flops = e + 5 * n
        dram = float(r["cache-misses"]) * LINE
        s = secs[(code, t)]
        points.append((code, t, flops / dram, flops / s / 1e9, dram / s / 1e9))
    if not points:
        raise SystemExit(f"no perf rows for {args.graph} with a matching benchmark time")

    flops = e + 5 * n
    model = (flops / (12 * e + 72 * n), flops / (4 * e + 72 * n))
    print(f"{args.graph}: {n:,} vertices, {e:,} edges, {flops / 1e6:.1f} M FLOP per iteration")
    print(f"model intensity of our CSR loop: {model[0]:.3f} to {model[1]:.3f} FLOP/byte")
    for t in sorted(bw):
        if t in peak:
            print(f"{t:>2} threads: bandwidth {bw[t]:.1f} GB/s, peak {peak[t]:.0f} GFLOP/s, "
                  f"ridge at {peak[t] / bw[t]:.1f} FLOP/byte")
    print(f"\n{'code':<10} {'thr':>3} {'FLOP/B':>7} {'GFLOP/s':>8} {'DRAM GB/s':>10} "
          f"{'% of bw':>8} {'% of roof':>9}")
    for code, t, ai, gf, gbs in points:
        roof = min(peak.get(t, float("inf")), bw[t] * ai) if t in bw else float("nan")
        pbw = 100 * gbs / bw[t] if t in bw else float("nan")
        print(f"{code:<10} {t:>3} {ai:>7.3f} {gf:>8.2f} {gbs:>10.1f} {pbw:>7.0f}% {100 * gf / roof:>8.0f}%")

    fig, ax = plt.subplots(figsize=(7.5, 5))
    lo, hi = 0.01, 100.0
    for i, t in enumerate(sorted(t for t in bw if t in peak)):
        ridge = peak[t] / bw[t]
        xs = [lo, ridge, hi]
        ax.plot(xs, [bw[t] * lo, peak[t], peak[t]], color=INK if i else MUTED,
                linewidth=2, linestyle="-" if i else "--")
        ax.annotate(f"{t} thread{'s' if t > 1 else ''}: {bw[t]:.0f} GB/s, {peak[t]:.0f} GFLOP/s",
                    (ridge, peak[t]), xytext=(6, 6), textcoords="offset points", color=MUTED, fontsize=9)
    ax.axvspan(*model, color=MUTED, alpha=0.12, linewidth=0)
    ax.text(model[1] * 1.1, 0.42, "model range of\nour CSR loop", transform=ax.get_xaxis_transform(),
            color=MUTED, fontsize=8)

    codes = list(dict.fromkeys(p[0] for p in points))
    for code, t, ai, gf, _ in points:
        c = COLORS[codes.index(code) % len(COLORS)]
        filled = t == max(p[1] for p in points)
        ax.plot(ai, gf, "o", markersize=9, markeredgewidth=2, markeredgecolor=c,
                markerfacecolor=c if filled else "white")
    for code in codes:
        ax.plot([], [], "o", color=COLORS[codes.index(code) % len(COLORS)], label=code)
    tmax = max(p[1] for p in points)
    ax.plot([], [], "o", markerfacecolor="white", markeredgecolor=MUTED, label="1 thread (hollow)")
    ax.plot([], [], "o", color=MUTED, label=f"{tmax} threads (filled)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_xlabel("arithmetic intensity (FLOP per byte from DRAM)")
    ax.set_ylabel("GFLOP/s")
    ax.set_title(f"Roofline: {args.graph} ({os.path.basename(os.path.normpath(args.machine_dir))})", color=INK)
    ax.grid(color=GRID, linewidth=1, which="major")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"roofline-{args.graph}.png")
    fig.savefig(out, dpi=150)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
