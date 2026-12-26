#!/usr/bin/env python3
"""Compares the baseline with our variants across machines.

    compare_machines.py results/machines/*/benchmarks.csv

Each CSV comes from one run of bench/run_bench.sh on one machine (run it with
OUT_DIR=results/machines/<name> MACHINE=<name>). For every machine, graph and
thread count this prints the baseline's time per iteration, the fastest of
our variants at that thread count, and how many times faster it is than the
baseline at the same thread count. It reads the BFS and SSSP files
(benchmarks-bfs.csv, benchmarks-sssp.csv) the same way; their times are of
a whole run, not per iteration. Give it one algorithm's files at a time.
"""

import argparse
import csv
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv", nargs="+", help="benchmarks.csv files, one per machine")
    args = ap.parse_args()

    # (machine, graph, threads) -> {variant: seconds per iteration}
    runs = defaultdict(dict)
    baseline_of = {}
    for path in args.csv:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                key = (row["machine"], row["graph"], int(row["threads"]))
                per_iter = "median_s_per_iter" in row
                runs[key][row["variant"]] = float(row["median_s_per_iter" if per_iter else "median_s"])
                baseline_of[key] = row["baseline"]

    unit = "ms/it" if per_iter else "ms"
    print(f"{'machine':<16} {'graph':<18} {'threads':>7} {'baseline ' + unit:>15} "
          f"{'best variant':<14} {unit:>9} {'x faster':>9}")
    for key in sorted(runs):
        times = runs[key]
        base = baseline_of[key]
        if base not in times:
            continue
        ours = {v: t for v, t in times.items() if v != base}
        if not ours:
            continue
        best = min(ours, key=ours.get)
        machine, graph, threads = key
        print(f"{machine:<16} {graph:<18} {threads:>7} {times[base] * 1e3:>15.3f} "
              f"{best.split('_', 1)[1]:<14} {ours[best] * 1e3:>9.3f} "
              f"{times[base] / ours[best]:>9.2f}")


if __name__ == "__main__":
    main()
