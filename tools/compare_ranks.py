#!/usr/bin/env python3
"""Checks that two ranks files rank the vertices the same way.

    compare_ranks.py ranks_graphmat.txt ranks_serial.txt [--top 100]

Used for the GraphMat baseline, whose ranks cannot match ours to 1e-6: it
computes in float, and it never updates a vertex that has no in-edges (that
vertex keeps GraphMat's initial value), while our variants use double and
update every vertex. Both files are normalized to sum to 1, then this prints
the L1 distance, the Spearman rank correlation, and how many of the top-k
vertices the two files share. On a graph where every vertex has an in-edge
the two computations are the same, so the L1 distance is at float rounding
level.

A ranks file has one "vertex rank" line per vertex, as written by -o.
Exit status: 0 = the top-k sets agree in at least 90% of their vertices and
Spearman >= 0.99, 1 = they do not.
"""

import argparse
import sys

import numpy as np
from scipy.stats import spearmanr


def read_ranks(path):
    data = np.loadtxt(path, ndmin=2)
    ranks = np.zeros(int(data[:, 0].max()) + 1)
    ranks[data[:, 0].astype(np.int64)] = data[:, 1]
    return ranks / ranks.sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("a", help="ranks file, e.g. from bin/graphmat/pagerank_graphmat -o")
    ap.add_argument("b", help="ranks file, e.g. from bin/pagerank_serial -o")
    ap.add_argument("--top", type=int, default=100, help="size of the top-k comparison")
    args = ap.parse_args()

    a, b = read_ranks(args.a), read_ranks(args.b)
    if len(a) != len(b):
        sys.exit(f"error: {len(a)} vertices in {args.a}, {len(b)} in {args.b}")
    k = min(args.top, len(a))
    top_a = set(np.argsort(-a, kind="stable")[:k])
    top_b = set(np.argsort(-b, kind="stable")[:k])
    shared = len(top_a & top_b)
    rho = spearmanr(a, b)[0]

    print(f"vertices:      {len(a)}")
    print(f"L1 distance:   {np.abs(a - b).sum():.3e}")
    print(f"Spearman rho:  {rho:.6f}")
    print(f"top-{k} shared: {shared} of {k}")
    return 0 if shared >= 0.9 * k and rho >= 0.99 else 1


if __name__ == "__main__":
    sys.exit(main())
