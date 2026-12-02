#!/usr/bin/env python3
"""Explains the difference between GraphMat's PageRank ranks and ours.

    graphmat_semantics.py data/rmat-20.txt [-i 100]

GraphMat's PageRank (src/PageRank.cpp in its repository) computes
x = alpha + (1 - alpha) * A^T D^-1 x in float, starting from 0.3, and its
runtime applies the update only to vertices that receive a message, so a
vertex with no in-edges keeps 0.3. This script computes, with NumPy:

  ours      our PageRank (double, dangling rank spread over all vertices)
  rule      GraphMat's update applied to every vertex
  graphmat  GraphMat's update applied only to vertices with an in-edge

and prints the L1 distance, Spearman correlation and top-100 overlap of
"rule" and "graphmat" against "ours", in the format of compare_ranks.py.
If "rule" agrees with ours to rounding and "graphmat" reproduces what
compare_ranks.py measured for the real GraphMat binary, the one rule
explains the whole difference. Reads the graph as common.h does.
"""

import argparse

import numpy as np
from scipy.stats import spearmanr


def load(path):
    edges = np.loadtxt(path, dtype=np.int64, comments="#", ndmin=2)
    n = int(edges.max()) + 1
    keys = np.unique(edges[:, 0] * n + edges[:, 1])  # duplicates removed, self-loops kept
    return n, keys // n, keys % n


def ours(n, src, dst, d, iters):
    out_deg = np.bincount(src, minlength=n)
    dangling = out_deg == 0
    x = np.full(n, 1.0 / n)
    for _ in range(iters):
        c = np.where(dangling, 0.0, x / np.maximum(out_deg, 1))
        x = (1 - d) / n + d * np.bincount(dst, weights=c[src], minlength=n) + d * x[dangling].sum() / n
    return x / x.sum()


def graphmat(n, src, dst, d, iters, only_with_in_edges):
    out_deg = np.bincount(src, minlength=n)
    has_in = np.bincount(dst, minlength=n) > 0
    alpha = np.float32(1 - d)
    x = np.full(n, 0.3, dtype=np.float32)
    for _ in range(iters):
        c = np.where(out_deg > 0, x / np.maximum(out_deg, 1), 0).astype(np.float32)
        new = (alpha + (1 - alpha) * np.bincount(dst, weights=c[src], minlength=n)).astype(np.float32)
        x = np.where(has_in, new, x) if only_with_in_edges else new
    x = x.astype(np.float64)
    return x / x.sum()


def compare(a, b, k=100):
    k = min(k, len(a))
    shared = len(set(np.argsort(-a, kind="stable")[:k]) & set(np.argsort(-b, kind="stable")[:k]))
    return f"L1 = {np.abs(a - b).sum():.3e}  Spearman = {spearmanr(a, b)[0]:.6f}  top-{k} shared = {shared}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("graph")
    ap.add_argument("-i", "--iters", type=int, default=100)
    ap.add_argument("-d", "--damping", type=float, default=0.85)
    args = ap.parse_args()

    n, src, dst = load(args.graph)
    ref = ours(n, src, dst, args.damping, args.iters)
    no_in = int((np.bincount(dst, minlength=n) == 0).sum())
    print(f"{args.graph}: {n} vertices, {len(src)} edges, {no_in} without in-edges")
    print(f"  rule on every vertex     vs ours: {compare(graphmat(n, src, dst, args.damping, args.iters, False), ref)}")
    print(f"  rule, in-edges only      vs ours: {compare(graphmat(n, src, dst, args.damping, args.iters, True), ref)}")


if __name__ == "__main__":
    main()
