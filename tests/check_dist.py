#!/usr/bin/env python3
"""Checks a BFS or SSSP distances file against a reference.

Two modes:

    check_dist.py --algo bfs|sssp --graph G.txt --dist D.txt
                                    compare D to NetworkX on graph G
    check_dist.py --ref REF.txt --dist D.txt
                                    compare D to another distances file
                                    (e.g. the serial output)

A distances file has one "vertex distance" line per vertex, as written by
`bin/<algorithm>_<variant> <graph> -o D.txt`; -1 means not reachable. The
source is not passed in: it is the one vertex at distance 0.

Distances are integers, so the pass criterion is exact equality at every
vertex, reachable or not.

Exit status: 0 = pass, 1 = fail, 2 = bad input.
"""

import argparse
import sys

WEIGHT_MAX = 255


def edge_weight(u, v):
    """Weight of the edge u -> v. Keep in step with edge_weight() in src/sssp_weights.h."""
    m = 0xFFFFFFFF
    h = ((u * 0x9E3779B1) & m) ^ ((v * 0x85EBCA77) & m)
    h ^= h >> 15
    h = (h * 0x2C1B3C6D) & m
    h ^= h >> 12
    return 1 + h % WEIGHT_MAX


def read_dist(path):
    """Reads a distances file into a list indexed by vertex id."""
    dist = {}
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 2:
                sys.exit(f"error: {path}:{line_no}: expected 'vertex distance'")
            v, d = int(parts[0]), int(parts[1])
            if v in dist:
                sys.exit(f"error: {path}:{line_no}: vertex {v} listed twice")
            dist[v] = d

    # Vertices must be exactly 0..n-1, as the C++ code numbers them.
    n = len(dist)
    if set(dist) != set(range(n)):
        sys.exit(f"error: {path}: vertex ids are not exactly 0..{n - 1}")
    return [dist[v] for v in range(n)]


def networkx_dist(graph_path, algo, source):
    """Computes the reference distances for a SNAP edge list with NetworkX."""
    import networkx as nx

    # DiGraph keeps one copy of each u -> v and keeps self-loops, which is
    # exactly what common.h's CSR builder does.
    g = nx.read_edgelist(graph_path, create_using=nx.DiGraph,
                         nodetype=int, comments="#")

    # The C++ loader sets n = max id + 1, so ids that never appear in an
    # edge are still vertices. Add them here too.
    n = max(g.nodes) + 1 if g.number_of_nodes() else 0
    g.add_nodes_from(range(n))

    if algo == "bfs":
        reached = nx.single_source_shortest_path_length(g, source)
    else:
        for u, v in g.edges:
            g[u][v]["weight"] = edge_weight(u, v)
        reached = nx.single_source_dijkstra_path_length(g, source)
    return [reached.get(v, -1) for v in range(n)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--graph", help="graph file: compare against NetworkX")
    src.add_argument("--ref", help="distances file: compare against it")
    ap.add_argument("--algo", choices=["bfs", "sssp"],
                    help="what the distances are (needed with --graph)")
    ap.add_argument("--dist", required=True, help="distances file to check")
    args = ap.parse_args()
    if args.graph and not args.algo:
        ap.error("--graph needs --algo")

    try:
        got = read_dist(args.dist)
        if args.graph:
            sources = [v for v, d in enumerate(got) if d == 0]
            if len(sources) != 1:
                print(f"FAIL  {len(sources)} vertices at distance 0, expected exactly the source")
                return 1
            want = networkx_dist(args.graph, args.algo, sources[0])
        else:
            want = read_dist(args.ref)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if len(got) != len(want):
        print(f"FAIL  vertex count {len(got)}, expected {len(want)}")
        return 1

    wrong = [v for v in range(len(got)) if got[v] != want[v]]
    reached = sum(d >= 0 for d in got)
    if wrong:
        v = wrong[0]
        print(f"FAIL  {len(wrong)} of {len(got)} vertices differ; first: vertex {v}"
              f" is {got[v]}, expected {want[v]}")
        return 1
    print(f"PASS  all {len(got)} distances equal  reached = {reached}"
          f"  max = {max(got, default=0)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
