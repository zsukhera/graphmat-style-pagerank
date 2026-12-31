// sssp_weights.h — edge weights for the SSSP variants and the GraphMat SSSP baseline.
//
// Header-only. The graph files hold no weights, so every edge u -> v gets an
// integer weight in 1..WEIGHT_MAX computed from (u, v) alone. Nothing is
// stored in a file and nothing depends on edge order, so our variants,
// GraphMat and the NetworkX check (tests/check_dist.py has the same function)
// all see the same weighted graph. Uniform integers in 1..255 are the weights
// the GAP benchmark suite gives its SSSP graphs.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "sell.h"
#include "source_driver.h"

// Weight of the edge u -> v. Keep in step with edge_weight() in tests/check_dist.py.
inline dist_t edge_weight(vid_t u, vid_t v) {
    uint32_t h = static_cast<uint32_t>(u) * 0x9E3779B1u ^ static_cast<uint32_t>(v) * 0x85EBCA77u;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    return static_cast<dist_t>(1 + h % WEIGHT_MAX);
}

// A shortest path has at most n - 1 edges, so this is what keeps every
// distance below DIST_INF.
inline void check_distance_range(const CSRGraph& g) {
    if (static_cast<int64_t>(g.n - 1) * WEIGHT_MAX >= DIST_INF) {
        std::cerr << "error: " << g.n << " vertices is too many for 32-bit distances\n";
        std::exit(1);
    }
}

// Weights in CSR order: w[k] is the weight of the edge col_idx[k] -> v, for
// every k in row v.
inline std::vector<dist_t> csr_weights(const CSRGraph& g) {
    check_distance_range(g);
    std::vector<dist_t> w(static_cast<size_t>(g.m));
    for (vid_t v = 0; v < g.n; ++v)
        for (eid_t k = g.row_ptr[v]; k < g.row_ptr[v + 1]; ++k)
            w[k] = edge_weight(g.col_idx[k], v);
    return w;
}

// Weights in the slot order of a SELLGraph: w[i] belongs to the edge stored
// in s.col_idx[i]. Padding slots get 0: they read the distance at index n,
// which the kernels keep at DIST_INF, so a padded candidate is DIST_INF and
// never wins the minimum.
inline std::vector<dist_t> sell_weights(const CSRGraph& g, const SELLGraph& s) {
    check_distance_range(g);
    std::vector<dist_t> w(s.col_idx.size(), 0);
    for (vid_t c = 0; c < s.num_chunks; ++c) {
        const vid_t width = s.width(c);
        for (int lane = 0; lane < SELL_C; ++lane) {
            const vid_t v = s.perm[static_cast<size_t>(c) * SELL_C + lane];
            for (vid_t j = 0; j < width; ++j) {
                const eid_t i = s.chunk_ptr[c] + SELL_C * j + lane;
                if (s.col_idx[i] < s.n) w[i] = edge_weight(s.col_idx[i], v);
            }
        }
    }
    return w;
}
