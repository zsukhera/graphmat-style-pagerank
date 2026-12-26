// sssp_serial.cpp — serial single-source shortest paths baseline.
//
// Every parallel SSSP variant is checked against this file's output, so it is
// kept deliberately simple: one thread, no SIMD, no tricks.
//
// SSSP is written the way PageRank is in this project: as a generalized
// sparse matrix-vector multiply over the transposed adjacency matrix Aᵀ, here
// with (min, +) in place of (+, *). One sweep is one round of Bellman-Ford:
//
//     dist_new[v] = min( dist[v],  min over edges u -> v of  dist[u] + w(u, v) )
//
// with the steps of GraphMat's SSSP program mapped as:
//     SEND_MESSAGE     dist[u]
//     PROCESS_MESSAGE  dist[u] + w(u, v) for each in-neighbor u of v
//     REDUCE           the minimum of those
//     APPLY            dist_new[v] = min(dist[v], that minimum)
//
// GraphMat runs the same rounds but sends only from the vertices whose
// distance changed in the previous round, along their out-edges. Here every
// round is a full pull over all edges, exactly like a PageRank iteration: it
// does more work per round, and every vertex writes only its own entry, so it
// is race-free on the CSR of Aᵀ. After each round both hold the same
// distances, and both stop when a round changes nothing.
//
// Distances are read from the previous round's array and written to a second
// one, as PageRank does with its ranks, so the result does not depend on the
// order the vertices are visited in. Edge weights are integers in 1..255
// computed from the edge's endpoints (sssp_weights.h), built before the timer
// starts. An unreached vertex holds DIST_INF, which is small enough to add a
// weight to without overflow, so the inner loop needs no test for it.
//
// Usage:  bin/sssp_serial <graph-file> [-s source] [-o dist.txt] [options]
//         (options are listed in source_driver.h)

#include <vector>

#include <omp.h>  // only for omp_get_wtime(); this variant runs on one thread

#include "source_driver.h"
#include "sssp_weights.h"

using namespace std;

// The sweep must stay scalar. An integer minimum may be taken in any order,
// so, unlike PageRank's floating-point sum, the compiler is free to turn the
// inner loop into gathers by itself, and GCC 11 and 13 do at -O3
// -march=native. This variant would then be a second SIMD one. Check:
// `objdump -d bin/sssp_serial` must show no vpgather*.
#pragma GCC optimize("no-tree-vectorize")

// Runs Bellman-Ford on g from p.source until a round changes no distance.
SourceResult sssp_serial(const CSRGraph& g, const SourceParams& p)
{
    const vid_t n = g.n;
    SourceResult res;

    // Once per process: with -r the driver calls this function once per repeat.
    static const vector<dist_t> weights = csr_weights(g);

    vector<dist_t> dist(n, DIST_INF);      // distances after the previous round
    vector<dist_t> dist_new(n, DIST_INF);  // distances being computed this round
    dist[p.source] = 0;

    const eid_t* row_ptr = g.row_ptr.data();
    const vid_t* col_idx = g.col_idx.data();
    const dist_t* w = weights.data();

    const double t_start = omp_get_wtime();

    for (int round = 0;; ++round) {
        // Re-read after each swap(dist, dist_new).
        const dist_t* cur = dist.data();
        dist_t* nxt = dist_new.data();

        // The sweep. Each vertex writes only nxt[v], so iterations of the
        // outer loop are independent; the parallel variants split it.
        int changed = 0;
        for (vid_t v = 0; v < n; ++v) {
            dist_t best = cur[v];
            for (eid_t k = row_ptr[v]; k < row_ptr[v + 1]; ++k)
                best = min(best, cur[col_idx[k]] + w[k]);
            nxt[v] = best;
            changed |= (best != cur[v]);
        }

        swap(dist, dist_new);
        res.iterations = round + 1;
        if (!changed) break;
    }

    res.seconds = omp_get_wtime() - t_start;
    res.dist = move(dist);
    return res;
}

int main(int argc, char** argv)
{
    return run_source_variant(argc, argv, "sssp", "serial", sssp_serial,
                              /*parallel=*/false);
}
