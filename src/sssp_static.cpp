// sssp_static.cpp — OpenMP SSSP with static scheduling.
//
// Identical to sssp_serial.cpp except that the sweep is split across threads
// with `schedule(static)`: thread t gets one contiguous block of n / T
// vertices. Nothing else changes, so the speedup over serial measures naive
// parallelism alone.
//
// Static blocks contain equal numbers of vertices, not equal numbers of
// in-edges, so on power-law graphs some threads get far more work than
// others, exactly as in pagerank_static.cpp. That load imbalance is what
// dynamic over-partitioning (sssp_dynamic.cpp) targets, so it is measured
// here, not fixed.
//
// Races: none. The sweep reads only the previous round's array and each
// vertex writes only its own entry of the new one. "Did anything change" is
// an OpenMP reduction; distances are integers and min does not depend on
// order, so they are exactly the serial ones at any thread count.
//
// Usage:  bin/sssp_static <graph-file> [-t threads] [-s source] [-o dist.txt] [options]
//         (options are listed in source_driver.h)

#include <vector>

#include <omp.h>

#include "source_driver.h"
#include "sssp_weights.h"

using namespace std;

// The sweep must stay scalar. An integer minimum may be taken in any order,
// so, unlike PageRank's floating-point sum, the compiler is free to turn the
// inner loop into gathers by itself, and GCC 11 and 13 do at -O3
// -march=native. This variant would then be a second SIMD one. Check:
// `objdump -d bin/sssp_static` must show no vpgather*.
#pragma GCC optimize("no-tree-vectorize")

SourceResult sssp_static(const CSRGraph& g, const SourceParams& p)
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

        // The sweep, split into equal vertex blocks per thread.
        int changed = 0;
        #pragma omp parallel for schedule(static) reduction(|:changed)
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
    return run_source_variant(argc, argv, "sssp", "static", sssp_static);
}
