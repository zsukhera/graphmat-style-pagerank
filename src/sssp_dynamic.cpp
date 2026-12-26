// sssp_dynamic.cpp — OpenMP SSSP with dynamic over-partitioning.
//
// Identical to sssp_static.cpp except for the schedule of the sweep:
// `schedule(dynamic, chunk)` with chunk = ceil(n / (K * T)), the rule
// pagerank_dynamic.cpp uses. The rows are split into P = K * T equal-vertex
// partitions (K = -p, T = threads), many more than threads, and handed out at
// run time, which is GraphMat's load balancing: a thread that draws a
// partition holding most of the in-edges no longer holds the others up.
//
// Races: none, for the same reason as static. A partition is a contiguous
// range of rows handed to exactly one thread, and which thread computes a row
// changes nothing about its value.
//
// Usage:  bin/sssp_dynamic <graph-file> [-t threads] [-p partitions] [-s source] [-o dist.txt] [options]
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
// `objdump -d bin/sssp_dynamic` must show no vpgather*.
#pragma GCC optimize("no-tree-vectorize")

SourceResult sssp_dynamic(const CSRGraph& g, const SourceParams& p)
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

    // At least 1: K * T can exceed n on tiny graphs. 64-bit so K * T cannot overflow.
    const int64_t parts = static_cast<int64_t>(p.partitions) * omp_get_max_threads();
    const int chunk = static_cast<int>(max<int64_t>(1, (n + parts - 1) / parts));

    const double t_start = omp_get_wtime();

    for (int round = 0;; ++round) {
        // Re-read after each swap(dist, dist_new).
        const dist_t* cur = dist.data();
        dist_t* nxt = dist_new.data();

        // The sweep, over-partitioned and handed out dynamically.
        int changed = 0;
        #pragma omp parallel for schedule(dynamic, chunk) reduction(|:changed)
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
    return run_source_variant(argc, argv, "sssp", "dynamic", sssp_dynamic);
}
