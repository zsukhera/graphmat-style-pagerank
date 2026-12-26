// bfs_dynamic.cpp — OpenMP BFS with dynamic over-partitioning.
//
// Identical to bfs_static.cpp except for the schedule of the sweep:
// `schedule(dynamic, chunk)` with chunk = ceil(n / (K * T)), the rule
// pagerank_dynamic.cpp uses. The rows are split into P = K * T equal-vertex
// partitions (K = -p, T = threads), many more than threads, and handed out at
// run time, which is GraphMat's load balancing. A thread that draws a
// partition full of vertices still looking for a parent no longer holds the
// others up.
//
// Races: none, for the same reason as static. A partition is a contiguous
// range of rows handed to exactly one thread, and which thread computes a row
// changes nothing about its value.
//
// Usage:  bin/bfs_dynamic <graph-file> [-t threads] [-p partitions] [-s source] [-o dist.txt] [options]
//         (options are listed in source_driver.h)

#include <vector>

#include <omp.h>

#include "source_driver.h"

using namespace std;

SourceResult bfs_dynamic(const CSRGraph& g, const SourceParams& p)
{
    const vid_t n = g.n;
    SourceResult res;

    vector<dist_t> depth(n, DIST_INF);      // depths after the previous level
    vector<dist_t> depth_new(n, DIST_INF);  // depths being computed this level
    depth[p.source] = 0;

    const eid_t* row_ptr = g.row_ptr.data();
    const vid_t* col_idx = g.col_idx.data();

    // At least 1: K * T can exceed n on tiny graphs. 64-bit so K * T cannot overflow.
    const int64_t parts = static_cast<int64_t>(p.partitions) * omp_get_max_threads();
    const int chunk = static_cast<int>(max<int64_t>(1, (n + parts - 1) / parts));

    const double t_start = omp_get_wtime();

    for (dist_t level = 0;; ++level) {
        // Re-read after each swap(depth, depth_new).
        const dist_t* cur = depth.data();
        dist_t* nxt = depth_new.data();

        // The sweep, over-partitioned and handed out dynamically.
        int64_t added = 0;
        #pragma omp parallel for schedule(dynamic, chunk) reduction(+:added)
        for (vid_t v = 0; v < n; ++v) {
            dist_t dv = cur[v];
            if (dv == DIST_INF) {
                for (eid_t k = row_ptr[v]; k < row_ptr[v + 1]; ++k) {
                    if (cur[col_idx[k]] == level) {
                        dv = level + 1;
                        ++added;
                        break;
                    }
                }
            }
            nxt[v] = dv;
        }

        swap(depth, depth_new);
        res.iterations = level + 1;
        if (added == 0) break;
    }

    res.seconds = omp_get_wtime() - t_start;
    res.dist = move(depth);
    return res;
}

int main(int argc, char** argv)
{
    return run_source_variant(argc, argv, "bfs", "dynamic", bfs_dynamic);
}
