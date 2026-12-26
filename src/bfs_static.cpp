// bfs_static.cpp — OpenMP BFS with static scheduling.
//
// Identical to bfs_serial.cpp except that the sweep is split across threads
// with `schedule(static)`: thread t gets one contiguous block of n / T
// vertices. Nothing else changes, so the speedup over serial measures naive
// parallelism alone.
//
// The work in a block is uneven twice over. Blocks hold equal numbers of
// vertices, not of in-edges, as in PageRank; and on a given level only the
// vertices without a depth look at their edges at all, so the work also
// follows where the frontier's neighbors sit. That is what dynamic
// over-partitioning (bfs_dynamic.cpp) targets, so it is measured here, not
// fixed.
//
// Races: none. The sweep reads only the previous level's array and each
// vertex writes only its own entry of the new one. The count of newly reached
// vertices is an OpenMP reduction; it is an integer, so the depths are
// exactly the serial ones at any thread count.
//
// Usage:  bin/bfs_static <graph-file> [-t threads] [-s source] [-o dist.txt] [options]
//         (options are listed in source_driver.h)

#include <vector>

#include <omp.h>

#include "source_driver.h"

using namespace std;

SourceResult bfs_static(const CSRGraph& g, const SourceParams& p)
{
    const vid_t n = g.n;
    SourceResult res;

    vector<dist_t> depth(n, DIST_INF);      // depths after the previous level
    vector<dist_t> depth_new(n, DIST_INF);  // depths being computed this level
    depth[p.source] = 0;

    const eid_t* row_ptr = g.row_ptr.data();
    const vid_t* col_idx = g.col_idx.data();

    const double t_start = omp_get_wtime();

    for (dist_t level = 0;; ++level) {
        // Re-read after each swap(depth, depth_new).
        const dist_t* cur = depth.data();
        dist_t* nxt = depth_new.data();

        // The sweep, split into equal vertex blocks per thread.
        int64_t added = 0;
        #pragma omp parallel for schedule(static) reduction(+:added)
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
    return run_source_variant(argc, argv, "bfs", "static", bfs_static);
}
