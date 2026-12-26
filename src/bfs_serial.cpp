// bfs_serial.cpp — serial breadth-first search baseline.
//
// Every parallel BFS variant is checked against this file's output, so it is
// kept deliberately simple: one thread, no SIMD, no tricks.
//
// BFS is written the way PageRank is in this project: as a generalized sparse
// matrix-vector multiply over the transposed adjacency matrix Aᵀ, one multiply
// per BFS level. Each vertex that has no depth yet pulls from its in-neighbors
// and takes depth = level + 1 if one of them is on the current level:
//
//     depth_new[v] = level + 1   if depth[v] is unset and some u -> v has depth[u] == level
//                    depth[v]    otherwise
//
// with the steps of GraphMat's BFS program mapped as:
//     SEND_MESSAGE     only the vertices at depth == level send
//     PROCESS_MESSAGE  look at depth[u] of each in-neighbor u of v
//     REDUCE           "did any in-neighbor send": stop at the first one
//     APPLY            a vertex without a depth takes level + 1
//
// GraphMat pushes from the frontier along out-edges. Pulling over all
// vertices instead is what keeps the sweep race-free on the CSR of Aᵀ, the
// layout every other variant in this project uses. Two things keep it from
// costing a full pass over the edges per level: a vertex that has a depth is
// skipped without looking at its edges, and a vertex without one stops at its
// first in-neighbor on the frontier.
//
// Depths are read from the previous level's array and written to a second
// one, as PageRank does with its ranks, so no sweep reads what it writes.
//
// Usage:  bin/bfs_serial <graph-file> [-s source] [-o dist.txt] [options]
//         (options are listed in source_driver.h)

#include <vector>

#include <omp.h>  // only for omp_get_wtime(); this variant runs on one thread

#include "source_driver.h"

using namespace std;

// Runs BFS on g from p.source until a level reaches no new vertex.
SourceResult bfs_serial(const CSRGraph& g, const SourceParams& p)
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

        // The sweep. Each vertex writes only nxt[v], so iterations of the
        // outer loop are independent; the parallel variants split it.
        int64_t added = 0;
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
        if (added == 0) break;  // the frontier is empty: nothing left to reach
    }

    res.seconds = omp_get_wtime() - t_start;
    res.dist = move(depth);
    return res;
}

int main(int argc, char** argv)
{
    return run_source_variant(argc, argv, "bfs", "serial", bfs_serial,
                              /*parallel=*/false);
}
