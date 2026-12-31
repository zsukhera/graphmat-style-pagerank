// bfs_ell_scalar.cpp — BFS on the sliced-ELLPACK layout, scalar kernel.
//
// Identical to bfs_static.cpp except that the sweep runs over chunks of
// SELL_C = 4 rows (see sell.h) instead of over single rows: step j looks at
// the j-th in-neighbor of each of the four rows, and the chunk stops when
// every row that needed a parent has found one. The j-outer / lane-inner
// order and the all-lanes-or-none stop are those of the AVX2 kernel on this
// layout, so this variant is the control that separates the effect of the
// layout (padding, permuted rows, a chunk scanned as far as its slowest row
// needs) from the effect of SIMD. The layout is the one PageRank uses, built
// once per process, before the timer starts.
//
// The kernel must stay scalar. At -O3 -march=native GCC may turn the
// four-lane step into gathers by itself, which would silently turn this
// control into the SIMD variant. Check after any change to this loop or to
// the compiler: `objdump -d bin/bfs_ell_scalar` must show no vpgather*.
//
// Padding and the extra element: padding entries index depth[n], which is
// kept at DIST_INF, so they never look like a frontier vertex and the kernel
// needs no masks. Index n is also where the empty lanes of a partial last
// chunk read and write: such a lane behaves like a vertex that is never
// reached, and the result is cut back to n entries.
//
// Races: none. The sweep reads only the previous level's array. Each row slot
// of perm is written by exactly one thread (a chunk belongs to one thread),
// and every real vertex appears in exactly one slot. The scratch slot n is
// written only by the last chunk, so by one thread.
//
// Usage:  bin/bfs_ell_scalar <graph-file> [-t threads] [-s source] [-o dist.txt] [options]
//         (options are listed in source_driver.h)

#include <vector>

#include <omp.h>

#include "sell.h"
#include "source_driver.h"

using namespace std;

static_assert(SELL_C == 4, "the kernel in the sweep hard-codes four lanes");

SourceResult bfs_ell_scalar(const CSRGraph& g, const SourceParams& p)
{
    const vid_t n = g.n;
    SourceResult res;

    // Once per process: with -r the driver calls this function once per repeat.
    static const SELLGraph s = build_sell(g, SELL_SIGMA);

    vector<dist_t> depth(n + 1, DIST_INF);      // depths after the previous level
    vector<dist_t> depth_new(n + 1, DIST_INF);  // depths being computed this level
    depth[p.source] = 0;

    const eid_t* chunk_ptr = s.chunk_ptr.data();
    const vid_t* col_idx = s.col_idx.data();
    const vid_t* perm = s.perm.data();
    const vid_t num_chunks = s.num_chunks;

    const double t_start = omp_get_wtime();

    for (dist_t level = 0;; ++level) {
        // Re-read after each swap(depth, depth_new).
        const dist_t* cur = depth.data();
        dist_t* nxt = depth_new.data();

        // The sweep, split into equal chunk blocks per thread.
        int64_t added = 0;
        #pragma omp parallel for schedule(static) reduction(+:added)
        for (vid_t k = 0; k < num_chunks; ++k) {
            const vid_t* slot = perm + static_cast<size_t>(k) * SELL_C;
            dist_t d0 = cur[slot[0]], d1 = cur[slot[1]], d2 = cur[slot[2]], d3 = cur[slot[3]];
            // Lanes whose row has no depth yet, and lanes that saw the frontier.
            const bool open0 = d0 == DIST_INF, open1 = d1 == DIST_INF,
                       open2 = d2 == DIST_INF, open3 = d3 == DIST_INF;
            bool hit0 = false, hit1 = false, hit2 = false, hit3 = false;
            if (open0 | open1 | open2 | open3) {
                const vid_t* idx = col_idx + chunk_ptr[k];
                const vid_t width = s.width(k);
                for (vid_t j = 0; j < width; ++j) {
                    hit0 |= cur[idx[SELL_C * j + 0]] == level;
                    hit1 |= cur[idx[SELL_C * j + 1]] == level;
                    hit2 |= cur[idx[SELL_C * j + 2]] == level;
                    hit3 |= cur[idx[SELL_C * j + 3]] == level;
                    if ((hit0 | !open0) & (hit1 | !open1) & (hit2 | !open2) & (hit3 | !open3))
                        break;
                }
            }
            if (open0 & hit0) { d0 = level + 1; ++added; }
            if (open1 & hit1) { d1 = level + 1; ++added; }
            if (open2 & hit2) { d2 = level + 1; ++added; }
            if (open3 & hit3) { d3 = level + 1; ++added; }
            nxt[slot[0]] = d0;
            nxt[slot[1]] = d1;
            nxt[slot[2]] = d2;
            nxt[slot[3]] = d3;
        }

        swap(depth, depth_new);
        res.iterations = level + 1;
        if (added == 0) break;
    }

    res.seconds = omp_get_wtime() - t_start;
    depth.resize(n);
    res.dist = move(depth);
    return res;
}

int main(int argc, char** argv)
{
    return run_source_variant(argc, argv, "bfs", "ell_scalar", bfs_ell_scalar);
}
