// sssp_ell_scalar.cpp — SSSP on the sliced-ELLPACK layout, scalar kernel.
//
// Identical to sssp_static.cpp except that the sweep runs over chunks of
// SELL_C = 4 rows (see sell.h) instead of over single rows: four running
// minima, and step j takes the j-th in-neighbor of each of the four rows. The
// j-outer / lane-inner order is the memory access order of the AVX2 kernel on
// this layout, so this variant is the control that separates the effect of
// the layout (padding, permuted rows, different access pattern) from the
// effect of SIMD. The layout is the one PageRank uses; it and the weights in
// its slot order are built once per process, before the timer starts.
//
// The kernel must stay scalar. At -O3 -march=native GCC 11 and 13 turn the
// four-lane step into gathers by themselves, which would silently turn this
// control into the SIMD variant, so the vectorizer is switched off for the
// kernel below. Check after any change to this loop or to the compiler:
// `objdump -d bin/sssp_ell_scalar` must show no vpgather*.
//
// Padding and the extra element: padding entries index dist[n], which is kept
// at DIST_INF, and carry weight 0, so a padded candidate is DIST_INF and
// never wins the minimum: the kernel needs no masks. Index n is also where
// the empty lanes of a partial last chunk read and write: such a lane behaves
// like a vertex that is never reached, and the result is cut back to n
// entries.
//
// Races: none. The sweep reads only the previous round's array. Each row slot
// of perm is written by exactly one thread (a chunk belongs to one thread),
// and every real vertex appears in exactly one slot. The scratch slot n is
// written only by the last chunk, so by one thread.
//
// Usage:  bin/sssp_ell_scalar <graph-file> [-t threads] [-s source] [-o dist.txt] [options]
//         (options are listed in source_driver.h)

#include <vector>

#include <omp.h>

#include "sell.h"
#include "source_driver.h"
#include "sssp_weights.h"

using namespace std;

static_assert(SELL_C == 4, "the kernel in the sweep hard-codes four lanes");

#pragma GCC optimize("no-tree-vectorize")

SourceResult sssp_ell_scalar(const CSRGraph& g, const SourceParams& p)
{
    const vid_t n = g.n;
    SourceResult res;

    // Once per process: with -r the driver calls this function once per repeat.
    static const SELLGraph s = build_sell(g, SELL_SIGMA);
    static const vector<dist_t> weights = sell_weights(g, s);

    vector<dist_t> dist(n + 1, DIST_INF);      // distances after the previous round
    vector<dist_t> dist_new(n + 1, DIST_INF);  // distances being computed this round
    dist[p.source] = 0;

    const eid_t* chunk_ptr = s.chunk_ptr.data();
    const vid_t* col_idx = s.col_idx.data();
    const vid_t* perm = s.perm.data();
    const vid_t num_chunks = s.num_chunks;
    const dist_t* w = weights.data();

    const double t_start = omp_get_wtime();

    for (int round = 0;; ++round) {
        // Re-read after each swap(dist, dist_new).
        const dist_t* cur = dist.data();
        dist_t* nxt = dist_new.data();

        // The sweep, split into equal chunk blocks per thread.
        int changed = 0;
        #pragma omp parallel for schedule(static) reduction(|:changed)
        for (vid_t k = 0; k < num_chunks; ++k) {
            const vid_t* slot = perm + static_cast<size_t>(k) * SELL_C;
            const dist_t d0 = cur[slot[0]], d1 = cur[slot[1]], d2 = cur[slot[2]], d3 = cur[slot[3]];
            dist_t best0 = d0, best1 = d1, best2 = d2, best3 = d3;
            const vid_t* idx = col_idx + chunk_ptr[k];
            const dist_t* wk = w + chunk_ptr[k];
            const vid_t width = s.width(k);
            for (vid_t j = 0; j < width; ++j) {
                best0 = min(best0, cur[idx[SELL_C * j + 0]] + wk[SELL_C * j + 0]);
                best1 = min(best1, cur[idx[SELL_C * j + 1]] + wk[SELL_C * j + 1]);
                best2 = min(best2, cur[idx[SELL_C * j + 2]] + wk[SELL_C * j + 2]);
                best3 = min(best3, cur[idx[SELL_C * j + 3]] + wk[SELL_C * j + 3]);
            }
            nxt[slot[0]] = best0;
            nxt[slot[1]] = best1;
            nxt[slot[2]] = best2;
            nxt[slot[3]] = best3;
            changed |= (best0 != d0) | (best1 != d1) | (best2 != d2) | (best3 != d3);
        }

        swap(dist, dist_new);
        res.iterations = round + 1;
        if (!changed) break;
    }

    res.seconds = omp_get_wtime() - t_start;
    dist.resize(n);
    res.dist = move(dist);
    return res;
}

int main(int argc, char** argv)
{
    return run_source_variant(argc, argv, "sssp", "ell_scalar", sssp_ell_scalar);
}
