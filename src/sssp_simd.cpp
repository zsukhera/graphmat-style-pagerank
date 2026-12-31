// sssp_simd.cpp — SSSP on the sliced-ELLPACK layout, AVX2 kernel.
//
// Identical to sssp_ell_scalar.cpp (same layout, same `schedule(static)` over
// chunks) except for the sweep: one running minimum per lane, one lane per
// row. Step j loads the four adjacent 32-bit indices and the four weights,
// gathers the four in-neighbor distances with vpgatherdd, adds the weights
// and takes the minimum. Integer min is exact in any order, so this variant
// gives the same distances as every other one. Comparing it with ell_scalar
// measures SIMD alone.
//
// Four lanes, not eight: distances are 32-bit, so an AVX2 register would hold
// eight, but the layout is the SELL_C = 4 one PageRank uses and is kept
// unchanged, so the gathers are the 128-bit form.
//
// AVX2 has no scatter instruction, so the four results are stored to a small
// buffer and written to nxt[perm[slot]] with four scalar stores: the rows of
// a chunk are not adjacent vertices.
//
// The layout, the padding and the scratch element at index n are described in
// sssp_ell_scalar.cpp and sell.h. Races: none, as in sssp_ell_scalar.cpp.
//
// Usage:  bin/sssp_simd <graph-file> [-t threads] [-s source] [-o dist.txt] [options]
//         (options are listed in source_driver.h)

#if !defined(__AVX2__)
#error "sssp_simd.cpp needs AVX2: build with -mavx2 or -march=native on an AVX2 CPU"
#endif

#include <immintrin.h>

#include <vector>

#include <omp.h>

#include "sell.h"
#include "source_driver.h"
#include "sssp_weights.h"

using namespace std;

static_assert(SELL_C == 4, "the kernel in the sweep hard-codes four lanes (__m128i)");

SourceResult sssp_simd(const CSRGraph& g, const SourceParams& p)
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
            const __m128i own = _mm_i32gather_epi32(
                cur, _mm_loadu_si128(reinterpret_cast<const __m128i*>(slot)), 4);
            __m128i best = own;
            const vid_t* idx = col_idx + chunk_ptr[k];
            const dist_t* wk = w + chunk_ptr[k];
            const vid_t width = s.width(k);
            for (vid_t j = 0; j < width; ++j) {
                const __m128i lanes = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(idx + SELL_C * j));
                const __m128i step = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(wk + SELL_C * j));
                best = _mm_min_epi32(best, _mm_add_epi32(
                    _mm_i32gather_epi32(cur, lanes, 4), step));
            }
            dist_t out[SELL_C];
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out), best);
            for (int lane = 0; lane < SELL_C; ++lane) nxt[slot[lane]] = out[lane];
            changed |= _mm_movemask_epi8(_mm_cmpeq_epi32(best, own)) != 0xFFFF;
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
    return run_source_variant(argc, argv, "sssp", "simd", sssp_simd);
}
