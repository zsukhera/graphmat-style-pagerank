// bfs_simd.cpp — BFS on the sliced-ELLPACK layout, AVX2 kernel.
//
// Identical to bfs_ell_scalar.cpp (same layout, same `schedule(static)` over
// chunks) except for the sweep: one lane per row. The four depths of a
// chunk's rows are gathered first; if any is unset, step j loads the four
// adjacent 32-bit indices, gathers the four in-neighbor depths with
// vpgatherdd, compares them with the current level and stops when every lane
// that needed a parent has one. Comparing this variant with ell_scalar
// measures SIMD alone.
//
// Four lanes, not eight: depths are 32-bit, so an AVX2 register would hold
// eight, but the layout is the SELL_C = 4 one PageRank uses and is kept
// unchanged, so the gathers are the 128-bit form.
//
// AVX2 has no scatter instruction, so the four results are stored to a small
// buffer and written to nxt[perm[slot]] with four scalar stores: the rows of
// a chunk are not adjacent vertices.
//
// The layout, the padding and the scratch element at index n are described in
// bfs_ell_scalar.cpp and sell.h. Races: none, as in bfs_ell_scalar.cpp.
//
// Usage:  bin/bfs_simd <graph-file> [-t threads] [-s source] [-o dist.txt] [options]
//         (options are listed in source_driver.h)

#if !defined(__AVX2__)
#error "bfs_simd.cpp needs AVX2: build with -mavx2 or -march=native on an AVX2 CPU"
#endif

#include <immintrin.h>

#include <vector>

#include <omp.h>

#include "sell.h"
#include "source_driver.h"

using namespace std;

static_assert(SELL_C == 4, "the kernel in the sweep hard-codes four lanes (__m128i)");

SourceResult bfs_simd(const CSRGraph& g, const SourceParams& p)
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

    const __m128i unset = _mm_set1_epi32(DIST_INF);

    const double t_start = omp_get_wtime();

    for (dist_t level = 0;; ++level) {
        // Re-read after each swap(depth, depth_new).
        const dist_t* cur = depth.data();
        dist_t* nxt = depth_new.data();

        const __m128i frontier = _mm_set1_epi32(level);
        const __m128i deeper = _mm_set1_epi32(level + 1);

        // The sweep, split into equal chunk blocks per thread.
        int64_t added = 0;
        #pragma omp parallel for schedule(static) reduction(+:added)
        for (vid_t k = 0; k < num_chunks; ++k) {
            const vid_t* slot = perm + static_cast<size_t>(k) * SELL_C;
            const __m128i own = _mm_i32gather_epi32(
                cur, _mm_loadu_si128(reinterpret_cast<const __m128i*>(slot)), 4);
            // Lanes whose row has no depth yet, and lanes that saw the frontier.
            const __m128i open = _mm_cmpeq_epi32(own, unset);
            __m128i hit = _mm_setzero_si128();
            if (!_mm_testz_si128(open, open)) {
                const vid_t* idx = col_idx + chunk_ptr[k];
                const vid_t width = s.width(k);
                for (vid_t j = 0; j < width; ++j) {
                    const __m128i lanes = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(idx + SELL_C * j));
                    hit = _mm_or_si128(hit, _mm_cmpeq_epi32(
                        _mm_i32gather_epi32(cur, lanes, 4), frontier));
                    if (_mm_testc_si128(hit, open)) break;  // every open lane has a hit
                }
                hit = _mm_and_si128(hit, open);
            }
            dist_t out[SELL_C];
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out),
                             _mm_blendv_epi8(own, deeper, hit));
            for (int lane = 0; lane < SELL_C; ++lane) nxt[slot[lane]] = out[lane];
            added += __builtin_popcount(_mm_movemask_ps(_mm_castsi128_ps(hit)));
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
    return run_source_variant(argc, argv, "bfs", "simd", bfs_simd);
}
