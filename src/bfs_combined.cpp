// bfs_combined.cpp — BFS with dynamic over-partitioning plus the AVX2 kernel.
//
// Identical to bfs_simd.cpp except for the schedule of the sweep:
// `schedule(dynamic, chunk)` over the SELL chunks, with
// chunk = ceil(num_chunks / (K * T)) (K = -p, T = threads), the same rule as
// bfs_dynamic.cpp uses for rows. It combines the two optimisations, so
// comparing it with simd isolates dynamic scheduling on the SIMD kernel, and
// comparing it with dynamic isolates the SIMD kernel under the same schedule.
//
// The layout, the AVX2 kernel, the padding and the scratch element are
// described in bfs_simd.cpp, bfs_ell_scalar.cpp and sell.h.
//
// Races: none. A partition is a contiguous range of chunks handed to exactly
// one thread, so each row slot of perm is written by one thread, and every
// real vertex appears in exactly one slot. Which thread computes a chunk does
// not change its value.
//
// Usage:  bin/bfs_combined <graph-file> [-t threads] [-p partitions] [-s source] [-o dist.txt] [options]
//         (options are listed in source_driver.h)

#if !defined(__AVX2__)
#error "bfs_combined.cpp needs AVX2: build with -mavx2 or -march=native on an AVX2 CPU"
#endif

#include <immintrin.h>

#include <vector>

#include <omp.h>

#include "sell.h"
#include "source_driver.h"

using namespace std;

static_assert(SELL_C == 4, "the kernel in the sweep hard-codes four lanes (__m128i)");

SourceResult bfs_combined(const CSRGraph& g, const SourceParams& p)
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

    // At least 1: K * T can exceed num_chunks on tiny graphs. 64-bit so K * T cannot overflow.
    const int64_t parts = static_cast<int64_t>(p.partitions) * omp_get_max_threads();
    const int chunk = static_cast<int>(max<int64_t>(1, (num_chunks + parts - 1) / parts));

    const double t_start = omp_get_wtime();

    for (dist_t level = 0;; ++level) {
        // Re-read after each swap(depth, depth_new).
        const dist_t* cur = depth.data();
        dist_t* nxt = depth_new.data();

        const __m128i frontier = _mm_set1_epi32(level);
        const __m128i deeper = _mm_set1_epi32(level + 1);

        // The sweep, over-partitioned and handed out dynamically.
        int64_t added = 0;
        #pragma omp parallel for schedule(dynamic, chunk) reduction(+:added)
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
    return run_source_variant(argc, argv, "bfs", "combined", bfs_combined);
}
