// sssp_combined.cpp — SSSP with dynamic over-partitioning plus the AVX2 kernel.
//
// Identical to sssp_simd.cpp except for the schedule of the sweep:
// `schedule(dynamic, chunk)` over the SELL chunks, with
// chunk = ceil(num_chunks / (K * T)) (K = -p, T = threads), the same rule as
// sssp_dynamic.cpp uses for rows. It combines the two optimisations, so
// comparing it with simd isolates dynamic scheduling on the SIMD kernel, and
// comparing it with dynamic isolates the SIMD kernel under the same schedule.
//
// The layout, the AVX2 kernel, the padding and the scratch element are
// described in sssp_simd.cpp, sssp_ell_scalar.cpp and sell.h.
//
// Races: none. A partition is a contiguous range of chunks handed to exactly
// one thread, so each row slot of perm is written by one thread, and every
// real vertex appears in exactly one slot. Which thread computes a chunk does
// not change its value.
//
// Usage:  bin/sssp_combined <graph-file> [-t threads] [-p partitions] [-s source] [-o dist.txt] [options]
//         (options are listed in source_driver.h)

#if !defined(__AVX2__)
#error "sssp_combined.cpp needs AVX2: build with -mavx2 or -march=native on an AVX2 CPU"
#endif

#include <immintrin.h>

#include <vector>

#include <omp.h>

#include "sell.h"
#include "source_driver.h"
#include "sssp_weights.h"

using namespace std;

static_assert(SELL_C == 4, "the kernel in the sweep hard-codes four lanes (__m128i)");

SourceResult sssp_combined(const CSRGraph& g, const SourceParams& p)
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

    // At least 1: K * T can exceed num_chunks on tiny graphs. 64-bit so K * T cannot overflow.
    const int64_t parts = static_cast<int64_t>(p.partitions) * omp_get_max_threads();
    const int chunk = static_cast<int>(max<int64_t>(1, (num_chunks + parts - 1) / parts));

    const double t_start = omp_get_wtime();

    for (int round = 0;; ++round) {
        // Re-read after each swap(dist, dist_new).
        const dist_t* cur = dist.data();
        dist_t* nxt = dist_new.data();

        // The sweep, over-partitioned and handed out dynamically.
        int changed = 0;
        #pragma omp parallel for schedule(dynamic, chunk) reduction(|:changed)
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
    return run_source_variant(argc, argv, "sssp", "combined", sssp_combined);
}
