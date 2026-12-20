// bandwidth.cpp — sustained memory bandwidth, the slanted roof of the roofline.
//
// The STREAM triad, a[i] = b[i] + s * c[i], over three arrays far larger than
// the L3 cache, timed with omp_get_wtime(); the best of BW_REPEATS runs is
// reported, as STREAM does. Bytes per element: 24 (read b and c, write a),
// STREAM's convention. Write-allocate traffic is not counted, so the figure
// is a conservative bandwidth.
//
// Not a PageRank variant. Build it into bin/tools/, because bench/run_bench.sh
// and bench/run_perf.sh run every file directly in bin/:
//     mkdir -p bin/tools
//     g++ -std=c++17 -O3 -march=native -fopenmp bench/bandwidth.cpp -o bin/tools/bandwidth
// Run it with the benchmarks' thread placement, one thread count per argument:
//     OMP_PLACES=cores OMP_PROC_BIND=close bin/tools/bandwidth 1 2 4 8 16 > bandwidth.csv
// and keep the file as results/machines/<name>/bandwidth.csv.
// Output (CSV on stdout): threads,triad_gb_per_s
// Environment: BW_ELEMS doubles per array (default 2^26, 1.5 GiB in all),
//              BW_REPEATS (default 10).

#include <cstdio>
#include <cstdlib>
#include <vector>

#include <omp.h>

using namespace std;

static long env_long(const char* name, long fallback)
{
    const char* s = getenv(name);
    return s ? strtol(s, nullptr, 10) : fallback;
}

int main(int argc, char** argv)
{
    const long n = env_long("BW_ELEMS", 1L << 26);
    const long repeats = env_long("BW_REPEATS", 10);
    if (argc < 2 || n < 1 || repeats < 1) {
        fprintf(stderr, "usage: %s THREADS... (e.g. 1 2 4 8 16)\n", argv[0]);
        return 2;
    }

    vector<double> a(n), b(n), c(n);
    // First touch in parallel, with the same static split as the timed loop.
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; ++i) { a[i] = 0.0; b[i] = 1.0; c[i] = 2.0; }

    double* pa = a.data();
    const double* pb = b.data();
    const double* pc = c.data();
    const double s = 3.0;

    printf("threads,triad_gb_per_s\n");
    for (int k = 1; k < argc; ++k) {
        const int t = atoi(argv[k]);
        if (t < 1) { fprintf(stderr, "error: bad thread count %s\n", argv[k]); return 2; }
        omp_set_num_threads(t);
        double best = 1e30;
        for (long r = 0; r < repeats; ++r) {
            const double t0 = omp_get_wtime();
            #pragma omp parallel for schedule(static)
            for (long i = 0; i < n; ++i) pa[i] = pb[i] + s * pc[i];
            const double dt = omp_get_wtime() - t0;
            if (dt < best) best = dt;
        }
        printf("%d,%.2f\n", t, 24.0 * n / best / 1e9);
        fflush(stdout);
    }

    // Read the result so the compiler cannot drop the timed loops.
    double sum = 0.0;
    for (long i = 0; i < n; i += 4096) sum += pa[i];
    fprintf(stderr, "checksum %.1f\n", sum);
    return 0;
}
