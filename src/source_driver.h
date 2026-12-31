// source_driver.h — command-line driver shared by every BFS and SSSP variant.
//
// The single-source counterpart of driver.h. Each src/bfs_<variant>.cpp and
// src/sssp_<variant>.cpp defines only its traversal function and calls
// run_source_variant() from main(). That keeps the CLI, timing and output
// format identical across variants, so the test harness can compare their
// distances and the benchmarks can compare their times.
//
// Usage:  bin/<algorithm>_<variant> <graph-file> [options]
//   -o FILE   write one "vertex distance" line per vertex to FILE
//             (-1 = not reachable from the source)
//   -t N      number of OpenMP threads (default: OMP_NUM_THREADS / all cores)
//   -r N      run N times and report min / median / max time (default 1)
//   -s V      source vertex (default: the vertex with the most out-edges,
//             lowest id on a tie, so every variant and GraphMat start alike)
//   -p K      partitions per thread, K >= 1 (default 32); used by the
//             dynamic and combined variants, the others ignore it
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <omp.h>

#include "common.h"

using dist_t = int32_t;  // BFS depth or SSSP distance

// Largest SSSP edge weight (weights are 1..WEIGHT_MAX, see sssp_weights.h).
constexpr dist_t WEIGHT_MAX = 255;

// "Not reached". It leaves room for one edge weight, so an SSSP kernel can
// add a weight to any stored distance, reached or not, without a branch and
// without overflow.
constexpr dist_t DIST_INF = INT32_MAX - WEIGHT_MAX;

// Algorithm parameters, passed to every variant.
struct SourceParams {
    vid_t source = 0;     // vertex the traversal starts from
    int partitions = 32;  // partitions per thread (dynamic, combined); the
                          // value chosen for PageRank, see driver.h
};

// Result of one traversal.
struct SourceResult {
    std::vector<dist_t> dist;  // BFS depth or SSSP distance of each vertex;
                               // DIST_INF = not reachable
    int iterations = 0;        // sweeps over the graph, including the last
                               // one, which finds nothing new
    double seconds = 0;        // time spent in the sweeps only (no loading,
                               // no building of layouts or weights)
};

using SourceFn = SourceResult (*)(const CSRGraph&, const SourceParams&);

namespace source_detail {

[[noreturn]] inline void usage(const char* prog) {
    std::cerr << "usage: " << prog << " <graph-file> [-o dist.txt] [-t threads]"
                 " [-r repeats] [-s source] [-p partitions]\n";
    std::exit(1);
}

// Parses a whole-string number; anything else is a usage error.
inline long parse_long(const char* prog, const char* s, long lo) {
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < lo) usage(prog);
    return v;
}

}  // namespace source_detail

// Parses arguments, loads the graph, runs `fn` (repeats times), and reports.
// `algorithm` is "bfs" or "sssp". `parallel` = false marks a single-threaded
// variant: -t is accepted (so scripts can pass it to every variant) but
// threads is reported as 1.
inline int run_source_variant(int argc, char** argv, const char* algorithm,
                              const char* name, SourceFn fn, bool parallel = true) {
    using namespace source_detail;
    const char* prog = argv[0];

    std::string graph_path, out_path;
    SourceParams params;
    long source = -1;  // -1 = pick the default below
    int repeats = 1;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) usage(prog);
            return argv[++i];
        };
        if      (!std::strcmp(a, "-o")) out_path = next();
        else if (!std::strcmp(a, "-t")) omp_set_num_threads(static_cast<int>(parse_long(prog, next(), 1)));
        else if (!std::strcmp(a, "-r")) repeats = static_cast<int>(parse_long(prog, next(), 1));
        else if (!std::strcmp(a, "-s")) source = parse_long(prog, next(), 0);
        else if (!std::strcmp(a, "-p")) params.partitions = static_cast<int>(parse_long(prog, next(), 1));
        else if (a[0] == '-' && a[1] != '\0') usage(prog);
        else if (graph_path.empty()) graph_path = a;
        else usage(prog);
    }
    if (graph_path.empty()) usage(prog);

    // Load the graph (not timed: loading isn't part of the algorithm).
    CSRGraph g;
    try {
        g = load_graph(graph_path);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    if (g.n == 0) {
        std::cerr << "error: graph has no vertices: " << graph_path << "\n";
        return 1;
    }

    if (source < 0) {
        source = std::max_element(g.out_deg.begin(), g.out_deg.end()) - g.out_deg.begin();
    } else if (source >= g.n) {
        std::cerr << "error: source " << source << " is not a vertex (the graph has "
                  << g.n << ")\n";
        return 1;
    }
    params.source = static_cast<vid_t>(source);

    // Start the OpenMP thread pool now: the first parallel region creates the
    // threads (milliseconds), which would otherwise be timed as part of the
    // first sweep.
    #pragma omp parallel
    { volatile int warm = omp_get_thread_num(); (void)warm; }

    std::vector<double> times;
    SourceResult r;
    for (int k = 0; k < repeats; ++k) {
        r = fn(g, params);
        times.push_back(r.seconds);
    }
    std::sort(times.begin(), times.end());

    eid_t reached = 0;
    dist_t farthest = 0;
    for (dist_t d : r.dist) {
        if (d == DIST_INF) continue;
        ++reached;
        farthest = std::max(farthest, d);
    }

    std::cout << "algorithm:   " << algorithm << "\n";
    std::cout << "variant:     " << name << "\n";
    std::cout << "graph:       " << graph_path << "\n";
    std::cout << "vertices:    " << g.n << "\n";
    std::cout << "edges:       " << g.m << "\n";
    std::cout << "source:      " << params.source << "\n";
    std::cout << "threads:     " << (parallel ? omp_get_max_threads() : 1) << "\n";
    std::cout << "iterations:  " << r.iterations << "\n";
    std::cout << "reached:     " << reached << "\n";
    std::cout << "max dist:    " << farthest << "\n";
    std::cout << std::fixed << std::setprecision(9);
    std::cout << "time (s):    " << times[times.size() / 2] << "\n";  // median of the repeats
    if (repeats > 1) {
        std::cout << "time min:    " << times.front() << "  (" << repeats << " runs)\n";
        std::cout << "time max:    " << times.back() << "\n";
    }

    // Save every distance to a file if -o was given.
    if (!out_path.empty()) {
        std::ofstream out(out_path);
        if (!out) {
            std::cerr << "error: cannot open output file: " << out_path << "\n";
            return 1;
        }
        for (size_t v = 0; v < r.dist.size(); ++v)
            out << v << " " << (r.dist[v] == DIST_INF ? -1 : r.dist[v]) << "\n";
        std::cout << "distances written to " << out_path << "\n";
    }
    return 0;
}
