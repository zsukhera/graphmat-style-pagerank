// pagerank_graphmat.cpp — the baseline: GraphMat's own PageRank (the paper's code),
// run through our driver so that it reads the same graph file, takes the same
// options and reports its time the same way as every variant in src/.
//
// The classes PR, Degree and PageRank below are copied unchanged from
// GraphMat's src/PageRank.cpp (github.com/narayanan2004/GraphMat, commit
// a892c36, BSD 3-clause licence, notice reproduced below). Only the code after
// them is ours: it builds GraphMat's graph from our CSR, runs GraphMat's
// runtime for a fixed number of iterations, and times that run.
//
// How it relates to our variants:
// - Same graph: our loader (duplicate edges removed, self-loops kept) builds
//   the edge list, so GraphMat and our variants see identical edges.
// - Same damping: GraphMat's update is alpha + (1 - alpha) * sum, so alpha is
//   set to 1 - d. Its fixed point is a constant multiple of ours (our
//   dangling-rank term only rescales it), so after normalization the ranks
//   are the same, with one exception: GraphMat applies the update only to
//   vertices that receive a message, so a vertex with no in-edges keeps its
//   initial value 0.3 instead of alpha. On email-Enron, where every vertex has
//   an in-edge, the ranks agree with ours to float rounding (L1 8e-7); on the
//   other graphs a simulation of this rule reproduces the measured difference
//   exactly (tools/graphmat_semantics.py; results in
//   results/machines/<machine>/graphmat_check.txt and graphmat_semantics.txt).
// - GraphMat computes in float; our variants in double.
// - With -e 0 it runs exactly -i iterations, like our variants. With -e > 0
//   it runs until GraphMat's own convergence test passes (every vertex changes
//   by less than 1e-5); the -e value itself is not used.
// - The reported ranks are normalized to sum to 1, the scale our variants use.
//
// Build:  make graphmat   (fetches GraphMat; needs MPICH and Boost serialization)
// Usage:  bin/graphmat/pagerank_graphmat <graph-file> [-t threads] [-o ranks.txt] [options]
//         (options are listed in driver.h; -p is ignored)

// GraphMat calls _popcnt32 and _bit_scan_forward, which the Intel compiler
// provides built in; GCC declares them in <x86intrin.h>, which GraphMat's
// headers never include, so it must come first.
#include <x86intrin.h>

/******************************************************************************
** Copyright (c) 2015, Intel Corporation                                     **
** All rights reserved.                                                      **
**                                                                           **
** Redistribution and use in source and binary forms, with or without        **
** modification, are permitted provided that the following conditions        **
** are met:                                                                  **
** 1. Redistributions of source code must retain the above copyright         **
**    notice, this list of conditions and the following disclaimer.          **
** 2. Redistributions in binary form must reproduce the above copyright      **
**    notice, this list of conditions and the following disclaimer in the    **
**    documentation and/or other materials provided with the distribution.   **
** 3. Neither the name of the copyright holder nor the names of its          **
**    contributors may be used to endorse or promote products derived        **
**    from this software without specific prior written permission.          **
**                                                                           **
** THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS       **
** "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT         **
** LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR     **
** A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT      **
** HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,    **
** SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED  **
** TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR    **
** PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF    **
** LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING      **
** NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS        **
** SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
* ******************************************************************************/
/* Narayanan Sundaram (Intel Corp.)
 * ******************************************************************************/
#include "GraphMatRuntime.h"


class PR {
  public:
    float pagerank;
    int degree;
  public:
    PR() {
      pagerank = 0.3;
      degree = 0;
    }
    int operator!=(const PR& p) {
      return (fabs(p.pagerank-pagerank)>1e-5);
    }
    friend std::ostream &operator<<(std::ostream &outstream, const PR & val)
    {
      outstream << val.pagerank;
      return outstream;
    }
};

template<class V, class E=int>
class Degree : public GraphMat::GraphProgram<int, int, V, E> {
  public:

  Degree() {
    this->order = GraphMat::IN_EDGES;
    this->process_message_requires_vertexprop = false;
  }

  bool send_message(const V& vertexprop, int& message) const {
    message = 1;
    return true;
  }

  void process_message(const int& message, const E edge_value, const V& vertexprop, int& result) const {
    result = message;
  }

  void reduce_function(int& a, const int& b) const {
    a += b;
  }

  void apply(const int& message_out, V& vertexprop) {
    vertexprop.degree = message_out;
  }

};

template <class E>
class PageRank : public GraphMat::GraphProgram<float, float, PR, E> {
  public:
    float alpha;

  public:

  PageRank(float a=0.3) {
    alpha = a;
    this->activity = GraphMat::ALL_VERTICES;
    this->process_message_requires_vertexprop = false;
  }

  void reduce_function(float& a, const float& b) const {
    a += b;
  }
  void process_message(const float& message, const E edge_val, const PR& vertexprop, float& res) const {
    res = message;
  }
  bool send_message(const PR& vertexprop, float& message) const {
    if (vertexprop.degree == 0) {
      message = 0.0;
    } else {
      message = vertexprop.pagerank/(float)vertexprop.degree;
    }
    return true;
  }
  void apply(const float& message_out, PR& vertexprop) {
    vertexprop.pagerank = alpha + (1.0-alpha)*message_out; //non-delta update
  }

};

// ---------------------------------------------------------------------------
// End of the code copied from GraphMat. Everything below is ours.
// ---------------------------------------------------------------------------

#include <cstdlib>
#include <iostream>

#include "../src/driver.h"

// GraphMat's PageRank, counting the iterations its runtime performs (the
// runtime does not return the count when it runs until convergence).
class CountingPageRank : public PageRank<int> {
  public:
    int iterations = 0;
    explicit CountingPageRank(float a) : PageRank<int>(a) {}
    void do_every_iteration(int) override { ++iterations; }
};

PRResult pageRank_graphmat(const CSRGraph& g, const PRParams& p)
{
    // Built once per process: with -r the driver calls this function once per
    // repeat, and graph construction is not part of the timed algorithm.
    static GraphMat::Graph<PR, int>* G = nullptr;
    if (G == nullptr) {
        // GraphMat ids are 1-based; an edge (src, dst) is src -> dst. Our CSR
        // row v holds the in-neighbors u of v, i.e. the edges u -> v.
        GraphMat::edgelist_t<int> edges(g.n, g.n, static_cast<int>(g.m));
        size_t k = 0;
        for (vid_t v = 0; v < g.n; ++v)
            for (eid_t e = g.row_ptr[v]; e < g.row_ptr[v + 1]; ++e)
                edges.edges[k++] = GraphMat::edge_t<int>(g.col_idx[e] + 1, v + 1, 1);
        G = new GraphMat::Graph<PR, int>();
        G->ReadEdgelist(edges);  // rewrites the ids in place; does not free
        edges.clear();
    }

    // Out-degrees, with GraphMat's own Degree program (not timed, as in the
    // original PageRank.cpp, which times it separately).
    G->setAllVertexproperty(PR());
    Degree<PR, int> dg;
    auto dg_tmp = GraphMat::graph_program_init(dg, *G);
    G->setAllActive();
    GraphMat::run_graph_program(&dg, *G, 1, &dg_tmp);
    GraphMat::graph_program_clear(dg_tmp);
    for (vid_t v = 0; v < g.n; ++v) {
        if (G->getVertexproperty(v + 1).degree != g.out_deg[v]) {
            std::cerr << "error: GraphMat degree of vertex " << v << " is "
                      << G->getVertexproperty(v + 1).degree << ", expected out-degree "
                      << g.out_deg[v] << " (edge direction mismatch)\n";
            std::exit(1);
        }
    }

    CountingPageRank pr(static_cast<float>(1.0 - p.d));
    auto pr_tmp = GraphMat::graph_program_init(pr, *G);
    const int iterations = p.eps > 0.0 ? GraphMat::UNTIL_CONVERGENCE : p.max_iters;

    const double t_start = omp_get_wtime();
    G->setAllActive();
    GraphMat::run_graph_program(&pr, *G, iterations, &pr_tmp);
    const double seconds = omp_get_wtime() - t_start;
    GraphMat::graph_program_clear(pr_tmp);

    PRResult res;
    res.seconds = seconds;
    res.iterations = pr.iterations;
    res.converged = p.eps > 0.0;
    res.rank.resize(g.n);
    double sum = 0.0;
    for (vid_t v = 0; v < g.n; ++v) {
        res.rank[v] = G->getVertexproperty(v + 1).pagerank;
        sum += res.rank[v];
    }
    for (double& r : res.rank) r /= sum;
    return res;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    const int rc = run_variant(argc, argv, "graphmat", pageRank_graphmat);
    MPI_Finalize();
    return rc;
}
