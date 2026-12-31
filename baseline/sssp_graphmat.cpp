// sssp_graphmat.cpp — the SSSP baseline: GraphMat's own SSSP (the paper's code),
// run through our driver so that it reads the same graph file, starts from the
// same source, takes the same options and reports its time the same way as
// every SSSP variant in src/.
//
// The classes SSSP_vertex_type and SSSP below are copied unchanged from
// GraphMat's src/SSSP.cpp (github.com/narayanan2004/GraphMat, commit a892c36,
// BSD 3-clause licence, notice reproduced below). Only the code after them is
// ours: it builds GraphMat's weighted graph from our CSR, sets up the source
// the way GraphMat's own run_sssp does, runs GraphMat's runtime until no
// vertex is active, and times that run.
//
// How it relates to our variants:
// - Same graph, direction and weights: our loader (duplicate edges removed,
//   self-loops kept) builds the edge list, each edge carries the weight
//   src/sssp_weights.h computes from its endpoints, and GraphMat sends along
//   out-edges, so both relax an edge u -> v from u to v.
// - Same algorithm: synchronous Bellman-Ford rounds, so both hold the same
//   distances after each round. The final distances are compared exactly
//   (integers).
// - Different work per round: GraphMat sends only from the vertices whose
//   distance changed in the previous round; our variants pull over every edge
//   (src/sssp_serial.cpp).
// - Timed: run_graph_program only, as in GraphMat's run_sssp. Resetting the
//   vertices, setting the source, and graph_program_init are not timed.
//
// Build:  make graphmat   (fetches GraphMat; needs MPICH and Boost serialization)
// Usage:  bin/graphmat/sssp_graphmat <graph-file> [-t threads] [-s source] [-o dist.txt] [options]
//         (options are listed in source_driver.h; -p is ignored)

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

#include <climits>
#include <cfloat>

#include "GraphMatRuntime.h"

//typedef unsigned char distance_type;
typedef unsigned int distance_type;
//typedef double distance_type;
//typedef float distance_type;

distance_type MAX_DIST = std::numeric_limits<distance_type>::max();

class SSSP_vertex_type {
  public: 
    distance_type distance;
  public:
    SSSP_vertex_type() {
      distance = MAX_DIST;
    }
    bool operator != (const SSSP_vertex_type& p) {
      return (this->distance != p.distance);
    }
    void print() const {
      if (distance < MAX_DIST) {
        std::cout << "distance = " << distance << std::endl;
      } else {
        std::cout << "distance = INF" << std::endl;
      }
    }
};

template <class edge_type>
class SSSP : public GraphMat::GraphProgram<distance_type, distance_type, SSSP_vertex_type, edge_type> {

  public:

  SSSP() {
    this->order = GraphMat::OUT_EDGES;
    this->process_message_requires_vertexprop = false;
  }

  void reduce_function(distance_type& a, const distance_type& b) const {
    a = (a<=b)?(a):(b);
  }

  void process_message(const distance_type& message, const edge_type edge_val, const SSSP_vertex_type& vertexprop, distance_type &res) const {
    res = message + edge_val;
  }

  bool send_message(const SSSP_vertex_type& vertexprop, distance_type& message) const {
    message = vertexprop.distance;
    return true;
  }

  void apply(const distance_type& message_out, SSSP_vertex_type& vertexprop)  {
    vertexprop.distance = std::min(vertexprop.distance, message_out);
  }

};

// ---------------------------------------------------------------------------
// End of the code copied from GraphMat. Everything below is ours.
// ---------------------------------------------------------------------------

#include <cstdlib>
#include <iostream>

#include "../src/sssp_weights.h"

// GraphMat's SSSP, counting the iterations its runtime performs (the runtime
// does not return the count when it runs until convergence).
class CountingSSSP : public SSSP<int> {
  public:
    int iterations = 0;
    void do_every_iteration(int) override { ++iterations; }
};

SourceResult sssp_graphmat(const CSRGraph& g, const SourceParams& p)
{
    // Built once per process: with -r the driver calls this function once per
    // repeat, and graph construction is not part of the timed algorithm.
    static GraphMat::Graph<SSSP_vertex_type, int>* G = nullptr;
    if (G == nullptr) {
        check_distance_range(g);
        // GraphMat ids are 1-based; an edge (src, dst) is src -> dst. Our CSR
        // row v holds the in-neighbors u of v, i.e. the edges u -> v.
        GraphMat::edgelist_t<int> edges(g.n, g.n, static_cast<int>(g.m));
        size_t k = 0;
        for (vid_t v = 0; v < g.n; ++v)
            for (eid_t e = g.row_ptr[v]; e < g.row_ptr[v + 1]; ++e)
                edges.edges[k++] = GraphMat::edge_t<int>(g.col_idx[e] + 1, v + 1,
                                                         edge_weight(g.col_idx[e], v));
        G = new GraphMat::Graph<SSSP_vertex_type, int>();
        G->ReadEdgelist(edges);  // rewrites the ids in place; does not free
        edges.clear();
    }

    // The setup of GraphMat's run_sssp: every vertex at infinity, only the
    // source active and at distance 0.
    CountingSSSP b;
    auto b_tmp = GraphMat::graph_program_init(b, *G);
    SSSP_vertex_type init;
    init.distance = 0;
    G->setAllVertexproperty(SSSP_vertex_type());
    G->setAllInactive();
    G->setVertexproperty(p.source + 1, init);
    G->setActive(p.source + 1);

    const double t_start = omp_get_wtime();
    GraphMat::run_graph_program(&b, *G, GraphMat::UNTIL_CONVERGENCE, &b_tmp);
    const double seconds = omp_get_wtime() - t_start;
    GraphMat::graph_program_clear(b_tmp);

    SourceResult res;
    res.seconds = seconds;
    res.iterations = b.iterations;
    res.dist.resize(g.n);
    for (vid_t v = 0; v < g.n; ++v) {
        const distance_type d = G->getVertexproperty(v + 1).distance;
        res.dist[v] = d == MAX_DIST ? DIST_INF : static_cast<dist_t>(d);
    }
    return res;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    const int rc = run_source_variant(argc, argv, "sssp", "graphmat", sssp_graphmat);
    MPI_Finalize();
    return rc;
}
