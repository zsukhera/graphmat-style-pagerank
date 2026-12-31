// bfs_graphmat.cpp — the BFS baseline: GraphMat's own BFS (the paper's code),
// run through our driver so that it reads the same graph file, starts from the
// same source, takes the same options and reports its time the same way as
// every BFS variant in src/.
//
// The classes BFSD2 and BFS2 below are copied unchanged from GraphMat's
// src/BFS.cpp (github.com/narayanan2004/GraphMat, commit a892c36, BSD 3-clause
// licence, notice reproduced below). Only the code after them is ours: it
// builds GraphMat's graph from our CSR, sets up the source the way GraphMat's
// own run_bfs does, runs GraphMat's runtime until no vertex is active, and
// times that run.
//
// How it relates to our variants:
// - Same graph and direction: our loader (duplicate edges removed, self-loops
//   kept) builds the edge list, and GraphMat sends along out-edges, so both
//   follow an edge u -> v from u to v.
// - Same result: the depth of every vertex, compared exactly (integers).
// - Different work per level: GraphMat's sparse vectors touch only the
//   out-edges of the frontier; our variants pull over every vertex that has
//   no depth yet (src/bfs_serial.cpp).
// - Timed: run_graph_program only, as in GraphMat's run_bfs. Resetting the
//   vertices, setting their ids and the source, and graph_program_init are
//   not timed.
//
// Build:  make graphmat   (fetches GraphMat; needs MPICH and Boost serialization)
// Usage:  bin/graphmat/bfs_graphmat <graph-file> [-t threads] [-s source] [-o dist.txt] [options]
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

#include "GraphMatRuntime.h"
#include <climits>
#include <ostream>

typedef unsigned int depth_type;

depth_type MAX_DIST = std::numeric_limits<depth_type>::max();

class BFSD2 {
  public: 
    depth_type depth;
    unsigned long long int parent;
    unsigned long long int id;
  public:
    BFSD2() {
      depth = MAX_DIST;
      parent = -1;
      id = -1;
    }
    bool operator != (const BFSD2& p) {
      return (this->depth != p.depth);
    }

  friend std::ostream &operator<<(std::ostream &outstream, const BFSD2 & val)
    {
      outstream << val.depth; 
      return outstream;
    }
};

class BFS2 : public GraphMat::GraphProgram<unsigned long long int, unsigned long long int, BFSD2> {

  public:
    depth_type current_depth;
    
  public:

  BFS2() {
    current_depth = 1;
    this->order = GraphMat::OUT_EDGES;
    this->process_message_requires_vertexprop = false;
  }

  void reduce_function(unsigned long long int& a, const unsigned long long int& b) const {
    a=b;
  }

  void process_message(const unsigned long long int& message, const int edge_val, const BFSD2& vertexprop, unsigned long long int &res) const {
    res = message;
  }

  bool send_message(const BFSD2& vertexprop, unsigned long long int& message) const {
    message = vertexprop.id;
    return (vertexprop.depth == current_depth-1);
  }

  void apply(const unsigned long long int& message_out, BFSD2& vertexprop)  {
    if (vertexprop.depth == MAX_DIST) {
      vertexprop.depth = current_depth;
      vertexprop.parent = message_out;
    }
  }

  void do_every_iteration(int iteration_number) {
    current_depth++;
  }

};

// ---------------------------------------------------------------------------
// End of the code copied from GraphMat. Everything below is ours.
// ---------------------------------------------------------------------------

#include <cstdlib>
#include <iostream>

#include "../src/source_driver.h"

SourceResult bfs_graphmat(const CSRGraph& g, const SourceParams& p)
{
    // Built once per process: with -r the driver calls this function once per
    // repeat, and graph construction is not part of the timed algorithm.
    static GraphMat::Graph<BFSD2>* G = nullptr;
    if (G == nullptr) {
        // GraphMat ids are 1-based; an edge (src, dst) is src -> dst. Our CSR
        // row v holds the in-neighbors u of v, i.e. the edges u -> v.
        GraphMat::edgelist_t<int> edges(g.n, g.n, static_cast<int>(g.m));
        size_t k = 0;
        for (vid_t v = 0; v < g.n; ++v)
            for (eid_t e = g.row_ptr[v]; e < g.row_ptr[v + 1]; ++e)
                edges.edges[k++] = GraphMat::edge_t<int>(g.col_idx[e] + 1, v + 1, 1);
        G = new GraphMat::Graph<BFSD2>();
        G->ReadEdgelist(edges);  // rewrites the ids in place; does not free
        edges.clear();
    }

    // The setup of GraphMat's run_bfs: every vertex unreached and knowing its
    // own id, only the source active and at depth 0.
    G->setAllVertexproperty(BFSD2());
    for (int i = 0; i < G->getNumberOfVertices(); i++) {
        BFSD2 vp = G->getVertexproperty(i + 1);
        vp.id = i + 1;
        G->setVertexproperty(i + 1, vp);
    }
    BFS2 b;
    auto b_tmp = GraphMat::graph_program_init(b, *G);
    G->setAllInactive();
    BFSD2 source = G->getVertexproperty(p.source + 1);
    source.depth = 0;
    G->setVertexproperty(p.source + 1, source);
    G->setActive(p.source + 1);

    const double t_start = omp_get_wtime();
    GraphMat::run_graph_program(&b, *G, GraphMat::UNTIL_CONVERGENCE, &b_tmp);
    const double seconds = omp_get_wtime() - t_start;
    GraphMat::graph_program_clear(b_tmp);

    SourceResult res;
    res.seconds = seconds;
    // BFS2 starts current_depth at 1 and adds one in do_every_iteration.
    res.iterations = static_cast<int>(b.current_depth) - 1;
    res.dist.resize(g.n);
    for (vid_t v = 0; v < g.n; ++v) {
        const depth_type d = G->getVertexproperty(v + 1).depth;
        res.dist[v] = d == MAX_DIST ? DIST_INF : static_cast<dist_t>(d);
    }
    return res;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    const int rc = run_source_variant(argc, argv, "bfs", "graphmat", bfs_graphmat);
    MPI_Finalize();
    return rc;
}
